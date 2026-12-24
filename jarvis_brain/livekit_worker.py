"""Jarvis Apex LiveKit Voice Worker (AgentServer num_idle_processes=1) + E2E latency harness.

Runs 100% on CPU (SMT siblings 12-15, 0 MiB VRAM):
- Silero VAD + LiveKit Semantic EOU (EnglishModel)
- Locked CPU STT (Moonshine v2 Streaming or Parakeet TDT 0.6B v3 int8)
- Tier-0 Deterministic Reflex Router (<15ms OS actions, <90ms audio ack)
- Hermes /p/jarvis/v1/runs SSE streaming -> In-process Phonon 31M TTS (3-word prosodic flush)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
import uuid
from pathlib import Path
from typing import AsyncIterator

import httpx
import numpy as np
import psutil
from livekit import agents, rtc
from livekit.agents import Agent, AgentServer, AgentSession, JobContext, stt, tts, llm
from livekit.plugins import silero
from livekit.plugins.turn_detector.english import EnglishModel

from jarvis_audio.phonon_tts import PhononTTS, ProsodicChunker, sanitize_for_speech
from jarvis_audio.stt_engine import STTEngine, load_locked_stt
from jarvis_brain.reflex_router import ReflexRouter

HERMES_BASE = "http://127.0.0.1:8642"
HERMES_ENV_PATH = Path("/home/md/.hermes/.env")
LIVEKIT_ENV_PATH = Path("/home/md/.local/share/jarvis/livekit.env")


def load_env_file(path: Path) -> dict[str, str]:
    vals: dict[str, str] = {}
    if not path.exists():
        return vals
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        vals[k.strip()] = v.strip().strip('"').strip("'")
    return vals


def load_hermes_key() -> str:
    return load_env_file(HERMES_ENV_PATH).get("API_SERVER_KEY", "")


class JarvisLocalSTT(stt.STT):
    """Wraps our locked CPU STT engine for LiveKit AgentSession."""

    def __init__(self, engine: STTEngine) -> None:
        super().__init__(
            capabilities=stt.STTCapabilities(streaming=False, interim_results=False)
        )
        self._engine = engine

    async def _recognize_impl(self, buffer, *, language=None, conn_options=None) -> stt.SpeechEvent:
        frame = rtc.combine_audio_frames(buffer) if isinstance(buffer, list) else buffer
        pcm16 = bytes(frame.data)
        sr = frame.sample_rate
        # Resample to 16kHz if LiveKit delivered 48kHz
        if sr != 16000:
            arr = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32)
            if frame.num_channels > 1:
                arr = arr.reshape(-1, frame.num_channels).mean(axis=1)
            n_out = int(round(len(arr) * 16000 / sr))
            x_old = np.linspace(0.0, 1.0, len(arr), endpoint=False)
            x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
            pcm16 = np.clip(np.interp(x_new, x_old, arr), -32768, 32767).astype(np.int16).tobytes()
            sr = 16000

        res = await asyncio.to_thread(self._engine.transcribe_pcm16, pcm16, sr)
        return stt.SpeechEvent(
            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
            alternatives=[
                stt.SpeechData(language="en", text=res.text, confidence=res.confidence)
            ],
        )


class _PhononChunkedStream(tts.ChunkedStream):
    def __init__(self, *, tts_wrapper: "JarvisPhononTTS", input_text: str, conn_options) -> None:
        super().__init__(tts=tts_wrapper, input_text=input_text, conn_options=conn_options)
        self._engine = tts_wrapper._engine

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        req_id = str(uuid.uuid4())
        output_emitter.initialize(
            request_id=req_id,
            sample_rate=self._engine.sample_rate,
            num_channels=1,
            mime_type="audio/pcm",
        )
        for pcm in self._engine.stream_pcm16(self.input_text):
            output_emitter.push(pcm)
        output_emitter.flush()


class JarvisPhononTTS(tts.TTS):
    """Wraps in-process Phonon 31M (ptts q8_0 CPU) for LiveKit AgentSession."""

    def __init__(self, engine: PhononTTS) -> None:
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False),
            sample_rate=engine.sample_rate,
            num_channels=1,
        )
        self._engine = engine

    def synthesize(self, text: str, *, conn_options=None) -> tts.ChunkedStream:
        return _PhononChunkedStream(tts_wrapper=self, input_text=text, conn_options=conn_options)


async def stream_hermes_run_deltas(
    client: httpx.AsyncClient,
    session_id: str,
    user_text: str,
    api_key: str,
) -> AsyncIterator[str]:
    """Submit a turn to /p/jarvis/v1/runs and yield message.delta text chunks over SSE."""
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    r = await client.post(
        f"{HERMES_BASE}/v1/runs",
        headers=headers,
        json={
            "session_id": session_id,
            "input": user_text,
            "model_options": {"reasoning": {"enabled": True, "effort": "low"}},
        },
        timeout=30.0,
    )
    r.raise_for_status()
    run_id = r.json().get("run_id") or r.json().get("id")
    event_type: str | None = None
    async with client.stream(
        "GET",
        f"{HERMES_BASE}/v1/runs/{run_id}/events",
        headers={"Authorization": f"Bearer {api_key}", "Accept": "text/event-stream"},
        timeout=60.0,
    ) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if line.startswith("event:"):
                event_type = line[6:].strip()
            elif line.startswith("data:"):
                raw = line[5:].strip()
                if not raw:
                    continue
                try:
                    ev = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                etype = event_type or ev.get("type") or ev.get("event") or ""
                if etype == "message.delta":
                    delta = ev.get("delta") or ev.get("text") or ev.get("content") or ""
                    if isinstance(delta, dict):
                        delta = delta.get("text") or delta.get("content") or ""
                    if delta:
                        yield str(delta)
                elif etype in ("run.completed", "run.failed", "run.cancelled", "run.stopped"):
                    break
            elif line == "":
                event_type = None


def create_agent_server() -> AgentServer:
    """Build the LiveKit AgentServer with num_idle_processes=1 for sub-320ms voice turns."""
    server = AgentServer(num_idle_processes=1)
    hermes_key = load_hermes_key()
    router = ReflexRouter(api_key=hermes_key)

    @server.rtc_session()
    async def entrypoint(ctx: JobContext) -> None:
        stt_engine = load_locked_stt(num_threads=4)
        phonon = PhononTTS(num_threads=2, quant="q8_0")
        phonon.prebake_micro_acks()
        vad = silero.VAD.load()

        session = AgentSession(
            vad=vad,
            stt=JarvisLocalSTT(stt_engine),
            tts=JarvisPhononTTS(phonon),
            turn_detection=EnglishModel(),
        )
        await session.start(
            room=ctx.room,
            agent=Agent(instructions="Jarvis Apex local voice assistant."),
        )

    return server


async def run_e2e_benchmark() -> None:
    """Measure exact mic_speech_end_ts -> first_tts_pcm_frame_ts for:
    1) Tier-0 reflex commands (< 100 ms target)
    2) Full Hermes + Strata + Phonon 31M conversational turns (< 360 ms median, < 480 ms p95)
    Plus total RSS of livekit-server + this jarvis-agent worker (< 1.6 GiB target).
    """
    api_key = load_hermes_key()
    stt_engine = load_locked_stt(num_threads=4)
    phonon = PhononTTS(num_threads=2, quant="q8_0")
    phonon.prebake_micro_acks()
    vad = silero.VAD.load()
    router = ReflexRouter(api_key=api_key)

    def _to_16k(pcm24: bytes) -> bytes:
        arr = np.frombuffer(pcm24, dtype=np.int16).astype(np.float32)
        n_out = int(round(len(arr) * 16000 / 24000))
        x_old = np.linspace(0.0, 1.0, len(arr), endpoint=False)
        x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
        return np.clip(np.interp(x_new, x_old, arr), -32768, 32767).astype(np.int16).tobytes()

    # Warmup STT & Hermes session
    warm_pcm = _to_16k(phonon.synth_pcm16("Pause music."))
    stt_engine.transcribe_pcm16(warm_pcm, 16000)

    # 1) Tier-0 Reflex Benchmark (5 commands, dry_run=True so we don't disrupt desktop)
    reflex_cmds = [
        "Pause music",
        "Switch to workspace two",
        "Volume up",
        "Mute audio",
        "Clear overlay",
    ]
    reflex_clips = [(c, _to_16k(phonon.synth_pcm16(c))) for c in reflex_cmds]
    reflex_lats = []
    for ref, pcm16 in reflex_clips:
        if hasattr(stt_engine, "transcribe_streaming_final_latency"):
            stt_res = stt_engine.transcribe_streaming_final_latency(pcm16, 16000)
            t0 = time.perf_counter()
            rx = router.try_match_and_execute(stt_res.text, dry_run=True)
            ack_pcm = phonon.micro_acks.get(rx.ack_key, phonon.micro_acks["done"])
            t_first_pcm = stt_res.latency_ms + (time.perf_counter() - t0) * 1000.0
        else:
            t0 = time.perf_counter()
            stt_res = stt_engine.transcribe_pcm16(pcm16, 16000)
            rx = router.try_match_and_execute(stt_res.text, dry_run=True)
            ack_pcm = phonon.micro_acks.get(rx.ack_key, phonon.micro_acks["done"])
            t_first_pcm = (time.perf_counter() - t0) * 1000.0
        reflex_lats.append(t_first_pcm)
        print(
            f"[TIER-0] ref={ref!r} -> stt={stt_res.text!r} ({stt_res.latency_ms:.1f}ms) "
            f"-> action={rx.action} -> first_pcm={t_first_pcm:.1f}ms (ack_bytes={len(ack_pcm)})"
        )

    # 2) Full Conversational Turn Benchmark (Hermes /p/jarvis/v1/runs + Strata + Phonon 31M)
    conv_prompts = [
        "Say ready in one word.",
        "Give a five word status check.",
        "What is two plus two?",
        "Name one Linux command for disk usage.",
        "Say all systems nominal.",
    ]
    conv_clips = [(c, _to_16k(phonon.synth_pcm16(c))) for c in conv_prompts]
    conv_lats = []
    async with httpx.AsyncClient() as client:
        # Warmup turn on persistent session
        async for _ in stream_hermes_run_deltas(client, "jarvis-voice-main", "Say ok.", api_key):
            pass

        for idx, (ref, pcm16) in enumerate(conv_clips):
            if hasattr(stt_engine, "transcribe_streaming_final_latency"):
                stt_res = stt_engine.transcribe_streaming_final_latency(pcm16, 16000)
                t_stt_done = stt_res.latency_ms
                t0 = time.perf_counter() - (t_stt_done / 1000.0)
            else:
                t0 = time.perf_counter()
                stt_res = stt_engine.transcribe_pcm16(pcm16, 16000)
                t_stt_done = (time.perf_counter() - t0) * 1000.0
            first_pcm_ms = None
            first_delta_ms = None
            chunker = ProsodicChunker()
            reply_parts = []
            async for delta in stream_hermes_run_deltas(
                client, "jarvis-voice-main", stt_res.text or ref, api_key
            ):
                if first_delta_ms is None:
                    first_delta_ms = (time.perf_counter() - t0) * 1000.0
                reply_parts.append(delta)
                for phrase in chunker.push(delta):
                    for frame in phonon.stream_pcm16(phrase):
                        if first_pcm_ms is None:
                            first_pcm_ms = (time.perf_counter() - t0) * 1000.0
                        break
                    if first_pcm_ms is not None:
                        break
            if first_pcm_ms is None:
                rem = chunker.flush()
                if rem:
                    for frame in phonon.stream_pcm16(rem):
                        first_pcm_ms = (time.perf_counter() - t0) * 1000.0
                        break
            conv_lats.append(first_pcm_ms or 9999.0)
            print(
                f"[CONV-{idx+1}] stt={t_stt_done:.1f}ms -> first_delta={first_delta_ms:.1f}ms "
                f"-> first_pcm={first_pcm_ms:.1f}ms | reply={''.join(reply_parts).strip()!r}"
            )

    # 3) RSS Accounting (livekit-server + jarvis-agent process)
    self_rss_mb = psutil.Process().memory_info().rss / (1024 * 1024)
    lk_rss_mb = 0.0
    for p in psutil.process_iter(["name", "memory_info"]):
        if p.info["name"] == "livekit-server":
            lk_rss_mb += p.info["memory_info"].rss / (1024 * 1024)
    total_rss_mb = self_rss_mb + lk_rss_mb

    print("\n=== GATE 2 E2E SUMMARY ===")
    print(f"STT Engine           : {stt_engine.name}")
    print(f"Tier-0 Reflex median : {np.median(reflex_lats):.1f} ms (target < 100 ms)")
    print(f"Conv E2E median      : {np.median(conv_lats):.1f} ms (target < 360 ms)")
    print(f"Conv E2E p95         : {np.percentile(conv_lats, 95):.1f} ms (target < 480 ms)")
    print(f"RSS: livekit-server={lk_rss_mb:.1f} MB + jarvis-agent={self_rss_mb:.1f} MB = {total_rss_mb:.1f} MB (target < 1638 MB)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench-e2e", action="store_true")
    args, unknown = parser.parse_known_args()
    if args.bench_e2e:
        asyncio.run(run_e2e_benchmark())
        return

    for k, v in load_env_file(LIVEKIT_ENV_PATH).items():
        os.environ.setdefault(k, v)
    server = create_agent_server()
    agents.cli.run_app(server)


if __name__ == "__main__":
    main()

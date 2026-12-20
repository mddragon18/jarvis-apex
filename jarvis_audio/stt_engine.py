"""Dual-engine CPU STT wrapper & 20-command Indian-English + dev-jargon A/B benchmark:
Moonshine v2 Streaming (moonshine-voice) vs Parakeet TDT 0.6B v3 int8 (sherpa-onnx).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import tarfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import psutil

MODELS_DIR = Path.home() / ".local" / "share" / "jarvis" / "models"
STT_CONFIG_PATH = Path.home() / ".local" / "share" / "jarvis" / "stt_config.json"

PARAKEET_MODELS: dict[str, tuple[str, str]] = {
    "v2": (
        "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8",
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
        "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8.tar.bz2",
    ),
    "v3": (
        "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8",
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
        "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2",
    ),
}
PARAKEET_DIR_NAME, PARAKEET_TAR_URL = PARAKEET_MODELS["v2"]

BENCHMARK_COMMANDS = [
    "Hey Jarvis switch to workspace two",
    "Pause the music right now",
    "Run pytest on the auth middleware",
    "Check Strata status on port eight zero eight zero",
    "Open kitty terminal and run git status",
    "Close this window please",
    "Where is the apply button on screen",
    "Spawn agy to refactor the FastAPI router",
    "Revert that last agy edit immediately",
    "Peek Jarvis shadow workspace",
    "Mute audio and clear overlay",
    "Check if PostgreSQL and Redis are running",
    "Restart Hermes gateway systemd service",
    "Show me the diff in api server dot py",
    "Move Chromium to workspace four",
    "Set volume down by ten percent",
    "Remind me to check Kubernetes pods at nine",
    "Summarize the traceback in stderr log",
    "Connect LiveKit over Tailscale port seven four four three",
    "Toggle fullscreen on the active window",
]


@dataclass
class STTResult:
    text: str
    confidence: float
    latency_ms: float
    engine: str


class STTEngine(Protocol):
    name: str
    def refresh_keyterms(self, terms: list[str]) -> bool:
        """Parakeet TDT does not support runtime keyterm biasing; no-op."""
        return False

    def transcribe_partial_pcm16(self, pcm16: bytes, sample_rate: int = 16000) -> str:
        """Fast direct partial decode for live caption display."""
        if len(pcm16) < 320:
            return ""
        return self.transcribe_pcm16(pcm16, sample_rate=sample_rate).text

    def transcribe_pcm16(self, pcm16: bytes, sample_rate: int = 16000) -> STTResult: ...


def _normalize_for_wer(s: str) -> list[str]:
    s = re.sub(r"[^\w\s]", " ", s.lower())
    return s.split()


def word_error_rate(ref: str, hyp: str) -> float:
    r = _normalize_for_wer(ref)
    h = _normalize_for_wer(hyp)
    if not r:
        return 0.0 if not h else 1.0
    dp = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1):
        dp[i][0] = i
    for j in range(len(h) + 1):
        dp[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[len(r)][len(h)] / len(r)


class MoonshineV2Engine:
    """Moonshine v2 Streaming (CPU ONNX via moonshine-voice)."""

    def __init__(self, arch_name: str = "small_streaming") -> None:
        from moonshine_voice import ModelArch, Transcriber, get_model_for_language

        arch_map = {
            "tiny_streaming": ModelArch.TINY_STREAMING,
            "small_streaming": ModelArch.SMALL_STREAMING,
            "medium_streaming": ModelArch.MEDIUM_STREAMING,
            "base": ModelArch.BASE,
        }
        arch = arch_map[arch_name]
        model_path, resolved_arch = get_model_for_language("en", wanted_model_arch=arch)
        self.name = f"moonshine-{arch_name}"
        self._transcriber = Transcriber(model_path=model_path, model_arch=resolved_arch)
        try:
            self._transcriber.set_keyterms([
                "Jarvis", "Strata", "Hermes", "agy", "Hyprland", "LiveKit",
                "Tailscale", "pytest", "FastAPI", "PostgreSQL", "Kubernetes",
                "kitty", "Chromium", "systemd", "PipeWire", "WirePlumber",
            ])
        except Exception:
            pass

    def refresh_keyterms(self, terms: list[str]) -> bool:
        """Update Moonshine dynamic keyterm bias list at runtime."""
        try:
            self._transcriber.set_keyterms(list(terms))
            return True
        except Exception:
            return False

    def transcribe_partial_pcm16(self, pcm16: bytes, sample_rate: int = 16000) -> str:
        """Fast tail-window partial decode for live caption display."""
        if len(pcm16) < 320:
            return ""
        max_bytes = max(320, int(sample_rate) * 4 * 2)
        window = pcm16[-max_bytes:] if len(pcm16) > max_bytes else pcm16
        audio = np.frombuffer(window, dtype=np.int16).astype(np.float32) / 32768.0
        transcript = self._transcriber.transcribe_without_streaming(audio.tolist(), sample_rate=sample_rate)
        return " ".join(line.text.strip() for line in transcript.lines if line.text.strip()).strip()

    def transcribe_pcm16(self, pcm16: bytes, sample_rate: int = 16000) -> STTResult:
        t0 = time.perf_counter()
        audio = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768.0
        transcript = self._transcriber.transcribe_without_streaming(audio.tolist(), sample_rate=sample_rate)
        text = " ".join(line.text.strip() for line in transcript.lines if line.text.strip()).strip()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        conf = 0.92 if text else 0.0
        return STTResult(text=text, confidence=conf, latency_ms=latency_ms, engine=self.name)

    def transcribe_streaming_final_latency(self, pcm16: bytes, sample_rate: int = 16000) -> STTResult:
        """Feed audio in 100ms chunks as in live mic capture, then measure speech-end finalization latency."""
        audio = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768.0
        stream = self._transcriber.create_stream(update_interval=0.2)
        stream.start()
        try:
            step = int(sample_rate * 0.1)  # 100ms live frames
            for i in range(0, len(audio), step):
                chunk = audio[i : i + step]
                if chunk.size:
                    stream.add_audio(chunk.tolist(), sample_rate)
            # Measure ONLY post-speech-end finalization!
            t0 = time.perf_counter()
            transcript = stream.update_transcription(self._transcriber.MOONSHINE_FLAG_FORCE_UPDATE)
            stream.stop()
            latency_ms = (time.perf_counter() - t0) * 1000.0
            text = " ".join(line.text.strip() for line in transcript.lines if line.text.strip()).strip()
            return STTResult(text=text, confidence=0.92 if text else 0.0, latency_ms=latency_ms, engine=self.name)
        finally:
            stream.close()


def ensure_parakeet_model(variant: str = "v2") -> Path:
    if variant not in PARAKEET_MODELS:
        variant = "v2"
    dir_name, tar_url = PARAKEET_MODELS[variant]
    target = MODELS_DIR / dir_name
    if (target / "encoder.int8.onnx").exists() and (target / "tokens.txt").exists():
        return target
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    archive = MODELS_DIR / f"{dir_name}.tar.bz2"
    print(f"Downloading {tar_url} ...")
    urllib.request.urlretrieve(tar_url, archive)
    print(f"Extracting {archive} ...")
    with tarfile.open(archive, "r:bz2") as tf:
        tf.extractall(MODELS_DIR)
    archive.unlink(missing_ok=True)
    return target


class ParakeetTDTEngine:
    """NVIDIA Parakeet TDT 0.6B (v2 English-only default, or v3) int8 via sherpa-onnx (CPU, 0 MiB VRAM)."""

    def __init__(self, num_threads: int = 4, variant: str = "v2") -> None:
        import sherpa_onnx

        if variant not in PARAKEET_MODELS:
            variant = "v2"
        model_dir = ensure_parakeet_model(variant)
        self.name = f"parakeet-tdt-0.6b-{variant}-int8"
        self._recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(model_dir / "encoder.int8.onnx"),
            decoder=str(model_dir / "decoder.int8.onnx"),
            joiner=str(model_dir / "joiner.int8.onnx"),
            tokens=str(model_dir / "tokens.txt"),
            num_threads=num_threads,
            provider="cpu",
            model_type="nemo_transducer",
        )

    def refresh_keyterms(self, terms: list[str]) -> bool:
        """Parakeet TDT does not support runtime keyterm biasing; no-op."""
        return False

    def transcribe_partial_pcm16(self, pcm16: bytes, sample_rate: int = 16000) -> str:
        """Fast direct partial decode for live caption display."""
        if len(pcm16) < 320:
            return ""
        return self.transcribe_pcm16(pcm16, sample_rate=sample_rate).text

    def transcribe_pcm16(self, pcm16: bytes, sample_rate: int = 16000) -> STTResult:
        t0 = time.perf_counter()
        audio = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768.0
        stream = self._recognizer.create_stream()
        stream.accept_waveform(sample_rate, audio)
        self._recognizer.decode_stream(stream)
        text = stream.result.text.strip()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        conf = 0.94 if text else 0.0
        return STTResult(text=text, confidence=conf, latency_ms=latency_ms, engine=self.name)


class FasterWhisperEngine:
    """English-only faster-whisper (CTranslate2 int8 on CPU, 0 MiB VRAM)."""

    def __init__(self, model_size: str = "small.en", num_threads: int = 4) -> None:
        from faster_whisper import WhisperModel

        self.name = f"faster-whisper-{model_size}"
        self._initial_prompt = ""
        try:
            self._model = WhisperModel(
                model_size,
                device="cpu",
                compute_type="int8",
                cpu_threads=num_threads,
                local_files_only=True,
            )
        except Exception:
            self._model = WhisperModel(
                model_size,
                device="cpu",
                compute_type="int8",
                cpu_threads=num_threads,
                local_files_only=False,
            )

    def refresh_keyterms(self, terms: list[str]) -> bool:
        """Bias decoder toward current proper nouns/commands via concise initial_prompt."""
        seen: set[str] = set()
        picked: list[str] = []
        total_len = 0
        for raw in terms:
            t = str(raw or "").strip()
            if not t:
                continue
            low = t.lower()
            if low in seen:
                continue
            added_len = len(t) + (2 if picked else 0)
            if total_len + added_len > 220 or len(picked) >= 24:
                break
            seen.add(low)
            picked.append(t)
            total_len += added_len
        self._initial_prompt = ", ".join(picked)
        return True

    def transcribe_partial_pcm16(self, pcm16: bytes, sample_rate: int = 16000) -> str:
        """Fast direct partial decode for live caption display."""
        if len(pcm16) < 320:
            return ""
        return self.transcribe_pcm16(pcm16, sample_rate=sample_rate).text

    def transcribe_pcm16(self, pcm16: bytes, sample_rate: int = 16000) -> STTResult:
        t0 = time.perf_counter()
        audio = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768.0
        if sample_rate != 16000 and audio.size > 0:
            n_out = max(1, int(round(audio.size * 16000 / float(sample_rate))))
            x_old = np.linspace(0.0, 1.0, audio.size, endpoint=False)
            x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
            audio = np.interp(x_new, x_old, audio).astype(np.float32)
        segments, _info = self._model.transcribe(
            audio,
            language="en",
            beam_size=1,
            best_of=1,
            temperature=0.0,
            vad_filter=False,
            condition_on_previous_text=False,
            without_timestamps=True,
            initial_prompt=self._initial_prompt or None,
        )
        text = " ".join(seg.text.strip() for seg in segments if seg.text and seg.text.strip()).strip()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        conf = 0.94 if text else 0.0
        return STTResult(text=text, confidence=conf, latency_ms=latency_ms, engine=self.name)


class GeminiTranscribeLiveEngine:
    """Gemini Transcribe Live 1 (`v1beta` WebSocket) with custom_vocabulary biasing
    and lazy local Parakeet v2 offline fallback (0 MiB VRAM, ~0% idle CPU).
    """

    def __init__(
        self,
        num_threads: int = 4,
        model: str = "gemini-transcribe-live-1",
        api_key: str | None = None,
        timeout_s: float = 6.0,
    ) -> None:
        import asyncio
        import threading

        self.name = model
        self._num_threads = num_threads
        self._timeout_s = float(timeout_s)
        self._custom_vocab: list[str] = [
            "June",
            "Jarvis",
            "workspace",
            "Antigravity",
            "Brave",
            "Hyprland",
            "Strata",
            "Hermes",
            "Omarchy",
            "Quickshell",
        ]
        if api_key is not None:
            self._api_key = api_key.strip()
        else:
            self._api_key = (
                os.environ.get("GOOGLE_API_KEY", "").strip()
                or os.environ.get("GEMINI_API_KEY", "").strip()
            )
            if not self._api_key:
                try:
                    from jarvis_brain.escalation_router import load_google_api_key

                    self._api_key = load_google_api_key().strip()
                except Exception:
                    self._api_key = ""
        self._fallback: ParakeetTDTEngine | None = None
        self._warned_fallback = False

        self._loop = asyncio.new_event_loop()

        def _run_loop() -> None:
            asyncio.set_event_loop(self._loop)
            self._loop.run_forever()

        self._thread = threading.Thread(target=_run_loop, name="gemini-stt-ws", daemon=True)
        self._thread.start()

    def _get_fallback(self) -> ParakeetTDTEngine:
        if self._fallback is None:
            self._fallback = ParakeetTDTEngine(num_threads=self._num_threads, variant="v2")
        return self._fallback

    def refresh_keyterms(self, terms: list[str]) -> bool:
        """Store up to 500 clean deduplicated terms for `custom_vocabulary` biasing."""
        seen: set[str] = set()
        picked: list[str] = []
        for raw in terms:
            t = str(raw or "").strip()
            if not (2 <= len(t) <= 48):
                continue
            low = t.lower()
            if low in seen:
                continue
            seen.add(low)
            picked.append(t)
            if len(picked) >= 500:
                break
        if picked:
            self._custom_vocab = picked
        return True

    def transcribe_partial_pcm16(self, pcm16: bytes, sample_rate: int = 16000) -> str:
        """Skip cloud WebSocket churn on interim captions."""
        return ""

    async def _transcribe_ws_async(self, pcm16_16k: bytes) -> str:
        import asyncio

        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self._api_key, http_options={"api_version": "v1beta"})
        config = types.LiveConnectConfig(
            response_modalities=["TEXT"],
            input_audio_transcription=types.AudioTranscriptionConfig(
                mode="SMART",
                custom_vocabulary=list(self._custom_vocab[:500]),
            ),
        )
        # Pad 600ms trailing silence (16kHz mono s16 = 32 bytes/ms) so server VAD finalizes short clips.
        padded = pcm16_16k + (b"\x00" * 19200)
        final_text = ""
        interim_text = ""
        async with client.aio.live.connect(model=self.name, config=config) as session:
            for i in range(0, len(padded), 16000):
                chunk = padded[i : i + 16000]
                if chunk:
                    await session.send_realtime_input(
                        audio=types.Blob(data=chunk, mime_type="audio/pcm;rate=16000")
                    )
            await session.send_realtime_input(audio_stream_end=True)

            async def _recv_loop() -> None:
                nonlocal final_text, interim_text
                async for msg in session.receive():
                    sc = msg.server_content
                    if sc and sc.interim_input_transcription and sc.interim_input_transcription.text:
                        interim_text = sc.interim_input_transcription.text
                    if sc and sc.input_transcription and sc.input_transcription.text is not None:
                        # Cumulative transcript — replace, never append.
                        final_text = sc.input_transcription.text
                    if sc and (sc.generation_complete or sc.turn_complete):
                        break

            try:
                await asyncio.wait_for(_recv_loop(), timeout=max(1.5, self._timeout_s - 1.0))
            except asyncio.TimeoutError:
                if not (final_text or interim_text):
                    raise
        return (final_text or interim_text).strip()

    def transcribe_pcm16(self, pcm16: bytes, sample_rate: int = 16000) -> STTResult:
        import asyncio

        if not pcm16:
            return STTResult(text="", confidence=0.0, latency_ms=0.0, engine=self.name)
        if not self._api_key:
            if not self._warned_fallback:
                print("[stt] Missing GOOGLE_API_KEY; falling back to local Parakeet v2.", flush=True)
                self._warned_fallback = True
            return self._get_fallback().transcribe_pcm16(pcm16, sample_rate=sample_rate)

        t0 = time.perf_counter()
        audio_bytes = pcm16
        if sample_rate != 16000:
            arr = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32)
            if arr.size > 0:
                n_out = max(1, int(round(arr.size * 16000 / float(sample_rate))))
                x_old = np.linspace(0.0, 1.0, arr.size, endpoint=False)
                x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
                audio_bytes = np.clip(np.interp(x_new, x_old, arr), -32768, 32767).astype(np.int16).tobytes()

        try:
            fut = asyncio.run_coroutine_threadsafe(
                asyncio.wait_for(self._transcribe_ws_async(audio_bytes), timeout=self._timeout_s),
                self._loop,
            )
            text = fut.result(timeout=self._timeout_s + 1.0)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            conf = 0.96 if text else 0.0
            return STTResult(text=text, confidence=conf, latency_ms=latency_ms, engine=self.name)
        except Exception as exc:
            print(
                f"[stt] {self.name} failed ({type(exc).__name__}: {exc}); falling back to local Parakeet v2.",
                flush=True,
            )
            return self._get_fallback().transcribe_pcm16(pcm16, sample_rate=sample_rate)


def load_locked_stt(num_threads: int = 4) -> STTEngine:
    if STT_CONFIG_PATH.exists():
        cfg = json.loads(STT_CONFIG_PATH.read_text(encoding="utf-8"))
        winner = cfg.get("winner", "moonshine-small_streaming")
        if winner.startswith("gemini-transcribe"):
            return GeminiTranscribeLiveEngine(num_threads=num_threads, model=winner)
        if winner.startswith("faster-whisper-"):
            return FasterWhisperEngine(winner.split("faster-whisper-", 1)[1], num_threads=num_threads)
        if winner.startswith("parakeet"):
            variant = "v2" if "v2" in winner else "v3"
            return ParakeetTDTEngine(num_threads=num_threads, variant=variant)
        if winner.startswith("moonshine-"):
            return MoonshineV2Engine(winner.split("moonshine-", 1)[1])
    return MoonshineV2Engine("small_streaming")


def _resample_24k_to_16k(pcm16_24k: bytes) -> bytes:
    arr = np.frombuffer(pcm16_24k, dtype=np.int16).astype(np.float32)
    n_out = int(round(len(arr) * 16000 / 24000))
    x_old = np.linspace(0.0, 1.0, len(arr), endpoint=False)
    x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
    out = np.interp(x_new, x_old, arr)
    return np.clip(out, -32768, 32767).astype(np.int16).tobytes()


def run_ab_benchmark() -> None:
    from jarvis_audio.phonon_tts import PhononTTS

    print("Synthesizing 20 benchmark commands via Phonon 31M (24kHz -> 16kHz)...")
    tts = PhononTTS(num_threads=2, quant="q8_0")
    clips: list[tuple[str, bytes]] = []
    for cmd in BENCHMARK_COMMANDS:
        pcm24 = tts.synth_pcm16(cmd)
        clips.append((cmd, _resample_24k_to_16k(pcm24)))

    proc = psutil.Process()
    results_summary = {}

    for label, factory in [
        ("moonshine-small_streaming", lambda: MoonshineV2Engine("small_streaming")),
        ("parakeet-tdt-0.6b-v3-int8", lambda: ParakeetTDTEngine(num_threads=4)),
    ]:
        rss_before = proc.memory_info().rss / (1024 * 1024)
        t_load0 = time.perf_counter()
        eng = factory()
        load_ms = (time.perf_counter() - t_load0) * 1000.0
        # Warmup 1 clip
        eng.transcribe_pcm16(clips[0][1], 16000)
        rss_after = proc.memory_info().rss / (1024 * 1024)

        wers = []
        lats = []
        for ref, pcm in clips:
            res = eng.transcribe_pcm16(pcm, 16000)
            w = word_error_rate(ref, res.text)
            wers.append(w)
            lats.append(res.latency_ms)

        avg_wer = float(np.mean(wers)) * 100.0
        med_lat = float(np.median(lats))
        p95_lat = float(np.percentile(lats, 95))
        results_summary[label] = {
            "avg_wer_pct": round(avg_wer, 2),
            "median_ms": round(med_lat, 1),
            "p95_ms": round(p95_lat, 1),
            "load_ms": round(load_ms, 1),
            "delta_rss_mb": round(rss_after - rss_before, 1),
        }
        print(
            f"[{label}] WER={avg_wer:.2f}% | median={med_lat:.1f}ms | p95={p95_lat:.1f}ms | "
            f"+RSS={rss_after - rss_before:.1f}MB"
        )

    # Pick lower-WER winner that meets <90ms median (or lowest latency if neither <90ms)
    eligible = {k: v for k, v in results_summary.items() if v["median_ms"] < 90.0}
    pool = eligible if eligible else results_summary
    winner = min(pool.keys(), key=lambda k: (pool[k]["avg_wer_pct"], pool[k]["median_ms"]))
    STT_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    STT_CONFIG_PATH.write_text(
        json.dumps({"winner": winner, "benchmark": results_summary}, indent=2),
        encoding="utf-8",
    )
    print(f"\nLOCKED STT WINNER: {winner} -> {STT_CONFIG_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ab-bench", action="store_true")
    args = parser.parse_args()
    if args.ab_bench:
        run_ab_benchmark()

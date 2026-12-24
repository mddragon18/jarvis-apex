"""Real-time streaming STT FrameProcessor for Pipecat.

Streams 16 kHz PCM16 audio concurrently to `gemini-transcribe-live-1` while the user
is still speaking (emitting live `InterimTranscriptionFrame` captions to the HUD), so
post-EOU finalization returns in ~150-350 ms instead of opening a blocking WebSocket
after speech ends. Falls back automatically to local `moonshine-small_streaming`
(~130 ms, ~389 MB RAM — never lazy-loading 727 MB Parakeet) if cloud STT times out
or `JARVIS_STT_ENGINE=moonshine`.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

from pipecat.frames.frames import (
    CancelFrame,
    DataFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    TranscriptionFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from jarvis_audio.vocab_bias import clean_transcript, is_noise_artifact

_WAKE_PREFIX_RE = re.compile(
    r"^\s*(?:hey|okay|ok|hi|yo)\s+(?:june|juno|jewel|jarvis|joon|jean)[,.\s!?-]*",
    re.IGNORECASE,
)


def strip_wake_prefix(text: str) -> str:
    """Strip an accidental leading 'Hey June,' wake phrase from STT output."""
    return _WAKE_PREFIX_RE.sub("", text or "").strip()

DEFAULT_STT_ENGINE = os.environ.get("JARVIS_STT_ENGINE", "gemini").strip().lower() or "gemini"
DEFAULT_GEMINI_STT_MODEL = os.environ.get("JARVIS_GEMINI_STT_MODEL", "gemini-transcribe-live-1")
DEFAULT_STT_DEADLINE_S = float(os.environ.get("JARVIS_STT_DEADLINE_S", "2.4"))

DEFAULT_CUSTOM_VOCAB = [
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
    "OpenCode",
    "Codex",
    "herdr",
    "Pipecat",
    "Kanban",
    "Tailscale",
    "PipeWire",
    "Neon",
    "Nothing",
]


@dataclass
class TurnContextFrame(DataFrame):
    """Metadata announcing which device/mode owns the upcoming audio segment."""

    device_id: str = "serpent"
    forced: bool = False
    in_followup: bool = False
    voiced_ms: float = 0.0


def _load_google_api_key() -> str:
    key = (os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY") or "").strip()
    if key:
        return key
    try:
        from jarvis_brain.escalation_router import load_google_api_key

        return load_google_api_key().strip()
    except Exception:
        return ""


class _GeminiLiveTurnStream:
    """Single-turn real-time streaming session to `gemini-transcribe-live-1`."""

    def __init__(
        self,
        api_key: str,
        model: str,
        vocab: list[str],
        on_interim: Optional[Callable[[str], None]] = None,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._vocab = list(vocab[:500])
        self._on_interim = on_interim
        self._audio_q: asyncio.Queue[Optional[bytes]] = asyncio.Queue()
        self._done_ev = asyncio.Event()
        self._final_text: str = ""
        self._interim_text: str = ""
        self._error: Optional[Exception] = None
        self._task: Optional[asyncio.Task] = None
        self._closed = False

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._run(), name="gemini-live-stt-turn")

    def push_pcm16(self, pcm16: bytes) -> None:
        if not self._closed and pcm16:
            self._audio_q.put_nowait(pcm16)

    async def finish(self, deadline_s: float = DEFAULT_STT_DEADLINE_S) -> str:
        if not self._closed:
            self._closed = True
            # Small 250ms trailing silence pad so server VAD closes cleanly on short phrases
            self._audio_q.put_nowait(b"\x00" * 8000)
            self._audio_q.put_nowait(None)
        if self._task is None:
            return ""
        try:
            await asyncio.wait_for(self._done_ev.wait(), timeout=max(0.5, deadline_s))
        except asyncio.TimeoutError:
            self.cancel()
            if self._final_text or self._interim_text:
                return (self._final_text or self._interim_text).strip()
            raise
        if self._error is not None and not (self._final_text or self._interim_text):
            raise self._error
        return (self._final_text or self._interim_text).strip()

    def cancel(self) -> None:
        self._closed = True
        if self._task is not None and not self._task.done():
            self._task.cancel()
        self._done_ev.set()

    async def _run(self) -> None:
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=self._api_key, http_options={"api_version": "v1beta"})
            config = types.LiveConnectConfig(
                response_modalities=["TEXT"],
                input_audio_transcription=types.AudioTranscriptionConfig(
                    mode="SMART",
                    custom_vocabulary=self._vocab,
                ),
            )
            async with client.aio.live.connect(model=self._model, config=config) as session:

                async def _send_loop() -> None:
                    buf = bytearray()
                    while True:
                        chunk = await self._audio_q.get()
                        if chunk is None:
                            if buf:
                                await session.send_realtime_input(
                                    audio=types.Blob(data=bytes(buf), mime_type="audio/pcm;rate=16000")
                                )
                                buf.clear()
                            await session.send_realtime_input(audio_stream_end=True)
                            return
                        buf.extend(chunk)
                        # Flush in ~100ms (3200B @ 16kHz s16) packets for real-time streaming
                        if len(buf) >= 3200:
                            await session.send_realtime_input(
                                audio=types.Blob(data=bytes(buf), mime_type="audio/pcm;rate=16000")
                            )
                            buf.clear()

                async def _recv_loop() -> None:
                    async for msg in session.receive():
                        sc = msg.server_content
                        if not sc:
                            continue
                        if sc.interim_input_transcription and sc.interim_input_transcription.text:
                            self._interim_text = sc.interim_input_transcription.text
                            if self._on_interim is not None:
                                try:
                                    self._on_interim(self._interim_text)
                                except Exception:
                                    pass
                        if sc.input_transcription and sc.input_transcription.text is not None:
                            self._final_text = sc.input_transcription.text
                        if sc.generation_complete or sc.turn_complete:
                            return

                sender = asyncio.create_task(_send_loop())
                receiver = asyncio.create_task(_recv_loop())
                try:
                    await asyncio.gather(sender, receiver)
                finally:
                    for t in (sender, receiver):
                        if not t.done():
                            t.cancel()
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            self._error = exc
        finally:
            self._done_ev.set()


class StreamingSTTProcessor(FrameProcessor):
    """Pipecat FrameProcessor converting gated speech audio into `TranscriptionFrame`s."""

    def __init__(
        self,
        *,
        engine_mode: str = DEFAULT_STT_ENGINE,
        gemini_model: str = DEFAULT_GEMINI_STT_MODEL,
        deadline_s: float = DEFAULT_STT_DEADLINE_S,
        fallback_engine: Optional[Any] = None,
        on_interim_caption: Optional[Callable[[str, str], None]] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._engine_mode = (engine_mode or "gemini").strip().lower()
        self._gemini_model = gemini_model
        self._deadline_s = float(deadline_s)
        self._api_key = _load_google_api_key()
        self._vocab: list[str] = list(DEFAULT_CUSTOM_VOCAB)
        self._fallback: Optional[Any] = fallback_engine
        self._on_interim_caption = on_interim_caption

        # Active turn state
        self._capturing = False
        self._device_id = "serpent"
        self._forced = False
        self._in_followup = False
        self._voiced_ms = 0.0
        self._pcm_buf = bytearray()
        self._live_stream: Optional[_GeminiLiveTurnStream] = None
        self._turn_t0 = 0.0

    def refresh_vocabulary(self, terms: list[str]) -> None:
        seen: set[str] = set()
        merged: list[str] = []
        for raw in list(DEFAULT_CUSTOM_VOCAB) + list(terms):
            t = str(raw or "").strip()
            if 2 <= len(t) <= 48 and t.lower() not in seen:
                seen.add(t.lower())
                merged.append(t)
            if len(merged) >= 500:
                break
        if merged:
            self._vocab = merged
            if self._fallback is not None:
                try:
                    self._fallback.refresh_keyterms(merged[:64])
                except Exception:
                    pass

    async def _run_isolated_moonshine(self, pcm: bytes) -> tuple[str, float, str]:
        """Run local Moonshine fallback in a short-lived subprocess so ORT/Moonshine pin 0 MB in jarvis_voice."""
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "jarvis_audio.moonshine_worker",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            stdout, _ = await asyncio.wait_for(proc.communicate(pcm), timeout=10.0)
            data = json.loads(stdout.decode("utf-8", errors="replace").strip() or "{}")
            return (
                str(data.get("text") or ""),
                float(data.get("confidence", 0.0)),
                str(data.get("engine") or "moonshine-small_streaming"),
            )
        except Exception as exc:
            try:
                proc.kill()
            except Exception:
                pass
            print(f"[jarvis-voice:stt] isolated moonshine fallback error: {exc}", flush=True)
            return "", 0.0, "moonshine-failed"

    def _get_fallback(self) -> Any:
        if self._fallback is None:
            from jarvis_audio.stt_engine import MoonshineV2Engine

            self._fallback = MoonshineV2Engine(arch_name="small_streaming")
            self._fallback.refresh_keyterms(self._vocab[:64])
        return self._fallback

    def _start_live_stream(self) -> None:
        self._cancel_live_stream()
        if self._engine_mode == "moonshine" or not self._api_key:
            return
        dev = self._device_id

        def _on_interim(txt: str) -> None:
            clean = strip_wake_prefix(txt).strip()
            if clean and self._on_interim_caption is not None:
                self._on_interim_caption(dev, clean)

        stream = _GeminiLiveTurnStream(
            api_key=self._api_key,
            model=self._gemini_model,
            vocab=self._vocab,
            on_interim=_on_interim,
        )
        stream.start()
        self._live_stream = stream

    def _cancel_live_stream(self) -> None:
        if self._live_stream is not None:
            self._live_stream.cancel()
            self._live_stream = None

    async def _finalize_utterance(self) -> None:
        pcm = bytes(self._pcm_buf)
        dev = self._device_id
        forced = self._forced
        in_followup = self._in_followup
        voiced_ms = self._voiced_ms
        stream = self._live_stream

        self._capturing = False
        self._pcm_buf.clear()
        self._live_stream = None

        if len(pcm) < 3200:  # < 100ms of 16kHz mono s16
            if stream is not None:
                stream.cancel()
            return

        t0 = time.perf_counter()
        raw_text = ""
        conf = 0.94
        engine_used = self._gemini_model

        if stream is not None:
            try:
                raw_text = await stream.finish(deadline_s=self._deadline_s)
                conf = 0.96 if raw_text else 0.0
            except Exception as exc:
                print(
                    f"[jarvis-voice:stt] live stream failed ({type(exc).__name__}: {exc}); "
                    "falling back to local moonshine-small_streaming",
                    flush=True,
                )
                raw_text = ""

        if not raw_text:
            if self._fallback is not None or self._engine_mode == "moonshine":
                fb = self._get_fallback()
                res = await asyncio.to_thread(fb.transcribe_pcm16, pcm, 16000)
                raw_text = res.text
                conf = res.confidence
                engine_used = res.engine
            else:
                raw_text, conf, engine_used = await self._run_isolated_moonshine(pcm)

        stt_ms = (time.perf_counter() - t0) * 1000.0
        cleaned = clean_transcript(strip_wake_prefix(raw_text)).strip()
        if not cleaned:
            return
        if not forced and is_noise_artifact(cleaned, voiced_ms=voiced_ms, in_followup=in_followup):
            print(f"[jarvis-voice:stt] dropped noise/micro={cleaned!r} ({voiced_ms:.0f}ms)", flush=True)
            return

        print(
            f"[jarvis-voice:{dev}] stt={cleaned!r} engine={engine_used} post_eou_ms={stt_ms:.0f}ms",
            flush=True,
        )
        await self.push_frame(
            TranscriptionFrame(
                text=cleaned,
                user_id=dev,
                timestamp=str(time.time()),
                finalized=True,
                result={
                    "device_id": dev,
                    "forced": forced,
                    "in_followup": in_followup,
                    "confidence": conf,
                    "stt_ms": round(stt_ms, 1),
                    "engine": engine_used,
                },
            )
        )

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if isinstance(frame, TurnContextFrame):
            self._device_id = frame.device_id
            self._forced = frame.forced
            self._in_followup = frame.in_followup
            if frame.voiced_ms > 0:
                self._voiced_ms = frame.voiced_ms
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, UserStartedSpeakingFrame):
            self._capturing = True
            self._pcm_buf.clear()
            self._voiced_ms = 0.0
            self._turn_t0 = time.perf_counter()
            self._start_live_stream()
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, InputAudioRawFrame):
            if self._capturing:
                self._pcm_buf.extend(frame.audio)
                if self._live_stream is not None:
                    self._live_stream.push_pcm16(frame.audio)
            return

        if isinstance(frame, UserStoppedSpeakingFrame):
            await self.push_frame(frame, direction)
            if self._capturing:
                await self._finalize_utterance()
            return

        if isinstance(frame, (InterruptionFrame, CancelFrame, EndFrame)):
            self._cancel_live_stream()
            if isinstance(frame, (CancelFrame, EndFrame)):
                self._capturing = False
                self._pcm_buf.clear()
            await self.push_frame(frame, direction)
            return

        await self.push_frame(frame, direction)

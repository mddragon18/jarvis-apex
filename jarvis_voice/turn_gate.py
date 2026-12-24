"""Pipecat Smart Turn v3 + OpenWakeWord + Single-Device Lock gate processor.

Replaces our DIY 448ms silence counter and hair-trigger barge-in with Pipecat's
official `SileroVADAnalyzer` + `LocalSmartTurnAnalyzerV3` (`smart-turn-v3.2-cpu.onnx`,
~12 ms CPU ONNX) while coordinating exclusive ownership between desktop (`serpent`)
and remote Android WebSocket clients via `DeviceSessionLock`.
"""
from __future__ import annotations

import asyncio
import collections
import math
import time
from typing import Any, Awaitable, Callable, Optional

import numpy as np
from pipecat.audio.turn.base_turn_analyzer import EndOfTurnState
from pipecat.audio.turn.smart_turn.base_smart_turn import SmartTurnParams
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams, VADState
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
    InterruptionFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from jarvis_audio.vad_preamp import DeskMicPreAmp
from jarvis_audio.wake_arbiter import WakeWordEngine, WAKE_MODEL_DIR, compute_rms_dbfs
from jarvis_voice.session_lock import DeviceSessionLock
from jarvis_voice.stt_streaming import TurnContextFrame

SAMPLE_RATE = 16000
FRAME_SAMPLES = 512  # 32 ms @ 16 kHz (matches Silero VAD v5)
FRAME_BYTES = FRAME_SAMPLES * 2
OWW_FRAME_BYTES = 1280 * 2  # 80 ms @ 16 kHz

# Barge-in defense: require strong, sustained human voice (prevents -54dB room murmur kills)
BARGE_IN_MIN_RAW_DB = -32.0
BARGE_IN_CONSEC_FRAMES = 9  # 288 ms sustained speech
WAKE_THRESHOLD = 0.50
PREROLL_FRAMES = 32  # ~1.0 s pre-roll
SMART_TURN_CHECK_SILENCE_MS = 224.0  # run 12ms Smart Turn v3 ONNX after ~224ms pause
MAX_CAPTURE_SEC = 18.0
INITIAL_SPEECH_TIMEOUT_SEC = 4.5


class SmartTurnGateProcessor(FrameProcessor):
    """Gates local desktop PipeWire audio using OpenWakeWord + Silero + Smart Turn v3."""

    def __init__(
        self,
        *,
        device_id: str,
        session_lock: DeviceSessionLock,
        speaker_echo_guard: bool = True,
        on_hud_event: Optional[Callable[[dict[str, Any]], None]] = None,
        on_play_earcon: Optional[Callable[[str], None]] = None,
        on_duck: Optional[Callable[[bool], None]] = None,
        wake_engine: Optional[WakeWordEngine] = None,
        smart_turn: Optional[LocalSmartTurnAnalyzerV3] = None,
        vad_analyzer: Optional[SileroVADAnalyzer] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._device_id = device_id
        self._lock = session_lock
        self._speaker_echo_guard = speaker_echo_guard
        self._on_hud = on_hud_event
        self._on_earcon = on_play_earcon
        self._on_duck = on_duck

        self._preamp = DeskMicPreAmp()
        self._vad = vad_analyzer or SileroVADAnalyzer(
            sample_rate=SAMPLE_RATE,
            params=VADParams(confidence=0.55, start_secs=0.12, stop_secs=0.22, min_volume=0.35),
        )
        self._vad.set_sample_rate(SAMPLE_RATE)
        self._smart_turn = smart_turn or LocalSmartTurnAnalyzerV3(
            sample_rate=SAMPLE_RATE,
            params=SmartTurnParams(stop_secs=2.2, pre_speech_ms=400.0, max_duration_secs=8.0),
        )
        self._smart_turn.set_sample_rate(SAMPLE_RATE)
        self._wake = wake_engine or WakeWordEngine(model_dir=WAKE_MODEL_DIR, threshold=WAKE_THRESHOLD)

        self._preroll: collections.deque[bytes] = collections.deque(maxlen=PREROLL_FRAMES)
        self._oww_accum = bytearray()
        self._capturing = False
        self._capture_forced = False
        self._capture_followup = False
        self._capture_started = 0.0
        self._voiced_ms = 0.0
        self._silence_ms = 0.0
        self._smart_turn_checked_at_ms = -1.0
        self._barge_in_consec = 0
        self._followup_voiced_consec = 0
        self._cooldown_until = 0.0
        self._echo_guard_until = 0.0
        self._waveform_tick = 0

    @property
    def wake_loaded(self) -> bool:
        return bool(self._wake.loaded)

    def _hud(self, payload: dict[str, Any]) -> None:
        if self._on_hud is not None:
            try:
                self._on_hud(payload)
            except Exception:
                pass

    def _earcon(self, name: str) -> None:
        if self._on_earcon is not None:
            try:
                self._on_earcon(name)
            except Exception:
                pass

    def _duck(self, active: bool) -> None:
        if self._on_duck is not None:
            try:
                self._on_duck(active)
            except Exception:
                pass

    async def trigger_forced_capture(self) -> bool:
        """Start desktop capture immediately (e.g. SUPER+ALT+V push-to-wake)."""
        if self._lock.state in ("processing", "speaking"):
            await self.push_frame(InterruptionFrame())
        self._lock.acquire(self._device_id, state="listening", force=True)
        await self._begin_capture(forced=True, followup=False)
        return True

    async def dismiss(self) -> None:
        """Abort any active local capture/follow-up cleanly."""
        was_active = self._capturing or (
            self._lock.owner == self._device_id and self._lock.state != "idle"
        )
        self._capturing = False
        self._smart_turn.clear()
        self._wake.reset()
        self._oww_accum.clear()
        self._preamp.frozen = False
        self._duck(False)
        if was_active:
            await self.push_frame(InterruptionFrame())
            self._lock.release(self._device_id)
            self._hud({"type": "island", "active": False, "mode": "idle", "text": "", "followup_ms": 0})

    async def _begin_capture(self, *, forced: bool, followup: bool) -> None:
        self._capturing = True
        self._capture_forced = forced
        self._capture_followup = followup
        self._capture_started = time.monotonic()
        self._voiced_ms = 0.0
        self._silence_ms = 0.0
        self._smart_turn_checked_at_ms = -1.0
        self._barge_in_consec = 0
        self._followup_voiced_consec = 0
        self._preamp.frozen = True
        self._smart_turn.clear()

        if not followup:
            self._earcon("wake")
        self._duck(True)
        self._hud({"type": "island", "active": True, "mode": "listening", "text": "Listening", "followup_ms": 0})

        await self.push_frame(
            TurnContextFrame(device_id=self._device_id, forced=forced, in_followup=followup)
        )
        await self.push_frame(UserStartedSpeakingFrame())

        # Flush pre-roll into StreamingSTT + SmartTurn so opening syllables never clip
        if not forced:
            n_pre = 20 if followup else len(self._preroll)
            for chunk in list(self._preroll)[-n_pre:]:
                self._smart_turn.append_audio(chunk, is_speech=True)
                await self.push_frame(InputAudioRawFrame(audio=chunk, sample_rate=SAMPLE_RATE, num_channels=1))

    async def _finish_capture(self, reason: str) -> None:
        if not self._capturing:
            return
        self._capturing = False
        self._preamp.frozen = False
        self._smart_turn.clear()
        self._wake.reset()
        self._oww_accum.clear()
        self._duck(False)
        voiced_ms = self._voiced_ms
        forced = self._capture_forced
        followup = self._capture_followup

        print(
            f"[jarvis-voice:{self._device_id}] capture_done reason={reason} "
            f"voiced={voiced_ms:.0f}ms forced={forced} followup={followup}",
            flush=True,
        )
        if voiced_ms < 160.0 and not forced:
            self._lock.release(self._device_id)
            self._hud({"type": "island", "active": False, "mode": "idle", "text": "", "followup_ms": 0})
            await self.push_frame(InterruptionFrame())
            return

        self._lock.set_state(self._device_id, "processing")
        await self.push_frame(
            TurnContextFrame(
                device_id=self._device_id,
                forced=forced,
                in_followup=followup,
                voiced_ms=voiced_ms,
            )
        )
        await self.push_frame(UserStoppedSpeakingFrame())

    async def process_local_pcm_frame(self, raw_32ms: bytes) -> None:
        """Process one 32 ms (1024B) 16 kHz mono PCM16 frame from the local desktop mic."""
        now = time.monotonic()
        pre_32ms, raw_db, pre_db = self._preamp.apply(raw_32ms)
        vad_raw = self._vad.voice_confidence(pre_32ms)
        vad_conf = float(np.asarray(vad_raw).reshape(-1)[0])
        is_speech = vad_conf >= 0.45
        self._preamp.update(raw_db, vad_conf, frame_sec=0.032)
        self._preroll.append(pre_32ms)

        # Remote phone owns the floor (listening/processing/speaking/followup) -> desktop yields completely!
        if self._lock.is_remote_busy(now) and not self._capturing:
            self._oww_accum.clear()
            self._barge_in_consec = 0
            self._followup_voiced_consec = 0
            return

        # Speaker echo guard: never wake or barge in on our own non-AEC speaker bleed
        if self._speaker_echo_guard and not self._capturing:
            if self._lock.owner == self._device_id and self._lock.state == "speaking":
                self._preamp.frozen = True
                self._echo_guard_until = now + 0.65
                self._oww_accum.clear()
                self._barge_in_consec = 0
                return
            if now < self._echo_guard_until:
                self._preamp.frozen = True
                self._oww_accum.clear()
                self._preroll.clear()
                return
            self._preamp.frozen = False

        # Barge-in when AEC is available (headphones/AEC) — strict energy + duration floor
        if not self._capturing and not self._speaker_echo_guard:
            if self._lock.owner == self._device_id and self._lock.state == "speaking":
                if vad_conf >= 0.72 and raw_db >= BARGE_IN_MIN_RAW_DB:
                    self._barge_in_consec += 1
                    if self._barge_in_consec >= BARGE_IN_CONSEC_FRAMES:
                        self._barge_in_consec = 0
                        await self.push_frame(InterruptionFrame())
                        self._lock.acquire(self._device_id, state="listening", force=True)
                        await self._begin_capture(forced=False, followup=True)
                        return
                else:
                    self._barge_in_consec = 0

        # Active capture: stream frame to STT + analyze turn completion via Pipecat Smart Turn v3
        if self._capturing:
            self._waveform_tick += 1
            if self._waveform_tick % 3 == 0:
                lvl = max(0.0, min(1.0, (pre_db + 48.0) / 32.0))
                self._hud({"type": "waveform", "level": round(lvl, 3)})

            await self.push_frame(InputAudioRawFrame(audio=pre_32ms, sample_rate=SAMPLE_RATE, num_channels=1))
            eou_state = self._smart_turn.append_audio(pre_32ms, is_speech=is_speech)

            if is_speech:
                self._voiced_ms += 32.0
                self._silence_ms = 0.0
                self._smart_turn_checked_at_ms = -1.0
            else:
                self._silence_ms += 32.0

            elapsed = now - self._capture_started
            if elapsed >= MAX_CAPTURE_SEC:
                await self._finish_capture("max_duration")
                return
            if self._voiced_ms == 0.0 and elapsed >= INITIAL_SPEECH_TIMEOUT_SEC:
                await self._finish_capture("no_speech_timeout")
                return
            if eou_state == EndOfTurnState.COMPLETE:
                await self._finish_capture("smart_turn_stop_secs")
                return

            # Run ~12ms Smart Turn v3 ONNX inference on speech pauses (every ~224ms of silence)
            if (
                self._voiced_ms >= 256.0
                and self._silence_ms >= SMART_TURN_CHECK_SILENCE_MS
                and (
                    self._smart_turn_checked_at_ms < 0
                    or (self._silence_ms - self._smart_turn_checked_at_ms) >= 320.0
                )
            ):
                self._smart_turn_checked_at_ms = self._silence_ms
                state, _metrics = await self._smart_turn.analyze_end_of_turn()
                if state == EndOfTurnState.COMPLETE:
                    await self._finish_capture(f"smart_turn_v3({self._silence_ms:.0f}ms)")
                    return
            return

        # Desktop 10s conversational follow-up window (no wake word needed)
        if (
            self._lock.owner == self._device_id
            and self._lock.state == "followup"
            and now < self._lock.followup_until
        ):
            self._waveform_tick += 1
            if self._waveform_tick % 4 == 0:
                lvl = max(0.0, min(1.0, (pre_db + 48.0) / 32.0))
                self._hud({"type": "waveform", "level": round(lvl, 3)})
            if vad_conf >= 0.65 and raw_db >= -44.0:
                self._followup_voiced_consec += 1
                if self._followup_voiced_consec >= 5:  # 160 ms real speech
                    self._lock.acquire(self._device_id, state="listening", force=True)
                    await self._begin_capture(forced=False, followup=True)
                    return
            else:
                self._followup_voiced_consec = 0
            return

        # Idle wake-word detection (OpenWakeWord hey_june.onnx)
        if now < self._cooldown_until or not self._wake.loaded:
            return
        if not self._lock.can_acquire(self._device_id, force=False, now=now):
            return
        self._oww_accum.extend(pre_32ms)
        while len(self._oww_accum) >= OWW_FRAME_BYTES:
            chunk80 = bytes(self._oww_accum[:OWW_FRAME_BYTES])
            del self._oww_accum[:OWW_FRAME_BYTES]
            score = self._wake.predict_frame(chunk80)
            if score >= WAKE_THRESHOLD and vad_conf >= 0.35:
                self._cooldown_until = now + 2.0
                self._wake.reset()
                self._oww_accum.clear()
                if self._lock.acquire(self._device_id, state="listening", force=False):
                    print(
                        f"[jarvis-voice:{self._device_id}] WAKE score={score:.2f} raw={raw_db:.1f}dB",
                        flush=True,
                    )
                    await self._begin_capture(forced=False, followup=False)
                return

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)


class PhoneSmartTurnSession:
    """Per-connection Android WebSocket turn detector using Pipecat Smart Turn v3 + Silero VAD."""

    def __init__(
        self,
        *,
        device_id: str,
        session_lock: DeviceSessionLock,
        push_frame_fn: Callable[[Frame], Awaitable[None]],
        on_hud_event: Optional[Callable[[dict[str, Any]], None]] = None,
    ) -> None:
        self.device_id = device_id
        self._lock = session_lock
        self._push = push_frame_fn
        self._on_hud = on_hud_event
        self._vad = SileroVADAnalyzer(
            sample_rate=SAMPLE_RATE,
            params=VADParams(confidence=0.55, start_secs=0.12, stop_secs=0.22, min_volume=0.35),
        )
        self._vad.set_sample_rate(SAMPLE_RATE)
        self._smart_turn = LocalSmartTurnAnalyzerV3(
            sample_rate=SAMPLE_RATE,
            params=SmartTurnParams(stop_secs=2.2, pre_speech_ms=400.0, max_duration_secs=8.0),
        )
        self._smart_turn.set_sample_rate(SAMPLE_RATE)
        self._active = False
        self._in_followup = False
        self._pcm_remainder = bytearray()
        self._voiced_ms = 0.0
        self._silence_ms = 0.0
        self._checked_at_ms = -1.0
        self._started_at = 0.0

    async def start_turn(self, *, in_followup: bool = False, force: bool = True) -> None:
        # Cancel any prior turn cleanly before taking the floor
        if self._lock.state in ("processing", "speaking") or self._active:
            await self._push(InterruptionFrame())
        self._lock.acquire(self.device_id, state="listening", force=force)
        self._active = True
        self._in_followup = in_followup
        self._pcm_remainder.clear()
        self._voiced_ms = 0.0
        self._silence_ms = 0.0
        self._checked_at_ms = -1.0
        self._started_at = time.monotonic()
        self._smart_turn.clear()
        if self._on_hud is not None:
            self._on_hud({"type": "island", "active": True, "mode": "listening", "text": "Listening", "followup_ms": 0})
        await self._push(TurnContextFrame(device_id=self.device_id, forced=False, in_followup=in_followup))
        await self._push(UserStartedSpeakingFrame())

    async def feed_pcm16(self, pcm16: bytes) -> None:
        if not self._active:
            # Drop trailing PCM packets arriving after Smart Turn already closed the turn
            # while the brain is processing or speaking — NEVER self-cancel our own turn!
            if self._lock.owner == self.device_id and self._lock.state in ("processing", "speaking"):
                return
            if self._lock.state == "followup" and self._lock.owner == self.device_id:
                await self.start_turn(in_followup=True, force=True)
            else:
                return

        self._pcm_remainder.extend(pcm16)
        while len(self._pcm_remainder) >= FRAME_BYTES:
            frame32 = bytes(self._pcm_remainder[:FRAME_BYTES])
            del self._pcm_remainder[:FRAME_BYTES]
            vad_raw = self._vad.voice_confidence(frame32)
            vad_conf = float(np.asarray(vad_raw).reshape(-1)[0])
            is_speech = vad_conf >= 0.40
            await self._push(InputAudioRawFrame(audio=frame32, sample_rate=SAMPLE_RATE, num_channels=1))
            eou_state = self._smart_turn.append_audio(frame32, is_speech=is_speech)

            if is_speech:
                self._voiced_ms += 32.0
                self._silence_ms = 0.0
                self._checked_at_ms = -1.0
            else:
                self._silence_ms += 32.0

            elapsed = time.monotonic() - self._started_at
            if elapsed >= MAX_CAPTURE_SEC or eou_state == EndOfTurnState.COMPLETE:
                await self.finish_turn("smart_turn_stop_secs" if eou_state == EndOfTurnState.COMPLETE else "max_duration")
                return
            if (
                self._voiced_ms >= 224.0
                and self._silence_ms >= SMART_TURN_CHECK_SILENCE_MS
                and (self._checked_at_ms < 0 or (self._silence_ms - self._checked_at_ms) >= 320.0)
            ):
                self._checked_at_ms = self._silence_ms
                state, _ = await self._smart_turn.analyze_end_of_turn()
                if state == EndOfTurnState.COMPLETE:
                    await self.finish_turn(f"smart_turn_v3({self._silence_ms:.0f}ms)")
                    return

    async def finish_turn(self, reason: str = "client_eou") -> None:
        if not self._active:
            return
        self._active = False
        if self._pcm_remainder:
            rem = bytes(self._pcm_remainder)
            self._pcm_remainder.clear()
            await self._push(InputAudioRawFrame(audio=rem, sample_rate=SAMPLE_RATE, num_channels=1))
        self._smart_turn.clear()
        voiced_ms = self._voiced_ms
        print(f"[jarvis-voice:{self.device_id}] phone_capture_done reason={reason} voiced={voiced_ms:.0f}ms", flush=True)
        self._lock.set_state(self.device_id, "processing")
        ch = self._lock.get_channel(self.device_id)
        if ch is not None:
            try:
                await ch.send_json({"phase": "thinking"})
            except Exception:
                pass
        await self._push(
            TurnContextFrame(
                device_id=self.device_id,
                forced=False,
                in_followup=self._in_followup,
                voiced_ms=voiced_ms,
            )
        )
        await self._push(UserStoppedSpeakingFrame())

    async def cancel(self) -> None:
        self._active = False
        self._pcm_remainder.clear()
        self._smart_turn.clear()
        await self._push(InterruptionFrame())
        self._lock.release(self.device_id)

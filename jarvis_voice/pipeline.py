"""Pipecat LLM, Phonon TTS, and Audio Sink FrameProcessors for Jarvis Apex.

Pipeline:
  SmartTurnGateProcessor -> StreamingSTTProcessor -> HermesLLMProcessor
      -> PhononTTSProcessor -> AudioSinkProcessor
"""
from __future__ import annotations

import asyncio
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from pipecat.frames.frames import (
    CancelFrame,
    DataFrame,
    EndFrame,
    Frame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSAudioRawFrame,
    TranscriptionFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from jarvis_audio.earcons import PersistentAudioPlayer, build_earcons, make_thinking_pulse
from jarvis_audio.phonon_tts import PhononTTS, ProsodicChunker, sanitize_for_speech
from jarvis_brain.hermes_runs_adapter import HermesRunsVoiceAdapter, is_halt_utterance
from jarvis_voice.helpers import (
    _active_window_class,
    _friendly_reflex_label,
    _friendly_tool_label,
    _is_internal_cancel_reply,
    _strip_silent_tag,
    build_smart_card_payload,
    extract_spoken_lead_in,
    is_structured_reply,
)
from jarvis_brain.reflex_router import ReflexRouter
from jarvis_skydive.ambient_context import format_ambient_prefix, gather_ambient_context
from jarvis_voice.session_lock import DeviceSessionLock

VOICE_REASONING_EFFORT = os.environ.get("JARVIS_VOICE_REASONING_EFFORT", "high").strip().lower() or "high"
FOLLOWUP_WINDOW_SEC = float(os.environ.get("JARVIS_FOLLOWUP_SEC", "10.0"))
TTS_SAMPLE_RATE = 24000
HERMES_ENV_PATH = Path.home() / ".hermes" / ".env"


def _load_hermes_key() -> str:
    env_key = os.environ.get("API_SERVER_KEY", "").strip()
    if env_key:
        return env_key
    if not HERMES_ENV_PATH.exists():
        return ""
    for line in HERMES_ENV_PATH.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k.strip() == "API_SERVER_KEY":
            return v.strip().strip('"').strip("'")
    return ""

_CLOSE_PHRASE_RE = re.compile(
    r"^(?:thanks|thank you|thank you june|thanks june|that'?s all|that is all|all good|done|stop|bye|goodbye|never\s*mind|cancel)\.?$",
    re.IGNORECASE,
)


@dataclass
class TextTurnFrame(DataFrame):
    """Direct typed text query (e.g. from SiriPanel HUD input box)."""

    text: str = ""
    device_id: str = "hud"


@dataclass
class TurnOutputMetaFrame(DataFrame):
    """Routes downstream TTS audio & completion state to the owning device."""

    device_id: str = "serpent"
    turn_id: int = 0
    keep_followup: bool = True
    silent: bool = False
    final_text: str = ""


class HermesLLMProcessor(FrameProcessor):
    """Streams Hermes `/v1/runs` SSE responses as Pipecat `LLMTextFrame`s (with Tier-0 reflex fast path)."""

    def __init__(
        self,
        *,
        device_id: str,
        session_lock: DeviceSessionLock,
        hermes_adapter: Optional[HermesRunsVoiceAdapter] = None,
        reflex_router: Optional[ReflexRouter] = None,
        on_hud_event: Optional[Callable[[dict[str, Any]], None]] = None,
        on_play_earcon: Optional[Callable[[str], None]] = None,
        thinking_pulse_delay_s: float = 2.5,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._local_device_id = device_id
        self._lock = session_lock
        self.hermes = hermes_adapter or HermesRunsVoiceAdapter(
            api_key=_load_hermes_key(),
            session_id=f"june-voice-{int(time.time())}",
        )
        self.reflex = reflex_router or ReflexRouter()
        self._on_hud = on_hud_event
        self._on_earcon = on_play_earcon
        self._thinking_pulse_delay_s = float(thinking_pulse_delay_s)

        self.quiet_mode: bool = False
        self._active_task: Optional[asyncio.Task] = None
        self._active_turn_id: int = 0
        self._turn_seq: int = 0
        self._active_device_id: str = device_id
        self._pulse_task: Optional[asyncio.Task] = None
        self._thinking_pulse_pcm: bytes = make_thinking_pulse(TTS_SAMPLE_RATE)

    def _hud(self, payload: dict[str, Any]) -> None:
        if self._on_hud is not None:
            try:
                self._on_hud(payload)
            except Exception:
                pass

    async def _emit_device_phase(self, device_id: str, payload: dict[str, Any]) -> None:
        ch = self._lock.get_channel(device_id)
        if ch is not None:
            try:
                await ch.send_json(payload)
            except Exception:
                pass

    def _cancel_pulse(self) -> None:
        if self._pulse_task is not None and not self._pulse_task.done():
            self._pulse_task.cancel()
        self._pulse_task = None

    def _schedule_thinking_pulse(self, device_id: str, turn_id: int) -> None:
        self._cancel_pulse()

        async def _pulse() -> None:
            try:
                await asyncio.sleep(self._thinking_pulse_delay_s)
                if self._active_turn_id != turn_id or self.quiet_mode:
                    return
                if self._lock.is_remote(device_id):
                    ch = self._lock.get_channel(device_id)
                    if ch is not None:
                        await ch.send_pcm24(self._thinking_pulse_pcm)
                elif self._on_earcon is not None:
                    self._on_earcon("thinking_pulse")
            except asyncio.CancelledError:
                return
            except Exception:
                return

        self._pulse_task = asyncio.create_task(_pulse(), name="thinking-pulse")

    async def cancel_active(self) -> None:
        self._cancel_pulse()
        self._active_turn_id += 1
        t = self._active_task
        self._active_task = None
        if t is not None and not t.done():
            t.cancel()
        try:
            await self.hermes.stop_active_run()
        except Exception:
            pass

    async def _run_turn(self, text: str, device_id: str, *, forced: bool = False, conf: float = 0.94) -> None:
        self._turn_seq += 1
        turn_id = self._turn_seq
        self._active_turn_id = turn_id
        self._active_device_id = device_id
        is_remote = self._lock.is_remote(device_id)

        try:
            clean = (text or "").strip()
            if not clean:
                self._lock.release(device_id)
                return

            # Pure halt / close phrase ends follow-up cleanly without burning LLM tokens
            if is_halt_utterance(clean) or _CLOSE_PHRASE_RE.match(clean):
                await self.hermes.stop_active_run()
                self._lock.release(device_id)
                self._hud({"type": "island", "active": False, "mode": "idle", "text": "", "followup_ms": 0})
                await self._emit_device_phase(device_id, {"phase": "done", "text": "", "followup_ms": 0})
                return

            self._lock.set_state(device_id, "processing")
            self._hud(
                {
                    "type": "island",
                    "active": True,
                    "mode": "thinking",
                    "text": "Thinking",
                    "user_text": clean,
                    "followup_ms": 0,
                }
            )
            await self._emit_device_phase(device_id, {"phase": "thinking", "transcript": clean})

            # Tier-0 deterministic reflex fast path (<15 ms for volume, mute, workspace switch, media)
            reflex_res = await asyncio.to_thread(
                self.reflex.try_match_and_execute,
                clean,
                biometric_sim=1.0,
                stt_conf=conf,
            )
            quiet_here = self.quiet_mode and not is_remote
            if reflex_res is not None and reflex_res.matched:
                reply = _friendly_reflex_label(reflex_res.action)
                self._hud(
                    {
                        "type": "island",
                        "active": True,
                        "mode": "speaking",
                        "text": reply,
                        "user_text": clean,
                        "followup_ms": 0,
                    }
                )
                await self._emit_device_phase(device_id, {"phase": "speaking", "reply": reply, "transcript": clean})
                await self.push_frame(TurnOutputMetaFrame(device_id=device_id, turn_id=turn_id, keep_followup=True, final_text=reply))
                await self.push_frame(LLMFullResponseStartFrame())
                if not quiet_here:
                    await self.push_frame(LLMTextFrame(text=reply))
                await self.push_frame(LLMFullResponseEndFrame())
                return

            # Gather lightweight desktop context ONLY for local desktop turns (skip subprocess overhead for phone)
            ambient_prefix = ""
            active_win = "remote-phone" if is_remote else _active_window_class()
            if not is_remote:
                try:
                    ctx = await gather_ambient_context(clean, include_cursor_element=True)
                    ambient_prefix = format_ambient_prefix(
                        ctx,
                        device_id=device_id,
                        sim=1.0,
                        conf=conf,
                    )
                except Exception:
                    ambient_prefix = ""

            reasoning_on = VOICE_REASONING_EFFORT not in ("off", "none", "false", "0")
            run_id = await self.hermes.start_run(
                clean,
                device_id=device_id,
                active_window=active_win,
                sim=1.0,
                conf=conf,
                reasoning_enabled=reasoning_on,
                reasoning_effort=VOICE_REASONING_EFFORT if reasoning_on else None,
                ambient_prefix=ambient_prefix,
            )

            full_parts: list[str] = []
            streamed_started = False
            card_offload = False
            buf_for_structure = ""

            async for ev in self.hermes.stream_events(run_id):
                if self._active_turn_id != turn_id:
                    return

                if ev.event_type == "tool.started":
                    raw_tool = str(ev.raw.get("tool_name") or ev.raw.get("tool") or ev.text or "")
                    label = _friendly_tool_label(raw_tool)
                    self._hud({"type": "island", "active": True, "mode": "tool", "text": label, "user_text": clean})
                    await self._emit_device_phase(device_id, {"phase": "tool", "tool": label, "raw_tool": raw_tool})
                    self._schedule_thinking_pulse(device_id, turn_id)
                    continue

                if ev.event_type in ("tool.completed", "tool.failed"):
                    self._cancel_pulse()
                    continue

                if ev.event_type == "message.delta" and ev.text:
                    self._cancel_pulse()
                    full_parts.append(ev.text)
                    buf_for_structure += ev.text

                    if not card_offload and is_structured_reply(buf_for_structure):
                        card_offload = True

                    if not streamed_started:
                        streamed_started = True
                        self._lock.set_state(device_id, "speaking")
                        await self._emit_device_phase(device_id, {"phase": "speaking", "transcript": clean})
                        await self.push_frame(
                            TurnOutputMetaFrame(device_id=device_id, turn_id=turn_id, keep_followup=True)
                        )
                        await self.push_frame(LLMFullResponseStartFrame())

                    if not quiet_here and not card_offload:
                        await self.push_frame(LLMTextFrame(text=ev.text))
                    continue

                if ev.event_type in ("run.completed", "run.failed", "run.cancelled"):
                    self._cancel_pulse()
                    if ev.event_type == "run.completed" and ev.text and not full_parts:
                        full_parts.append(ev.text)
                    break

            if self._active_turn_id != turn_id:
                return

            raw_reply = "".join(full_parts).strip()
            clean_reply = _strip_silent_tag(raw_reply).strip()
            is_silent = (not clean_reply) or _is_internal_cancel_reply(clean_reply)

            print(
                f"[jarvis-voice:{device_id}] reply={clean_reply[:160]!r} "
                f"silent={is_silent} card_offload={card_offload}",
                flush=True,
            )

            if is_silent:
                if streamed_started:
                    await self.push_frame(LLMFullResponseEndFrame())
                self._lock.set_state(device_id, "followup", followup_sec=FOLLOWUP_WINDOW_SEC)
                self._hud(
                    {
                        "type": "island",
                        "active": True,
                        "mode": "followup",
                        "text": "Ready",
                        "followup_ms": int(FOLLOWUP_WINDOW_SEC * 1000),
                    }
                )
                await self._emit_device_phase(
                    device_id,
                    {"phase": "followup", "text": "", "followup_ms": int(FOLLOWUP_WINDOW_SEC * 1000)},
                )
                return

            if card_offload:
                card = build_smart_card_payload(clean_reply, user_text=clean)
                if card is not None:
                    self._hud(card)
                lead = extract_spoken_lead_in(clean_reply)
                if not streamed_started:
                    self._lock.set_state(device_id, "speaking")
                    await self.push_frame(
                        TurnOutputMetaFrame(
                            device_id=device_id,
                            turn_id=turn_id,
                            keep_followup=True,
                            final_text=clean_reply,
                        )
                    )
                    await self.push_frame(LLMFullResponseStartFrame())
                    if lead and not quiet_here:
                        await self.push_frame(LLMTextFrame(text=lead))
                    streamed_started = True
            else:
                self._hud(
                    {
                        "type": "island",
                        "active": True,
                        "mode": "speaking",
                        "text": clean_reply,
                        "user_text": clean,
                        "followup_ms": 0,
                    }
                )
                if not streamed_started:
                    self._lock.set_state(device_id, "speaking")
                    await self.push_frame(
                        TurnOutputMetaFrame(
                            device_id=device_id,
                            turn_id=turn_id,
                            keep_followup=True,
                            final_text=clean_reply,
                        )
                    )
                    await self.push_frame(LLMFullResponseStartFrame())
                    if not quiet_here:
                        await self.push_frame(LLMTextFrame(text=clean_reply))
                    streamed_started = True

            await self._emit_device_phase(device_id, {"phase": "speaking", "reply": clean_reply, "transcript": clean})
            self.hermes.record_exchange(clean, clean_reply)
            await self.push_frame(
                TurnOutputMetaFrame(
                    device_id=device_id,
                    turn_id=turn_id,
                    keep_followup=True,
                    final_text=clean_reply,
                )
            )
            await self.push_frame(LLMFullResponseEndFrame())

        except asyncio.CancelledError:
            self._cancel_pulse()
            return
        except Exception as exc:
            self._cancel_pulse()
            print(f"[jarvis-voice:{device_id}] turn error: {type(exc).__name__}: {exc}", flush=True)
            self._lock.release(device_id)
            self._hud({"type": "island", "active": False, "mode": "idle", "text": "", "followup_ms": 0})
            await self._emit_device_phase(device_id, {"phase": "error", "error": str(exc)})

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if isinstance(frame, InterruptionFrame):
            await self.cancel_active()
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, (CancelFrame, EndFrame)):
            await self.cancel_active()
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, TranscriptionFrame):
            await self.cancel_active()
            meta = frame.result if isinstance(frame.result, dict) else {}
            dev = str(meta.get("device_id") or frame.user_id or self._local_device_id)
            forced = bool(meta.get("forced", False))
            conf = float(meta.get("confidence", 0.94))
            self._active_task = asyncio.create_task(
                self._run_turn(frame.text, dev, forced=forced, conf=conf),
                name=f"hermes-turn-{dev}",
            )
            return

        if isinstance(frame, TextTurnFrame):
            await self.cancel_active()
            dev = frame.device_id or "hud"
            self._lock.acquire(dev, state="processing", force=True)
            self._active_task = asyncio.create_task(
                self._run_turn(frame.text, dev, forced=True, conf=1.0),
                name=f"hermes-text-{dev}",
            )
            return

        await self.push_frame(frame, direction)


class PhononTTSProcessor(FrameProcessor):
    """Clause-aware streaming Phonon 31M TTS FrameProcessor (zero 3-word blank-gap stutter)."""

    def __init__(self, *, tts_engine: Optional[PhononTTS] = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._tts = tts_engine or PhononTTS(num_threads=2, quant="q8_0")
        self._tts.prebake_micro_acks()
        self._chunker = ProsodicChunker()
        self._phrase_q: asyncio.Queue[Optional[tuple[int, str]]] = asyncio.Queue()
        self._gen_id: int = 0
        self._worker_task: Optional[asyncio.Task] = None
        self._end_pending = asyncio.Event()
        self._end_pending.set()

    @property
    def sample_rate(self) -> int:
        return int(self._tts.sample_rate)

    def _ensure_worker(self) -> None:
        if self._worker_task is None or self._worker_task.done():
            self._worker_task = asyncio.create_task(self._worker_loop(), name="phonon-tts-worker")

    def _reset_queue(self) -> None:
        self._gen_id += 1
        self._chunker = ProsodicChunker()
        while not self._phrase_q.empty():
            try:
                self._phrase_q.get_nowait()
            except asyncio.QueueEmpty:
                break
        self._end_pending.set()

    async def _worker_loop(self) -> None:
        while True:
            item = await self._phrase_q.get()
            if item is None:
                return
            gen, phrase = item
            if gen != self._gen_id:
                continue
            if phrase == "__END__":
                if gen == self._gen_id:
                    await self.push_frame(LLMFullResponseEndFrame())
                self._end_pending.set()
                continue
            clean = sanitize_for_speech(phrase)
            if not clean:
                continue
            try:
                chunks = await asyncio.to_thread(lambda p=clean: list(self._tts.stream_pcm16(p)))
            except Exception as exc:
                print(f"[jarvis-voice:tts] synth error: {exc}", flush=True)
                continue
            if gen != self._gen_id:
                continue
            for pcm24 in chunks:
                if gen != self._gen_id:
                    break
                if pcm24:
                    await self.push_frame(
                        TTSAudioRawFrame(
                            audio=pcm24,
                            sample_rate=self.sample_rate,
                            num_channels=1,
                        )
                    )

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        self._ensure_worker()

        if isinstance(frame, InterruptionFrame):
            self._reset_queue()
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, (CancelFrame, EndFrame)):
            self._reset_queue()
            self._phrase_q.put_nowait(None)
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, LLMFullResponseStartFrame):
            self._chunker = ProsodicChunker()
            self._end_pending.clear()
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, LLMTextFrame):
            for phrase in self._chunker.push(frame.text):
                self._phrase_q.put_nowait((self._gen_id, phrase))
            return

        if isinstance(frame, LLMFullResponseEndFrame):
            rem = self._chunker.flush()
            if rem:
                self._phrase_q.put_nowait((self._gen_id, rem))
            self._phrase_q.put_nowait((self._gen_id, "__END__"))
            return

        await self.push_frame(frame, direction)


class AudioSinkProcessor(FrameProcessor):
    """Routes 24 kHz TTS audio & follow-up signals to either local PipeWire or Android WebSocket."""

    def __init__(
        self,
        *,
        device_id: str,
        session_lock: DeviceSessionLock,
        player: Optional[PersistentAudioPlayer] = None,
        on_hud_event: Optional[Callable[[dict[str, Any]], None]] = None,
        followup_sec: float = FOLLOWUP_WINDOW_SEC,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._local_device_id = device_id
        self._lock = session_lock
        self.player = player or PersistentAudioPlayer(sample_rate=TTS_SAMPLE_RATE)
        self._on_hud = on_hud_event
        self._followup_sec = float(followup_sec)
        self._earcons = build_earcons(TTS_SAMPLE_RATE)
        self._earcons["thinking_pulse"] = make_thinking_pulse(TTS_SAMPLE_RATE)

        self._cur_device_id = device_id
        self._cur_keep_followup = True
        self._cur_final_text = ""
        self._finish_task: Optional[asyncio.Task] = None
        self._finish_gen: int = 0

    def _cancel_finish_task(self) -> None:
        self._finish_gen += 1
        t = self._finish_task
        self._finish_task = None
        if t is not None and not t.done():
            t.cancel()

    def play_earcon(self, name: str) -> None:
        pcm = self._earcons.get(name)
        if pcm:
            self.player.enqueue(pcm)

    def _hud(self, payload: dict[str, Any]) -> None:
        if self._on_hud is not None:
            try:
                self._on_hud(payload)
            except Exception:
                pass

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if isinstance(frame, TurnOutputMetaFrame):
            self._cur_device_id = frame.device_id
            self._cur_keep_followup = frame.keep_followup
            if frame.final_text:
                self._cur_final_text = frame.final_text
            return

        if isinstance(frame, InterruptionFrame):
            self._cancel_finish_task()
            self.player.abort()
            ch = self._lock.get_channel(self._cur_device_id)
            if ch is not None:
                try:
                    await ch.send_json({"phase": "interrupted"})
                except Exception:
                    pass
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, (CancelFrame, EndFrame)):
            self._cancel_finish_task()
            self.player.abort()
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, TTSAudioRawFrame):
            dev = self._cur_device_id
            if self._lock.is_remote(dev):
                ch = self._lock.get_channel(dev)
                if ch is not None:
                    try:
                        await ch.send_pcm24(frame.audio)
                    except Exception:
                        pass
            else:
                self.player.enqueue(frame.audio)
            return

        if isinstance(frame, LLMFullResponseEndFrame):
            self._cancel_finish_task()
            gen = self._finish_gen
            dev = self._cur_device_id
            keep_followup = self._cur_keep_followup
            final_text = self._cur_final_text
            self._cur_final_text = ""

            async def _complete_after_drain() -> None:
                try:
                    if not self._lock.is_remote(dev):
                        await self.player.wait_idle()
                    if gen != self._finish_gen:
                        return
                    if keep_followup and self._followup_sec > 0.0:
                        self._lock.set_state(dev, "followup", followup_sec=self._followup_sec)
                        f_ms = int(self._followup_sec * 1000)
                        if self._lock.is_remote(dev):
                            ch = self._lock.get_channel(dev)
                            if ch is not None:
                                try:
                                    await ch.send_json({"phase": "followup", "followup_ms": f_ms, "reply": final_text})
                                except Exception:
                                    pass
                        else:
                            self._hud(
                                {
                                    "type": "island",
                                    "active": True,
                                    "mode": "followup",
                                    "text": final_text or "Ready",
                                    "followup_ms": f_ms,
                                }
                            )
                    else:
                        self._lock.release(dev)
                        if self._lock.is_remote(dev):
                            ch = self._lock.get_channel(dev)
                            if ch is not None:
                                try:
                                    await ch.send_json({"phase": "done", "reply": final_text, "followup_ms": 0})
                                except Exception:
                                    pass
                        else:
                            self._hud({"type": "island", "active": False, "mode": "idle", "text": "", "followup_ms": 0})
                except asyncio.CancelledError:
                    return

            self._finish_task = asyncio.create_task(_complete_after_drain(), name="audio-sink-drain")
            await self.push_frame(frame, direction)
            return

        await self.push_frame(frame, direction)

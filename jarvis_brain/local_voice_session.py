"""Unified Warm Voice Turn Engine for `serpent`, remote laptops (`viper`), and Android.

Runs inside a SINGLE daemon process (`jarvis-edge.service`, <1.05 GiB RSS total):
  - Shared `SileroVAD`, `Parakeet TDT` / locked STT, `Phonon 31M` TTS, `PersistentAudioPlayer`,
    `PipeWireDucker`, `ReflexRouter`, and `HermesRunsVoiceAdapter`.
  - True full-duplex barge-in (`/steer` mid-tool or `<12ms` audio abort + `/stop` + restart).
  - Ambient Deixis context capsule injection, rolling session handoff notes,
    visual-only `quiet_mode`, Smart Answer Cards, and hybrid HUD text command parity.
  - Embeds a lightweight `livekit.rtc.Room` subscriber (`ws://127.0.0.1:7880`, room `jarvis-main`)
    for remote `viper` & Android clients.
"""
from __future__ import annotations

import asyncio
import collections
import datetime
import json
import os
import re
import socket
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Optional

from jarvis_audio.biometric_gate import normalize_p95_pcm16
from jarvis_audio.earcons import PersistentAudioPlayer, build_earcons, make_thinking_pulse
from jarvis_audio.phonon_tts import PhononTTS, ProsodicChunker, sanitize_for_speech
from jarvis_audio.pipewire_duck import PipeWireDucker
from jarvis_audio.stt_engine import STTEngine, load_locked_stt
from jarvis_audio.vad_preamp import VAD_FRAME_BYTES, SileroVAD, is_wake_only_transcript
from jarvis_audio.vocab_bias import clean_transcript, is_noise_artifact
from jarvis_brain.hermes_runs_adapter import (
    CAPSULE_MAX_TOKENS,
    HermesRunsVoiceAdapter,
    _HALT_WORDS,
    build_continuity_capsule,
    is_halt_utterance,
)
from jarvis_brain.livekit_worker import load_hermes_key
from jarvis_brain.reflex_router import ReflexRouter, normalize_utterance
from jarvis_skydive.ambient_context import format_ambient_prefix, gather_ambient_context
from jarvis_skydive.human_override import PANIC_FLAG, send_hud
from jarvis_skydive.screencast_ring import notify_screencast
from jarvis_skydive.shadow_workspace import list_shadow_windows
from jarvis_skydive.undo_ledger import peek_undo, undo_last

LIVEKIT_ENV_PATH = Path("/home/md/.local/share/jarvis/livekit.env")
EVENTS_SOCK = Path("/run/user/1000/jarvis/events.sock")
WS_VOICE_HOST = os.environ.get("JARVIS_WS_HOST", "0.0.0.0")
WS_VOICE_PORT = int(os.environ.get("JARVIS_WS_PORT", "8651"))
SESSION_IDLE_RESET_SEC = 20 * 60  # Rotate voice session after 20 min idle (prevents multi-day KV bloat)
SESSION_MAX_TURNS = 16  # Hard cap turns per session so voice context stays small without slow LLM compression
VOICE_REASONING_EFFORT = os.environ.get("JARVIS_VOICE_REASONING_EFFORT", "high").strip().lower() or "high"

_CONFIRM_PHRASES = frozenset(
    {
        "confirm",
        "confirmed",
        "send it",
        "do it",
        "approve",
        "approved",
        "go ahead",
        "proceed",
        "yes send it",
        "yes do it",
        "yes confirm",
    }
)
_CANCEL_CONFIRM_PHRASES = frozenset(
    {
        "cancel",
        "cancel it",
        "abort",
        "dont send",
        "don't send",
        "no cancel",
        "nope",
        "no",
    }
)


def _classify_confirm_utterance(norm: str) -> Optional[str]:
    """Classify a voice reply to a pending amber safety_gate confirm card."""
    s = (norm or "").strip().lower()
    if not s:
        return None
    if (
        s in _CANCEL_CONFIRM_PHRASES
        or s == "cancel"
        or s.startswith(("cancel ", "abort ", "dont send", "don't send", "no cancel", "never mind", "nevermind"))
    ):
        return "cancel"
    if (
        s in _CONFIRM_PHRASES
        or s.startswith(("confirm ", "approve ", "send it", "go ahead", "yes send", "yes confirm"))
    ):
        return "confirm"
    return None


def _query_pending_confirm(events_sock: Path = EVENTS_SOCK, timeout: float = 0.08) -> str:
    """Query Sentinel events.sock for the newest pending confirm card_id ('' if none)."""
    if not events_sock.exists():
        return ""
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(timeout)
            s.connect(str(events_sock))
            s.sendall(b'{"type":"get_pending_confirm"}\n')
            buf = b""
            while b"\n" not in buf:
                chunk = s.recv(4096)
                if not chunk:
                    break
                buf += chunk
            if not buf:
                return ""
            line = buf.split(b"\n", 1)[0].decode("utf-8", errors="ignore").strip()
            data = json.loads(line)
            if data.get("type") == "pending_confirm":
                return str(data.get("card_id") or "")
    except Exception:
        return ""
    return ""


def _send_confirm_action(card_id: str, action: str, events_sock: Path = EVENTS_SOCK, timeout: float = 0.15) -> bool:
    """Emit a voice confirm/cancel callback onto Sentinel events.sock."""
    if not card_id or not events_sock.exists():
        return False
    payload = {
        "type": "action",
        "action": action,
        "card_id": card_id,
        "source": "voice",
        "ts": time.time(),
    }
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(timeout)
            s.connect(str(events_sock))
            s.sendall((json.dumps(payload) + "\n").encode("utf-8"))
        return True
    except Exception:
        return False

_DISMISS_PHRASES = frozenset(
    {
        "done",
        "thanks",
        "thank you",
        "that's all",
        "thats all",
        "all good",
        "never mind",
        "nevermind",
        "cancel",
        "stop",
        "close",
        "dismiss",
        "bye",
        "goodbye",
        "nothing",
        "no thanks",
        "halt",
        "shut up",
        "quiet",
    }
)

_CARD_DETAIL_RE = re.compile(
    r"(```|https?://|\btraceback\b)",
    re.IGNORECASE,
)


def _friendly_tool_label(raw_name: str) -> str:
    s = (raw_name or "").strip().lower()
    if not s:
        return "Working"
    if "calendar" in s or "gws" in s:
        return "Checking calendar"
    if "mail" in s or "gmail" in s:
        return "Checking mail"
    if "escalate" in s or "kanban" in s:
        return "Queuing deep task"
    if "web" in s or "search" in s or "browse" in s:
        return "Searching"
    if "perceive" in s or "see_screen" in s:
        return "Reading screen"
    if "switch_workspace" in s or "move_window" in s:
        return "Managing windows"
    if "launch_app" in s:
        return "Opening app"
    if "desktop_act" in s:
        return "Acting on screen"
    if "terminal" in s:
        return "Running command"
    if "remind" in s:
        return "Setting reminder"
    if "shadow" in s:
        return "Background app"
    if "media" in s:
        return "Media"
    return "Working"


def _friendly_reflex_label(action: str) -> str:
    if action.startswith("hypr:workspace:"):
        return f"Workspace {action.split(':')[-1]}"
    labels = {
        "media:pause": "Paused",
        "media:play": "Playing",
        "media:next": "Next track",
        "media:previous": "Previous track",
        "audio:vol_up": "Volume up",
        "audio:vol_down": "Volume down",
        "audio:mute": "Muted",
        "audio:unmute": "Unmuted",
        "hypr:fullscreen": "Fullscreen",
        "hypr:peek_jarvis": "Scratchpad",
        "hypr:banish_shadow": "Sent to shadow",
        "hypr:close_window": "Closed window",
        "hud:clear": "Cleared",
        "control:stop": "Stopped",
        "cua:yield": "Paused cursor",
        "system:undo": "Undone",
        "mode:quiet_on": "Quiet mode on",
        "mode:quiet_off": "Voice mode on",
        "desktop:type": "Typed",
        "desktop:type_send": "Typed & sent",
        "desktop:enter": "Enter",
        "desktop:key": "Key",
    }
    return labels.get(action, "Done")


def _active_window_class() -> str:
    try:
        out = subprocess.check_output(["hyprctl", "activewindow", "-j"], timeout=0.5, text=True)
        return str(json.loads(out).get("class") or "desktop")
    except Exception:
        return "desktop"


def _panic_ts() -> float:
    if not PANIC_FLAG.exists():
        return 0.0
    try:
        return float(json.loads(PANIC_FLAG.read_text(encoding="utf-8")).get("ts", 0.0))
    except Exception:
        return 0.0


def _load_env_file(path: Path) -> dict[str, str]:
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


def _prepare_stt_pcm16(pcm16: bytes, vad: SileroVAD, sample_rate: int = 16000) -> bytes:
    """Trim leading/trailing silence using Silero VAD (keeping 256ms consonant padding)
    and normalize by 95th-percentile voiced amplitude (never fooled by 1-sample clicks)."""
    if len(pcm16) < sample_rate // 4:
        return normalize_p95_pcm16(pcm16)

    _, _, probs = vad.extract_voiced_frames(pcm16, threshold=0.25)
    active = [i for i, p in enumerate(probs) if p >= 0.25]
    if active:
        start_f = max(0, active[0] - 8)
        end_f = min(len(probs), active[-1] + 9)
        trimmed = pcm16[start_f * VAD_FRAME_BYTES : end_f * VAD_FRAME_BYTES]
    else:
        trimmed = pcm16
    return normalize_p95_pcm16(trimmed, target_p95=12000.0)


_SILENT_TAG_RE = re.compile(r"\[silent\]", re.IGNORECASE)
_STRUCTURED_BLOCK_RE = re.compile(r"(?:^|\n)\s*(?:[-*•]\s+|\d+[.)]\s+|```)", re.MULTILINE)
_SENTENCE_END_RE = re.compile(r"[.!?](?:\s|$)")


def _strip_silent_tag(reply_text: str) -> str:
    s = _SILENT_TAG_RE.sub("", reply_text or "")
    return re.sub(r"\n{3,}", "\n\n", s).strip()


def _is_internal_cancel_reply(text: str) -> bool:
    low = (text or "").lower()
    return "operation interrupted:" in low or "your request was not processed" in low


def is_structured_reply(text: str) -> bool:
    """Return True when reply contains bullets, numbered lists, code blocks, or dense multi-line text."""
    s = _strip_silent_tag(text)
    if not s:
        return False
    if _STRUCTURED_BLOCK_RE.search(s):
        return True
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    return len(lines) >= 3 and len(s) >= 160


def extract_spoken_lead_in(text: str, *, max_sentences: int = 2, max_chars: int = 220) -> str:
    """Extract a crisp 1–2 sentence spoken lead-in before any bullet list / code block."""
    s = _strip_silent_tag(text)
    if not s:
        return ""
    m_block = _STRUCTURED_BLOCK_RE.search(s)
    head = s[: m_block.start()].strip() if m_block else s
    if not head:
        return "I put the details on your screen."
    # Keep at most max_sentences sentences
    ends = list(_SENTENCE_END_RE.finditer(head))
    if len(ends) >= max_sentences:
        head = head[: ends[max_sentences - 1].end()].strip()
    if len(head) > max_chars:
        cut = head[:max_chars].rsplit(" ", 1)[0].rstrip(" ,;:-")
        head = (cut + ".") if cut else head[:max_chars]
    return head


def build_smart_card_payload(
    reply_text: str,
    *,
    title: str = "Jarvis",
    quiet_mode: bool = False,
    undo_entry: Optional[dict[str, Any]] = None,
    force: bool = False,
) -> Optional[dict[str, Any]]:
    """Build a Smart Answer Card payload when reply benefits from visual display or in quiet_mode."""
    if _is_internal_cancel_reply(reply_text):
        return None
    display_text = _strip_silent_tag(reply_text)
    if not display_text:
        return None
    needs_card = (
        force
        or quiet_mode
        or bool(_CARD_DETAIL_RE.search(display_text))
        or is_structured_reply(display_text)
    )
    if not needs_card:
        return None

    actions: list[dict[str, str]] = [{"id": "copy", "label": "Copy", "value": display_text}]
    if undo_entry is not None:
        actions.append({"id": "undo", "label": "Undo", "value": str(undo_entry.get("id") or "")})

    return {
        "type": "card",
        "title": title,
        "body": display_text,
        "copy_text": display_text,
        "actions": actions,
        "auto_hide_ms": 14000 if (quiet_mode or force) else 10000,
    }


def format_rotation_handoff_note(exchanges: list[tuple[str, str]]) -> str:
    """Build a crisp <=3-line continuity note from recent (user, assistant) turns."""
    if not exchanges:
        return ""
    lines = ["[Session rotated; recent context:"]
    for user_q, reply_a in list(exchanges)[-3:]:
        u = " ".join((user_q or "").split())[:72]
        a = " ".join(_strip_silent_tag(reply_a).split())[:96]
        if a:
            lines.append(f"- User: {u} -> Jarvis: {a}")
        else:
            lines.append(f"- User: {u}")
    # Keep to at most 3 lines total by joining items onto line 2-3 if needed
    if len(lines) > 3:
        lines = [lines[0], lines[1], "; ".join(l[2:] for l in lines[2:])]
    lines[-1] = lines[-1] + "]"
    return "\n".join(lines[:3])


class LocalVoiceTurnEngine:
    """Unified full-duplex Voice & Hybrid Turn Engine in RAM (Parakeet/Moonshine + Phonon 31M + Silero VAD)."""

    def __init__(
        self,
        device_id: str = "serpent",
        vad: Optional[SileroVAD] = None,
        *,
        stt: Optional[STTEngine] = None,
        phonon: Optional[PhononTTS] = None,
        player: Optional[PersistentAudioPlayer] = None,
        api_key: Optional[str] = None,
    ) -> None:
        self.device_id = device_id
        self.api_key = api_key if api_key is not None else load_hermes_key()
        self.vad = vad or SileroVAD()
        self.stt: STTEngine = stt or load_locked_stt(num_threads=4)
        self.phonon = phonon or PhononTTS(num_threads=2, quant="q8_0")
        if phonon is None:
            self.phonon.prebake_micro_acks()

        self.player = player or PersistentAudioPlayer(sample_rate=self.phonon.sample_rate)
        self.earcons: dict[str, bytes] = build_earcons(self.phonon.sample_rate)
        self._thinking_pulse_pcm: bytes = make_thinking_pulse(self.phonon.sample_rate)
        self.ducker = PipeWireDucker(duck_factor=0.25)

        self.router = ReflexRouter(api_key=self.api_key)
        self.biometric = None

        self._session_id = f"june-voice-{int(time.time())}"
        self._last_turn_mono = time.monotonic()
        self._turn_count = 0
        self._recent_exchanges: collections.deque[tuple[str, str]] = collections.deque(maxlen=5)
        self._pending_handoff_note: str = ""
        self._capsule_injected: bool = False
        self._pending_lasso_roi: Optional[dict[str, Any]] = None
        self._pending_lasso_ts: float = 0.0
        self._last_seen_panic_ts: float = _panic_ts()

        self.adapter = HermesRunsVoiceAdapter(
            api_key=self.api_key, session_id=self._session_id
        )

        self.quiet_mode: bool = False
        self.audio_mode: str = "kef_aec"

        self._active_turn_task: Optional[asyncio.Task[Any]] = None
        self._active_turn_gen: int = 0
        self._speaking_active: bool = False
        # Kept as a non-blocking compatibility alias; full-duplex never drops speech via _busy
        self._busy = asyncio.Lock()

    @property
    def is_speaking(self) -> bool:
        return self._speaking_active or self.player.is_playing

    @property
    def is_in_tool_call(self) -> bool:
        return bool(self.adapter.in_tool_call)

    @property
    def is_turn_active(self) -> bool:
        task_running = self._active_turn_task is not None and not self._active_turn_task.done()
        return task_running or self._speaking_active or self.adapter.active_run_id is not None

    def play_earcon(self, name: str) -> None:
        """Instant non-blocking RAM earcon playback unless visual-only `quiet_mode` is active."""
        if self.quiet_mode:
            return
        pcm = self.earcons.get(name) or self.phonon.micro_acks.get(name)
        if pcm:
            self.player.enqueue(pcm)

    def emit_status_meta(self) -> dict[str, Any]:
        """Push current HUD status cockpit metadata (`quiet_mode`, `audio_mode`, shadow, undo)."""
        try:
            shadow_wins = list_shadow_windows()
        except Exception:
            shadow_wins = []
        try:
            top_undo = peek_undo()
        except Exception:
            top_undo = None

        payload: dict[str, Any] = {
            "type": "status_meta",
            "quiet_mode": self.quiet_mode,
            "audio_mode": self.audio_mode,
            "shadow_count": len(shadow_wins),
            "shadow_windows": [
                {
                    "address": str(w.get("address") or ""),
                    "class": str(w.get("class") or ""),
                    "title": str(w.get("title") or "")[:40],
                }
                for w in shadow_wins[:6]
            ],
            "can_undo": top_undo is not None,
            "undo_label": str(top_undo.get("description") or "")[:48] if top_undo else "",
        }
        send_hud(payload)
        return payload

    def toggle_quiet_mode(self, val: Optional[bool] = None) -> bool:
        """Toggle or explicitly set Visual-Only Silent Mode and refresh HUD metadata."""
        self.quiet_mode = (not self.quiet_mode) if val is None else bool(val)
        if self.quiet_mode and self.is_speaking:
            self.player.abort(fade_ms=12.0)
            self._speaking_active = False
        self.emit_status_meta()
        return self.quiet_mode

    async def execute_undo(self) -> dict[str, Any]:
        """Undo most recent reversible action, play earcon, and update HUD card/status."""
        res = await asyncio.to_thread(undo_last)
        if res.get("ok"):
            self.play_earcon("undo")
            desc = str(res.get("description") or res.get("undone_kind") or "Action undone")
            send_hud({"type": "island", "active": True, "mode": "done", "text": f"Undid: {desc[:38]}", "auto_hide_ms": 2600})
            send_hud({"type": "card", "title": "Undone", "body": desc, "auto_hide_ms": 5000})
        else:
            self.play_earcon("error")
            err = str(res.get("error") or "Nothing to undo")
            send_hud({"type": "island", "active": True, "mode": "done", "text": err[:40], "auto_hide_ms": 2400})
        self.emit_status_meta()
        return res

    async def aclose(self) -> None:
        await self._cancel_active_turn()
        self.player.close()
        await self.adapter.aclose()

    def set_pending_lasso_roi(self, roi: dict[str, Any]) -> None:
        """Bind a user-dragged Point & Lasso ROI to the next voice turn."""
        try:
            self._pending_lasso_roi = {
                "x": int(roi.get("x", 0)),
                "y": int(roi.get("y", 0)),
                "w": int(roi.get("w", 0)),
                "h": int(roi.get("h", 0)),
                "mode": str(roi.get("mode") or "region"),
            }
            self._pending_lasso_ts = time.monotonic()
        except (TypeError, ValueError):
            self._pending_lasso_roi = None
            self._pending_lasso_ts = 0.0

    def consume_pending_lasso_roi(self, ttl_s: float = 45.0) -> Optional[dict[str, Any]]:
        """Pop and return pending Lasso ROI if still fresh within `ttl_s`."""
        roi = self._pending_lasso_roi
        ts = self._pending_lasso_ts
        self._pending_lasso_roi = None
        self._pending_lasso_ts = 0.0
        if roi is None or (time.monotonic() - ts) > ttl_s:
            return None
        return roi

    def _build_turn1_capsule(self) -> str:
        """Build a <=120-token Turn-1 Continuity Capsule (reminders + cross-channel highlight)."""
        top_rem = ""
        highlight = ""
        try:
            from jarvis_life.reminders import jarvis_remind

            rem_res = jarvis_remind(action="list")
            items = rem_res.get("reminders") if isinstance(rem_res, dict) else None
            if isinstance(items, list) and items:
                first = items[0]
                if isinstance(first, dict):
                    top_rem = str(first.get("text") or "").strip()[:80]
        except Exception:
            pass
        try:
            from jarvis_brain.memory_bridge import get_top_cross_channel_highlight

            highlight = str(get_top_cross_channel_highlight(days=2) or "").strip()
        except Exception:
            pass
        try:
            return build_continuity_capsule(
                list(self._recent_exchanges)[-3:],
                top_reminder=top_rem,
                cross_channel_highlight=highlight,
                max_tokens=CAPSULE_MAX_TOKENS,
            )
        except Exception:
            return format_rotation_handoff_note(list(self._recent_exchanges))

    def _rotate_fresh_after_panic(self, panic_ts: float) -> None:
        """Start a completely clean voice session after an Esc x 2 panic abort."""
        self._last_seen_panic_ts = float(panic_ts)
        self._session_id = f"june-voice-{int(time.time())}-{uuid.uuid4().hex[:6]}"
        self.adapter.session_id = self._session_id
        self._turn_count = 0
        self._last_turn_mono = time.monotonic()
        self._recent_exchanges.clear()
        self._pending_handoff_note = ""
        self._capsule_injected = True
        self.adapter._pending_interrupt_prefix = None
        print(f"[jarvis-voice:{self.device_id}] Fresh session after panic abort -> {self._session_id}", flush=True)

    def current_session_id(self) -> str:
        """Rotate voice session after panic abort, 20 min idle, or 16 turns."""
        now = time.monotonic()
        p_ts = _panic_ts()
        if p_ts > self._last_seen_panic_ts:
            self._rotate_fresh_after_panic(p_ts)
            self._turn_count = 1
            return self._session_id
        rotated = (now - self._last_turn_mono) >= SESSION_IDLE_RESET_SEC or self._turn_count >= SESSION_MAX_TURNS
        if rotated:
            self._session_id = f"june-voice-{int(time.time())}"
            self._turn_count = 0
            self.adapter.session_id = self._session_id
            print(f"[jarvis-voice:{self.device_id}] Rotated voice session -> {self._session_id}", flush=True)
        if rotated or not self._capsule_injected:
            capsule = self._build_turn1_capsule()
            if capsule:
                self._pending_handoff_note = capsule
            self._capsule_injected = True
        self._last_turn_mono = now
        self._turn_count += 1
        return self._session_id

    async def _cancel_active_turn(self, *, clear_interrupt_prefix: bool = False) -> None:
        """Abort current playback, cancel any in-flight turn task, and stop active Hermes run."""
        prev_run_id = self.adapter.active_run_id
        self.player.abort(fade_ms=12.0)
        self._speaking_active = False
        task = self._active_turn_task
        cur = asyncio.current_task()
        if task is not None and task is not cur and not task.done():
            task.cancel()
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=0.4)
            except (asyncio.CancelledError, asyncio.TimeoutError, Exception):
                pass
        if task is not cur:
            self._active_turn_task = None
        if prev_run_id:
            try:
                await asyncio.wait_for(self.adapter.stop_active_run(prev_run_id), timeout=1.0)
            except Exception:
                pass
        if clear_interrupt_prefix:
            self.adapter._pending_interrupt_prefix = None
        self.adapter.reset_active_run_state()

    async def announce(self, text: str, *, title: str = "June") -> None:
        """Speak/display a short async alert (respecting quiet_mode and auto-ducking PipeWire)."""
        clean = sanitize_for_speech(text)
        if not clean:
            return
        if self.quiet_mode:
            send_hud(
                {
                    "type": "card",
                    "title": title,
                    "body": text.strip() or clean,
                    "copy_text": text.strip() or clean,
                    "actions": [{"id": "copy", "label": "Copy", "value": text.strip() or clean}],
                    "auto_hide_ms": 12000,
                }
            )
            send_hud({"type": "island", "active": True, "mode": "done", "text": f"{title} done", "auto_hide_ms": 2400})
            return

        panic_before = _panic_ts()
        send_hud({"type": "island", "active": True, "mode": "speaking", "text": f"{title}: {clean[:54]}"})
        self._speaking_active = True
        try:
            async with self.ducker:
                pcm24 = await asyncio.to_thread(self.phonon.synth_pcm16, clean)
                await self.player.play_and_wait(
                    pcm24,
                    abort_check=lambda: _panic_ts() > panic_before,
                )
        finally:
            self._speaking_active = False
            send_hud({"type": "island", "active": True, "mode": "done", "text": f"{title} done", "auto_hide_ms": 2200})

    async def play_pcm24(self, pcm24: bytes, *, panic_before: float) -> bool:
        """Play 24 kHz mono s16le PCM via warm PersistentAudioPlayer; aborts on Esc x 2."""
        if not pcm24:
            return True
        self._speaking_active = True
        try:
            return await self.player.play_and_wait(
                pcm24,
                abort_check=lambda: _panic_ts() > panic_before,
            )
        finally:
            self._speaking_active = False

    async def handle_barge_in_utterance(
        self,
        pcm16: bytes,
        *,
        voiced_ms: float = 0.0,
        source_device: Optional[str] = None,
    ) -> str:
        """Full-duplex barge-in handler: <12ms audio abort, STT, /steer mid-tool or /stop + restart."""
        if self._speaking_active or self.player.is_playing:
            self.player.abort(fade_ms=12.0)
            self._speaking_active = False

        stt_pcm = await asyncio.to_thread(_prepare_stt_pcm16, pcm16, self.vad, 16000)
        stt_res = await asyncio.to_thread(self.stt.transcribe_pcm16, stt_pcm, 16000)
        raw_text = (stt_res.text or "").strip()
        cleaned = clean_transcript(raw_text)
        if is_noise_artifact(cleaned, voiced_ms):
            return "ignored"

        dev_name = source_device or self.device_id
        print(
            f"[jarvis-voice:{dev_name}] barge-in stt={cleaned!r} conf={stt_res.confidence:.2f} "
            f"in_tool={self.adapter.in_tool_call}",
            flush=True,
        )

        barge = await self.adapter.handle_barge_in(
            cleaned,
            cancel_audio_cb=lambda: self.player.abort(12.0),
        )
        if barge.action == "steered":
            self.play_earcon("steer")
            send_hud(
                {
                    "type": "island",
                    "active": True,
                    "mode": "tool",
                    "text": f"Steered: {cleaned[:38]}",
                }
            )
            return "steered"

        # If speech tail finished streaming on Hermes just before user spoke, preserve spoken_prefix manually
        if barge.action == "noop" and self.adapter.spoken_prefix:
            self.adapter._pending_interrupt_prefix = self.adapter.spoken_prefix

        await self._cancel_active_turn()

        norm = normalize_utterance(cleaned)
        if is_halt_utterance(cleaned) or is_halt_utterance(norm) or norm in _HALT_WORDS or norm in _DISMISS_PHRASES:
            self.play_earcon("dismiss")
            send_hud({"type": "island", "active": False, "mode": "idle", "text": "", "followup_ms": 0})
            return "stopped"

        await self._process_text_turn(
            cleaned,
            stt_conf=stt_res.confidence,
            source_device=dev_name,
            already_cleaned=True,
            voiced_ms=voiced_ms,
        )
        return "restarted"

    async def handle_text_turn(self, text: str, *, source_device: str = "hud") -> bool:
        """Hybrid inline text command entry point sharing 100% of voice's Reflex + Hermes + Card pipeline."""
        raw = (text or "").strip()
        if not raw:
            return False
        if self.is_turn_active:
            await self._cancel_active_turn(clear_interrupt_prefix=True)
        return await self._process_text_turn(
            raw,
            stt_conf=1.0,
            source_device=source_device,
            already_cleaned=False,
            voiced_ms=1000.0,
        )

    async def handle_utterance(
        self,
        pcm16: bytes,
        *,
        forced_push_to_wake: bool = False,
        source_device: Optional[str] = None,
        audio_sink_cb: Optional[Callable[[bytes], Any]] = None,
        event_sink_cb: Optional[Callable[[dict], Any]] = None,
        pre_transcript: Optional[str] = None,
        pre_conf: float = 0.92,
        voiced_ms: float = 0.0,
        in_followup: bool = False,
    ) -> bool:
        """Run single-pass STT -> noise filter -> Tier-0 Reflex / Mini-June Hermes -> TTS + Smart Card.

        Returns True when the edge daemon should open/extend the 15s follow-up listening window.
        """
        dev_name = source_device or self.device_id
        if self.is_turn_active:
            await self._cancel_active_turn(clear_interrupt_prefix=True)

        if pre_transcript is not None:
            raw_text = pre_transcript.strip()
            stt_conf = pre_conf
            stt_ms = 0.0
        else:
            stt_pcm = await asyncio.to_thread(_prepare_stt_pcm16, pcm16, self.vad, 16000)
            send_hud({"type": "island", "active": True, "mode": "thinking", "text": "Listening..."})
            stt_res = await asyncio.to_thread(self.stt.transcribe_pcm16, stt_pcm, 16000)
            raw_text = (stt_res.text or "").strip()
            stt_conf = stt_res.confidence
            stt_ms = stt_res.latency_ms

        print(
            f"[jarvis-voice:{dev_name}] conf={stt_conf:.2f} "
            f"forced={forced_push_to_wake} stt={raw_text!r} ({stt_ms:.0f}ms)",
            flush=True,
        )

        return await self._process_text_turn(
            raw_text,
            stt_conf=stt_conf,
            source_device=dev_name,
            forced_push_to_wake=forced_push_to_wake,
            in_followup=in_followup,
            audio_sink_cb=audio_sink_cb,
            event_sink_cb=event_sink_cb,
            already_cleaned=False,
            voiced_ms=voiced_ms,
        )

    async def _process_text_turn(
        self,
        raw_text: str,
        *,
        stt_conf: float,
        source_device: str,
        forced_push_to_wake: bool = False,
        in_followup: bool = False,
        audio_sink_cb: Optional[Callable[[bytes], Any]] = None,
        event_sink_cb: Optional[Callable[[dict], Any]] = None,
        already_cleaned: bool = False,
        voiced_ms: float = 0.0,
    ) -> bool:
        cleaned = raw_text.strip() if already_cleaned else clean_transcript(raw_text)

        async def _emit_event(payload: dict) -> None:
            if event_sink_cb is not None:
                try:
                    await event_sink_cb(payload)
                except Exception:
                    pass

        if not cleaned or is_noise_artifact(cleaned, voiced_ms):
            if in_followup:
                return True
            send_hud({"type": "island", "active": False, "mode": "idle", "text": ""})
            await _emit_event({"phase": "done"})
            return False

        await _emit_event({"phase": "thinking", "transcript": cleaned})

        norm = normalize_utterance(cleaned)

        # Wake-only ("Hey Jarvis") with no command yet -> keep follow-up window open!
        if not norm or is_wake_only_transcript(cleaned):
            if audio_sink_cb is not None:
                await audio_sink_cb(self.earcons.get("tick", self.phonon.micro_acks["tick"]))
            else:
                self.play_earcon("tick")
            return True

        # Voice confirmation for pending amber safety_gate cards ("Send it" / "Cancel" / "Cancel them")
        confirm_act = _classify_confirm_utterance(norm)
        if confirm_act is not None:
            pending_cid = await asyncio.to_thread(_query_pending_confirm)
            if pending_cid:
                await asyncio.to_thread(_send_confirm_action, pending_cid, confirm_act)
                self.play_earcon("tick" if confirm_act == "confirm" else "dismiss")
                send_hud(
                    {
                        "type": "island",
                        "active": True,
                        "mode": "done",
                        "text": "Confirmed" if confirm_act == "confirm" else "Cancelled",
                        "auto_hide_ms": 2000,
                    }
                )
                return False

        # Dismissal phrases ("done", "thanks", "cancel", "stop", "Stop, stop.") -> close quietly
        if norm in _DISMISS_PHRASES or (is_halt_utterance(norm) and norm not in ("no", "nope", "nah")):
            self.play_earcon("dismiss")
            send_hud({"type": "island", "active": False, "mode": "idle", "text": "", "followup_ms": 0})
            await _emit_event({"phase": "done"})
            return False

        # Tier-0 Deterministic Reflex Router (<15ms)
        rx_exec = self.router.try_match_and_execute(
            cleaned, biometric_sim=1.0, stt_conf=stt_conf, dry_run=False
        )
        if rx_exec.matched:
            if rx_exec.action == "mode:quiet_on":
                self.toggle_quiet_mode(True)
            elif rx_exec.action == "mode:quiet_off":
                self.toggle_quiet_mode(False)
            elif rx_exec.action in ("system:undo", "hypr:banish_shadow") or rx_exec.action.startswith("hypr:workspace:"):
                self.emit_status_meta()

            label = _friendly_reflex_label(rx_exec.action)
            send_hud({"type": "island", "active": True, "mode": "done", "text": label, "auto_hide_ms": 2200})
            await _emit_event({
                "phase": "speaking",
                "tool": f"serpent → {rx_exec.action}",
                "reply": rx_exec.note or label,
            })

            ack_pcm = self.earcons.get(rx_exec.ack_key) or self.phonon.micro_acks.get(rx_exec.ack_key) or self.earcons["tick"]
            if audio_sink_cb is not None:
                await audio_sink_cb(ack_pcm)
            else:
                self.play_earcon(rx_exec.ack_key)

            await _emit_event({
                "phase": "done",
                "tool": f"serpent → {rx_exec.action}",
                "reply": rx_exec.note or label,
            })

            if rx_exec.note:
                sid = self.current_session_id()
                asyncio.create_task(self.router.log_reflex_to_hermes(sid, rx_exec.note))
            return rx_exec.action != "control:stop"

        # Mini-June Hermes `/p/jarvis/v1/runs` + Ambient Context + Phonon TTS + Smart Card
        self._active_turn_gen += 1
        my_gen = self._active_turn_gen
        self._active_turn_task = asyncio.current_task()
        panic_before = _panic_ts()
        notify_screencast({"cmd": "wake", "fps": 2, "ttl_s": 25})

        send_hud({"type": "caption", "text": cleaned, "final": True})
        send_hud({"type": "island", "active": True, "mode": "thinking", "user_text": cleaned, "text": ""})

        local_audio_enqueued = False
        sent_speaking_event = False
        is_remote_device = source_device not in (self.device_id, "hud", "desktop")

        async def _emit_audio(
            pcm24: bytes,
            *,
            text_len: int = 0,
            on_progress: Optional[Callable[[int], None]] = None,
            pipeline: bool = True,
        ) -> bool:
            nonlocal local_audio_enqueued, sent_speaking_event
            if not pcm24:
                if on_progress is not None and text_len > 0:
                    on_progress(text_len)
                return True
            if self.quiet_mode:
                if on_progress is not None and text_len > 0:
                    on_progress(text_len)
                return True
            if audio_sink_cb is not None:
                if not sent_speaking_event:
                    sent_speaking_event = True
                    await _emit_event({"phase": "speaking"})
                await audio_sink_cb(pcm24)
                if on_progress is not None and text_len > 0:
                    on_progress(text_len)
                return True
            if _panic_ts() > panic_before:
                return False
            self._speaking_active = True
            if pipeline:
                self.player.enqueue(pcm24, text_len=text_len, on_progress=on_progress)
                local_audio_enqueued = True
                return True
            try:
                return await self.player.play_and_wait(
                    pcm24,
                    text_len=text_len,
                    on_progress=on_progress,
                    abort_check=lambda: _panic_ts() > panic_before,
                )
            finally:
                if self._active_turn_gen == my_gen:
                    self._speaking_active = False

        spoke_anything = False
        phrase_q: asyncio.Queue[Optional[str]] = asyncio.Queue()
        audio_q: asyncio.Queue[Optional[tuple[bytes, int, Optional[Callable[[int], None]]]]] = asyncio.Queue()
        audio_aborted = False
        tool_pulse_task: Optional[asyncio.Task[Any]] = None
        tool_pulse_fired = False

        def _cancel_tool_pulse() -> None:
            nonlocal tool_pulse_task
            if tool_pulse_task is not None and not tool_pulse_task.done():
                tool_pulse_task.cancel()
            tool_pulse_task = None

        async def _delayed_tool_pulse() -> None:
            nonlocal tool_pulse_fired
            try:
                await asyncio.sleep(2.5)
                if tool_pulse_fired or spoke_anything or self.quiet_mode or _panic_ts() > panic_before:
                    return
                tool_pulse_fired = True
                if audio_sink_cb is not None:
                    await audio_sink_cb(self._thinking_pulse_pcm)
                else:
                    self.player.enqueue(self._thinking_pulse_pcm)
            except asyncio.CancelledError:
                pass

        async def _tts_worker() -> None:
            """Synthesize queued clauses off the event loop using streaming PCM where available."""
            loop = asyncio.get_running_loop()
            use_stream = callable(getattr(self.phonon, "stream_pcm16", None))
            try:
                while True:
                    clean = await phrase_q.get()
                    if clean is None:
                        break
                    if audio_aborted or _panic_ts() > panic_before:
                        continue
                    if self.quiet_mode:
                        self.adapter.mark_spoken_chars(len(clean))
                        continue

                    if use_stream:
                        # Stream sub-clause PCM chunks immediately onto audio_q so TTFA is minimal
                        # and the next clause begins synthesizing before playback drains.
                        def _pump_stream(text_item: str) -> int:
                            chunk_count = 0
                            for pcm_frame in self.phonon.stream_pcm16(text_item):
                                if audio_aborted or _panic_ts() > panic_before:
                                    break
                                if pcm_frame:
                                    chunk_count += 1
                                    loop.call_soon_threadsafe(audio_q.put_nowait, (pcm_frame, 0, None))
                            return chunk_count

                        emitted = await asyncio.to_thread(_pump_stream, clean)
                        if emitted > 0:
                            await audio_q.put((b"", len(clean), self.adapter.mark_spoken_chars))
                    else:
                        pcm24 = await asyncio.to_thread(self.phonon.synth_pcm16, clean)
                        await audio_q.put((pcm24, len(clean), self.adapter.mark_spoken_chars))
            finally:
                await audio_q.put(None)

        async def _audio_worker() -> None:
            """Drain synthesized PCM frames to local player or remote WebSocket/LiveKit sink."""
            nonlocal audio_aborted
            while True:
                item = await audio_q.get()
                if item is None:
                    break
                if audio_aborted or _panic_ts() > panic_before:
                    continue
                pcm24, tlen, prog_cb = item
                ok = await _emit_audio(pcm24, text_len=tlen, on_progress=prog_cb)
                if not ok:
                    audio_aborted = True

        tts_task = asyncio.create_task(_tts_worker())
        audio_task = asyncio.create_task(_audio_worker())
        try:
            self.current_session_id()
            handoff_note = self._pending_handoff_note
            self._pending_handoff_note = ""

            if is_remote_device:
                # Skip desktop hyprctl/wl-paste subprocesses for phone/remote turns (~150ms saved)
                ambient_prefix = f"[dev={source_device}|sim=1.00|conf={stt_conf:.2f}]"
                active_win = "remote"
            else:
                ctx = await gather_ambient_context(cleaned, include_cursor_element=True)
                ambient_prefix = format_ambient_prefix(ctx, device_id=source_device, sim=1.0, conf=stt_conf)
                active_win = str((ctx.get("active_window") or {}).get("class") or "") or _active_window_class()
                lasso = self.consume_pending_lasso_roi()
                if lasso is not None:
                    lx, ly, lw, lh = int(lasso["x"]), int(lasso["y"]), int(lasso["w"]), int(lasso["h"])
                    ambient_prefix += (
                        f" [LASSO_ROI x={lx} y={ly} w={lw} h={lh} — user boxed this exact region; "
                        f"pass scope='lasso', roi=[{lx},{ly},{lw},{lh}] to jarvis_see_screen or jarvis_watch_screen]"
                    )

            reasoning_on = VOICE_REASONING_EFFORT not in ("off", "none", "false", "0")
            run_id = await self.adapter.start_run(
                cleaned,
                device_id=source_device,
                active_window=active_win,
                sim=1.0,
                conf=stt_conf,
                reasoning_enabled=reasoning_on,
                reasoning_effort=VOICE_REASONING_EFFORT if reasoning_on else None,
                ambient_prefix=ambient_prefix,
                handoff_note=handoff_note,
            )

            chunker = ProsodicChunker()
            full_reply: list[str] = []
            prefix_buf = ""
            prefix_checked = False
            silent_reply = False
            speech_capped = False
            spoken_sentences = 0
            spoken_chars_queued = 0
            last_hud_reply_ts = 0.0

            async def _speak_text(text: str) -> bool:
                nonlocal spoke_anything, spoken_sentences, spoken_chars_queued
                if not text or audio_aborted:
                    return not audio_aborted
                for phrase in chunker.push(text):
                    clean = sanitize_for_speech(phrase)
                    if not clean:
                        continue
                    _cancel_tool_pulse()
                    spoken_sentences += len(_SENTENCE_END_RE.findall(clean))
                    spoken_chars_queued += len(clean)
                    if not self.quiet_mode and not spoke_anything:
                        spoke_anything = True
                        send_hud(
                            {
                                "type": "island",
                                "active": True,
                                "mode": "speaking",
                                "user_text": cleaned,
                                "text": _strip_silent_tag("".join(full_reply)) or clean,
                            }
                        )
                    await phrase_q.put(clean)
                return not audio_aborted

            def _clip_for_structured_offload(delta_text: str, acc_text: str) -> str:
                """Stop speaking before bullets/code blocks or after 2 sentences of dense multi-line output."""
                nonlocal speech_capped
                if speech_capped:
                    return ""
                m_block = _STRUCTURED_BLOCK_RE.search(acc_text)
                if m_block is not None:
                    prev_len = len(acc_text) - len(delta_text)
                    keep_n = max(0, m_block.start() - prev_len)
                    speech_capped = True
                    return delta_text[:keep_n]
                if spoken_sentences >= 2 and ("\n" in delta_text or spoken_chars_queued >= 220):
                    speech_capped = True
                    return ""
                return delta_text

            async for ev in self.adapter.stream_events(run_id):
                p_now = _panic_ts()
                if p_now > panic_before:
                    audio_aborted = True
                    _cancel_tool_pulse()
                    await self.adapter.stop_active_run(run_id)
                    self.adapter.reset_active_run_state()
                    self._rotate_fresh_after_panic(p_now)
                    return False

                if ev.event_type in ("tool.started", "tool.start", "tool.call", "tool.calling"):
                    tname = str((ev.raw or {}).get("tool") or (ev.raw or {}).get("name") or "")
                    label = _friendly_tool_label(tname)
                    send_hud({"type": "island", "active": True, "mode": "tool", "user_text": cleaned, "tool_name": label, "text": label})
                    await _emit_event({"phase": "tool", "tool": label})
                    if not spoke_anything and not tool_pulse_fired and tool_pulse_task is None:
                        tool_pulse_task = asyncio.create_task(_delayed_tool_pulse())
                    continue

                if ev.event_type in ("tool.completed", "tool.complete", "tool.result", "tool.error", "tool.failed"):
                    _cancel_tool_pulse()
                    if not spoke_anything:
                        send_hud({"type": "island", "active": True, "mode": "thinking", "user_text": cleaned, "tool_name": "", "text": ""})
                        await _emit_event({"phase": "thinking"})
                    continue

                if ev.event_type == "message.delta" and ev.text:
                    full_reply.append(ev.text)
                    if silent_reply or speech_capped:
                        continue
                    acc_now = "".join(full_reply)
                    now_m = time.monotonic()
                    if spoke_anything and (now_m - last_hud_reply_ts) >= 0.08:
                        last_hud_reply_ts = now_m
                        send_hud(
                            {
                                "type": "island",
                                "active": True,
                                "mode": "speaking",
                                "user_text": cleaned,
                                "text": _strip_silent_tag(acc_now),
                            }
                        )
                    if not prefix_checked:
                        prefix_buf += ev.text
                        stripped = prefix_buf.lstrip()
                        low_strip = stripped.lower()
                        if (
                            (len(stripped) < 8 and "[silent]".startswith(low_strip))
                            or (len(stripped) < 23 and "operation interrupted:".startswith(low_strip))
                            or (len(stripped) < 31 and "your request was not processed".startswith(low_strip))
                        ):
                            continue
                        prefix_checked = True
                        if _is_internal_cancel_reply(stripped):
                            silent_reply = True
                            continue
                        if low_strip.startswith("[silent]"):
                            rest = _strip_silent_tag(stripped)
                            if not rest:
                                silent_reply = True
                                continue
                            speak_piece = _clip_for_structured_offload(rest, rest)
                            if speak_piece and not await _speak_text(speak_piece):
                                break
                        else:
                            speak_piece = _clip_for_structured_offload(prefix_buf, acc_now)
                            if speak_piece and not await _speak_text(speak_piece):
                                break
                    else:
                        speak_piece = _clip_for_structured_offload(ev.text, acc_now)
                        if speak_piece and not await _speak_text(speak_piece):
                            break

            _cancel_tool_pulse()
            if not prefix_checked and prefix_buf:
                stripped = prefix_buf.strip()
                if _is_internal_cancel_reply(stripped):
                    silent_reply = True
                elif stripped.lower().startswith("[silent]"):
                    rest = _strip_silent_tag(stripped)
                    if rest:
                        speak_piece = _clip_for_structured_offload(rest, rest)
                        if speak_piece:
                            await _speak_text(speak_piece)
                    else:
                        silent_reply = True
                elif stripped:
                    speak_piece = _clip_for_structured_offload(prefix_buf, prefix_buf)
                    if speak_piece:
                        await _speak_text(speak_piece)

            raw_reply_text = "".join(full_reply).strip()
            suppressed_cancel = _is_internal_cancel_reply(raw_reply_text)
            reply_text = "" if suppressed_cancel else _strip_silent_tag(raw_reply_text)
            structured_offload = speech_capped or is_structured_reply(reply_text)

            if not silent_reply and not suppressed_cancel and _panic_ts() <= panic_before:
                rem = chunker.flush()
                if rem:
                    clean = sanitize_for_speech(rem)
                    if clean:
                        if not self.quiet_mode and not spoke_anything:
                            spoke_anything = True
                            send_hud(
                                {
                                    "type": "island",
                                    "active": True,
                                    "mode": "speaking",
                                    "user_text": cleaned,
                                    "text": reply_text or clean,
                                }
                            )
                        await phrase_q.put(clean)
                elif structured_offload and not spoke_anything and reply_text and not self.quiet_mode:
                    lead = extract_spoken_lead_in(reply_text)
                    clean_lead = sanitize_for_speech(lead)
                    if clean_lead:
                        spoke_anything = True
                        send_hud(
                            {
                                "type": "island",
                                "active": True,
                                "mode": "speaking",
                                "user_text": cleaned,
                                "text": reply_text,
                            }
                        )
                        await phrase_q.put(clean_lead)

            # Signal TTS worker to finish and wait for decoupled synthesis + remote sink drain
            await phrase_q.put(None)
            await asyncio.gather(tts_task, audio_task, return_exceptions=True)

            print(
                f"[jarvis-voice:{source_device}] reply={reply_text!r} silent={silent_reply} "
                f"suppressed={suppressed_cancel} card_offload={structured_offload}",
                flush=True,
            )

            if suppressed_cancel:
                return False

            if reply_text:
                self._recent_exchanges.append((cleaned, reply_text))

            try:
                top_undo = peek_undo()
            except Exception:
                top_undo = None
            card = build_smart_card_payload(
                reply_text,
                title="June",
                quiet_mode=self.quiet_mode,
                undo_entry=top_undo,
                force=structured_offload,
            )
            if card is not None:
                send_hud(card)
            elif reply_text and not is_remote_device:
                # Unified Siri panel displays the reply smoothly with inline Copy/Undo — no detached card
                inline_actions: list[dict[str, str]] = [{"id": "copy", "label": "Copy", "value": reply_text}]
                if top_undo is not None:
                    inline_actions.append({"id": "undo", "label": "Undo", "value": str(top_undo.get("id") or "")})
                send_hud(
                    {
                        "type": "island",
                        "active": True,
                        "mode": "speaking" if local_audio_enqueued else "done",
                        "user_text": cleaned,
                        "text": reply_text,
                        "actions": inline_actions,
                        "auto_hide_ms": 0 if local_audio_enqueued else 9000,
                    }
                )

            self.emit_status_meta()

            if local_audio_enqueued:
                try:
                    await self.player.wait_idle(abort_check=lambda: _panic_ts() > panic_before)
                finally:
                    if self._active_turn_gen == my_gen:
                        self._speaking_active = False

            if self.quiet_mode:
                send_hud({"type": "island", "active": True, "mode": "done", "user_text": cleaned, "text": reply_text or "Done", "auto_hide_ms": 9000})
            elif not spoke_anything and _panic_ts() <= panic_before:
                if audio_sink_cb is not None:
                    await audio_sink_cb(self.earcons.get("tick", self.phonon.micro_acks["tick"]))
                else:
                    self.play_earcon("tick")
                send_hud({"type": "island", "active": True, "mode": "done", "user_text": cleaned, "text": reply_text or "Done", "auto_hide_ms": 4000})
            elif reply_text and not is_remote_device and _panic_ts() <= panic_before:
                send_hud({"type": "island", "active": True, "mode": "done", "user_text": cleaned, "text": reply_text, "auto_hide_ms": 9000})

            if audio_sink_cb is not None:
                await _emit_event({"phase": "done", "reply": reply_text})

            return _panic_ts() <= panic_before
        except asyncio.CancelledError:
            audio_aborted = True
            _cancel_tool_pulse()
            self.adapter.reset_active_run_state()
            raise
        except Exception as exc:
            audio_aborted = True
            _cancel_tool_pulse()
            print(f"[jarvis-voice:{source_device}] Hermes turn error: {exc}", flush=True)
            self.play_earcon("error")
            send_hud({"type": "island", "active": True, "mode": "halted", "text": "Error", "auto_hide_ms": 2500})
            await _emit_event({"phase": "done", "reply": ""})
            return False
        finally:
            _cancel_tool_pulse()
            for t in (tts_task, audio_task):
                if not t.done():
                    t.cancel()
            if self._active_turn_gen == my_gen:
                self._speaking_active = False
                if self._active_turn_task is asyncio.current_task():
                    self._active_turn_task = None

    async def run_livekit_bridge(self, room_name: str = "jarvis-main") -> None:
        """Embedded LiveKit room subscriber (ws://127.0.0.1:7880) for remote laptop/Android turns."""
        env = _load_env_file(LIVEKIT_ENV_PATH)
        lk_url = env.get("LIVEKIT_URL", os.environ.get("LIVEKIT_URL", "ws://127.0.0.1:7880"))
        lk_key = env.get("LIVEKIT_API_KEY", os.environ.get("LIVEKIT_API_KEY", ""))
        lk_secret = env.get("LIVEKIT_API_SECRET", os.environ.get("LIVEKIT_API_SECRET", ""))
        if not lk_key or not lk_secret:
            print("[jarvis-lk-bridge] LIVEKIT_API_KEY/SECRET not set; skipping remote room bridge.", flush=True)
            return

        from livekit import api as lk_api
        from livekit import rtc

        while True:
            room = rtc.Room()
            audio_src = rtc.AudioSource(self.phonon.sample_rate, 1)
            local_track = rtc.LocalAudioTrack.create_audio_track("jarvis-tts", audio_src)
            disconnected = asyncio.Event()
            turn_lock = asyncio.Lock()
            tts_lock = asyncio.Lock()
            active_consumers: dict[str, asyncio.Task] = {}

            async def _publish_event(payload: dict) -> None:
                if disconnected.is_set():
                    return
                try:
                    data = json.dumps(payload).encode("utf-8")
                    await room.local_participant.publish_data(data, reliable=True)
                except Exception:
                    pass

            async def _publish_pcm24(pcm24: bytes) -> None:
                if disconnected.is_set() or not pcm24:
                    return
                frame_samples = 480
                frame_bytes = frame_samples * 2
                async with tts_lock:
                    for off in range(0, len(pcm24), frame_bytes):
                        if disconnected.is_set():
                            return
                        seg = pcm24[off : off + frame_bytes]
                        if len(seg) < frame_bytes:
                            seg = seg + b"\x00" * (frame_bytes - len(seg))
                        frame = rtc.AudioFrame(
                            data=seg,
                            sample_rate=self.phonon.sample_rate,
                            num_channels=1,
                            samples_per_channel=frame_samples,
                        )
                        try:
                            await audio_src.capture_frame(frame)
                        except Exception as exc:
                            print(f"[jarvis-lk-bridge] audio capture stopped: {exc}", flush=True)
                            return

            async def _run_remote_turn(
                utterance: bytes,
                participant_id: str,
                v_ms: float,
                fast_stt: Any,
            ) -> None:
                async with turn_lock:
                    try:
                        final_res = await asyncio.to_thread(fast_stt.transcribe_pcm16, utterance, 16000)
                        raw_final = (final_res.text or "").strip()
                        cleaned_final = clean_transcript(raw_final)
                        if cleaned_final:
                            await _publish_event({"phase": "thinking", "transcript": cleaned_final})
                        await self.handle_utterance(
                            utterance,
                            forced_push_to_wake=False,
                            source_device=participant_id,
                            audio_sink_cb=_publish_pcm24,
                            event_sink_cb=_publish_event,
                            pre_transcript=raw_final,
                            pre_conf=final_res.confidence,
                            voiced_ms=v_ms,
                        )
                    except Exception as exc:
                        print(f"[jarvis-lk-bridge] remote turn error ({participant_id}): {exc}", flush=True)
                        await _publish_event({"phase": "done"})

            async def _consume_remote_audio(track: rtc.Track, participant_id: str) -> None:
                fast_stt = self.stt._get_fallback() if hasattr(self.stt, "_get_fallback") else self.stt
                stream = rtc.AudioStream(track, sample_rate=16000, num_channels=1)
                remote_vad = SileroVAD()
                buf = bytearray()
                speech_chunks: list[bytes] = []
                in_speech = False
                silence_frames = 0
                voiced_frames = 0
                frames_since_partial = 0
                partial_running = False
                last_partial = ""

                async def _emit_partial(snap: bytes) -> None:
                    nonlocal partial_running, last_partial
                    partial_running = True
                    try:
                        res = await asyncio.to_thread(fast_stt.transcribe_pcm16, snap, 16000)
                        partial = clean_transcript((res.text or "").strip())
                        if partial and partial != last_partial and not turn_lock.locked() and not disconnected.is_set():
                            last_partial = partial
                            await _publish_event({"phase": "listening", "transcript": partial})
                    except Exception:
                        pass
                    finally:
                        partial_running = False

                try:
                    async for ev in stream:
                        if disconnected.is_set():
                            break
                        if turn_lock.locked():
                            # Ignore echo/duplicates while June is transcribing/thinking/speaking
                            buf.clear()
                            speech_chunks.clear()
                            in_speech = False
                            silence_frames = 0
                            voiced_frames = 0
                            frames_since_partial = 0
                            last_partial = ""
                            continue
                        buf.extend(bytes(ev.frame.data))
                        while len(buf) >= VAD_FRAME_BYTES:
                            chunk = bytes(buf[:VAD_FRAME_BYTES])
                            del buf[:VAD_FRAME_BYTES]
                            prob = remote_vad.prob_frame(chunk)
                            if prob >= 0.45:
                                in_speech = True
                                silence_frames = 0
                                voiced_frames += 1
                                frames_since_partial += 1
                                speech_chunks.append(chunk)
                                if (
                                    voiced_frames >= 6
                                    and frames_since_partial >= 10
                                    and not partial_running
                                    and not turn_lock.locked()
                                ):
                                    frames_since_partial = 0
                                    snap = b"".join(speech_chunks)
                                    asyncio.create_task(_emit_partial(snap))
                            elif in_speech:
                                speech_chunks.append(chunk)
                                silence_frames += 1
                                if silence_frames >= 16:  # ~512 ms trailing silence
                                    utterance = b"".join(speech_chunks)
                                    v_ms = voiced_frames * 32.0
                                    speech_chunks.clear()
                                    in_speech = False
                                    silence_frames = 0
                                    voiced_frames = 0
                                    frames_since_partial = 0
                                    last_partial = ""
                                    if len(utterance) >= 16000 and not turn_lock.locked():  # >= 0.5 s
                                        asyncio.create_task(_run_remote_turn(utterance, participant_id, v_ms, fast_stt))
                except asyncio.CancelledError:
                    pass
                except Exception as exc:
                    print(f"[jarvis-lk-bridge] remote track ended ({participant_id}): {exc}", flush=True)
                finally:
                    if active_consumers.get(participant_id) is asyncio.current_task():
                        active_consumers.pop(participant_id, None)

            @room.on("track_subscribed")
            def _on_track_subscribed(track, publication, participant):
                if track.kind == rtc.TrackKind.KIND_AUDIO:
                    pid = participant.identity or "remote"
                    prev = active_consumers.pop(pid, None)
                    if prev is not None and not prev.done():
                        prev.cancel()
                    active_consumers[pid] = asyncio.create_task(_consume_remote_audio(track, pid))

            @room.on("participant_disconnected")
            def _on_participant_disconnected(participant):
                pid = participant.identity or "remote"
                prev = active_consumers.pop(pid, None)
                if prev is not None and not prev.done():
                    prev.cancel()

            @room.on("disconnected")
            def _on_disconnected(*_args):
                for task in list(active_consumers.values()):
                    if not task.done():
                        task.cancel()
                active_consumers.clear()
                disconnected.set()

            try:
                token = (
                    lk_api.AccessToken(lk_key, lk_secret)
                    .with_identity("jarvis-brain-unified")
                    .with_name("Jarvis Unified Brain")
                    .with_ttl(datetime.timedelta(hours=12))
                    .with_grants(
                        lk_api.VideoGrants(
                            room_join=True,
                            room=room_name,
                            can_publish=True,
                            can_subscribe=True,
                        )
                    )
                    .to_jwt()
                )
                await room.connect(lk_url, token, options=rtc.RoomOptions(auto_subscribe=True))
                await room.local_participant.publish_track(local_track)
                print(f"[jarvis-lk-bridge] Connected unified brain to {lk_url} room={room_name}", flush=True)
                await disconnected.wait()
            except asyncio.CancelledError:
                try:
                    await room.disconnect()
                except Exception:
                    pass
                return
            except Exception as exc:
                print(f"[jarvis-lk-bridge] Reconnecting in 15s ({exc})", flush=True)
            await asyncio.sleep(15.0)

    def create_ws_voice_app(self) -> Any:
        """Build the aiohttp app serving persistent low-latency `/ws/voice` over Tailscale."""
        from aiohttp import WSMsgType, web

        app = web.Application()

        async def _health(_req: web.Request) -> web.Response:
            return web.json_response(
                {
                    "ok": True,
                    "service": "jarvis-ws-voice",
                    "device_id": self.device_id,
                    "sample_rate_in": 16000,
                    "sample_rate_out": self.phonon.sample_rate,
                }
            )

        async def _ws_voice(request: web.Request) -> web.WebSocketResponse:
            ws = web.WebSocketResponse(heartbeat=20.0, max_msg_size=4 * 1024 * 1024)
            await ws.prepare(request)

            fast_stt = self.stt._get_fallback() if hasattr(self.stt, "_get_fallback") else self.stt
            remote_vad = SileroVAD()
            turn_lock = asyncio.Lock()
            send_lock = asyncio.Lock()
            device_id = request.query.get("device_id", "remote-ws")
            turn_active = False
            active_turn_task: Optional[asyncio.Task[Any]] = None

            buf = bytearray()
            speech_chunks: list[bytes] = []
            in_speech = False
            silence_frames = 0
            voiced_frames = 0
            frames_since_partial = 0
            partial_running = False
            last_partial = ""

            def _reset_capture() -> None:
                nonlocal in_speech, silence_frames, voiced_frames, frames_since_partial, last_partial
                buf.clear()
                speech_chunks.clear()
                in_speech = False
                silence_frames = 0
                voiced_frames = 0
                frames_since_partial = 0
                last_partial = ""

            async def _send_json(payload: dict[str, Any]) -> None:
                if ws.closed:
                    return
                async with send_lock:
                    if not ws.closed:
                        try:
                            await ws.send_str(json.dumps(payload))
                        except Exception:
                            pass

            async def _send_pcm24(pcm24: bytes) -> None:
                if ws.closed or not pcm24:
                    return
                # Push PCM24 directly as binary WS frames (no real-time sleep stall!)
                chunk_size = 9600  # 200ms @ 24kHz s16le per WS frame
                async with send_lock:
                    for off in range(0, len(pcm24), chunk_size):
                        if ws.closed:
                            return
                        try:
                            await ws.send_bytes(pcm24[off : off + chunk_size])
                        except Exception:
                            return

            async def _emit_partial(snap: bytes) -> None:
                nonlocal partial_running, last_partial
                partial_running = True
                try:
                    res = await asyncio.to_thread(fast_stt.transcribe_pcm16, snap, 16000)
                    partial = clean_transcript((res.text or "").strip())
                    if partial and partial != last_partial and not turn_lock.locked() and not ws.closed:
                        last_partial = partial
                        await _send_json({"phase": "listening", "transcript": partial})
                except Exception:
                    pass
                finally:
                    partial_running = False

            async def _run_ws_turn(utterance: bytes, dev_id: str, v_ms: float, *, in_followup: bool = False) -> None:
                nonlocal turn_active
                async with turn_lock:
                    turn_active = False
                    keep_open = False
                    try:
                        stt_pcm = await asyncio.to_thread(_prepare_stt_pcm16, utterance, remote_vad, 16000)
                        final_res = await asyncio.to_thread(fast_stt.transcribe_pcm16, stt_pcm, 16000)
                        raw_final = (final_res.text or "").strip()
                        cleaned_final = clean_transcript(raw_final)
                        if cleaned_final:
                            await _send_json({"phase": "thinking", "transcript": cleaned_final})
                        keep_open = await self.handle_utterance(
                            utterance,
                            forced_push_to_wake=False,
                            source_device=dev_id,
                            audio_sink_cb=_send_pcm24,
                            event_sink_cb=_send_json,
                            pre_transcript=raw_final,
                            pre_conf=final_res.confidence,
                            voiced_ms=v_ms,
                            in_followup=in_followup,
                        )
                        if keep_open:
                            await _send_json({"phase": "followup", "followup_ms": 10000})
                    except asyncio.CancelledError:
                        await _send_json({"phase": "done", "followup_ms": 0})
                        raise
                    except Exception as exc:
                        print(f"[jarvis-ws-voice] turn error ({dev_id}): {exc}", flush=True)
                        await _send_json({"phase": "done", "followup_ms": 0})

            turn_is_followup = False

            def _dispatch_current_utterance() -> None:
                nonlocal active_turn_task, turn_active
                utterance = b"".join(speech_chunks)
                v_ms = voiced_frames * 32.0
                was_fu = turn_is_followup
                _reset_capture()
                turn_active = False
                if len(utterance) >= 9600 and not turn_lock.locked():  # >= 0.3s audio
                    active_turn_task = asyncio.create_task(
                        _run_ws_turn(utterance, device_id, v_ms, in_followup=was_fu)
                    )
                else:
                    asyncio.create_task(_send_json({"phase": "done", "followup_ms": 0}))

            await _send_json({"type": "ready", "sample_rate_in": 16000, "sample_rate_out": self.phonon.sample_rate})
            print(f"[jarvis-ws-voice] Connected client={device_id} remote={request.remote}", flush=True)

            try:
                async for msg in ws:
                    if msg.type == WSMsgType.TEXT:
                        try:
                            data = json.loads(msg.data)
                        except json.JSONDecodeError:
                            continue
                        mtype = str(data.get("type") or "").lower()
                        if mtype == "ping":
                            await _send_json({"type": "pong", "ts": time.time()})
                        elif mtype == "turn_start":
                            if data.get("device_id"):
                                device_id = str(data["device_id"])
                            turn_is_followup = bool(data.get("followup", False))
                            if active_turn_task is not None and not active_turn_task.done():
                                active_turn_task.cancel()
                            await self._cancel_active_turn(clear_interrupt_prefix=True)
                            _reset_capture()
                            turn_active = True
                            if not turn_is_followup:
                                await _send_json({"phase": "listening", "transcript": "", "reply": "", "tool": ""})
                            else:
                                await _send_json({"phase": "listening"})
                        elif mtype == "turn_end":
                            if turn_active and speech_chunks:
                                _dispatch_current_utterance()
                            else:
                                turn_active = False
                                _reset_capture()
                                await _send_json({"phase": "done"})
                        elif mtype in ("barge_in", "stop", "cancel"):
                            turn_active = False
                            _reset_capture()
                            if active_turn_task is not None and not active_turn_task.done():
                                active_turn_task.cancel()
                            await self._cancel_active_turn(clear_interrupt_prefix=True)
                            await _send_json({"phase": "done"})
                    elif msg.type == WSMsgType.BINARY:
                        if not turn_active or turn_lock.locked():
                            continue
                        buf.extend(msg.data)
                        while len(buf) >= VAD_FRAME_BYTES:
                            chunk = bytes(buf[:VAD_FRAME_BYTES])
                            del buf[:VAD_FRAME_BYTES]
                            prob = remote_vad.prob_frame(chunk)
                            if prob >= 0.42:
                                in_speech = True
                                silence_frames = 0
                                voiced_frames += 1
                                frames_since_partial += 1
                                speech_chunks.append(chunk)
                                if (
                                    voiced_frames >= 5
                                    and frames_since_partial >= 8
                                    and not partial_running
                                    and not turn_lock.locked()
                                ):
                                    frames_since_partial = 0
                                    asyncio.create_task(_emit_partial(b"".join(speech_chunks)))
                            elif in_speech:
                                speech_chunks.append(chunk)
                                silence_frames += 1
                                if silence_frames >= 12:  # ~384ms trailing silence
                                    _dispatch_current_utterance()
                                    break
                            else:
                                # Keep small pre-speech pad (up to ~320ms) so soft opening consonants never clip
                                speech_chunks.append(chunk)
                                if len(speech_chunks) > 10:
                                    speech_chunks.pop(0)
                    elif msg.type in (WSMsgType.ERROR, WSMsgType.CLOSE):
                        break
            finally:
                if active_turn_task is not None and not active_turn_task.done():
                    active_turn_task.cancel()
                print(f"[jarvis-ws-voice] Disconnected client={device_id}", flush=True)
            return ws

        app.router.add_get("/health", _health)
        app.router.add_get("/ws/voice", _ws_voice)
        return app

    async def run_ws_voice_server(
        self,
        host: str = WS_VOICE_HOST,
        port: int = WS_VOICE_PORT,
    ) -> None:
        """Serve persistent direct Tailscale WebSocket audio stream (`/ws/voice`) on `:8651`."""
        from aiohttp import web

        app = self.create_ws_voice_app()
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        site = web.TCPSite(runner, host, port, reuse_address=True)
        try:
            await site.start()
            print(f"[jarvis-ws-voice] Listening on ws://{host}:{port}/ws/voice", flush=True)
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            raise
        finally:
            await runner.cleanup()

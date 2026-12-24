"""Flow-State Interruption Gate for Jarvis Sentinel (Phase 3).

Monitors 4 real-time user-focus signals (all injectable/mockable for testing):
1. ``in_call`` — active non-Jarvis PipeWire audio capture stream (``pw-dump``).
2. ``in_fullscreen`` — fullscreen game or video window (``hyprctl activewindow -j``).
3. ``actively_typing`` — keyboard burst detected via ``evdev`` within last 6s.
4. ``quiet_mode`` — explicit user quiet toggle (HUD Control Center / voice).

Iron Courtesy Rule:
- NEVER speaks during calls, fullscreen games/video, or active typing bursts.
- Routes every event into 3 clean tiers:
  - ``ambient`` (low): silent badge / queued for next breakpoint.
  - ``actionable`` (medium): non-focus-stealing interactive SmartCard; speaks
    a 1-sentence cue ONLY at a natural breakpoint (fullscreen exit, desk unlock,
    call end, typing pause).
  - ``critical`` (high — meeting in 5m, reminder due, thermal/OOM alert):
    interactive card + soft earcon + 1-sentence cue when clear; speech is
    suppressed during calls, fullscreen, and active typing bursts (and queued
    for immediate breakpoint delivery).
"""
from __future__ import annotations

import json
import os
import selectors
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

TYPING_BURST_WINDOW_S = 6.0

_IGNORED_INPUT_BINARIES = frozenset(
    {
        "jarvis",
        "jarvis-agent",
        "python",
        "python3",
        "python3.12",
        "wireplumber",
        "pipewire",
        "pipewire-pulse",
        "pw-record",
        "pw-cat",
        "pw-play",
        "voxtype",
    }
)

_PRODUCTIVITY_CLASSES = frozenset(
    {
        "kitty",
        "alacritty",
        "ghostty",
        "code",
        "chromium",
        "brave-browser",
        "brave-origin",
        "google-chrome",
        "neovide",
        "antigravity",
        "firefox",
    }
)

_TIER_ORDER = {"critical": 0, "actionable": 1, "ambient": 2}
_VALID_TIERS = frozenset(_TIER_ORDER.keys())


def detect_active_call(pw_dump_objects: Optional[list[dict[str, Any]]] = None) -> Optional[str]:
    """Return app name if a non-Jarvis audio capture stream is currently running."""
    objs = pw_dump_objects
    if objs is None:
        try:
            raw = subprocess.check_output(["pw-dump"], timeout=1.5, text=True)
            objs = json.loads(raw)
        except Exception:
            return None

    for obj in objs or []:
        if obj.get("type") != "PipeWire:Interface:Node":
            continue
        info = obj.get("info") or {}
        if info.get("state") != "running":
            continue
        props = info.get("props") or {}
        if props.get("media.class") != "Stream/Input/Audio":
            continue
        binary = str(
            props.get("application.process.binary") or props.get("application.name") or ""
        ).lower()
        app_name = str(props.get("application.name") or "").lower()
        node_name = str(props.get("node.name") or "").lower()
        if not binary or binary in _IGNORED_INPUT_BINARIES:
            continue
        if "jarvis" in app_name or "jarvis" in node_name:
            continue
        return binary
    return None


def detect_fullscreen(active_win: Optional[dict[str, Any]] = None) -> Optional[str]:
    """Return window class if a fullscreen game or video window is focused.

    In Hyprland, ``fullscreen == 2`` is true fullscreen (games, F11 video),
    whereas ``fullscreen == 1`` is maximized-monocle. Productivity apps are
    ignored for ``fullscreen == 1`` so maximized editors/browsers stay clear,
    while true fullscreen (``2``) or non-productivity fullscreen suppresses.
    """
    win = active_win
    if win is None:
        try:
            raw = subprocess.check_output(["hyprctl", "activewindow", "-j"], timeout=1.0, text=True)
            win = json.loads(raw)
        except Exception:
            return None
    if not isinstance(win, dict):
        return None
    try:
        fs = int(win.get("fullscreen", 0) or 0)
    except (TypeError, ValueError):
        fs = 0
    if fs == 0:
        return None
    cls = str(win.get("class") or "unknown").lower()
    if fs == 2:
        return cls
    if cls in _PRODUCTIVITY_CLASSES:
        return None
    return cls


class KeystrokeBurstMonitor:
    """Lightweight non-blocking evdev listener tracking last key-down timestamp."""

    def __init__(self, burst_window_s: float = TYPING_BURST_WINDOW_S) -> None:
        self.burst_window_s = float(burst_window_s)
        self._lock = threading.Lock()
        self._last_key_ts: float = 0.0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def record_keystroke(self, ts: Optional[float] = None) -> None:
        now = time.time() if ts is None else float(ts)
        with self._lock:
            if now >= self._last_key_ts:
                self._last_key_ts = now

    @property
    def last_key_ts(self) -> float:
        with self._lock:
            return self._last_key_ts

    def seconds_since_key(self, now: Optional[float] = None) -> float:
        t = time.time() if now is None else float(now)
        last = self.last_key_ts
        if last <= 0.0:
            return float("inf")
        return max(0.0, t - last)

    def is_typing(self, now: Optional[float] = None) -> bool:
        return self.seconds_since_key(now) < self.burst_window_s

    def start(self) -> bool:
        """Start background evdev keyboard watcher. Fails softly if unavailable."""
        if self._thread is not None and self._thread.is_alive():
            return True
        try:
            import evdev  # type: ignore
        except Exception:
            return False

        devices = []
        input_dir = Path("/dev/input")
        if not input_dir.exists():
            return False
        for path in sorted(input_dir.glob("event*")):
            try:
                dev = evdev.InputDevice(str(path))
                caps = dev.capabilities()
                if evdev.ecodes.EV_KEY in caps and evdev.ecodes.KEY_SPACE in caps[evdev.ecodes.EV_KEY]:
                    devices.append(dev)
                else:
                    dev.close()
            except Exception:
                continue
        if not devices:
            return False

        self._stop.clear()

        def _loop() -> None:
            sel = selectors.DefaultSelector()
            try:
                for dev in devices:
                    try:
                        os.set_blocking(dev.fd, False)
                        sel.register(dev, selectors.EVENT_READ)
                    except Exception:
                        continue
                while not self._stop.is_set():
                    events = sel.select(timeout=0.5)
                    for key, _ in events:
                        dev = key.fileobj
                        try:
                            for ev in dev.read():
                                if ev.type == evdev.ecodes.EV_KEY and ev.value == 1:
                                    self.record_keystroke()
                        except BlockingIOError:
                            continue
                        except OSError:
                            try:
                                sel.unregister(dev)
                            except Exception:
                                pass
            finally:
                sel.close()
                for dev in devices:
                    try:
                        dev.close()
                    except Exception:
                        pass

        self._thread = threading.Thread(target=_loop, name="sentinel-evdev-typing", daemon=True)
        self._thread.start()
        return True

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None


@dataclass
class FlowEvent:
    """An event evaluated by FlowGate for interruption routing."""

    event_id: str
    tier: str  # "ambient" | "actionable" | "critical"
    title: str
    body: str = ""
    speak_text: str = ""
    source: str = "sentinel"
    dedup_key: str = ""
    card: Optional[dict[str, Any]] = None
    ts: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        norm = str(self.tier or "actionable").lower()
        self.tier = norm if norm in _VALID_TIERS else "actionable"
        if not self.dedup_key:
            self.dedup_key = f"{self.source}:{self.event_id}"


@dataclass
class FlowSnapshot:
    """Point-in-time snapshot of all 4 flow-state signals."""

    in_call: bool = False
    call_app: Optional[str] = None
    in_fullscreen: bool = False
    fullscreen_class: Optional[str] = None
    actively_typing: bool = False
    idle_since_key_s: float = float("inf")
    quiet_mode: bool = False
    is_away: bool = False
    ts: float = field(default_factory=time.time)

    @property
    def speech_suppressed(self) -> bool:
        return self.in_call or self.in_fullscreen or self.actively_typing or self.quiet_mode

    @property
    def notifications_unseen(self) -> bool:
        """True when desktop notifications are occluded or unseen (excludes normal typing)."""
        return self.in_call or self.in_fullscreen or self.quiet_mode or self.is_away

    @property
    def reason(self) -> str:
        if self.in_call:
            return f"in_call:{self.call_app or 'unknown'}"
        if self.in_fullscreen:
            return f"fullscreen:{self.fullscreen_class or 'unknown'}"
        if self.actively_typing:
            return "actively_typing"
        if self.quiet_mode:
            return "quiet_mode"
        if self.is_away:
            return "away"
        return "clear"

    @property
    def is_natural_breakpoint(self) -> bool:
        return not self.speech_suppressed and not self.is_away

    def to_dict(self, queued_count: int = 0) -> dict[str, Any]:
        return {
            "type": "flow_state",
            "in_call": self.in_call,
            "in_fullscreen": self.in_fullscreen,
            "actively_typing": self.actively_typing,
            "quiet_mode": self.quiet_mode,
            "suppressed": self.speech_suppressed or self.is_away,
            "reason": self.reason,
            "queued_count": queued_count,
            "ts": self.ts,
            "source": "sentinel",
        }


@dataclass
class RouteDecision:
    """Routing decision returned by ``FlowGate.evaluate``."""

    tier: str
    show_card: bool
    show_badge: bool
    speak: bool
    play_earcon: bool
    queue_for_breakpoint: bool
    suppressed: bool
    reason: str
    snapshot: FlowSnapshot


@dataclass
class BreakpointFlush:
    """Aggregated payload flushed when user hits a natural breakpoint."""

    trigger: str  # "fullscreen_exit" | "call_end" | "typing_pause" | "desk_unlock" | "quiet_mode_off" | "manual"
    events: list[FlowEvent]
    spoken_summary: str
    cards: list[dict[str, Any]]
    play_earcon: bool = False


class FlowGate:
    """Evaluates real-time focus signals and gates Jarvis interruptions."""

    def __init__(
        self,
        *,
        typing_burst_window_s: float = TYPING_BURST_WINDOW_S,
        enable_evdev: bool = False,
        call_detector: Optional[Callable[[], Optional[str]]] = None,
        fullscreen_detector: Optional[Callable[[], Optional[str]]] = None,
        typing_detector: Optional[Callable[[float], bool]] = None,
        away_detector: Optional[Callable[[], bool]] = None,
        quiet_mode: bool = False,
    ) -> None:
        self.typing_monitor = KeystrokeBurstMonitor(burst_window_s=typing_burst_window_s)
        self._call_detector = call_detector or detect_active_call
        self._fullscreen_detector = fullscreen_detector or detect_fullscreen
        self._typing_detector = typing_detector
        self._away_detector = away_detector
        self._quiet_mode = bool(quiet_mode)
        self._lock = threading.Lock()
        self._queue: list[FlowEvent] = []
        self._seen_keys: dict[str, int] = {}
        self._prev_snapshot: Optional[FlowSnapshot] = None
        if enable_evdev:
            self.typing_monitor.start()

    @property
    def quiet_mode(self) -> bool:
        with self._lock:
            return self._quiet_mode

    def set_quiet_mode(self, enabled: bool) -> bool:
        with self._lock:
            self._quiet_mode = bool(enabled)
            return self._quiet_mode

    def record_keystroke(self, ts: Optional[float] = None) -> None:
        self.typing_monitor.record_keystroke(ts)

    @property
    def queued_count(self) -> int:
        with self._lock:
            return len(self._queue)

    def snapshot(self, now: Optional[float] = None) -> FlowSnapshot:
        t = time.time() if now is None else float(now)
        try:
            call_app = self._call_detector()
        except Exception:
            call_app = None
        try:
            fs_cls = self._fullscreen_detector()
        except Exception:
            fs_cls = None
        if self._typing_detector is not None:
            try:
                typing = bool(self._typing_detector(t))
            except Exception:
                typing = False
            idle_s = 0.0 if typing else float("inf")
        else:
            idle_s = self.typing_monitor.seconds_since_key(t)
            typing = idle_s < self.typing_monitor.burst_window_s
        try:
            away = bool(self._away_detector()) if self._away_detector is not None else False
        except Exception:
            away = False
        return FlowSnapshot(
            in_call=bool(call_app),
            call_app=call_app,
            in_fullscreen=bool(fs_cls),
            fullscreen_class=fs_cls,
            actively_typing=typing,
            idle_since_key_s=idle_s,
            quiet_mode=self.quiet_mode,
            is_away=away,
            ts=t,
        )

    def enqueue(self, event: FlowEvent) -> None:
        """Queue an event for the next natural breakpoint, deduping by dedup_key."""
        with self._lock:
            if event.dedup_key in self._seen_keys:
                idx = self._seen_keys[event.dedup_key]
                if 0 <= idx < len(self._queue):
                    # Keep the higher-priority tier and freshest payload.
                    existing = self._queue[idx]
                    if _TIER_ORDER[event.tier] < _TIER_ORDER[existing.tier]:
                        self._queue[idx] = event
                    else:
                        self._queue[idx] = FlowEvent(
                            event_id=event.event_id,
                            tier=existing.tier,
                            title=event.title or existing.title,
                            body=event.body or existing.body,
                            speak_text=event.speak_text or existing.speak_text,
                            source=event.source,
                            dedup_key=event.dedup_key,
                            card=event.card or existing.card,
                            ts=event.ts,
                        )
                    return
            self._seen_keys[event.dedup_key] = len(self._queue)
            self._queue.append(event)

    def evaluate(
        self,
        event: FlowEvent,
        *,
        now: Optional[float] = None,
        auto_queue: bool = True,
        snapshot: Optional[FlowSnapshot] = None,
    ) -> RouteDecision:
        """Evaluate interruption routing for a single event."""
        snap = snapshot if snapshot is not None else self.snapshot(now)
        tier = event.tier
        has_speech = bool((event.speak_text or "").strip())

        if tier == "ambient":
            decision = RouteDecision(
                tier=tier,
                show_card=False,
                show_badge=True,
                speak=False,
                play_earcon=False,
                queue_for_breakpoint=True,
                suppressed=snap.speech_suppressed or snap.is_away,
                reason=snap.reason,
                snapshot=snap,
            )
        elif tier == "actionable":
            if snap.speech_suppressed or snap.is_away:
                # Non-focus-stealing card allowed during fullscreen/typing/quiet;
                # hold speech strictly for the next natural breakpoint.
                decision = RouteDecision(
                    tier=tier,
                    show_card=not snap.is_away,
                    show_badge=True,
                    speak=False,
                    play_earcon=False,
                    queue_for_breakpoint=True,
                    suppressed=True,
                    reason=snap.reason,
                    snapshot=snap,
                )
            else:
                decision = RouteDecision(
                    tier=tier,
                    show_card=True,
                    show_badge=False,
                    speak=has_speech,
                    play_earcon=False,
                    queue_for_breakpoint=False,
                    suppressed=False,
                    reason="clear",
                    snapshot=snap,
                )
        else:
            # critical: meeting in 5m, reminder due, thermal/OOM alert.
            # NEVER speak during live calls, fullscreen, or active typing bursts.
            if snap.in_call:
                decision = RouteDecision(
                    tier=tier,
                    show_card=True,
                    show_badge=True,
                    speak=False,
                    play_earcon=False,
                    queue_for_breakpoint=True,
                    suppressed=True,
                    reason=snap.reason,
                    snapshot=snap,
                )
            elif snap.in_fullscreen or snap.actively_typing:
                decision = RouteDecision(
                    tier=tier,
                    show_card=True,
                    show_badge=True,
                    speak=False,
                    play_earcon=False,
                    queue_for_breakpoint=True,
                    suppressed=True,
                    reason=snap.reason,
                    snapshot=snap,
                )
            elif snap.quiet_mode:
                decision = RouteDecision(
                    tier=tier,
                    show_card=True,
                    show_badge=True,
                    speak=False,
                    play_earcon=True,
                    queue_for_breakpoint=True,
                    suppressed=True,
                    reason="quiet_mode",
                    snapshot=snap,
                )
            else:
                decision = RouteDecision(
                    tier=tier,
                    show_card=True,
                    show_badge=False,
                    speak=has_speech,
                    play_earcon=True,
                    queue_for_breakpoint=False,
                    suppressed=False,
                    reason="clear",
                    snapshot=snap,
                )

        if auto_queue and decision.queue_for_breakpoint:
            self.enqueue(event)
        return decision

    def detect_breakpoint(
        self,
        curr: Optional[FlowSnapshot] = None,
        *,
        external_trigger: Optional[str] = None,
        now: Optional[float] = None,
    ) -> Optional[str]:
        """Update stored snapshot and return breakpoint trigger name if exited focus."""
        snap = curr if curr is not None else self.snapshot(now)
        prev = self._prev_snapshot
        self._prev_snapshot = snap

        if not snap.is_natural_breakpoint:
            return None
        if external_trigger:
            return external_trigger
        if prev is None:
            return None
        if prev.in_call and not snap.in_call:
            return "call_end"
        if prev.in_fullscreen and not snap.in_fullscreen:
            return "fullscreen_exit"
        if prev.actively_typing and not snap.actively_typing:
            return "typing_pause"
        if prev.quiet_mode and not snap.quiet_mode:
            return "quiet_mode_off"
        if prev.is_away and not snap.is_away:
            return "desk_unlock"
        return None

    def flush_breakpoint(
        self,
        *,
        trigger: str = "manual",
        now: Optional[float] = None,
        force: bool = False,
    ) -> Optional[BreakpointFlush]:
        """Drain queued events into one crisp breakpoint brief if currently clear."""
        if not force:
            snap = self.snapshot(now)
            if not snap.is_natural_breakpoint:
                return None

        with self._lock:
            if not self._queue:
                return None
            events = sorted(self._queue, key=lambda e: (_TIER_ORDER[e.tier], e.ts))
            self._queue.clear()
            self._seen_keys.clear()

        spoken_parts: list[str] = []
        cards: list[dict[str, Any]] = []
        play_earcon = False
        for ev in events:
            if ev.tier == "critical":
                play_earcon = True
            cue = (ev.speak_text or ev.title).strip().rstrip(".")
            if cue and cue not in spoken_parts:
                spoken_parts.append(cue)
            if ev.card is not None:
                cards.append(ev.card)

        if not spoken_parts:
            spoken_summary = ""
        elif len(spoken_parts) == 1:
            spoken_summary = f"{spoken_parts[0]}."
        elif len(spoken_parts) == 2:
            spoken_summary = f"{spoken_parts[0]}, and {spoken_parts[1]}."
        else:
            head = "; ".join(spoken_parts[:3])
            extra = len(spoken_parts) - 3
            spoken_summary = (
                f"While you were busy: {head}, plus {extra} more."
                if extra > 0
                else f"While you were busy: {head}."
            )

        return BreakpointFlush(
            trigger=trigger,
            events=events,
            spoken_summary=spoken_summary,
            cards=cards,
            play_earcon=play_earcon,
        )

    def close(self) -> None:
        self.typing_monitor.stop()

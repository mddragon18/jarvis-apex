"""Context-Aware Completion Alert Router for Jarvis Apex.

Before speaking/chiming on an async completion (`agy -p`, `delegate_task_async`),
checks two live OS suppression gates:
1) Active Call Check: `pw-dump` for any running `Stream/Input/Audio` node belonging
   to a non-Jarvis app (Discord, Chromium/Brave WebRTC call, Zoom, OBS, etc.).
2) Fullscreen Game / Cinema Check: `hyprctl activewindow -j` -> `fullscreen != 0`
   for any non-productivity class (or explicit gaming classes).

- If CLEAR: duck music volume by 45% (150ms ramp), send HUD island + `notify-send`,
  play subtle chime (optional), restore volume.
- If SUPPRESSED: 100% silent — suppress chime & speech, send low-urgency `notify-send`,
  queue summary into `/p/jarvis` session context for next wake, and attempt `herald-push`.
"""
from __future__ import annotations

import asyncio
import json
import shutil
import socket
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import httpx

from jarvis_audio.pipewire_duck import PipeWireDucker
from jarvis_skydive.human_override import send_hud

HERMES_BASE = "http://127.0.0.1:8642"
HERMES_ENV_PATH = Path("/home/md/.hermes/.env")
WAKE_SOCK = Path("/run/user/1000/jarvis/wake.sock")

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
    }
)


@dataclass
class AlertDecision:
    suppressed: bool
    reason: str  # "clear" | "active_call:<app>" | "fullscreen:<class>"
    delivered_channels: list[str]


def detect_active_call(pw_dump_objects: Optional[list[dict]] = None) -> Optional[str]:
    """Return app binary name if a non-Jarvis audio capture stream is currently running."""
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
        if not binary or binary in _IGNORED_INPUT_BINARIES:
            continue
        return binary
    return None


def detect_fullscreen_suppression(active_win: Optional[dict] = None) -> Optional[str]:
    """Return window class if a fullscreen game/cinema window is currently focused."""
    win = active_win
    if win is None:
        try:
            raw = subprocess.check_output(["hyprctl", "activewindow", "-j"], timeout=1.0, text=True)
            win = json.loads(raw)
        except Exception:
            return None
    if not isinstance(win, dict):
        return None
    fs = int(win.get("fullscreen", 0) or 0)
    if fs == 0:
        return None
    cls = str(win.get("class") or "unknown").lower()
    if cls in _PRODUCTIVITY_CLASSES:
        return None
    return cls


def _load_hermes_key() -> str:
    if not HERMES_ENV_PATH.exists():
        return ""
    for line in HERMES_ENV_PATH.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("API_SERVER_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


async def _duck_media(factor: float = 0.55) -> Optional[PipeWireDucker]:
    """Duck active external PipeWire audio streams smoothly using PipeWireDucker."""
    try:
        ducker = PipeWireDucker(duck_factor=factor)
        await ducker.duck()
        return ducker
    except Exception:
        return None


async def _restore_media(prev: Optional[PipeWireDucker]) -> None:
    if prev is None:
        return
    try:
        if hasattr(prev, "restore"):
            await prev.restore(force=True)
    except Exception:
        pass


def _send_wake_announce(speak_text: str, title: str) -> bool:
    if not speak_text or not WAKE_SOCK.exists():
        return False
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(0.25)
            s.connect(str(WAKE_SOCK))
            s.sendall((json.dumps({"announce": speak_text, "title": title}) + "\n").encode("utf-8"))
        return True
    except OSError:
        return False


async def _queue_to_hermes(summary: str, session_id: str = "jarvis-voice-main") -> bool:
    key = _load_hermes_key()
    if not key:
        return False
    try:
        async with httpx.AsyncClient(timeout=2.5) as client:
            r = await client.post(
                f"{HERMES_BASE}/api/sessions/{session_id}/messages",
                headers={"Authorization": f"Bearer {key}"},
                json={"role": "system", "content": f"[Background Alert Queued]: {summary}"},
            )
            return r.status_code < 300
    except Exception:
        return False


def _send_notify(title: str, body: str, *, silent: bool = False) -> bool:
    if not shutil.which("notify-send"):
        return False
    cmd = ["notify-send", "-a", "Jarvis Apex"]
    if silent:
        cmd.extend(["-u", "low"])
    cmd.extend([title, body[:240]])
    try:
        subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except Exception:
        return False


async def route_alert(
    title: str,
    summary: str,
    *,
    source: str = "jarvis",
    speak_text: str = "",
    actions: Optional[list[dict[str, Any]]] = None,
    pw_dump_objects: Optional[list[dict]] = None,
    active_win: Optional[dict] = None,
    dry_run: bool = False,
) -> AlertDecision:
    """Evaluate suppression gates and route completion alert appropriately."""
    call_app = detect_active_call(pw_dump_objects)
    fs_cls = detect_fullscreen_suppression(active_win)

    channels: list[str] = []
    if call_app or fs_cls:
        reason = f"active_call:{call_app}" if call_app else f"fullscreen:{fs_cls}"
        if not dry_run:
            if _send_notify(title, summary, silent=True):
                channels.append("notify-send-silent")
            if await _queue_to_hermes(f"{title} — {summary}"):
                channels.append("hermes-session-queue")
        else:
            channels.extend(["notify-send-silent", "hermes-session-queue"])
        return AlertDecision(suppressed=True, reason=reason, delivered_channels=channels)

    # Clear to speak & notify
    if not dry_run:
        prev_duck = await _duck_media(0.55)
        send_hud(
            {
                "type": "island",
                "active": True,
                "mode": "idle",
                "text": f"{title}: {summary[:48]}",
                "auto_hide_ms": 4000,
            }
        )
        channels.append("hud-island")
        card_payload: dict[str, Any] = {
            "type": "card",
            "title": title,
            "body": summary,
            "source": source,
            "auto_hide_ms": 12000,
        }
        if actions:
            card_payload["actions"] = actions
        if send_hud(card_payload):
            channels.append("hud-card")
        if speak_text and _send_wake_announce(speak_text, title):
            channels.append("voice-announce")
        if _send_notify(title, summary, silent=False):
            channels.append("notify-send")
        await _restore_media(prev_duck)
    else:
        channels.extend(["hud-island", "hud-card", "notify-send", "voice-chime"])
        if speak_text:
            channels.append("voice-announce")

    return AlertDecision(suppressed=False, reason="clear", delivered_channels=channels)

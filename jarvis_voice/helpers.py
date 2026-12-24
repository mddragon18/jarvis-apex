"""Zero-dependency pure-Python helpers for `jarvis_voice`.

Extracted out of legacy `local_voice_session.py` and `wake_arbiter.py` so the
lean `jarvis_voice` brain never transitively imports `sherpa_onnx`, `livekit`,
`openwakeword`, `onnxruntime`, or `cv2`.
"""
from __future__ import annotations

import json
import re
import subprocess
from typing import Any, Optional

USBC_MIC_NODE = "alsa_input.usb-Generic_AB13X_USB_Audio_20210926172016-00.mono-fallback"
AEC_MIC_NODE = "jarvis_aec_source"

_CARD_DETAIL_RE = re.compile(r"(```|https?://|\btraceback\b)", re.IGNORECASE)
_SILENT_TAG_RE = re.compile(r"\[silent\]", re.IGNORECASE)
_STRUCTURED_BLOCK_RE = re.compile(r"(?:^|\n)\s*(?:[-*•]\s+|\d+[.)]\s+|```)", re.MULTILINE)
_SENTENCE_END_RE = re.compile(r"[.!?](?:\s|$)")


def select_pipewire_capture_node() -> tuple[str, bool]:
    """Choose KEF external AEC source when KEF speakers are active, or raw USB-C mic otherwise."""
    try:
        out = subprocess.check_output(
            ["wpctl", "inspect", "@DEFAULT_AUDIO_SINK@"], timeout=1.0, text=True
        )
        if "KEF_LSX_II_LT" in out:
            return AEC_MIC_NODE, True
    except Exception:
        pass
    return USBC_MIC_NODE, False


def is_headphone_sink_active() -> bool:
    """Return True if the active default PipeWire audio sink is earbuds/headphones (not a speaker)."""
    try:
        out = subprocess.check_output(
            ["wpctl", "inspect", "@DEFAULT_AUDIO_SINK@"], timeout=1.0, text=True
        )
        low = out.lower()
        if any(sp in low for sp in ("speaker", "soundbar", "boombox", "hdmi", "kef_")):
            return False
        return ("bluez_output" in low) or any(
            m in low
            for m in ("headphone", "headset", "earbud", "buds", "airpods", "wh-1000", "wf-1000", "tws")
        )
    except Exception:
        return False


def _active_window_class() -> str:
    try:
        out = subprocess.check_output(["hyprctl", "activewindow", "-j"], timeout=0.5, text=True)
        return str(json.loads(out).get("class") or "desktop")
    except Exception:
        return "desktop"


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
    if action.startswith("app:launch:"):
        return f"Opened {action.split(':', 2)[-1]}"
    if action.startswith("app:close:"):
        return f"Closed {action.split(':', 2)[-1]}"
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
    """Extract a crisp 1-2 sentence spoken lead-in before any bullet list / code block."""
    s = _strip_silent_tag(text)
    if not s:
        return ""
    m_block = _STRUCTURED_BLOCK_RE.search(s)
    head = s[: m_block.start()].strip() if m_block else s
    if not head:
        return "I put the details on your screen."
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
    title: str = "June",
    user_text: str = "",
    quiet_mode: bool = False,
    undo_entry: Optional[dict[str, Any]] = None,
    force: bool = False,
) -> Optional[dict[str, Any]]:
    """Build a compact HUD reply payload when text benefits from visual display."""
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
        "user_text": user_text,
        "body": display_text,
        "copy_text": display_text,
        "actions": actions,
        "auto_hide_ms": 14000 if (quiet_mode or force) else 10000,
    }

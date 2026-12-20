"""Jarvis Apex MCP Server (`jarvis_apex`) — June's real-time desktop body, eyes, HUD & Hyprland hands.

Exposes 22 lean desktop-body tools directly on real June (`~/.hermes/config.yaml`):
- Eyes & overlay: `jarvis_perceive`, `jarvis_see_screen`, `jarvis_annotate`,
  `jarvis_locate_and_annotate`, `jarvis_clear_overlay`, `jarvis_watch_screen`,
  `jarvis_list_watchers`, `jarvis_cancel_watcher`
- Hyprland hands: `jarvis_switch_workspace`, `jarvis_move_window`, `jarvis_launch_app`,
  `jarvis_desktop_act`, `jarvis_media_control`, `jarvis_undo`
- Shadow workbench: `jarvis_shadow_exec`, `jarvis_shadow_summon`,
  `jarvis_shadow_banish`, `jarvis_shadow_peek`
- HUD, timeline & exact-second timers: `jarvis_hud_card`, `jarvis_live_status`,
  `jarvis_recent_context`, `jarvis_remind`
"""
from __future__ import annotations

import json
import time
from typing import Any, Optional

from mcp.server.mcpserver import MCPServer

from jarvis_brain.activity_timeline import jarvis_recent_context as _recent_context
from jarvis_brain.alert_router import route_alert
from jarvis_life.reminders import jarvis_remind as _remind
from jarvis_skydive.cloud_vision import jarvis_see_screen as _cloud_see_screen
from jarvis_skydive.desktop_actions import (
    desktop_act,
    launch_app,
    move_window_to_workspace,
    switch_workspace_with_snapshot,
)
from jarvis_skydive.human_override import send_hud
from jarvis_skydive.native_readers import get_live_status
from jarvis_skydive.perception_3speed import match_element, perceive
from jarvis_skydive.shadow_workspace import (
    _active_window_address,
    banish_window,
    list_shadow_windows,
    peek_shadow,
    shadow_exec,
    summon_window,
)
from jarvis_skydive.undo_ledger import undo_last
from jarvis_skydive.visual_watcher import VisualWatcherManager

_WATCHER_MANAGER: Optional[VisualWatcherManager] = None


def _get_watcher_manager() -> VisualWatcherManager:
    global _WATCHER_MANAGER
    if _WATCHER_MANAGER is None:
        _WATCHER_MANAGER = VisualWatcherManager()
    return _WATCHER_MANAGER


mcp = MCPServer("jarvis_apex")


@mcp.tool()
async def jarvis_perceive(scope: str = "active", mode: str = "auto", find: str = "") -> str:
    """Inspect UI elements via 3-speed zero-VLM cascade (CDP -> AT-SPI2 -> RapidOCR/OmniParser)."""
    res = await perceive(scope=scope, mode=mode)
    # Keep perception output compact so voice context never snowballs
    out = res.to_som_text(max_items=12 if find else 30)
    if find:
        hit = match_element(res.elements, find)
        if hit:
            out += f"\nBEST_MATCH: {hit.to_som_line()}"
        else:
            out += f"\nBEST_MATCH: none for {find!r}"
    return out


@mcp.tool()
def jarvis_annotate(
    x: int,
    y: int,
    label: str = "",
    w: int = 64,
    h: int = 64,
    kind: str = "ring",
    color: str = "#00e5ff",
    step: str = "",
    from_x: int = -1,
    from_y: int = -1,
    auto_expire_ms: int = 4500,
) -> str:
    """Draw a click-through Guidance Mode ring/box/arrow on the Quickshell HUD overlay."""
    ok = send_hud(
        {
            "type": "annotate",
            "kind": kind,
            "x": x,
            "y": y,
            "w": w,
            "h": h,
            "label": label,
            "color": color,
            "step": step,
            "from_x": from_x,
            "from_y": from_y,
            "auto_expire_ms": auto_expire_ms,
        }
    )
    return json.dumps({"ok": ok, "x": x, "y": y, "label": label})


@mcp.tool()
async def jarvis_locate_and_annotate(
    query: str,
    scope: str = "screen",
    color: str = "#00e5ff",
    auto_expire_ms: int = 5000,
) -> str:
    """Find a UI button/element by label and draw a click-through glowing ring on screen."""
    t0 = time.perf_counter()
    res = await perceive(scope=scope, mode="auto")
    hit = match_element(res.elements, query)
    if not hit:
        return json.dumps(
            {
                "ok": False,
                "error": f"Could not find {query!r} on screen",
                "speed_used": res.speed_used,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        )
    hud_ok = send_hud(
        {
            "type": "annotate",
            "kind": "ring",
            "x": hit.cx,
            "y": hit.cy,
            "w": max(48, hit.w),
            "h": max(40, hit.h),
            "label": hit.label,
            "color": color,
            "auto_expire_ms": auto_expire_ms,
        }
    )
    return json.dumps(
        {
            "ok": True,
            "hud_sent": hud_ok,
            "speed_used": res.speed_used,
            "element": {
                "label": hit.label,
                "cx": hit.cx,
                "cy": hit.cy,
                "w": hit.w,
                "h": hit.h,
                "source": hit.source,
            },
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "note": "Guidance ring drawn on screen. Do NOT read pixel coordinates aloud.",
        }
    )


@mcp.tool()
def jarvis_switch_workspace(workspace: int) -> str:
    """Switch Hyprland to workspace N (1-9) via Lua `hl.dsp.focus` and return all windows + MPRIS status on workspace N."""
    return json.dumps(switch_workspace_with_snapshot(int(workspace)))


@mcp.tool()
def jarvis_move_window(workspace: int, window_query: str = "", follow: bool = False) -> str:
    """Move the active window (or a window matching `window_query` on class/title) to Hyprland workspace N."""
    return json.dumps(move_window_to_workspace(int(workspace), window_query=window_query, follow=follow))


@mcp.tool()
def jarvis_launch_app(app: str, workspace: int = 0) -> str:
    """Resolve and launch a Linux app via `.desktop`/PATH on optional Hyprland workspace N."""
    return json.dumps(launch_app(app, workspace=int(workspace)))


@mcp.tool()
async def jarvis_desktop_act(
    action: str,
    x: int = -1,
    y: int = -1,
    query: str = "",
    keys: str = "",
    text: str = "",
    workspace: int = 0,
    window_address: str = "",
    label: str = "",
) -> str:
    """Mouse-flick-safe Wayland GUI & media action tool.

    action:
    - "click" | "double_click" | "right_click": click at (x, y) or locate via `query` (animates GhostCursor, yields if mouse flicked)
    - "key": send key or chord (e.g. "k", "space", "Return", "CTRL+l")
    - "type": type text into focused/target window
    - "play_media": switch to `workspace` if given, locate the video/media window on that workspace, start playback via matched MPRIS or Skydive++ visual Play/key fallback, and verify playback
    """
    res = await desktop_act(
        action,
        x=x,
        y=y,
        query=query,
        keys=keys,
        text=text,
        workspace=workspace,
        window_address=window_address,
        label=label,
    )
    return json.dumps(res)


@mcp.tool()
async def jarvis_media_control(action: str = "play-pause", workspace: int = 0) -> str:
    """Control active workspace media cleanly: 'play' uses window-scoped MPRIS + visual Skydive++ verification; 'pause'/'next'/'previous' target matched MPRIS."""
    verb = action.strip().lower()
    if verb in ("play", "resume"):
        res = await desktop_act("play_media", workspace=workspace)
        return json.dumps(res)
    from jarvis_brain.reflex_router import _media_cmd

    ok = _media_cmd(verb)
    return json.dumps({"ok": ok, "action": verb})


@mcp.tool()
def jarvis_clear_overlay() -> str:
    """Clear all Guidance Mode annotations and hide Ghost Cursor."""
    ok = send_hud({"type": "clear"})
    return json.dumps({"ok": ok})


@mcp.tool()
def jarvis_shadow_exec(command: str, wait_ms: int = 1800) -> str:
    """Launch a GUI app silently in Hyprland's `special:jarvis` shadow workspace."""
    res = shadow_exec(command, wait_ms=wait_ms)
    send_hud({"type": "island", "shadow_count": len(list_shadow_windows())})
    return json.dumps(res)


@mcp.tool()
def jarvis_shadow_summon(query: str = "") -> str:
    """Bring a window from `special:jarvis` onto the current active workspace."""
    res = summon_window(query)
    send_hud({"type": "island", "shadow_count": len(list_shadow_windows())})
    return json.dumps(res)


@mcp.tool()
def jarvis_shadow_banish(address: str = "") -> str:
    """Move the active window (or specified window address) back into `special:jarvis`."""
    addr = address.strip() or _active_window_address()
    if not addr:
        return json.dumps({"ok": False, "error": "No active window to move to shadow"})
    res = banish_window(addr)
    send_hud({"type": "island", "shadow_count": len(list_shadow_windows())})
    return json.dumps(res)


@mcp.tool()
def jarvis_shadow_peek() -> str:
    """Toggle visibility of the `special:jarvis` shadow workspace."""
    return json.dumps(peek_shadow())


@mcp.tool()
def jarvis_undo() -> str:
    """Undo the most recent reversible Jarvis action (workspace switch, shadow window, or click/type)."""
    return json.dumps(undo_last())


@mcp.tool()
async def jarvis_watch_screen(
    target_text: str = "",
    mode: str = "appear",
    window_title: str = "",
    poll_sec: float = 2.0,
    timeout_sec: float = 600.0,
    settle_sec: float = 5.0,
) -> str:
    """Start a zero-LLM background visual watcher (`appear`, `disappear`, `change`, or `settle` = detect when an actively streaming chat/build/task stops changing and finishes!) with MAD-gated OCR."""
    mgr = _get_watcher_manager()
    label = target_text.strip() or window_title.strip() or "screen"

    async def _on_watcher_trigger(event: dict[str, Any]) -> None:
        wid = str(event.get("watcher_id") or "")
        summary = str(event.get("summary") or "Visual watcher triggered")
        send_hud(
            {
                "type": "job_update",
                "kind": "watcher",
                "job_id": wid,
                "title": f"Watch ({mode}): {label[:34]}",
                "detail": summary[:64],
                "status": "completed",
            }
        )
        await route_alert(
            title=f"Visual Watcher ({mode})",
            summary=summary,
            source="visual_watcher",
            speak_text=summary,
        )

    res = mgr.start_watcher(
        target_text=target_text,
        mode=mode,
        window_title=window_title,
        poll_sec=poll_sec,
        timeout_sec=timeout_sec,
        settle_sec=settle_sec,
        on_trigger=_on_watcher_trigger,
    )
    if res.get("ok") and isinstance(res.get("watcher"), dict):
        w = res["watcher"]
        wid = str(w.get("id") or "")
        send_hud(
            {
                "type": "job_update",
                "kind": "watcher",
                "job_id": wid,
                "title": f"Watch ({w.get('mode', mode)}): {label[:34]}",
                "detail": "watching...",
                "status": "running",
                "actions": [{"id": "cancel_watcher", "label": "Cancel", "value": wid}],
            }
        )
    return json.dumps(res)


@mcp.tool()
def jarvis_list_watchers() -> str:
    """List active and recent background visual watchers."""
    mgr = _get_watcher_manager()
    return json.dumps({"ok": True, "watchers": mgr.list_watchers()})


@mcp.tool()
def jarvis_cancel_watcher(watcher_id: str = "") -> str:
    """Cancel a specific background visual watcher by ID, or all active watchers if empty."""
    mgr = _get_watcher_manager()
    res = mgr.cancel_watcher(watcher_id)
    for wid in res.get("cancelled", []):
        send_hud(
            {
                "type": "job_update",
                "kind": "watcher",
                "job_id": wid,
                "title": f"Watch {wid}",
                "detail": "cancelled",
                "status": "cancelled",
            }
        )
    return json.dumps(res)


@mcp.tool()
def jarvis_live_status(kind: str = "downloads") -> str:
    """Zero-OCR deterministic live status reader: kind='downloads'|'media'|'tabs'|'system'."""
    return json.dumps(get_live_status(kind))


def _parse_roi_arg(roi: str) -> Optional[list[int]]:
    raw = (roi or "").strip()
    if not raw:
        return None
    try:
        if raw.startswith("["):
            vals = json.loads(raw)
        else:
            vals = [v.strip() for v in raw.split(",") if v.strip()]
        if isinstance(vals, list) and len(vals) == 4:
            return [int(round(float(v))) for v in vals]
    except Exception:
        return None
    return None


@mcp.tool()
async def jarvis_see_screen(
    question: str = "What is currently on my screen?",
    scope: str = "active",
    roi: str = "",
    force: bool = False,
) -> str:
    """Speed-3 cropped cloud vision (Gemini Flash via GOOGLE_API_KEY; privacy-shield protected)."""
    parsed_roi = _parse_roi_arg(roi)
    res = await _cloud_see_screen(question=question, scope=scope, roi=parsed_roi, force=force)
    return json.dumps(res)


@mcp.tool()
def jarvis_hud_card(
    title: str,
    body: str,
    code: str = "",
    copy_text: str = "",
    open_path: str = "",
    auto_hide_ms: int = 14000,
) -> str:
    """Display a clean Smart Answer Card on the Quickshell HUD (with Copy / Open actions)."""
    effective_copy = copy_text or code or body
    actions: list[dict[str, str]] = []
    if effective_copy:
        actions.append({"id": "copy", "label": "Copy", "value": effective_copy})
    if open_path:
        actions.append({"id": "open_path", "label": "Open", "value": open_path})
    payload = {
        "type": "card",
        "title": title,
        "body": body,
        "code": code,
        "copy_text": effective_copy,
        "open_path": open_path,
        "actions": actions,
        "auto_hide_ms": int(auto_hide_ms),
    }
    ok = send_hud(payload)
    return json.dumps({"ok": ok, "title": title})


@mcp.tool()
def jarvis_recent_context(query: str = "", minutes: int = 120) -> str:
    """Query the passive 4-hour rolling Activity Timeline (windows, tabs, media, notifications, downloads)."""
    return json.dumps(_recent_context(query=query, minutes=minutes), ensure_ascii=False)


@mcp.tool()
def jarvis_remind(
    action: str = "list",
    when: str = "",
    text: str = "",
    reminder_id: str = "",
) -> str:
    """Exact-second local HUD chime timers executed by Sentinel: add | list | cancel. Pass relative strings like 'in 15 seconds' or 'in 20 minutes' verbatim to `when`."""
    return json.dumps(
        _remind(action=action, when=when, text=text, reminder_id=reminder_id),
        ensure_ascii=False,
    )


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()

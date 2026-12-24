"""Jarvis Apex MCP Server (`jarvis_apex`) — lean 11-tool desktop body, eyes, HUD & Hyprland hands.

Trimmed to the crisp core surface so Hermes/Qwen4 never drown in deferred tool schemas:
- Deterministic OS state: `jarvis_live_status` (`workspaces`|`downloads`|`media`|`tabs`|`system`)
- Hyprland hands: `jarvis_switch_workspace`, `jarvis_move_window`, `jarvis_launch_app`,
  `jarvis_desktop_act`, `jarvis_media_control`
- Perception & vision: `jarvis_perceive`, `jarvis_see_screen`
- HUD, exact-second timers & Kanban background tasks: `jarvis_hud_card`, `jarvis_remind`,
  `jarvis_escalate_task`
"""
from __future__ import annotations

import asyncio
import json
import shutil
import time
from typing import Any, Optional

from mcp.server.mcpserver import MCPServer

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

mcp = MCPServer("jarvis_apex")


@mcp.tool()
def jarvis_live_status(kind: str = "workspaces") -> str:
    """Zero-OCR deterministic <10ms OS reader: kind='workspaces'|'downloads'|'media'|'tabs'|'system'.

    Use `kind='workspaces'` to list all Hyprland workspaces, open apps/windows, and active focus.
    """
    return json.dumps(get_live_status(kind), ensure_ascii=False)


@mcp.tool()
def jarvis_switch_workspace(workspace: int) -> str:
    """Switch Hyprland to workspace N (1-9) and return all windows + MPRIS status on workspace N."""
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
    - "click" | "double_click" | "right_click": click at (x, y) or locate via `query`
    - "key": send key or chord (e.g. "k", "space", "Return", "CTRL+l")
    - "type": type text reliably into focused/target Wayland/Electron window via clipboard paste
    - "close_window": gracefully close the active window or window matching `query` / `window_address`
    - "play_media": switch to `workspace` if given, start media playback via MPRIS or Play/key fallback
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
    """Control active workspace media cleanly: 'play' uses window-scoped MPRIS + visual fallback; 'pause'/'next'/'previous' target matched MPRIS."""
    verb = action.strip().lower()
    if verb in ("play", "resume"):
        res = await desktop_act("play_media", workspace=workspace)
        return json.dumps(res)
    from jarvis_brain.reflex_router import _media_cmd

    ok = _media_cmd(verb)
    return json.dumps({"ok": ok, "action": verb})


@mcp.tool()
async def jarvis_perceive(scope: str = "active", mode: str = "auto", find: str = "") -> str:
    """Inspect UI elements via 3-speed zero-VLM cascade (CDP -> AT-SPI2 -> RapidOCR)."""
    res = await perceive(scope=scope, mode=mode)
    out = res.to_som_text(max_items=12 if find else 30)
    if find:
        hit = match_element(res.elements, find)
        if hit:
            out += f"\nBEST_MATCH: {hit.to_som_line()}"
        else:
            out += f"\nBEST_MATCH: none for {find!r}"
    return out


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
    """Speed-3 OS-grounded cropped cloud vision (Gemini Flash via GOOGLE_API_KEY; privacy-shield protected)."""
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
    """Display a structured answer card on the top-right Siri HUD (with Copy / Open actions)."""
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
def jarvis_remind(
    action: str = "list",
    when: str = "",
    text: str = "",
    reminder_id: str = "",
) -> str:
    """Exact-second local HUD chime timers: add | list | cancel. Pass relative strings like 'in 15 seconds' verbatim to `when`."""
    return json.dumps(
        _remind(action=action, when=when, text=text, reminder_id=reminder_id),
        ensure_ascii=False,
    )


@mcp.tool()
async def jarvis_escalate_task(
    title: str,
    body: str,
    workspace: str = "scratch",
    project: str = "",
    assignee: str = "default",
    board: str = "",
) -> str:
    """Queue a genuinely long-running background task (multi-file coding, deep debugging, multi-minute research) onto the Hermes Kanban board so it runs asynchronously without blocking voice.

    NEVER use for everyday questions, calendar/mail/web lookups, or desktop actions.
    """
    clean_title = " ".join((title or "").split()).strip()[:120]
    clean_body = (body or "").strip()
    if not clean_title or not clean_body:
        return json.dumps({"ok": False, "error": "Both title and body are required"})

    hermes_bin = shutil.which("hermes") or "/home/md/.local/bin/hermes"
    cmd: list[str] = [hermes_bin, "kanban"]
    if board and board.strip():
        cmd.extend(["--board", board.strip()])
    cmd.extend(
        [
            "create",
            clean_title,
            "--body-file",
            "-",
            "--assignee",
            (assignee or "default").strip() or "default",
            "--workspace",
            (workspace or "scratch").strip() or "scratch",
            "--created-by",
            "jarvis-voice",
            "--json",
        ]
    )
    if project and project.strip():
        cmd.extend(["--project", project.strip()])

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout_b, stderr_b = await asyncio.wait_for(
            proc.communicate(input=clean_body.encode("utf-8")),
            timeout=15.0,
        )
    except Exception as exc:
        return json.dumps({"ok": False, "error": f"Failed to run hermes kanban create: {exc}"})

    stdout_s = stdout_b.decode("utf-8", errors="replace").strip()
    stderr_s = stderr_b.decode("utf-8", errors="replace").strip()
    if proc.returncode != 0:
        return json.dumps(
            {
                "ok": False,
                "error": stderr_s or stdout_s or f"hermes kanban create exited {proc.returncode}",
            }
        )

    task_obj: dict[str, Any] = {}
    try:
        parsed = json.loads(stdout_s)
        if isinstance(parsed, dict):
            task_obj = parsed.get("task") if isinstance(parsed.get("task"), dict) else parsed
    except json.JSONDecodeError:
        pass

    task_id = str(task_obj.get("id") or "")
    status = str(task_obj.get("status") or "ready")
    send_hud(
        {
            "type": "job_update",
            "kind": "kanban",
            "job_id": task_id or f"kanban_{int(time.time())}",
            "title": clean_title[:42],
            "detail": f"queued ({assignee or 'default'})",
            "status": "running",
        }
    )
    return json.dumps(
        {
            "ok": True,
            "task_id": task_id,
            "title": clean_title,
            "status": status,
            "assignee": assignee or "default",
            "board": board or "default",
        },
        ensure_ascii=False,
    )


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()

"""Hyprland `special:jarvis` invisible shadow workspace manager (Omarchy Hyprland Lua).

Launches or moves GUI apps silently into `special:jarvis` using verified
`hl.dsp.*` Lua dispatchers so Jarvis can operate them in the background without
stealing focus, and lets the user peek (`SUPER+SHIFT+J`) or summon a finished
window onto their active workspace.
"""
from __future__ import annotations

import json
import subprocess
import time
from typing import Optional

from jarvis_skydive.undo_ledger import record_undo

SHADOW_WS = "special:jarvis"


def _lua_str(value: str) -> str:
    """Encode a Python string as a safe double-quoted Lua string literal."""
    return json.dumps(value)


def _hypr_json(subcmd: str) -> list | dict:
    out = subprocess.check_output(["hyprctl", subcmd, "-j"], timeout=1.5, text=True)
    return json.loads(out)


def _hypr_dispatch(expr: str) -> str:
    return subprocess.check_output(
        ["hyprctl", "dispatch", expr], timeout=1.5, text=True
    ).strip()


def _active_window_address() -> str:
    try:
        aw = _hypr_json("activewindow")
        if isinstance(aw, dict):
            return str(aw.get("address", "") or "")
    except Exception:
        pass
    return ""


def _active_workspace_id() -> str:
    try:
        ws = _hypr_json("activeworkspace")
        if isinstance(ws, dict) and ws.get("id") is not None:
            return str(ws["id"])
    except Exception:
        pass
    return "1"


def list_shadow_windows() -> list[dict]:
    clients = _hypr_json("clients")
    if not isinstance(clients, list):
        return []
    return [
        {
            "address": c.get("address", ""),
            "class": c.get("class", ""),
            "title": c.get("title", ""),
            "pid": c.get("pid", 0),
            "at": c.get("at", [0, 0]),
            "size": c.get("size", [0, 0]),
        }
        for c in clients
        if (c.get("workspace") or {}).get("name") == SHADOW_WS
    ]


def _window_workspace_name(address: str) -> str:
    try:
        clients = _hypr_json("clients")
        if isinstance(clients, list):
            target = address.strip().lower()
            for c in clients:
                if not isinstance(c, dict):
                    continue
                if str(c.get("address") or "").strip().lower() == target:
                    ws = c.get("workspace") or {}
                    name = str(ws.get("name") or "")
                    if name:
                        return name
                    if ws.get("id") is not None:
                        return str(ws["id"])
    except Exception:
        pass
    return ""


def shadow_exec(cmd_or_app: str, *, wait_ms: int = 2000) -> dict:
    """Launch a GUI command directly into `special:jarvis` with zero focus flash."""
    prev_active = _active_window_address()
    before_all = {
        c.get("address", "")
        for c in (_hypr_json("clients") or [])
        if isinstance(c, dict) and c.get("address")
    }

    # Omarchy Hyprland Lua supports silent workspace spawn directly via exec_cmd rules table
    res = _hypr_dispatch(
        f'hl.dsp.exec_cmd({_lua_str(cmd_or_app)}, {{ workspace = "{SHADOW_WS} silent" }})'
    )
    if res != "ok":
        res = _hypr_dispatch(f"hl.dsp.exec_cmd({_lua_str(cmd_or_app)})")
    if res != "ok":
        return {
            "ok": False,
            "workspace": SHADOW_WS,
            "command": cmd_or_app,
            "hypr_reply": res,
            "window": None,
        }

    deadline = time.monotonic() + (wait_ms / 1000.0)
    spawned: Optional[dict] = None
    move_reply = ""
    while time.monotonic() < deadline:
        clients = _hypr_json("clients")
        if isinstance(clients, list):
            for c in clients:
                addr = c.get("address", "")
                if addr and addr not in before_all:
                    if (c.get("workspace") or {}).get("name") != SHADOW_WS:
                        move_reply = _hypr_dispatch(
                            f'hl.dsp.window.move({{ workspace = "{SHADOW_WS}", follow = false, window = "address:{addr}" }})'
                        )
                    if prev_active and prev_active != addr and _active_window_address() != prev_active:
                        try:
                            _hypr_dispatch(f'hl.dsp.focus({{ window = "address:{prev_active}" }})')
                        except Exception:
                            pass
                    spawned = {
                        "address": addr,
                        "class": c.get("class", ""),
                        "title": c.get("title", ""),
                        "pid": c.get("pid", 0),
                        "at": c.get("at", [0, 0]),
                        "size": c.get("size", [0, 0]),
                    }
                    break
        if spawned:
            break
        time.sleep(0.015)

    return {
        "ok": spawned is not None,
        "workspace": SHADOW_WS,
        "command": cmd_or_app,
        "hypr_reply": res,
        "move_reply": move_reply,
        "window": spawned,
    }


def banish_window(address: str) -> dict:
    """Move an existing window silently to `special:jarvis`."""
    prev_ws = _window_workspace_name(address)
    res = _hypr_dispatch(
        f'hl.dsp.window.move({{ workspace = "{SHADOW_WS}", follow = false, window = "address:{address}" }})'
    )
    if res == "ok" and prev_ws and prev_ws != SHADOW_WS:
        try:
            record_undo(
                "shadow_banish",
                f"Banished window {address} from {prev_ws} to {SHADOW_WS}",
                {"address": address, "prev_workspace": prev_ws},
            )
        except Exception:
            pass
    return {"ok": res == "ok", "address": address, "workspace": SHADOW_WS, "hypr_reply": res}


def summon_window(address_or_query: str = "") -> dict:
    """Move a window from `special:jarvis` onto the user's current active workspace."""
    windows = list_shadow_windows()
    if not windows:
        return {"ok": False, "error": "No windows in special:jarvis"}

    target = None
    q = address_or_query.strip().lower()
    if not q:
        target = windows[-1]
    else:
        for w in windows:
            if (
                w["address"].lower() == q
                or q in w["class"].lower()
                or q in w["title"].lower()
            ):
                target = w
                break
    if not target:
        return {"ok": False, "error": f"No shadow window matching {address_or_query!r}"}

    target_ws = _active_workspace_id()
    res = _hypr_dispatch(
        f'hl.dsp.window.move({{ workspace = "{target_ws}", follow = false, window = "address:{target["address"]}" }})'
    )
    if res == "ok":
        try:
            record_undo(
                "shadow_summon",
                f"Summoned {target.get('class') or target['address']} to workspace {target_ws}",
                {"address": target["address"]},
            )
        except Exception:
            pass
    return {
        "ok": res == "ok",
        "workspace": target_ws,
        "summoned": target,
        "hypr_reply": res,
    }


def peek_shadow() -> dict:
    """Toggle visibility of `special:jarvis`."""
    res = _hypr_dispatch('hl.dsp.workspace.toggle_special("jarvis")')
    return {"ok": res == "ok", "hypr_reply": res}


def close_window(address: str) -> dict:
    """Close a specific Hyprland window by address."""
    res = _hypr_dispatch(f'hl.dsp.window.close({{ window = "address:{address}" }})')
    return {"ok": res == "ok", "address": address, "hypr_reply": res}

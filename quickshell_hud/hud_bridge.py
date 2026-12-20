#!/usr/bin/env python3
"""Unix domain socket <-> stdout NDJSON bridge for Jarvis Apex Quickshell HUD.

- Listens on /run/user/1000/jarvis/hud.sock and forwards each JSON line immediately to stdout.
- Subscribes to /run/user/1000/jarvis/events.sock (Sentinel bus) and forwards SmartCard,
  service_health, quiet_mode, sentinel_enabled, reminder_tick, flow_state, and action_ack
  events cleanly to stdout.
- Subscribes to /run/user/1000/jarvis/click_events.sock (human_override.py) and forwards
  physical click coordinates to stdout for self-advancing GuidanceCanvas walkthroughs.
- Syncs Omarchy's active theme colors (~/.local/state/omarchy/current/theme/colors.toml) into QML.
- Routes commands from QML stdin:
  - {"copy_clipboard": "<text>"} -> non-blocking wl-copy + emits {"type": "toast_copied", "ok": true}
  - {"open_path": "<path_or_url>"} -> detached xdg-open
  - {"card_action": "<action>", "card_id": "...", "value": "..."} -> canonical events.sock action callback
  - {"lasso_roi": {"x":..,"y":..,"w":..,"h":..,"mode":"region|point"}} -> wake.sock + events.sock
  - {"toggle_quiet": ...} / {"toggle_sentinel": ...} -> events.sock (+ wake.sock)
  - {"shadow_pip_active": true|false} -> screencast.sock wake_shadow_pip / sleep_shadow_pip (2 fps)
  - {"walkthrough_state": {"active": bool, ...}} -> updates walkthrough_active.json
  - {"walkthrough_advance": {...}} -> events.sock
  - {"calibrate_mic": true} -> wake.sock + events.sock (+ calibration status toast)
  - {"close_shadow": "<addr_or_query>"} -> wake.sock (or hyprctl closewindow fallback)
  - All other commands -> forwarded to /run/user/1000/jarvis/wake.sock
"""
from __future__ import annotations

import asyncio
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import tomllib
from pathlib import Path
from typing import Any, Callable, Optional

RUNTIME_DIR = Path("/run/user/1000/jarvis")
HUD_SOCK = RUNTIME_DIR / "hud.sock"
WAKE_SOCK = RUNTIME_DIR / "wake.sock"
EVENTS_SOCK = RUNTIME_DIR / "events.sock"
CLICK_EVENT_SOCK = RUNTIME_DIR / "click_events.sock"
SCREENCAST_SOCK = RUNTIME_DIR / "screencast.sock"
WALKTHROUGH_ACTIVE_FILE = RUNTIME_DIR / "walkthrough_active.json"
SHADOW_PIP_LATEST = Path("/dev/shm/jarvis_shadow_pip.jpg")
SHADOW_PIP_META = Path("/dev/shm/jarvis_shadow_pip_meta.json")
THEME_COLORS_PATH = Path.home() / ".local" / "state" / "omarchy" / "current" / "theme" / "colors.toml"

SMARTCARD_EVENT_ACTIONS = frozenset(
    {"confirm", "cancel", "open", "snooze", "dismiss", "summon", "undo"}
)

_ACTION_ALIASES = {
    "approve": "confirm",
    "send": "confirm",
    "do_it": "confirm",
    "cancel_watcher": "cancel",
    "revert": "undo",
    "revert_agy": "undo",
    "summon_shadow": "summon",
    "open_path": "open",
    "hide": "dismiss",
}

_HANDLERS: dict[str, list[Callable[[dict[str, Any]], None]]] = {}
_HANDLER_LOCK = threading.Lock()
_PIP_TICK = 0


def register_action_handler(action: str, handler: Callable[[dict[str, Any]], None]) -> None:
    """Register an in-process handler for a SmartCard/HUD action (used by embeds & tests)."""
    key = normalize_action_name(action)
    with _HANDLER_LOCK:
        _HANDLERS.setdefault(key, []).append(handler)


def clear_action_handlers() -> None:
    with _HANDLER_LOCK:
        _HANDLERS.clear()


def normalize_action_name(raw: str) -> str:
    name = str(raw or "").strip().lower()
    return _ACTION_ALIASES.get(name, name)


def _emit(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


def _read_theme_payload() -> dict[str, str]:
    defaults = {
        "type": "theme",
        "bg": "#101315",
        "fg": "#cacccc",
        "muted": "#6e747a",
        "accent": "#798186",
        "danger": "#de6145",
    }
    if not THEME_COLORS_PATH.exists():
        return defaults
    try:
        data = tomllib.loads(THEME_COLORS_PATH.read_text(encoding="utf-8"))
        return {
            "type": "theme",
            "bg": str(data.get("background") or defaults["bg"]),
            "fg": str(data.get("foreground") or defaults["fg"]),
            "muted": str(data.get("muted") or data.get("dark_foreground") or defaults["muted"]),
            "accent": str(data.get("accent") or defaults["accent"]),
            "danger": str(data.get("bright_red") or data.get("red") or defaults["danger"]),
        }
    except Exception:
        return defaults


def _theme_mtime() -> float:
    try:
        return THEME_COLORS_PATH.stat().st_mtime if THEME_COLORS_PATH.exists() else 0.0
    except OSError:
        return 0.0


async def _watch_theme(stop: asyncio.Event, initial_mtime: float = -1.0) -> None:
    last_mtime = initial_mtime
    while not stop.is_set():
        mtime = _theme_mtime()
        if mtime != last_mtime:
            last_mtime = mtime
            _emit(_read_theme_payload())
        try:
            await asyncio.wait_for(stop.wait(), timeout=3.0)
        except asyncio.TimeoutError:
            pass


def _reap_async(proc: subprocess.Popen[Any]) -> None:
    threading.Thread(target=proc.wait, daemon=True).start()


def _copy_to_clipboard(text: str) -> bool:
    try:
        proc = subprocess.Popen(
            ["wl-copy"],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        if proc.stdin is not None:
            proc.stdin.write(text.encode("utf-8"))
            proc.stdin.close()
        _reap_async(proc)
        return True
    except OSError:
        return False


def _open_path_detached(target: str) -> bool:
    cleaned = target.strip()
    if not cleaned:
        return False
    try:
        proc = subprocess.Popen(
            ["xdg-open", cleaned],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        _reap_async(proc)
        return True
    except OSError:
        return False


def _send_unix_line(sock_path: Path, raw_line: str, *, timeout: float = 0.25) -> bool:
    if not sock_path.exists():
        return False
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(timeout)
            sock.connect(str(sock_path))
            sock.sendall((raw_line.strip() + "\n").encode("utf-8"))
        return True
    except OSError:
        return False


def _send_unix_rpc(sock_path: Path, payload: dict[str, Any], *, timeout: float = 0.5) -> Optional[dict[str, Any]]:
    if not sock_path.exists():
        return None
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(timeout)
            sock.connect(str(sock_path))
            sock.sendall((json.dumps(payload) + "\n").encode("utf-8"))
            data = b""
            while b"\n" not in data and len(data) < 65536:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                data += chunk
        if not data:
            return None
        line = data.split(b"\n", 1)[0].decode("utf-8", errors="ignore").strip()
        return json.loads(line) if line else None
    except (OSError, json.JSONDecodeError):
        return None


def _forward_to_wake_sock(raw_line: str) -> bool:
    return _send_unix_line(WAKE_SOCK, raw_line)


def _forward_to_events_sock(payload: dict[str, Any]) -> bool:
    return _send_unix_line(EVENTS_SOCK, json.dumps(payload))


def build_action_event(
    action: str,
    *,
    card_id: str = "",
    value: Any = "",
    payload: Optional[dict[str, Any]] = None,
    source: str = "hud",
) -> dict[str, Any]:
    """Build canonical @sentinel events.sock action callback payload."""
    act = normalize_action_name(action)
    body: dict[str, Any] = dict(payload) if isinstance(payload, dict) else {}
    if value not in ("", None):
        if act == "open" and "url" not in body:
            body["url"] = str(value)
        elif act == "snooze" and "minutes" not in body:
            try:
                body["minutes"] = int(float(value))
            except (TypeError, ValueError):
                body["minutes"] = 5
        elif act == "summon" and "workspace" not in body:
            body["workspace"] = str(value)
        elif act == "undo" and "undo_id" not in body:
            body["undo_id"] = str(value)
        else:
            body.setdefault("value", value)
    return {
        "type": "action",
        "action": act,
        "card_id": str(card_id or ""),
        "ts": time.time(),
        "source": source,
        "payload": body,
    }


def route_smartcard_action(
    action: str,
    *,
    card_id: str = "",
    value: Any = "",
    payload: Optional[dict[str, Any]] = None,
    source: str = "hud",
) -> dict[str, Any]:
    """Route a SmartCard action callback to events.sock + registered handlers."""
    event = build_action_event(action, card_id=card_id, value=value, payload=payload, source=source)
    act = event["action"]

    sent_events = _forward_to_events_sock(event)
    sent_wake = False
    if act in ("summon", "undo", "cancel"):
        sent_wake = _forward_to_wake_sock(json.dumps(event))

    if act == "open":
        target = str(event["payload"].get("url") or event["payload"].get("path") or value or "").strip()
        if target:
            _open_path_detached(target)

    with _HANDLER_LOCK:
        handlers = list(_HANDLERS.get(act, [])) + list(_HANDLERS.get("*", []))
    for fn in handlers:
        try:
            fn(event)
        except Exception:
            pass

    return {
        "event": event,
        "sent_events": sent_events,
        "sent_wake": sent_wake,
        "handler_count": len(handlers),
    }


def parse_events_sock_payload(raw_line: str) -> Optional[dict[str, Any]]:
    """Validate and normalize an incoming NDJSON line from events.sock or hud.sock."""
    text = raw_line.strip()
    if not text:
        return None
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None

    msg_type = str(obj.get("type") or "")
    if msg_type == "card":
        norm = dict(obj)
        variant = str(norm.get("variant") or norm.get("kind") or "info").lower()
        norm["variant"] = variant
        if "progress" in norm and norm["progress"] is not None:
            try:
                norm["progress"] = max(0.0, min(1.0, float(norm["progress"])))
            except (TypeError, ValueError):
                norm["progress"] = -1.0
        elif "percent" in norm and norm["percent"] is not None:
            try:
                norm["progress"] = max(0.0, min(1.0, float(norm["percent"]) / 100.0))
            except (TypeError, ValueError):
                pass
        if variant == "confirm" and not norm.get("accent"):
            norm["accent"] = "amber"
        if variant == "confirm" and not norm.get("actions"):
            norm["actions"] = [
                {"id": "confirm", "label": "Confirm", "style": "primary"},
                {"id": "cancel", "label": "Cancel", "style": "danger"},
            ]
        return norm

    return obj


def _set_walkthrough_active_file(state: dict[str, Any]) -> bool:
    """Write or clear /run/user/1000/jarvis/walkthrough_active.json for human_override.py."""
    active = bool(state.get("active", False))
    try:
        if active:
            WALKTHROUGH_ACTIVE_FILE.parent.mkdir(parents=True, exist_ok=True)
            tmp = WALKTHROUGH_ACTIVE_FILE.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(
                    {
                        "active": True,
                        "walkthrough_id": str(state.get("walkthrough_id") or state.get("id") or ""),
                        "step_index": int(state.get("step_index", 0)),
                        "total_steps": int(state.get("total_steps", 0)),
                        "ts": time.time(),
                    }
                ),
                encoding="utf-8",
            )
            os.replace(tmp, WALKTHROUGH_ACTIVE_FILE)
        else:
            if WALKTHROUGH_ACTIVE_FILE.exists():
                WALKTHROUGH_ACTIVE_FILE.unlink()
        return True
    except OSError:
        return False


def _read_shadow_pip_status(meta_path: Optional[Path] = None, frame_path: Optional[Path] = None) -> dict[str, Any]:
    global _PIP_TICK
    _PIP_TICK += 1
    mpath = Path(meta_path) if meta_path is not None else SHADOW_PIP_META
    fpath = Path(frame_path) if frame_path is not None else SHADOW_PIP_LATEST
    meta: dict[str, Any] = {}
    if mpath.exists():
        try:
            meta = json.loads(mpath.read_text(encoding="utf-8"))
        except Exception:
            meta = {}
    available = bool(meta.get("available", fpath.exists())) and fpath.exists()
    return {
        "type": "shadow_pip_meta",
        "path": str(meta.get("path") or fpath),
        "available": available,
        "stale": bool(meta.get("stale", False)),
        "window_count": int(meta.get("window_count", 0)),
        "tick": _PIP_TICK,
    }


def _handle_shadow_pip_toggle(active: bool, fps: float = 2.0) -> dict[str, Any]:
    if active:
        resp = _send_unix_rpc(
            SCREENCAST_SOCK,
            {"cmd": "wake_shadow_pip", "fps": float(fps), "ttl_s": 25.0},
            timeout=0.5,
        )
        if resp and isinstance(resp.get("meta"), dict):
            m = resp["meta"]
            global _PIP_TICK
            _PIP_TICK += 1
            payload = {
                "type": "shadow_pip_meta",
                "path": str(m.get("path") or SHADOW_PIP_LATEST),
                "available": bool(m.get("available", False)),
                "stale": bool(m.get("stale", False)),
                "window_count": int(m.get("window_count", 0)),
                "tick": _PIP_TICK,
            }
        else:
            payload = _read_shadow_pip_status()
        _emit(payload)
        return payload

    _send_unix_line(SCREENCAST_SOCK, json.dumps({"cmd": "sleep_shadow_pip"}), timeout=0.2)
    payload = {"type": "shadow_pip_meta", "path": str(SHADOW_PIP_LATEST), "available": False, "active": False, "tick": _PIP_TICK}
    return payload


def _handle_lasso_roi(roi_obj: dict[str, Any]) -> dict[str, Any]:
    x = max(0, int(round(float(roi_obj.get("x", 0)))))
    y = max(0, int(round(float(roi_obj.get("y", 0)))))
    w = max(1, int(round(float(roi_obj.get("w", 1)))))
    h = max(1, int(round(float(roi_obj.get("h", 1)))))
    mode = str(roi_obj.get("mode") or "region").lower()
    if mode not in ("region", "point"):
        mode = "region"
    event = {
        "type": "lasso_roi",
        "x": x,
        "y": y,
        "w": w,
        "h": h,
        "roi": [x, y, w, h],
        "mode": mode,
        "ts": time.time(),
        "source": "hud",
    }
    _forward_to_wake_sock(json.dumps(event))
    _forward_to_events_sock(event)
    return event


def handle_stdin_command(raw_line: str) -> str:
    """Inspect a single line from QML stdin and execute or forward it."""
    text = raw_line.strip()
    if not text:
        return "noop"

    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        _forward_to_wake_sock(text)
        return "forward"

    if isinstance(obj, dict):
        if "copy_clipboard" in obj:
            ok = _copy_to_clipboard(str(obj.get("copy_clipboard") or ""))
            _emit({"type": "toast_copied", "ok": ok})
            return "copy_clipboard"

        if "open_path" in obj:
            _open_path_detached(str(obj.get("open_path") or ""))
            return "open_path"

        if "card_action" in obj or obj.get("type") == "action":
            action_name = str(obj.get("card_action") or obj.get("action") or "")
            card_id = str(obj.get("card_id") or "")
            value = obj.get("value", "")
            extra = obj.get("payload") if isinstance(obj.get("payload"), dict) else None
            route_smartcard_action(action_name, card_id=card_id, value=value, payload=extra, source="hud")
            return "card_action"

        if "lasso_roi" in obj and isinstance(obj["lasso_roi"], dict):
            _handle_lasso_roi(obj["lasso_roi"])
            return "lasso_roi"

        if "toggle_quiet" in obj:
            val = obj.get("toggle_quiet")
            enabled = val if isinstance(val, bool) else obj.get("enabled")
            ev: dict[str, Any] = {"type": "quiet_mode", "ts": time.time(), "source": "hud"}
            if isinstance(enabled, bool):
                ev["enabled"] = enabled
            _forward_to_events_sock(ev)
            _forward_to_wake_sock(text)
            return "forward"

        if "toggle_sentinel" in obj:
            val = obj.get("toggle_sentinel")
            enabled = val if isinstance(val, bool) else obj.get("enabled")
            ev = {"type": "sentinel_enabled", "ts": time.time(), "source": "hud"}
            if isinstance(enabled, bool):
                ev["enabled"] = enabled
            _forward_to_events_sock(ev)
            return "toggle_sentinel"

        if "shadow_pip_active" in obj:
            _handle_shadow_pip_toggle(bool(obj.get("shadow_pip_active")), fps=float(obj.get("fps", 2.0)))
            return "shadow_pip_active"

        if "peek_shadow" in obj:
            _forward_to_wake_sock(text)
            _handle_shadow_pip_toggle(True, fps=2.0)
            return "forward"

        if "close_shadow" in obj:
            query = str(obj.get("close_shadow") or "").strip()
            sent = _forward_to_wake_sock(text)
            if not sent and query.startswith("0x"):
                try:
                    proc = subprocess.Popen(
                        ["hyprctl", "dispatch", "closewindow", f"address:{query}"],
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        start_new_session=True,
                    )
                    _reap_async(proc)
                except OSError:
                    pass
            return "close_shadow"

        if "walkthrough_state" in obj and isinstance(obj["walkthrough_state"], dict):
            _set_walkthrough_active_file(obj["walkthrough_state"])
            return "walkthrough_state"

        if "walkthrough_advance" in obj and isinstance(obj["walkthrough_advance"], dict):
            wt = dict(obj["walkthrough_advance"])
            wt.setdefault("type", "walkthrough_advance")
            wt.setdefault("ts", time.time())
            wt.setdefault("source", "hud")
            _forward_to_events_sock(wt)
            return "walkthrough_advance"

        if "calibrate_mic" in obj:
            _emit({"type": "calibration_state", "calibrating": True, "status": "Listening 10s..."})
            _forward_to_wake_sock(json.dumps({"calibrate_mic": True, "duration_s": 10.0, "source": "hud"}))
            return "calibrate_mic"

    _forward_to_wake_sock(text)
    return "forward"


async def _watch_stdin(stop: asyncio.Event) -> None:
    loop = asyncio.get_running_loop()
    reader = asyncio.StreamReader()
    protocol = asyncio.StreamReaderProtocol(reader)
    try:
        await loop.connect_read_pipe(lambda: protocol, sys.stdin)
    except Exception:
        return
    while not stop.is_set():
        line = await reader.readline()
        if not line:
            break
        text = line.decode("utf-8", errors="ignore").strip()
        if text:
            await asyncio.to_thread(handle_stdin_command, text)


async def _subscribe_ndjson_socket(
    sock_path: Path,
    stop: asyncio.Event,
    *,
    on_connect_send: Optional[dict[str, Any]] = None,
    parser: Callable[[str], Optional[dict[str, Any]]] = parse_events_sock_payload,
) -> None:
    """Passively subscribe to a Unix NDJSON broadcast socket and emit lines to stdout."""
    while not stop.is_set():
        if not sock_path.exists():
            try:
                await asyncio.wait_for(stop.wait(), timeout=1.5)
            except asyncio.TimeoutError:
                pass
            continue

        writer: Optional[asyncio.StreamWriter] = None
        try:
            reader, writer = await asyncio.open_unix_connection(str(sock_path))
            if on_connect_send is not None:
                writer.write((json.dumps(on_connect_send) + "\n").encode("utf-8"))
                await writer.drain()
            while not stop.is_set():
                line = await reader.readline()
                if not line:
                    break
                text = line.decode("utf-8", errors="ignore").strip()
                if not text:
                    continue
                parsed = parser(text)
                if parsed is not None:
                    _emit(parsed)
        except Exception:
            pass
        finally:
            if writer is not None:
                writer.close()
                try:
                    await writer.wait_closed()
                except Exception:
                    pass

        try:
            await asyncio.wait_for(stop.wait(), timeout=1.5)
        except asyncio.TimeoutError:
            pass


async def handle_client(
    reader: asyncio.StreamReader, writer: asyncio.StreamWriter
) -> None:
    try:
        while True:
            line = await reader.readline()
            if not line:
                break
            text = line.decode("utf-8", errors="ignore").strip()
            if not text:
                continue
            parsed = parse_events_sock_payload(text)
            if parsed is None:
                continue
            _emit(parsed)
    except Exception:
        pass
    finally:
        writer.close()
        try:
            await writer.wait_closed()
        except Exception:
            pass


async def main() -> None:
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    if HUD_SOCK.exists():
        try:
            HUD_SOCK.unlink()
        except OSError:
            pass

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop.set)
        except NotImplementedError:
            pass

    server = await asyncio.start_unix_server(handle_client, path=str(HUD_SOCK))
    os.chmod(HUD_SOCK, 0o600)
    _emit({"type": "bridge_ready", "sock": str(HUD_SOCK)})
    initial_mtime = _theme_mtime()
    _emit(_read_theme_payload())
    await asyncio.to_thread(_forward_to_wake_sock, json.dumps({"request_status": True}))

    theme_task = asyncio.create_task(_watch_theme(stop, initial_mtime=initial_mtime))
    stdin_task = asyncio.create_task(_watch_stdin(stop))
    events_task = asyncio.create_task(
        _subscribe_ndjson_socket(EVENTS_SOCK, stop, on_connect_send={"type": "get_state"})
    )
    click_task = asyncio.create_task(
        _subscribe_ndjson_socket(CLICK_EVENT_SOCK, stop, on_connect_send=None)
    )
    try:
        async with server:
            await stop.wait()
    finally:
        for t in (theme_task, stdin_task, events_task, click_task):
            t.cancel()
        if HUD_SOCK.exists():
            try:
                HUD_SOCK.unlink()
            except OSError:
                pass


if __name__ == "__main__":
    asyncio.run(main())

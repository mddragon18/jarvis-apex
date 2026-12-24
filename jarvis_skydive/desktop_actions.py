"""Context-aware, mouse-flick-safe Wayland desktop actions for Jarvis Apex.

Implements:
- `switch_workspace_with_snapshot(workspace)`: `hl.dsp.focus` + 80ms settle + full window & matched MPRIS snapshot.
- `desktop_act(...)`:
  - `click` / `double_click` / `right_click`: wired to `begin_foreground_cua`, Quickshell `GhostCursor`,
    `<20ms` physical mouse-flick (`check_cua_yielded`) & `PANIC_FLAG` abort, `hl.dsp.cursor.move`,
    and a persistent virtual `evdev.UInput` pointer (`jarvis-virtual-pointer`).
  - `key` / `type`: clean Wayland keyboard dispatch via `wtype` with shell-injection guard.
  - `play_media`: window-scoped Tier-1 MPRIS (matched by PID/class, verified via `PlaybackStatus`)
    with Tier-2 Skydive++ visual Play-button / `k` / `space` fallback + PipeWire audio stream check.
"""
from __future__ import annotations

import asyncio
import json
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Optional

import evdev
from evdev import UInput, ecodes

from jarvis_skydive.action_verifier import (
    capture_action_snapshot_async,
    verify_action_change,
)
from jarvis_skydive.human_override import (
    PANIC_FLAG,
    begin_foreground_cua,
    check_cua_yielded,
    end_foreground_cua,
    send_hud,
)
from jarvis_skydive.perception_3speed import match_element, perceive
from jarvis_skydive.undo_ledger import record_undo

_MEDIA_CLASS_HINTS = (
    "brave",
    "chromium",
    "chrome",
    "firefox",
    "zen",
    "mpv",
    "vlc",
    "spotify",
    "celluloid",
    "totem",
    "haruna",
    "elisa",
    "strawberry",
)

_DANGEROUS_TYPE_PATTERNS = (
    re.compile(r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f\b"),
    re.compile(r"\bmkfs\b"),
    re.compile(r"\bdd\s+if="),
    re.compile(r"\bcurl\b.*\|\s*(?:ba)?sh\b"),
    re.compile(r"\bwget\b.*\|\s*(?:ba)?sh\b"),
    re.compile(r":\(\)\s*\{"),
)

_IRREVERSIBLE_CLICK_RE = re.compile(
    r"\b(?:checkout|check\s+out|place\s+order|complete\s+purchase|buy\s+now|"
    r"confirm\s+payment|pay\s+now|submit\s+payment|delete\s+forever|"
    r"permanently\s+delete|delete\s+account|send\s+email|send\s+message)\b",
    re.IGNORECASE,
)


def _speed_to_verify_method(speed_used: str) -> str:
    s = (speed_used or "").lower()
    if "cdp" in s:
        return "cdp"
    if "atspi" in s:
        return "atspi"
    if "visual" in s or "ocr" in s or "icon" in s or "omni" in s:
        return "omniparser"
    if "cloud" in s:
        return "cloud_ground"
    return "coords"


async def _check_safety_gate_for_click(label: str, query: str, action: str) -> Optional[dict[str, Any]]:
    """Optional guarded hook into `jarvis_brain.safety_gate` for irreversible clicks."""
    combined = f"{label} {query}".strip()
    if not combined or not _IRREVERSIBLE_CLICK_RE.search(combined):
        return None
    try:
        from jarvis_brain import safety_gate  # type: ignore[import-not-found]
    except ImportError:
        return None
    except Exception:
        return None

    gate_fn = getattr(safety_gate, "request_confirmation", None)
    if callable(gate_fn):
        try:
            decision = await gate_fn(
                action_type=f"desktop_{action}",
                title="Confirm Action",
                body=f"Click '{combined[:64]}'?",
                meta={"label": label, "query": query, "action": action},
            )
            allowed = bool(getattr(decision, "allowed", True))
            reason = str(getattr(decision, "reason", "denied"))
            if not allowed:
                return {
                    "ok": False,
                    "verified_change": False,
                    "blocked_by_safety_gate": True,
                    "method": "safety_gate",
                    "error": f"Blocked by safety gate ({reason})",
                    "gate_reason": reason,
                }
            return None
        except Exception:
            return {
                "ok": False,
                "verified_change": False,
                "blocked_by_safety_gate": True,
                "method": "safety_gate",
                "error": "Blocked by safety gate (gate error; fail-closed)",
            }

    fallback_fn = getattr(safety_gate, "check_action", None) or getattr(safety_gate, "require_confirmation", None)
    if not callable(fallback_fn):
        return None
    try:
        res = fallback_fn(
            action_kind=f"desktop_{action}",
            summary=f"Click '{combined[:64]}'",
            risk="irreversible_click",
        )
        if asyncio.iscoroutine(res):
            res = await res
        if isinstance(res, dict) and not res.get("allowed", res.get("approved", True)):
            return {
                "ok": False,
                "verified_change": False,
                "blocked_by_safety_gate": True,
                "method": "safety_gate",
                "error": str(res.get("reason") or "Blocked by safety gate (confirmation denied/pending)"),
            }
        if res is False:
            return {
                "ok": False,
                "verified_change": False,
                "blocked_by_safety_gate": True,
                "method": "safety_gate",
                "error": "Blocked by safety gate (confirmation denied)",
            }
    except Exception:
        return None
    return None


async def _cloud_ground_query(query: str, *, active_win: Optional[dict[str, Any]] = None) -> Optional[dict[str, Any]]:
    """Locate an unlabeled icon or element via Speed-3 `cloud_vision.locate_element`."""
    try:
        from jarvis_skydive import cloud_vision
        from jarvis_skydive.screencast_ring import capture_fresh_frame

        win = active_win if active_win is not None else _hypr_json("activewindow")
        blocked, reason = cloud_vision.should_block_cloud_vision(win)
        if blocked:
            return {"ok": False, "privacy_blocked": True, "reason": reason}
        img_path, meta = await asyncio.to_thread(capture_fresh_frame, 400.0)
        crop_jpg, crop_info = await asyncio.to_thread(
            cloud_vision.prepare_crop_jpeg,
            img_path,
            scope="active",
            active_win=win,
            meta=meta,
        )
        return await cloud_vision.locate_element(
            crop_jpg,
            query,
            crop_info=crop_info,
            active_win=win,
        )
    except Exception:
        return None

_VIRTUAL_POINTER: Optional[UInput] = None


def _get_virtual_pointer() -> UInput:
    """Lazy persistent virtual mouse excluded by `human_override._VIRTUAL_NAME_HINTS`."""
    global _VIRTUAL_POINTER
    if _VIRTUAL_POINTER is None:
        _VIRTUAL_POINTER = UInput(
            {
                ecodes.EV_KEY: [ecodes.BTN_LEFT, ecodes.BTN_RIGHT, ecodes.BTN_MIDDLE],
                ecodes.EV_REL: [ecodes.REL_X, ecodes.REL_Y, ecodes.REL_WHEEL],
            },
            name="jarvis-virtual-pointer",
        )
        # Allow libinput/Hyprland one-time device attach settle
        time.sleep(0.10)
    return _VIRTUAL_POINTER


def _hypr_json(subcmd: str) -> Any:
    out = subprocess.check_output(["hyprctl", subcmd, "-j"], timeout=1.5, text=True)
    return json.loads(out)


def _hypr_dispatch(expr: str) -> str:
    return subprocess.check_output(["hyprctl", "dispatch", expr], timeout=1.5, text=True).strip()


def _panic_recent(window_s: float = 2.0) -> bool:
    if not PANIC_FLAG.exists():
        return False
    try:
        data = json.loads(PANIC_FLAG.read_text(encoding="utf-8"))
        return (time.time() - float(data.get("ts", 0.0))) < window_s
    except Exception:
        return False


def _list_mpris_players() -> list[dict[str, Any]]:
    """Inspect all user D-Bus MPRIS2 players with PID and PlaybackStatus."""
    if not shutil.which("busctl"):
        return []
    try:
        out = subprocess.check_output(["busctl", "--user", "list", "--no-legend"], timeout=1.0, text=True)
    except Exception:
        return []

    players: list[dict[str, Any]] = []
    for line in out.splitlines():
        parts = line.split()
        if not parts or not parts[0].startswith("org.mpris.MediaPlayer2."):
            continue
        bus = parts[0]
        pid = 0
        if len(parts) >= 2 and parts[1].isdigit():
            pid = int(parts[1])
        m = re.search(r"instance(\d+)", bus)
        if not pid and m:
            pid = int(m.group(1))
        status = _mpris_get_status(bus)
        players.append({"bus": bus, "pid": pid, "status": status})
    return players


def _mpris_get_status(bus: str) -> str:
    try:
        out = subprocess.check_output(
            [
                "busctl",
                "--user",
                "get-property",
                bus,
                "/org/mpris/MediaPlayer2",
                "org.mpris.MediaPlayer2.Player",
                "PlaybackStatus",
            ],
            timeout=0.8,
            text=True,
        ).strip()
        # Format: s "Playing"
        m = re.search(r'"([^"]+)"', out)
        return m.group(1) if m else out
    except Exception:
        return ""


def _mpris_call_bus(bus: str, method: str) -> bool:
    try:
        subprocess.run(
            [
                "busctl",
                "--user",
                "call",
                bus,
                "/org/mpris/MediaPlayer2",
                "org.mpris.MediaPlayer2.Player",
                method,
            ],
            timeout=1.0,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return True
    except Exception:
        return False


def _match_mpris_to_window(win: dict[str, Any], players: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """Match an MPRIS player to a specific window by PID first, then class hint."""
    win_pid = int(win.get("pid", 0) or 0)
    win_cls = (win.get("class") or "").lower()

    # 1. Exact PID match
    if win_pid > 0:
        for p in players:
            if p.get("pid") == win_pid or f"instance{win_pid}" in p.get("bus", ""):
                return p

    # 2. Browser / media class match
    class_tokens: list[str] = []
    if any(b in win_cls for b in ("brave", "chromium", "chrome")):
        class_tokens = ["chromium", "brave", "chrome"]
    elif "firefox" in win_cls or "zen" in win_cls:
        class_tokens = ["firefox", "zen", "mozilla"]
    elif win_cls:
        class_tokens = [win_cls.split(".")[-1]]

    for p in players:
        bus_l = p.get("bus", "").lower()
        if any(tok and tok in bus_l for tok in class_tokens):
            return p
    return None


def _has_running_audio_stream(prefer_pid: int = 0) -> bool:
    """Check PipeWire `pw-dump` for an active `Stream/Output/Audio` in state `running`."""
    if not shutil.which("pw-dump"):
        return False
    try:
        raw = subprocess.check_output(["pw-dump"], timeout=1.5, text=True)
        objs = json.loads(raw)
    except Exception:
        return False

    any_running = False
    for obj in objs:
        if obj.get("type") != "PipeWire:Interface:Node":
            continue
        info = obj.get("info") or {}
        if info.get("state") != "running":
            continue
        props = info.get("props") or {}
        if props.get("media.class") != "Stream/Output/Audio":
            continue
        app_name = str(props.get("application.name", "") or "").lower()
        # Ignore Jarvis's own TTS playback stream
        if "jarvis" in app_name or "phonon" in app_name or "pw-play" in app_name:
            continue
        any_running = True
        if prefer_pid and str(props.get("application.process.id", "")) == str(prefer_pid):
            return True
    return any_running


def get_workspace_windows(workspace_id: Optional[int] = None) -> tuple[int, list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (workspace_id, windows_on_ws, mpris_players)."""
    if workspace_id is None or workspace_id <= 0:
        aw = _hypr_json("activeworkspace")
        workspace_id = int(aw.get("id", 1)) if isinstance(aw, dict) else 1

    active_win = _hypr_json("activewindow")
    focused_addr = active_win.get("address", "") if isinstance(active_win, dict) else ""
    clients = _hypr_json("clients")
    players = _list_mpris_players()

    windows: list[dict[str, Any]] = []
    if isinstance(clients, list):
        for c in clients:
            ws = c.get("workspace") or {}
            if ws.get("id") != workspace_id:
                continue
            w = {
                "address": c.get("address", ""),
                "class": c.get("class", ""),
                "title": c.get("title", ""),
                "pid": c.get("pid", 0),
                "at": c.get("at", [0, 0]),
                "size": c.get("size", [0, 0]),
                "focused": c.get("address", "") == focused_addr,
            }
            matched = _match_mpris_to_window(w, players)
            if matched:
                w["mpris_bus"] = matched["bus"]
                w["mpris_status"] = matched["status"]
            windows.append(w)

    return workspace_id, windows, players


def _safe_active_window_address() -> str:
    try:
        aw = _hypr_json("activewindow")
        if isinstance(aw, dict):
            return str(aw.get("address") or "")
    except Exception:
        pass
    return ""


def switch_workspace_with_snapshot(workspace: int) -> dict[str, Any]:
    """Switch Hyprland to workspace N via `hl.dsp.focus`, settle 80ms, and return windows + MPRIS snapshot."""
    ws_num = int(workspace)
    prev_ws: Optional[int] = None
    try:
        aw = _hypr_json("activeworkspace")
        if isinstance(aw, dict) and aw.get("id") is not None:
            prev_ws = int(aw["id"])
    except Exception:
        prev_ws = None

    reply = _hypr_dispatch(f'hl.dsp.focus({{ workspace = "{ws_num}" }})')
    if reply == "ok" and prev_ws is not None and prev_ws != ws_num:
        try:
            record_undo(
                "workspace_switch",
                f"Workspace {prev_ws} -> {ws_num}",
                {"prev_workspace": prev_ws},
            )
        except Exception:
            pass
    time.sleep(0.08)
    _, windows, players = get_workspace_windows(ws_num)
    return {
        "ok": reply == "ok",
        "workspace": ws_num,
        "reply": reply,
        "windows": windows,
        "mpris_players": players,
    }


def find_matching_window(
    window_query: str = "",
    *,
    clients: Optional[list[dict[str, Any]]] = None,
    active_win: Optional[dict[str, Any]] = None,
) -> Optional[dict[str, Any]]:
    """Find the active window (if `window_query` empty) or best fuzzy match on `class`/`title`."""
    if clients is None:
        raw_clients = _hypr_json("clients")
        clients = raw_clients if isinstance(raw_clients, list) else []
    if active_win is None:
        raw_aw = _hypr_json("activewindow")
        active_win = raw_aw if isinstance(raw_aw, dict) else {}

    q = (window_query or "").strip().lower()
    if not q:
        if active_win.get("address"):
            return active_win
        return clients[0] if clients else None

    q_compact = re.sub(r"[^a-z0-9]", "", q)
    q_tokens = [tok for tok in re.findall(r"[a-z0-9]+", q) if tok]
    active_addr = str(active_win.get("address") or "").lower()

    best_score = 0.0
    best_win: Optional[dict[str, Any]] = None
    for c in clients:
        if not isinstance(c, dict) or not c.get("address"):
            continue
        cls = str(c.get("class") or "").lower()
        icls = str(c.get("initialClass") or "").lower()
        title = str(c.get("title") or "").lower()
        combined = f"{cls} {icls} {title}"
        cls_compact = re.sub(r"[^a-z0-9]", "", cls)
        icls_compact = re.sub(r"[^a-z0-9]", "", icls)
        comb_compact = re.sub(r"[^a-z0-9]", "", combined)

        score = 0.0
        if cls == q or icls == q or (q_compact and (cls_compact == q_compact or icls_compact == q_compact)):
            score = 120.0
        elif q in cls or q in icls:
            score = 95.0
        elif q_compact and q_compact in comb_compact:
            score = 80.0
        elif q in title:
            score = 65.0
        elif q_tokens:
            hits = sum(1 for tok in q_tokens if tok in combined)
            if hits > 0:
                score = 45.0 * (hits / len(q_tokens))

        if score > 0.0 and str(c.get("address") or "").lower() == active_addr:
            score += 2.0
        if score > best_score:
            best_score = score
            best_win = c

    return best_win if best_score > 0.0 else None


def move_window_to_workspace(
    workspace: int,
    window_query: str = "",
    follow: bool = False,
) -> dict[str, Any]:
    """Move active or fuzzy-matched window to workspace N via Omarchy Lua `hl.dsp.window.move`."""
    ws_num = int(workspace)
    target = find_matching_window(window_query)
    if not target or not target.get("address"):
        return {
            "ok": False,
            "error": f"No window found matching {window_query!r}" if window_query else "No active window found",
            "to_workspace": str(ws_num),
        }

    addr = str(target["address"])
    ws_info = target.get("workspace") or {}
    ws_id = ws_info.get("id")
    prev_ws = str(ws_id) if (ws_id is not None and int(ws_id) > 0) else str(ws_info.get("name") or "")

    follow_lua = "true" if follow else "false"
    reply = _hypr_dispatch(
        f'hl.dsp.window.move({{ workspace = "{ws_num}", follow = {follow_lua}, window = "address:{addr}" }})'
    )
    if reply == "ok" and prev_ws and prev_ws != str(ws_num):
        try:
            label = str(target.get("class") or target.get("title") or addr)[:32]
            record_undo(
                "window_move",
                f"Move {label} ws {prev_ws} -> {ws_num}",
                {"address": addr, "prev_workspace": prev_ws},
            )
        except Exception:
            pass

    return {
        "ok": reply == "ok",
        "window": {
            "address": addr,
            "class": str(target.get("class") or ""),
            "title": str(target.get("title") or ""),
        },
        "from_workspace": prev_ws,
        "to_workspace": str(ws_num),
        "follow": bool(follow),
        "hypr_reply": reply,
    }


def _parse_desktop_entry(path: Path) -> dict[str, str]:
    """Parse `[Desktop Entry]` fields (`Name`, `Exec`, `StartupWMClass`, `Hidden`, `NoDisplay`)."""
    fields: dict[str, str] = {}
    in_entry = False
    try:
        for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("["):
                in_entry = line == "[Desktop Entry]"
                continue
            if not in_entry or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            if k in ("Name", "Exec", "StartupWMClass", "Hidden", "NoDisplay"):
                fields[k] = v.strip()
    except OSError:
        return {}
    return fields


def resolve_app_launch(app: str) -> dict[str, Any]:
    """Resolve a Linux desktop app name to its `.desktop` Exec command (or PATH binary)."""
    query = (app or "").strip()
    if not query:
        return {"ok": False, "app": app, "resolved_cmd": "", "desktop_file": "", "desktop_id": ""}

    q_low = query.lower()
    q_norm = re.sub(r"[^a-z0-9]+", " ", q_low).strip()
    q_compact = q_norm.replace(" ", "")
    q_tokens = set(q_norm.split())

    desktop_dirs = (
        Path.home() / ".local" / "share" / "applications",
        Path("/usr/share/applications"),
    )
    best_score = 0.0
    best_path: Optional[Path] = None
    best_exec = ""
    best_wm_cls = ""
    best_exec_bin = ""
    scored_candidates: list[tuple[float, str, str]] = []

    seen_ids: set[str] = set()
    for ddir in desktop_dirs:
        if not ddir.is_dir():
            continue
        for p in sorted(ddir.glob("*.desktop")):
            if p.name in seen_ids:
                continue
            seen_ids.add(p.name)
            entry = _parse_desktop_entry(p)
            exec_raw = entry.get("Exec", "")
            if not exec_raw:
                continue
            name = entry.get("Name", "")
            wm_cls = entry.get("StartupWMClass", "")

            stem_norm = re.sub(r"[^a-z0-9]+", " ", p.stem.lower()).strip()
            stem_compact = stem_norm.replace(" ", "")
            name_norm = re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()
            name_compact = name_norm.replace(" ", "")
            wm_compact = re.sub(r"[^a-z0-9]+", "", wm_cls.lower())

            # Extract primary Exec binary basename (skipping leading `env` / VAR=VAL assignments)
            exec_bin = ""
            for tok in exec_raw.split():
                t_clean = tok.strip("\"'")
                if not t_clean or t_clean == "env" or "=" in t_clean:
                    continue
                exec_bin = Path(t_clean).name.lower()
                break

            score = 0.0
            if p.stem.lower() == q_low or stem_norm == q_norm or (q_compact and stem_compact == q_compact):
                score = 120.0
            elif exec_bin and exec_bin == q_low:
                score = 118.0
            elif wm_compact and q_compact and wm_compact == q_compact:
                score = 116.0
            elif name.lower() == q_low or name_norm == q_norm or (q_compact and name_compact == q_compact):
                score = 115.0
            elif q_norm and (
                stem_norm.startswith(q_norm + " ") or name_norm.startswith(q_norm + " ")
            ):
                score = 105.0 + (len(q_compact) / max(1, len(stem_compact or name_compact)))
            elif q_tokens and q_tokens.issubset(set(stem_norm.split()) | set(name_norm.split())):
                score = 98.0 + (len(q_compact) / max(1, len(stem_compact or name_compact)))
            elif q_compact and (q_compact in stem_compact or q_compact in name_compact):
                score = 90.0 + (len(q_compact) / max(1, len(stem_compact or name_compact)))
            elif q_tokens:
                cand_tokens = set(stem_norm.split()) | set(name_norm.split())
                overlap = q_tokens & cand_tokens
                if overlap:
                    score = 75.0 * (len(overlap) / len(q_tokens))
                    if len(overlap) == len(q_tokens):
                        score += 10.0

            if score == 0.0 and q_compact and wm_compact and q_compact in wm_compact:
                score = 65.0

            if score > 0.0 and (
                entry.get("Hidden", "").lower() == "true" or entry.get("NoDisplay", "").lower() == "true"
            ):
                score -= 12.0

            if score >= 45.0:
                scored_candidates.append((score, p.name, re.sub(r"\s+%[uUfFickvmndDN](?=\s|$)", "", exec_raw).strip()))

            if score > best_score:
                best_score = score
                best_path = p
                best_exec = exec_raw
                best_wm_cls = wm_cls
                best_exec_bin = exec_bin

    if best_path is not None and best_score >= 45.0:
        cleaned_exec = re.sub(r"\s+%[uUfFickvmndDN](?=\s|$)", "", best_exec).strip()
        if not cleaned_exec and shutil.which("gtk-launch"):
            cleaned_exec = f"gtk-launch {best_path.name}"
        alts = [
            {"desktop_id": did, "cmd": cmd}
            for sc, did, cmd in sorted(scored_candidates, key=lambda x: -x[0])
            if did != best_path.name and sc >= (best_score - 15.0)
        ][:3]
        return {
            "ok": bool(cleaned_exec),
            "app": app,
            "resolved_cmd": cleaned_exec,
            "desktop_file": str(best_path),
            "desktop_id": best_path.name,
            "startup_wm_class": best_wm_cls,
            "exec_bin": best_exec_bin,
            "alternatives": alts,
        }

    for cand in (query, q_low, q_low.replace(" ", "-")):
        found = shutil.which(cand)
        if found:
            return {
                "ok": True,
                "app": app,
                "resolved_cmd": found,
                "desktop_file": "",
                "desktop_id": "",
                "startup_wm_class": "",
                "exec_bin": Path(found).name.lower(),
                "alternatives": [],
            }

    return {
        "ok": False,
        "app": app,
        "resolved_cmd": "",
        "desktop_file": "",
        "desktop_id": "",
        "startup_wm_class": "",
        "exec_bin": "",
        "alternatives": [],
    }


def _match_resolved_app_window(
    resolved: dict[str, Any],
    clients: list[dict[str, Any]],
) -> Optional[dict[str, Any]]:
    """Find an existing Hyprland window matching a resolved `.desktop` app (preferring shadow/special windows)."""
    wm = str(resolved.get("startup_wm_class") or "").strip().lower()
    did_stem = Path(str(resolved.get("desktop_id") or "")).stem.lower()
    exec_bin = str(resolved.get("exec_bin") or "").strip().lower()
    tokens = {t for t in (wm, did_stem, exec_bin) if t and len(t) >= 3}
    if not tokens:
        return None

    shadow_hit: Optional[dict[str, Any]] = None
    normal_hit: Optional[dict[str, Any]] = None
    for c in clients:
        if not isinstance(c, dict) or not c.get("address"):
            continue
        cls = str(c.get("class") or "").strip().lower()
        icls = str(c.get("initialClass") or "").strip().lower()
        if not (cls in tokens or icls in tokens or (wm and (wm == cls or wm == icls))):
            continue
        ws_name = str((c.get("workspace") or {}).get("name") or "")
        if ws_name.startswith("special:"):
            if shadow_hit is None:
                shadow_hit = c
        elif normal_hit is None:
            normal_hit = c
    return shadow_hit or normal_hit


def _safe_clients_list() -> list[dict[str, Any]]:
    try:
        raw = _hypr_json("clients")
        return [c for c in raw if isinstance(c, dict)] if isinstance(raw, list) else []
    except Exception:
        return []


def _safe_active_workspace_id() -> int:
    try:
        ws = _hypr_json("activeworkspace")
        if isinstance(ws, dict) and ws.get("id") is not None:
            return int(ws["id"])
    except Exception:
        pass
    return 1


def launch_app(app: str, workspace: int = 0) -> dict[str, Any]:
    """Resolve and launch a Linux app via Omarchy Lua `hl.dsp.exec_cmd`, handling shadow/single-instance windows."""
    resolved = resolve_app_launch(app)
    ws_num = int(workspace)
    if not resolved["ok"]:
        return {
            **resolved,
            "workspace": ws_num,
            "hypr_reply": "",
            "error": f"Could not resolve desktop app or binary for {app!r}",
        }

    target_ws = ws_num if ws_num > 0 else _safe_active_workspace_id()
    before_clients = _safe_clients_list()
    before_addrs = {str(c.get("address") or "").lower() for c in before_clients}

    # If a single-instance window of this app is already trapped in `special:jarvis`, summon it directly!
    existing = _match_resolved_app_window(resolved, before_clients)
    if existing is not None:
        ex_ws_name = str((existing.get("workspace") or {}).get("name") or "")
        if ex_ws_name.startswith("special:"):
            addr = str(existing["address"])
            mv_reply = _hypr_dispatch(
                f'hl.dsp.window.move({{ workspace = "{target_ws}", follow = false, window = "address:{addr}" }})'
            )
            _hypr_dispatch(f'hl.dsp.focus({{ window = "address:{addr}" }})')
            return {
                "ok": mv_reply == "ok",
                "verified_window": mv_reply == "ok",
                "action": "summoned_from_shadow",
                "app": app,
                "resolved_cmd": resolved["resolved_cmd"],
                "desktop_file": resolved["desktop_file"],
                "workspace": target_ws,
                "window": {
                    "address": addr,
                    "class": str(existing.get("class") or ""),
                    "title": str(existing.get("title") or ""),
                    "from_workspace": ex_ws_name,
                },
                "alternatives": resolved.get("alternatives", []),
                "hypr_reply": mv_reply,
            }

    cmd = resolved["resolved_cmd"]
    if ws_num > 0 and "--gtk-single-instance=true" in cmd:
        cmd = cmd.replace("--gtk-single-instance=true", "--gtk-single-instance=false")
    if ws_num > 0:
        expr = f'hl.dsp.exec_cmd({json.dumps(cmd)}, {{ workspace = "{ws_num}" }})'
    else:
        expr = f"hl.dsp.exec_cmd({json.dumps(cmd)})"
    reply = _hypr_dispatch(expr)

    # Briefly verify whether a new window appeared (up to ~1.9s, early-exiting immediately on spawn)
    spawned: Optional[dict[str, Any]] = None
    after_clients = before_clients
    if reply == "ok":
        for _ in range(16):
            time.sleep(0.12)
            after_clients = _safe_clients_list()
            new_wins = [
                c for c in after_clients
                if str(c.get("address") or "").lower() not in before_addrs
            ]
            if new_wins:
                spawned = new_wins[-1]
                break

    if spawned is not None:
        sws = (spawned.get("workspace") or {}).get("id") or (spawned.get("workspace") or {}).get("name")
        return {
            "ok": True,
            "verified_window": True,
            "action": "launched",
            "app": app,
            "resolved_cmd": cmd,
            "desktop_file": resolved["desktop_file"],
            "workspace": target_ws,
            "window": {
                "address": str(spawned.get("address") or ""),
                "class": str(spawned.get("class") or ""),
                "title": str(spawned.get("title") or ""),
                "workspace": sws,
            },
            "alternatives": resolved.get("alternatives", []),
            "hypr_reply": reply,
        }

    # No new window appeared — check if an existing single-instance window owns it
    existing_after = _match_resolved_app_window(resolved, after_clients)
    if existing_after is not None:
        addr = str(existing_after["address"])
        ex_ws = existing_after.get("workspace") or {}
        ex_ws_id = ex_ws.get("id")
        ex_ws_name = str(ex_ws.get("name") or ex_ws_id or "")
        if ex_ws_name.startswith("special:") or (ws_num > 0 and ex_ws_id != ws_num):
            mv_reply = _hypr_dispatch(
                f'hl.dsp.window.move({{ workspace = "{target_ws}", follow = false, window = "address:{addr}" }})'
            )
            _hypr_dispatch(f'hl.dsp.focus({{ window = "address:{addr}" }})')
            return {
                "ok": mv_reply == "ok",
                "verified_window": mv_reply == "ok",
                "action": "moved_existing_window",
                "app": app,
                "resolved_cmd": cmd,
                "desktop_file": resolved["desktop_file"],
                "workspace": target_ws,
                "window": {
                    "address": addr,
                    "class": str(existing_after.get("class") or ""),
                    "title": str(existing_after.get("title") or ""),
                    "from_workspace": ex_ws_name,
                },
                "alternatives": resolved.get("alternatives", []),
                "hypr_reply": mv_reply,
            }
        return {
            "ok": True,
            "verified_window": True,
            "action": "already_open",
            "app": app,
            "resolved_cmd": cmd,
            "desktop_file": resolved["desktop_file"],
            "workspace": ex_ws_id or ex_ws_name,
            "window": {
                "address": addr,
                "class": str(existing_after.get("class") or ""),
                "title": str(existing_after.get("title") or ""),
                "workspace": ex_ws_id or ex_ws_name,
            },
            "alternatives": resolved.get("alternatives", []),
            "hypr_reply": reply,
        }

    return {
        "ok": reply == "ok",
        "verified_window": False,
        "action": "dispatched_unverified",
        "app": app,
        "resolved_cmd": cmd,
        "desktop_file": resolved["desktop_file"],
        "workspace": ws_num,
        "alternatives": resolved.get("alternatives", []),
        "hypr_reply": reply,
        "note": "Launch dispatched, but no matching window appeared on screen yet.",
    }


def _send_wtype_keys(keys: str) -> tuple[bool, str]:
    """Send a single key or chord like `CTRL+l`, `space`, `k`, `Return` via `wtype`."""
    if not shutil.which("wtype"):
        return False, "wtype not installed"
    parts = [p.strip() for p in keys.split("+") if p.strip()]
    if not parts:
        return False, "empty keys"

    mod_map = {
        "ctrl": "ctrl",
        "control": "ctrl",
        "alt": "alt",
        "shift": "shift",
        "super": "logo",
        "meta": "logo",
        "logo": "logo",
    }
    key_alias = {
        "enter": "Return",
        "return": "Return",
        "esc": "Escape",
        "escape": "Escape",
        "space": "space",
        "tab": "Tab",
        "backspace": "BackSpace",
        "delete": "Delete",
        "up": "Up",
        "down": "Down",
        "left": "Left",
        "right": "Right",
    }

    mods: list[str] = []
    main_key = parts[-1]
    for p in parts[:-1]:
        m = mod_map.get(p.lower())
        if m:
            mods.append(m)

    cmd = ["wtype"]
    for m in mods:
        cmd.extend(["-M", m])
    mapped = key_alias.get(main_key.lower(), main_key)
    if len(mapped) == 1 and not mods:
        cmd.extend(["--", mapped])
    else:
        cmd.extend(["-k", mapped])
    for m in reversed(mods):
        cmd.extend(["-m", m])

    try:
        subprocess.run(cmd, timeout=2.0, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        return True, "wtype"
    except Exception as e:
        return False, f"wtype failed: {e}"


def _active_window_info() -> dict[str, Any]:
    """Return active Hyprland window JSON dict, or {} on failure."""
    try:
        raw = _hypr_json("activewindow")
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def type_text_safe(text: str) -> tuple[bool, str]:
    """Type text into the focused Wayland/XWayland window reliably.

    On Wayland, Chromium/Electron Ozone apps (Antigravity, VS Code, Brave, Discord)
    notoriously drop leading characters when driven by raw `wtype` virtual-keyboard
    events. Following the standard Wayland computer-use pattern, multi-character text
    uses `wl-copy` + universal paste with clipboard save/restore, falling back to
    paced `wtype -d 15` only if clipboard tooling is unavailable.
    """
    if not text:
        return False, "empty text"
    win = _active_window_info()
    is_xwayland = bool(win.get("xwayland"))
    use_clipboard = shutil.which("wl-copy") and (is_xwayland or len(text) > 1 or not text.isascii())
    if use_clipboard:
        prev_clip: Optional[bytes] = None
        if shutil.which("wl-paste"):
            try:
                proc = subprocess.run(
                    ["wl-paste", "--no-newline"],
                    timeout=0.4,
                    capture_output=True,
                )
                if proc.returncode == 0:
                    prev_clip = proc.stdout
            except Exception:
                prev_clip = None
        try:
            subprocess.run(
                ["wl-copy", "--", text],
                timeout=1.0,
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            paste_reply = ""
            try:
                paste_reply = _hypr_dispatch("o.universal_paste")
            except Exception:
                paste_reply = ""
            if paste_reply != "ok":
                if shutil.which("wtype") and not is_xwayland:
                    subprocess.run(
                        ["wtype", "-M", "ctrl", "-k", "v", "-m", "ctrl"],
                        timeout=2.0,
                        check=True,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                else:
                    _hypr_dispatch('hl.dsp.send_key_state({ mods = "CTRL", key = "V", state = "down" })')
                    time.sleep(0.05)
                    _hypr_dispatch('hl.dsp.send_key_state({ mods = "CTRL", key = "V", state = "up" })')
            # Wait past Omarchy's 50ms synthetic key-up timer + Wayland clipboard read before restoring
            time.sleep(0.14)
            return True, ("clipboard_xwayland" if is_xwayland else "clipboard_wayland")
        except Exception as exc:
            if is_xwayland:
                return False, f"clipboard_xwayland failed: {exc}"
            # Fall through to paced wtype on native Wayland if clipboard paste failed
        finally:
            if prev_clip is not None:
                try:
                    subprocess.run(
                        ["wl-copy"],
                        input=prev_clip,
                        timeout=0.6,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                except Exception:
                    pass

    if not shutil.which("wtype"):
        return False, "wtype not installed"
    try:
        subprocess.run(["wtype", "-d", "15", "--", text], timeout=5.0, check=True)
        return True, "wtype"
    except Exception as exc:
        return False, f"wtype failed: {exc}"


def _emit_yield_ring(x: int, y: int, label: str) -> None:
    send_hud({"type": "ghost_cursor", "visible": False})
    send_hud(
        {
            "type": "annotate",
            "kind": "ring",
            "x": int(x),
            "y": int(y),
            "w": 64,
            "h": 64,
            "label": f"Paused cursor — {label or 'Target'}",
            "color": "#fbbf24",
            "auto_expire_ms": 5000,
        }
    )


async def _mouse_flick_safe_click(
    x: int,
    y: int,
    *,
    button: str = "left",
    clicks: int = 1,
    label: str = "Target",
    window_address: str = "",
    clear_yielded: bool = True,
) -> dict[str, Any]:
    """Animate GhostCursor -> check yield/panic (<20ms) -> move Wayland cursor -> UInput click."""
    t0 = time.perf_counter()
    if not clear_yielded:
        pre_yield = check_cua_yielded()
        if pre_yield:
            _emit_yield_ring(x, y, label or "Target")
            end_foreground_cua()
            return {
                "ok": False,
                "yielded": True,
                "reason": "physical_mouse_yield",
                "yield_info": pre_yield,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
    begin_foreground_cua(x, y, label=label or "Target", clear_yielded=clear_yielded)
    send_hud({"type": "ghost_cursor", "visible": True, "x": x, "y": y, "label": label or "Target"})

    try:
        # 120ms ghost-cursor glide polled every 15ms for <20ms human-yield abort
        for _ in range(8):
            yielded = check_cua_yielded()
            if yielded:
                send_hud({"type": "ghost_cursor", "visible": False})
                end_foreground_cua()
                return {
                    "ok": False,
                    "yielded": True,
                    "reason": "physical_mouse_yield",
                    "yield_info": yielded,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
            if _panic_recent():
                send_hud({"type": "ghost_cursor", "visible": False})
                end_foreground_cua()
                return {
                    "ok": False,
                    "yielded": True,
                    "reason": "panic_active",
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
            await asyncio.sleep(0.015)

        if window_address:
            _hypr_dispatch(f'hl.dsp.focus({{ window = "address:{window_address}" }})')
            await asyncio.sleep(0.03)

        # Final yield gate right before click
        yielded = check_cua_yielded()
        if yielded or _panic_recent():
            send_hud({"type": "ghost_cursor", "visible": False})
            end_foreground_cua()
            return {
                "ok": False,
                "yielded": True,
                "reason": "physical_mouse_yield" if yielded else "panic_active",
                "yield_info": yielded,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        mv_reply = _hypr_dispatch(f"hl.dsp.cursor.move({{ x = {int(x)}, y = {int(y)} }})")
        await asyncio.sleep(0.02)

        btn_code = ecodes.BTN_RIGHT if button == "right" else ecodes.BTN_LEFT
        ui = _get_virtual_pointer()
        for idx in range(max(1, clicks)):
            ui.write(ecodes.EV_KEY, btn_code, 1)
            ui.syn()
            await asyncio.sleep(0.025)
            ui.write(ecodes.EV_KEY, btn_code, 0)
            ui.syn()
            if idx + 1 < clicks:
                await asyncio.sleep(0.06)

        return {
            "ok": mv_reply == "ok",
            "x": x,
            "y": y,
            "button": button,
            "clicks": clicks,
            "label": label,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    finally:
        send_hud({"type": "ghost_cursor", "visible": False})
        end_foreground_cua()


def _pick_media_window(windows: list[dict[str, Any]], window_address: str = "") -> Optional[dict[str, Any]]:
    if window_address:
        for w in windows:
            if w["address"].lower() == window_address.lower():
                return w
    # Prefer windows with a matched MPRIS player first
    for w in windows:
        if w.get("mpris_bus"):
            return w
    # Prefer browser / media classes (and YouTube/video titles)
    def _score(w: dict[str, Any]) -> int:
        s = 0
        cls = (w.get("class") or "").lower()
        title = (w.get("title") or "").lower()
        if any(h in cls for h in _MEDIA_CLASS_HINTS):
            s += 10
        if any(t in title for t in ("youtube", "vimeo", "twitch", "netflix", "video", "spotify", "mpv", "vlc")):
            s += 8
        if w.get("focused"):
            s += 2
        return s

    ranked = sorted(windows, key=_score, reverse=True)
    return ranked[0] if ranked and _score(ranked[0]) > 0 else (windows[0] if windows else None)


async def desktop_act(
    action: str,
    *,
    x: int = -1,
    y: int = -1,
    query: str = "",
    keys: str = "",
    text: str = "",
    workspace: int = 0,
    window_address: str = "",
    label: str = "",
) -> dict[str, Any]:
    """Execute a context-aware, mouse-flick-safe Wayland desktop or media action."""
    act = action.strip().lower()

    if workspace > 0:
        _hypr_dispatch(f'hl.dsp.focus({{ workspace = "{int(workspace)}" }})')
        await asyncio.sleep(0.08)

    if act in ("click", "double_click", "right_click"):
        tx, ty = int(x), int(y)
        lbl = label or query or "Target"
        verify_method = "coords"
        speed_used = ""
        used_local_speed2 = False
        active_win_for_cloud: Optional[dict[str, Any]] = None
        begin_foreground_cua(max(0, tx), max(0, ty), label=lbl, clear_yielded=True)

        if (tx < 0 or ty < 0) and query:
            if window_address:
                _hypr_dispatch(f'hl.dsp.focus({{ window = "address:{window_address}" }})')
                await asyncio.sleep(0.05)
            res = await perceive(scope="active", mode="auto")
            speed_used = res.speed_used
            active_win_for_cloud = res.active_window
            hit = match_element(res.elements, query)
            if hit:
                tx, ty = hit.cx, hit.cy
                lbl = hit.label
                verify_method = _speed_to_verify_method(res.speed_used)
                used_local_speed2 = verify_method == "omniparser"
            else:
                # Speed-3 visual grounding fallback when Speed 0/1/2 miss
                cg = await _cloud_ground_query(query, active_win=active_win_for_cloud)
                if cg and cg.get("privacy_blocked"):
                    end_foreground_cua()
                    return {
                        "ok": False,
                        "verified_change": False,
                        "privacy_blocked": True,
                        "method": "cloud_ground",
                        "error": f"Privacy shield blocked cloud grounding ({cg.get('reason', '')})",
                    }
                if not cg or not cg.get("ok") or "cx" not in cg or "cy" not in cg:
                    end_foreground_cua()
                    return {
                        "ok": False,
                        "verified_change": False,
                        "method": verify_method,
                        "error": f"Element {query!r} not found",
                        "speed_used": res.speed_used,
                    }
                tx, ty = int(cg["cx"]), int(cg["cy"])
                lbl = str(cg.get("label") or query)
                verify_method = "cloud_ground"

        if tx < 0 or ty < 0:
            end_foreground_cua()
            return {"ok": False, "verified_change": False, "error": "click requires (x, y) or query"}

        yielded_early = check_cua_yielded()
        if yielded_early:
            _emit_yield_ring(tx, ty, lbl)
            end_foreground_cua()
            return {
                "ok": False,
                "yielded": True,
                "verified_change": False,
                "reason": "physical_mouse_yield",
                "method": verify_method,
                "yield_info": yielded_early,
            }

        gate_block = await _check_safety_gate_for_click(lbl, query, act)
        if gate_block is not None:
            end_foreground_cua()
            return gate_block

        before_snap = await capture_action_snapshot_async(tx, ty)
        click_res = await _mouse_flick_safe_click(
            tx,
            ty,
            button="right" if act == "right_click" else "left",
            clicks=2 if act == "double_click" else 1,
            label=lbl,
            window_address=window_address,
            clear_yielded=False,
        )
        if click_res.get("yielded"):
            click_res["verified_change"] = False
            click_res["method"] = verify_method
            return click_res

        if click_res.get("ok"):
            ver = await verify_action_change(before_snap, delay_ms=250.0, method=verify_method)
            click_res["verified_change"] = bool(ver.get("verified_change"))
            click_res["method"] = verify_method
            click_res["verify"] = ver

            # Self-healing single retry: if local Speed-2 click produced no change,
            # retry ONCE via Speed-3 Cloud Grounding.
            if (
                not click_res["verified_change"]
                and used_local_speed2
                and query
                and act in ("click", "double_click")
            ):
                cg = await _cloud_ground_query(query, active_win=active_win_for_cloud)
                if cg and cg.get("ok") and "cx" in cg and "cy" in cg:
                    rtx, rty = int(cg["cx"]), int(cg["cy"])
                    rlbl = str(cg.get("label") or lbl)
                    before_retry = await capture_action_snapshot_async(rtx, rty)
                    retry_res = await _mouse_flick_safe_click(
                        rtx,
                        rty,
                        button="left",
                        clicks=2 if act == "double_click" else 1,
                        label=rlbl,
                        window_address=window_address,
                    )
                    if retry_res.get("ok") and not retry_res.get("yielded"):
                        ver_retry = await verify_action_change(
                            before_retry, delay_ms=250.0, method="cloud_ground"
                        )
                        retry_res["verified_change"] = bool(ver_retry.get("verified_change"))
                        retry_res["method"] = "cloud_ground"
                        retry_res["verify"] = ver_retry
                        retry_res["retried_with_cloud"] = True
                        retry_res["first_attempt"] = {
                            "x": tx,
                            "y": ty,
                            "method": verify_method,
                            "verified_change": False,
                        }
                        click_res = retry_res
                        tx, ty, lbl = rtx, rty, rlbl
                    elif retry_res.get("yielded"):
                        retry_res["verified_change"] = False
                        retry_res["method"] = "cloud_ground"
                        retry_res["retried_with_cloud"] = True
                        return retry_res
                elif cg and cg.get("privacy_blocked"):
                    click_res["cloud_retry_blocked"] = str(cg.get("reason") or "privacy_shield")
        else:
            click_res["verified_change"] = False
            click_res["method"] = verify_method

        if act == "click" and click_res.get("ok"):
            try:
                win_addr = window_address or _safe_active_window_address()
                record_undo(
                    "desktop_click",
                    f"Click {lbl} ({tx},{ty})",
                    {"window_address": win_addr, "x": tx, "y": ty},
                )
            except Exception:
                pass
        return click_res

    if act == "key":
        if not keys:
            return {"ok": False, "verified_change": False, "error": "key action requires keys"}
        if window_address:
            _hypr_dispatch(f'hl.dsp.focus({{ window = "address:{window_address}" }})')
            await asyncio.sleep(0.05)
        before_snap = await capture_action_snapshot_async(-1, -1)
        ok, method = _send_wtype_keys(keys)
        ver = (
            await verify_action_change(before_snap, delay_ms=250.0, method=method)
            if ok
            else {"ok": False, "verified_change": False, "method": method}
        )
        return {
            "ok": ok,
            "verified_change": bool(ver.get("verified_change")),
            "action": "key",
            "keys": keys,
            "method": method,
            "verify": ver,
        }

    if act == "type":
        if not text:
            return {"ok": False, "verified_change": False, "error": "type action requires text"}
        for pat in _DANGEROUS_TYPE_PATTERNS:
            if pat.search(text):
                return {"ok": False, "verified_change": False, "error": "Blocked potentially destructive command text"}
        if window_address:
            _hypr_dispatch(f'hl.dsp.focus({{ window = "address:{window_address}" }})')
            await asyncio.sleep(0.05)
        before_snap = await capture_action_snapshot_async(-1, -1)
        ok_type, type_method = await asyncio.to_thread(type_text_safe, text)
        if not ok_type:
            return {"ok": False, "verified_change": False, "method": type_method, "error": type_method}
        ver = await verify_action_change(before_snap, delay_ms=250.0, method=type_method)
        try:
            win_addr = window_address or _safe_active_window_address()
            record_undo(
                "desktop_type",
                f"Type '{text[:28]}'",
                {"window_address": win_addr, "chars": len(text)},
            )
        except Exception:
            pass
        return {
            "ok": True,
            "verified_change": bool(ver.get("verified_change")),
            "method": type_method,
            "action": "type",
            "chars": len(text),
            "verify": ver,
        }

    if act in ("close_window", "close"):
        target = None
        if window_address:
            target = {"address": window_address, "class": "", "title": ""}
        else:
            target = find_matching_window(query or label)
        if not target or not target.get("address"):
            return {
                "ok": False,
                "action": "close_window",
                "error": f"No window found matching {(query or label)!r}" if (query or label) else "No active window found",
            }
        addr = str(target["address"])
        try:
            _hypr_dispatch(f'hl.dsp.focus({{ window = "address:{addr}" }})')
            await asyncio.sleep(0.04)
            reply = _hypr_dispatch("hl.dsp.window.close()")
        except Exception as exc:
            return {
                "ok": False,
                "verified_change": False,
                "action": "close_window",
                "error": f"Failed to close window {addr}: {exc}",
            }
        await asyncio.sleep(0.15)
        try:
            remaining = _hypr_json("clients")
            still_open = any(
                isinstance(c, dict) and str(c.get("address") or "").lower() == addr.lower()
                for c in (remaining if isinstance(remaining, list) else [])
            )
        except Exception:
            still_open = False
        return {
            "ok": reply == "ok" and not still_open,
            "verified_change": not still_open,
            "action": "close_window",
            "window": {
                "address": addr,
                "class": str(target.get("class") or ""),
                "title": str(target.get("title") or ""),
            },
            "hypr_reply": reply,
        }

    if act == "play_media":
        ws_id, windows, players = get_workspace_windows(workspace if workspace > 0 else None)
        target = _pick_media_window(windows, window_address=window_address)
        if not target:
            return {"ok": False, "error": f"No media or browser window found on workspace {ws_id}", "workspace": ws_id}

        # Tier 1: Exact window-matched MPRIS (NEVER blind global loop!)
        matched_bus = target.get("mpris_bus", "")
        if matched_bus:
            status_before = _mpris_get_status(matched_bus)
            if status_before == "Playing":
                return {
                    "ok": True,
                    "method": "mpris_already_playing",
                    "workspace": ws_id,
                    "window": target["title"],
                    "bus": matched_bus,
                    "playback_status": "Playing",
                }
            _mpris_call_bus(matched_bus, "Play")
            await asyncio.sleep(0.18)
            status_after = _mpris_get_status(matched_bus)
            if status_after == "Playing":
                return {
                    "ok": True,
                    "method": "mpris_verified",
                    "workspace": ws_id,
                    "window": target["title"],
                    "bus": matched_bus,
                    "playback_status": "Playing",
                }

        # Tier 2: Focus target window -> Visual Skydive++ Play button or 'k' / 'space' -> verify
        _hypr_dispatch(f'hl.dsp.focus({{ window = "address:{target["address"]}" }})')
        await asyncio.sleep(0.10)

        method_used = ""
        res = await perceive(scope="active", mode="auto")
        hit = None
        for q in ("Play", "Play (k)", "Play video", "Resume", "Watch"):
            hit = match_element(res.elements, q)
            if hit:
                break

        if hit:
            click_res = await _mouse_flick_safe_click(
                hit.cx,
                hit.cy,
                label=hit.label,
                window_address=target["address"],
            )
            if click_res.get("yielded"):
                return click_res
            method_used = f"visual_click:{res.speed_used}"
        else:
            # Send 'k' (YouTube/HTML5 play/pause) or 'space' for desktop players
            cls_l = (target.get("class") or "").lower()
            play_key = "k" if any(b in cls_l for b in ("brave", "chromium", "chrome", "firefox", "zen")) else "space"
            _send_wtype_keys(play_key)
            method_used = f"focus_key:{play_key}"

        await asyncio.sleep(0.30)
        # Re-check MPRIS & PipeWire audio stream
        players_after = _list_mpris_players()
        matched_after = _match_mpris_to_window(target, players_after)
        mpris_status = matched_after["status"] if matched_after else ""
        audio_running = _has_running_audio_stream(prefer_pid=int(target.get("pid", 0) or 0))

        # If browser 'k' didn't start audio, try 'space' once as final fallback
        if mpris_status != "Playing" and not audio_running and method_used == "focus_key:k":
            _send_wtype_keys("space")
            method_used = "focus_key:space"
            await asyncio.sleep(0.30)
            players_after = _list_mpris_players()
            matched_after = _match_mpris_to_window(target, players_after)
            mpris_status = matched_after["status"] if matched_after else ""
            audio_running = _has_running_audio_stream(prefer_pid=int(target.get("pid", 0) or 0))

        verified = (mpris_status == "Playing") or audio_running
        return {
            "ok": verified,
            "method": method_used,
            "workspace": ws_id,
            "window": target["title"],
            "address": target["address"],
            "mpris_status": mpris_status,
            "audio_running": audio_running,
        }

    return {"ok": False, "error": f"Unknown desktop action: {action!r}"}

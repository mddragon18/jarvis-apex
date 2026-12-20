"""Universal Reversible Action Ledger for Jarvis Apex.

Persists reversible actions atomically at `/run/user/1000/jarvis/undo_stack.json`
(max 25 entries, 30-minute TTL) so voice/desktop/agy actions can be undone
cleanly in LIFO order.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, Optional

UNDO_STACK_PATH = Path("/run/user/1000/jarvis/undo_stack.json")
MAX_UNDO_ENTRIES = 25
DEFAULT_TTL_SECONDS = 1800.0  # 30 minutes


def _resolve_path(stack_path: Optional[Path]) -> Path:
    return stack_path if stack_path is not None else UNDO_STACK_PATH


def _load_entries(path: Path, *, ttl_seconds: float = DEFAULT_TTL_SECONDS) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            return []
    except Exception:
        return []

    now = time.time()
    valid: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        ts = float(item.get("ts", 0.0) or 0.0)
        if ttl_seconds > 0 and (now - ts) > ttl_seconds:
            continue
        valid.append(item)
    return valid[-MAX_UNDO_ENTRIES:]


def _save_entries(path: Path, entries: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(entries[-MAX_UNDO_ENTRIES:], indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _hypr_dispatch(expr: str) -> str:
    return subprocess.check_output(
        ["hyprctl", "dispatch", expr], timeout=1.5, text=True
    ).strip()


def _send_ctrl_z() -> tuple[bool, str]:
    if not shutil.which("wtype"):
        return False, "wtype not installed"
    try:
        subprocess.run(
            ["wtype", "-M", "ctrl", "-k", "z", "-m", "ctrl"],
            timeout=2.0,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        return True, "wtype CTRL+z"
    except Exception as exc:
        return False, f"wtype failed: {exc}"


def record_undo(
    kind: str,
    description: str,
    payload: dict[str, Any],
    *,
    stack_path: Optional[Path] = None,
    ttl_seconds: float = DEFAULT_TTL_SECONDS,
) -> dict[str, Any]:
    """Append a reversible action entry atomically to the undo ledger."""
    path = _resolve_path(stack_path)
    entries = _load_entries(path, ttl_seconds=ttl_seconds)
    entry: dict[str, Any] = {
        "id": uuid.uuid4().hex[:10],
        "ts": time.time(),
        "kind": str(kind),
        "description": str(description),
        "payload": dict(payload or {}),
    }
    entries.append(entry)
    entries = entries[-MAX_UNDO_ENTRIES:]
    _save_entries(path, entries)
    return entry


def peek_undo(
    *,
    stack_path: Optional[Path] = None,
    ttl_seconds: float = DEFAULT_TTL_SECONDS,
) -> Optional[dict[str, Any]]:
    """Return the most recent non-expired undo entry without popping it."""
    path = _resolve_path(stack_path)
    entries = _load_entries(path, ttl_seconds=ttl_seconds)
    return entries[-1] if entries else None


def list_undo(
    limit: int = 5,
    *,
    stack_path: Optional[Path] = None,
    ttl_seconds: float = DEFAULT_TTL_SECONDS,
) -> list[dict[str, Any]]:
    """Return up to `limit` most recent non-expired entries (newest first)."""
    path = _resolve_path(stack_path)
    entries = _load_entries(path, ttl_seconds=ttl_seconds)
    if limit <= 0:
        return []
    return list(reversed(entries[-limit:]))


def _execute_inverse(kind: str, payload: dict[str, Any]) -> tuple[bool, Any]:
    if kind == "workspace_switch":
        prev_ws = payload.get("prev_workspace")
        if prev_ws in (None, ""):
            return False, "Missing prev_workspace in payload"
        reply = _hypr_dispatch(f'hl.dsp.focus({{ workspace = "{prev_ws}" }})')
        return reply == "ok", {"hypr_reply": reply, "workspace": str(prev_ws)}

    if kind == "shadow_banish":
        addr = str(payload.get("address") or "").strip()
        prev_ws = str(payload.get("prev_workspace") or "").strip()
        if not addr or not prev_ws:
            return False, "Missing address or prev_workspace in payload"
        reply = _hypr_dispatch(
            f'hl.dsp.window.move({{ workspace = "{prev_ws}", follow = false, window = "address:{addr}" }})'
        )
        return reply == "ok", {"hypr_reply": reply, "address": addr, "workspace": prev_ws}

    if kind == "window_move":
        addr = str(payload.get("address") or "").strip()
        prev_ws = str(payload.get("prev_workspace") or "").strip()
        if not addr or not prev_ws:
            return False, "Missing address or prev_workspace in payload"
        reply = _hypr_dispatch(
            f'hl.dsp.window.move({{ workspace = "{prev_ws}", follow = false, window = "address:{addr}" }})'
        )
        return reply == "ok", {"hypr_reply": reply, "address": addr, "workspace": prev_ws}

    if kind == "shadow_summon":
        addr = str(payload.get("address") or "").strip()
        if not addr:
            return False, "Missing address in payload"
        reply = _hypr_dispatch(
            f'hl.dsp.window.move({{ workspace = "special:jarvis", follow = false, window = "address:{addr}" }})'
        )
        return reply == "ok", {"hypr_reply": reply, "address": addr, "workspace": "special:jarvis"}

    if kind in ("desktop_type", "desktop_click"):
        win_addr = str(payload.get("window_address") or "").strip()
        focus_reply = ""
        if win_addr:
            try:
                focus_reply = _hypr_dispatch(f'hl.dsp.focus({{ window = "address:{win_addr}" }})')
            except Exception as exc:
                focus_reply = f"focus_err: {exc}"
        ok, method = _send_ctrl_z()
        return ok, {"focus_reply": focus_reply, "method": method}

    if kind == "agy_job":
        job_id = str(payload.get("job_id") or "").strip()
        if not job_id:
            return False, "Missing job_id in payload"
        from jarvis_agy.supervisor import revert_agy_job

        res = revert_agy_job(job_id)
        return bool(res.get("ok")), res

    return False, f"Unsupported undo kind: {kind!r}"


def undo_last(
    *,
    dry_run: bool = False,
    stack_path: Optional[Path] = None,
    ttl_seconds: float = DEFAULT_TTL_SECONDS,
) -> dict[str, Any]:
    """Pop the most recent non-expired entry and execute its inverse action."""
    path = _resolve_path(stack_path)
    entries = _load_entries(path, ttl_seconds=ttl_seconds)
    if not entries:
        _save_entries(path, [])
        return {"ok": False, "error": "Nothing to undo"}

    entry = entries.pop()
    _save_entries(path, entries)

    kind = str(entry.get("kind") or "")
    desc = str(entry.get("description") or "")
    payload = entry.get("payload") or {}

    if dry_run:
        return {
            "ok": True,
            "undone_kind": kind,
            "description": desc,
            "detail": {"dry_run": True, "id": entry.get("id"), "payload": payload},
        }

    try:
        ok, detail = _execute_inverse(kind, payload)
    except Exception as exc:
        return {
            "ok": False,
            "undone_kind": kind,
            "description": desc,
            "error": str(exc),
            "detail": {"id": entry.get("id")},
        }

    out: dict[str, Any] = {
        "ok": ok,
        "undone_kind": kind,
        "description": desc,
        "detail": detail,
    }
    if not ok and isinstance(detail, str):
        out["error"] = detail
    return out

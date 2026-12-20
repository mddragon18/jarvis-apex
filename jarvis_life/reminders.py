"""Local persistent reminders (`~/.local/share/jarvis/reminders.json`) executed by Sentinel."""
from __future__ import annotations

import datetime
import json
import os
import re
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Optional

REMINDERS_FILE = Path.home() / ".local" / "share" / "jarvis" / "reminders.json"

_REL_RE = re.compile(
    r"^\s*(?:in\s+)?(\d+(?:\.\d+)?)\s*(s|sec|secs|second|seconds|m|min|mins|minute|minutes|h|hr|hrs|hour|hours|d|day|days)\b",
    re.IGNORECASE,
)
_AT_TIME_RE = re.compile(
    r"^\s*(?:(today|tomorrow)\s+)?(?:at\s+)?(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\s*$",
    re.IGNORECASE,
)


def parse_when_to_epoch(when: str, *, now_ts: Optional[float] = None) -> Optional[float]:
    """Parse relative ('in 20 minutes'), clock ('at 8pm', '20:30', 'tomorrow at 9am'), or ISO/epoch time."""
    now = float(now_ts) if now_ts is not None else time.time()
    s = (when or "").strip()
    if not s:
        return None
    try:
        val = float(s)
        if val > 1_000_000_000:
            return val
        return now + val
    except ValueError:
        pass

    m_rel = _REL_RE.match(s)
    if m_rel:
        amt = float(m_rel.group(1))
        unit = m_rel.group(2).lower()
        if unit.startswith("s"):
            mult = 1.0
        elif unit.startswith("m"):
            mult = 60.0
        elif unit.startswith("h"):
            mult = 3600.0
        else:
            mult = 86400.0
        return now + amt * mult

    m_at = _AT_TIME_RE.match(s)
    if m_at:
        day_kw = (m_at.group(1) or "").lower()
        hour = int(m_at.group(2))
        minute = int(m_at.group(3) or 0)
        ampm = (m_at.group(4) or "").lower()
        if ampm == "pm" and hour < 12:
            hour += 12
        elif ampm == "am" and hour == 12:
            hour = 0
        elif not ampm and 1 <= hour <= 11:
            base_dt = datetime.datetime.fromtimestamp(now)
            # Bias bare "at 8" toward upcoming evening if 8am already passed
            cand_am = base_dt.replace(hour=hour, minute=minute, second=0, microsecond=0)
            if cand_am.timestamp() <= now and (hour + 12) < 24:
                hour += 12
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            return None
        base_dt = datetime.datetime.fromtimestamp(now)
        target = base_dt.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if day_kw == "tomorrow":
            target += datetime.timedelta(days=1)
        elif target.timestamp() <= now and day_kw != "today":
            target += datetime.timedelta(days=1)
        return target.timestamp()

    try:
        dt = datetime.datetime.fromisoformat(s.replace("Z", "+00:00"))
        return dt.timestamp()
    except ValueError:
        return None


def load_reminders(path: Optional[Path] = None) -> list[dict[str, Any]]:
    target = Path(path) if path is not None else REMINDERS_FILE
    if not target.is_file():
        return []
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return [x for x in data if isinstance(x, dict)]
        if isinstance(data, dict) and isinstance(data.get("reminders"), list):
            return [x for x in data["reminders"] if isinstance(x, dict)]
    except (OSError, json.JSONDecodeError):
        pass
    return []


def save_reminders(items: list[dict[str, Any]], path: Optional[Path] = None) -> None:
    target = Path(path) if path is not None else REMINDERS_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".rem_", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({"reminders": items}, f, indent=2, ensure_ascii=False)
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def get_top_active_reminder(path: Optional[Path] = None, *, now_ts: Optional[float] = None) -> Optional[dict[str, Any]]:
    """Return soonest active/pending reminder (for Turn-1 Continuity Capsule)."""
    now = float(now_ts) if now_ts is not None else time.time()
    active = [
        r for r in load_reminders(path)
        if str(r.get("state") or "pending") in ("pending", "upcoming", "snoozed", "due")
    ]
    if not active:
        return None
    active.sort(key=lambda r: float(r.get("due_ts") or (now + 9e9)))
    return active[0]


def jarvis_remind(
    action: str = "list",
    when: str = "",
    text: str = "",
    *,
    reminder_id: str = "",
    path: Optional[Path] = None,
    now_ts: Optional[float] = None,
) -> dict[str, Any]:
    """CRUD tool for local persistent reminders (`add` | `list` | `cancel`)."""
    act = (action or "list").strip().lower()
    now = float(now_ts) if now_ts is not None else time.time()
    items = load_reminders(path)

    if act == "list":
        active = [r for r in items if str(r.get("state") or "pending") != "cancelled"]
        active.sort(key=lambda r: float(r.get("due_ts") or 0.0))
        return {"ok": True, "action": "list", "reminders": active, "count": len(active)}

    if act == "add":
        clean_text = (text or "").strip()
        if not clean_text:
            return {"ok": False, "error": "missing_reminder_text"}
        due_ts = parse_when_to_epoch(when, now_ts=now)
        if due_ts is None:
            return {"ok": False, "error": f"unparseable_time:{when}"}
        entry = {
            "id": f"rem-{uuid.uuid4().hex[:8]}",
            "text": clean_text,
            "when_raw": (when or "").strip(),
            "due_ts": round(due_ts, 3),
            "due_iso": datetime.datetime.fromtimestamp(due_ts).isoformat(timespec="seconds"),
            "created_ts": round(now, 3),
            "state": "pending",
        }
        items.append(entry)
        save_reminders(items, path)
        return {"ok": True, "action": "add", "reminder": entry}

    if act in ("cancel", "delete", "remove"):
        rid = (reminder_id or "").strip()
        match_text = (text or "").strip().lower()
        if not rid and not match_text:
            return {"ok": False, "error": "missing_reminder_id_or_text"}
        kept: list[dict[str, Any]] = []
        removed: Optional[dict[str, Any]] = None
        for r in items:
            if removed is None:
                if rid and str(r.get("id") or "") == rid:
                    removed = r
                    continue
                if match_text and match_text in str(r.get("text") or "").lower():
                    removed = r
                    continue
            kept.append(r)
        if removed is None:
            return {"ok": False, "error": "reminder_not_found"}
        save_reminders(kept, path)
        return {"ok": True, "action": "cancel", "cancelled": removed, "remaining": len(kept)}

    return {"ok": False, "error": f"unknown_action:{act}"}

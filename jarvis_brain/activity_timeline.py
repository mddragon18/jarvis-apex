"""Zero-LLM rolling 4-hour Activity Timeline (`/run/user/1000/jarvis/timeline.sqlite`).

Passively tracks:
  1. Hyprland `socket2` (`activewindow`, `openwindow`, `closewindow`, `workspace`)
  2. Brave CDP `:9223` active tab title + URL (privacy-filtered & secret-redacted)
  3. MPRIS media tracks / videos played
  4. D-Bus `org.freedesktop.Notifications` incoming notifications
  5. Active downloads (Steam `.acf` + `~/Downloads` partials)

Secret-redacted, auto-pruned to 4 hours (`RETENTION_SECONDS = 14400`), zero LLM calls.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import sqlite3
import subprocess
import time
import urllib.parse
from pathlib import Path
from typing import Any, Optional

import httpx

TIMELINE_DB = Path("/run/user/1000/jarvis/timeline.sqlite")
RETENTION_SECONDS = 4 * 3600  # 4 hours rolling window
CDP_LIST_URL = "http://127.0.0.1:9223/json/list"

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b"),
    re.compile(r"\bsk-[0-9A-Za-z\-_]{16,}\b"),
    re.compile(r"\btvly-[0-9A-Za-z\-_]{12,}\b"),
    re.compile(r"\bghp_[0-9A-Za-z]{20,}\b"),
    re.compile(r"\beyJ[0-9A-Za-z\-_]+\.eyJ[0-9A-Za-z\-_]+\.[0-9A-Za-z\-_]+\b"),
    re.compile(r"(?i)\bBearer\s+[0-9A-Za-z\-_\.=]{12,}"),
    re.compile(r"(?i)((?:token|access_token|id_token|api_key|apikey|secret|password|passwd|auth|code|session)=)[^&\s#]+"),
    re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b"),
)

_PRIVATE_URL_HOSTS = (
    "bitwarden",
    "1password",
    "keepass",
    "chase.com",
    "bankofamerica",
    "wellsfargo",
    "citibank",
    "hdfcbank",
    "icicibank",
    "sbi.co.in",
    "paypal.com",
    "stripe.com/dashboard",
    "accounts.google.com/signin",
)


def redact_secrets(text: str) -> str:
    """Redact API keys, JWTs, bearer tokens, sensitive query params, and card numbers."""
    if not text:
        return ""
    s = str(text)
    for pat in _SECRET_PATTERNS:
        if pat.groups >= 1:
            s = pat.sub(r"\1[REDACTED]", s)
        else:
            s = pat.sub("[REDACTED]", s)
    return s


def is_private_url_or_title(url: str = "", title: str = "") -> bool:
    low_u = (url or "").lower()
    low_t = (title or "").lower()
    if any(k in low_t for k in ("incognito", "private browsing", "inprivate", "bitwarden", "1password", "keepassxc")):
        return True
    if any(h in low_u for h in _PRIVATE_URL_HOSTS):
        return True
    return False


def _sanitize_url(url: str) -> str:
    if not url:
        return ""
    redacted = redact_secrets(url)
    try:
        parsed = urllib.parse.urlsplit(redacted)
        if parsed.scheme in ("http", "https") and parsed.query:
            pairs = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
            safe_pairs = []
            for k, v in pairs:
                if k.lower() in ("token", "access_token", "id_token", "api_key", "apikey", "secret", "password", "auth", "code", "sig", "signature", "session"):
                    safe_pairs.append((k, "[REDACTED]"))
                else:
                    safe_pairs.append((k, redact_secrets(v)))
            return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, parsed.path, urllib.parse.urlencode(safe_pairs), ""))
    except Exception:
        pass
    return redacted


def _open_timeline_db(db_path: Optional[Path] = None) -> sqlite3.Connection:
    path = Path(db_path) if db_path is not None else TIMELINE_DB
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=2.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS timeline_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts REAL NOT NULL,
            kind TEXT NOT NULL,
            app TEXT NOT NULL DEFAULT '',
            title TEXT NOT NULL DEFAULT '',
            url TEXT NOT NULL DEFAULT '',
            detail TEXT NOT NULL DEFAULT ''
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_timeline_ts ON timeline_events(ts)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_timeline_kind ON timeline_events(kind)")
    return conn


def prune_timeline(
    *,
    db_path: Optional[Path] = None,
    retention_s: float = RETENTION_SECONDS,
    now_ts: Optional[float] = None,
) -> int:
    """Delete entries older than `retention_s` (default 4h). Returns deleted row count."""
    now = float(now_ts) if now_ts is not None else time.time()
    cutoff = now - float(retention_s)
    conn = _open_timeline_db(db_path)
    try:
        cur = conn.execute("DELETE FROM timeline_events WHERE ts < ?", (cutoff,))
        conn.commit()
        return cur.rowcount or 0
    finally:
        conn.close()


def record_event(
    kind: str,
    *,
    app: str = "",
    title: str = "",
    url: str = "",
    detail: str = "",
    ts: Optional[float] = None,
    db_path: Optional[Path] = None,
    auto_prune: bool = True,
) -> Optional[int]:
    """Append a secret-redacted, privacy-filtered event to the rolling 4-hour timeline."""
    if kind in ("tab", "browser_tab", "window") and is_private_url_or_title(url, title):
        return None
    now = float(ts) if ts is not None else time.time()
    safe_app = redact_secrets(app)[:80]
    safe_title = redact_secrets(title)[:240]
    safe_url = _sanitize_url(url)[:400]
    safe_detail = redact_secrets(detail)[:400]

    conn = _open_timeline_db(db_path)
    try:
        cur = conn.execute(
            "INSERT INTO timeline_events (ts, kind, app, title, url, detail) VALUES (?, ?, ?, ?, ?, ?)",
            (now, kind.strip().lower(), safe_app, safe_title, safe_url, safe_detail),
        )
        if auto_prune:
            conn.execute("DELETE FROM timeline_events WHERE ts < ?", (now - RETENTION_SECONDS,))
        conn.commit()
        return int(cur.lastrowid)
    finally:
        conn.close()


def jarvis_recent_context(
    query: str = "",
    minutes: int = 120,
    *,
    limit: int = 25,
    kind: str = "",
    db_path: Optional[Path] = None,
    now_ts: Optional[float] = None,
) -> dict[str, Any]:
    """Query the 4-hour rolling Activity Timeline."""
    t0 = time.perf_counter()
    now = float(now_ts) if now_ts is not None else time.time()
    clamped_min = max(1, min(int(minutes), 240))
    cutoff = now - (clamped_min * 60.0)
    path = Path(db_path) if db_path is not None else TIMELINE_DB
    if not path.is_file():
        return {
            "ok": True,
            "minutes": clamped_min,
            "events": [],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    conn = _open_timeline_db(path)
    try:
        clauses = ["ts >= ?"]
        params: list[Any] = [cutoff]
        eff_kind = kind.strip().lower()
        q = (query or "").strip().lower()
        if q in {"all", "everything", "recent", "activity", "history", "timeline", "context"}:
            q = ""
        elif not eff_kind:
            _kind_aliases = {
                "app": "window",
                "apps": "window",
                "application": "window",
                "applications": "window",
                "window": "window",
                "windows": "window",
                "tab": "tab",
                "tabs": "tab",
                "browser": "tab",
                "pages": "tab",
                "notification": "notification",
                "notifications": "notification",
                "alert": "notification",
                "alerts": "notification",
                "media": "media",
                "music": "media",
                "video": "media",
                "videos": "media",
                "download": "download",
                "downloads": "download",
                "workspace": "workspace",
                "workspaces": "workspace",
            }
            if q in _kind_aliases:
                eff_kind = _kind_aliases[q]
                q = ""
        if eff_kind:
            clauses.append("kind = ?")
            params.append(eff_kind)
        if q:
            like_q = f"%{q}%"
            clauses.append(
                "(LOWER(kind) LIKE ? OR LOWER(app) LIKE ? OR LOWER(title) LIKE ? OR LOWER(url) LIKE ? OR LOWER(detail) LIKE ?)"
            )
            params.extend([like_q, like_q, like_q, like_q, like_q])
        params.append(max(1, int(limit)))
        rows = conn.execute(
            f"SELECT id, ts, kind, app, title, url, detail FROM timeline_events "
            f"WHERE {' AND '.join(clauses)} ORDER BY ts DESC LIMIT ?",
            params,
        ).fetchall()
        events = []
        for r in rows:
            age_min = round(max(0.0, (now - float(r["ts"])) / 60.0), 1)
            events.append(
                {
                    "id": r["id"],
                    "ts": r["ts"],
                    "age_min": age_min,
                    "kind": r["kind"],
                    "app": r["app"],
                    "title": r["title"],
                    "url": r["url"],
                    "detail": r["detail"],
                }
            )
        return {
            "ok": True,
            "minutes": clamped_min,
            "events": events,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    finally:
        conn.close()


def parse_hypr_socket2_line(line: str) -> Optional[dict[str, str]]:
    """Parse a single Hyprland socket2 event line (`event>>data`)."""
    if ">>" not in line:
        return None
    ev, data = line.strip().split(">>", 1)
    if ev == "activewindow":
        parts = data.split(",", 1)
        app = parts[0] if parts else ""
        title = parts[1] if len(parts) > 1 else ""
        return {"kind": "window", "app": app, "title": title, "detail": "activewindow"}
    if ev == "openwindow":
        parts = data.split(",", 3)
        app = parts[2] if len(parts) > 2 else ""
        title = parts[3] if len(parts) > 3 else ""
        return {"kind": "window", "app": app, "title": title, "detail": "openwindow"}
    if ev == "closewindow":
        return {"kind": "window", "app": "", "title": "", "detail": f"closewindow:{data}"}
    if ev == "workspace":
        return {"kind": "workspace", "app": "hyprland", "title": f"Workspace {data}", "detail": data}
    return None


def poll_brave_cdp_tabs(
    cdp_url: str = CDP_LIST_URL,
    *,
    last_seen: Optional[set[str]] = None,
    db_path: Optional[Path] = None,
) -> list[dict[str, str]]:
    """Snapshot active Brave CDP :9223 tabs (gracefully skipped if CDP offline)."""
    recorded: list[dict[str, str]] = []
    try:
        r = httpx.get(cdp_url, timeout=0.35)
        if r.status_code != 200:
            return []
        tabs = r.json()
    except Exception:
        return []
    if not isinstance(tabs, list):
        return []
    for tab in tabs[:15]:
        if not isinstance(tab, dict) or tab.get("type") not in ("page", None):
            continue
        url = str(tab.get("url") or "")
        title = str(tab.get("title") or "")
        if not url or url.startswith(("chrome://", "brave://", "devtools://")):
            continue
        sig = f"{title}|{url}"
        if last_seen is not None and sig in last_seen:
            continue
        if is_private_url_or_title(url, title):
            continue
        if last_seen is not None:
            last_seen.add(sig)
        record_event("tab", app="brave", title=title, url=url, db_path=db_path)
        recorded.append({"title": title, "url": _sanitize_url(url)})
    return recorded


def poll_mpris_media(*, last_sig: str = "", db_path: Optional[Path] = None) -> str:
    """Poll active MPRIS media track via playerctl (zero-LLM, graceful skip)."""
    try:
        out = subprocess.check_output(
            ["playerctl", "metadata", "--format", "{{playerName}}|{{status}}|{{artist}}|{{title}}"],
            timeout=0.5,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return last_sig
    if not out or out == last_sig:
        return last_sig
    parts = out.split("|", 3)
    player, status, artist, title = (parts + ["", "", "", ""])[:4]
    if status.lower() == "playing" and title:
        record_event("media", app=player, title=title, detail=f"{artist} ({status})".strip(), db_path=db_path)
    return out


class ActivityTimelineCollector:
    """Passive background collector for Hyprland socket2, Brave CDP, MPRIS, D-Bus notifications, and downloads."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else TIMELINE_DB
        self._stop = asyncio.Event()
        self._seen_tabs: set[str] = set()
        self._last_mpris: str = ""
        self._last_downloads: set[str] = set()

    def stop(self) -> None:
        self._stop.set()

    async def _watch_hypr_socket2(self) -> None:
        sig = os.environ.get("HYPRLAND_INSTANCE_SIGNATURE")
        xdg = os.environ.get("XDG_RUNTIME_DIR", "/run/user/1000")
        sock_path: Optional[Path] = None
        if sig:
            cand = Path(xdg) / "hypr" / sig / ".socket2.sock"
            if cand.exists():
                sock_path = cand
        if sock_path is None:
            hypr_dir = Path(xdg) / "hypr"
            candidates = sorted(
                hypr_dir.glob("*/.socket2.sock"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            ) if hypr_dir.is_dir() else []
            if candidates:
                sock_path = candidates[0]
        if sock_path is None or not sock_path.exists():
            return
        try:
            reader, writer = await asyncio.open_unix_connection(str(sock_path))
            try:
                while not self._stop.is_set():
                    raw = await reader.readline()
                    if not raw:
                        break
                    ev = parse_hypr_socket2_line(raw.decode("utf-8", errors="replace"))
                    if ev:
                        record_event(
                            ev["kind"],
                            app=ev.get("app", ""),
                            title=ev.get("title", ""),
                            detail=ev.get("detail", ""),
                            db_path=self.db_path,
                        )
            finally:
                writer.close()
        except Exception:
            pass

    def _poll_downloads_once(self) -> None:
        dl_dir = Path.home() / "Downloads"
        if dl_dir.is_dir():
            for p in dl_dir.iterdir():
                if p.suffix in (".crdownload", ".part"):
                    key = f"dl:{p.name}"
                    if key not in self._last_downloads:
                        self._last_downloads.add(key)
                        record_event("download", app="browser", title=p.name, detail="downloading", db_path=self.db_path)

    async def _watch_periodic(self) -> None:
        while not self._stop.is_set():
            await asyncio.to_thread(poll_brave_cdp_tabs, CDP_LIST_URL, last_seen=self._seen_tabs, db_path=self.db_path)
            self._last_mpris = await asyncio.to_thread(poll_mpris_media, last_sig=self._last_mpris, db_path=self.db_path)
            await asyncio.to_thread(self._poll_downloads_once)
            await asyncio.to_thread(prune_timeline, db_path=self.db_path)
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=15.0)
            except asyncio.TimeoutError:
                pass

    async def _watch_notifications(self) -> None:
        try:
            from dbus_fast import Message, MessageType
            from dbus_fast.aio import MessageBus
        except Exception:
            return
        bus = None
        try:
            bus = await MessageBus().connect()

            def _on_msg(msg: Message) -> bool:
                if (
                    msg.message_type == MessageType.METHOD_CALL
                    and msg.interface == "org.freedesktop.Notifications"
                    and msg.member == "Notify"
                    and msg.body
                    and len(msg.body) >= 5
                ):
                    app_name = str(msg.body[0] or "")
                    summary = str(msg.body[3] or "")
                    body = str(msg.body[4] or "")
                    record_event(
                        "notification",
                        app=app_name,
                        title=summary,
                        detail=body,
                        db_path=self.db_path,
                    )
                return False

            bus.add_message_handler(_on_msg)
            await bus.call(
                Message(
                    destination="org.freedesktop.DBus",
                    path="/org/freedesktop/DBus",
                    interface="org.freedesktop.DBus",
                    member="AddMatch",
                    signature="s",
                    body=["type='method_call',interface='org.freedesktop.Notifications',member='Notify',eavesdrop=true"],
                )
            )
            await self._stop.wait()
        except Exception:
            pass
        finally:
            if bus is not None:
                try:
                    bus.disconnect()
                except Exception:
                    pass

    async def run(self) -> None:
        try:
            conn = _open_timeline_db(self.db_path)
            conn.close()
        except Exception:
            pass
        await asyncio.gather(
            self._watch_hypr_socket2(),
            self._watch_periodic(),
            self._watch_notifications(),
        )

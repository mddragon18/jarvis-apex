"""Ambient Sentinel & Pre-Emptive Personal Co-Pilot (Phase 3).

Runs as a lightweight background daemon pinned to CPUs 12-15 (`MALLOC_ARENA_MAX=2`).

SACRED INVARIANT:
- ZERO HTTP requests and ZERO LLM calls to Strata (`:8080`) at idle or in any
  of the 6 monitors! Strata liveness uses a raw TCP connect check only.
- All optional background prep summaries use Tier-2 Cloud (Gemini Flash-Lite
  via `GOOGLE_API_KEY` ONLY), with deterministic local fallback when offline or
  when no API key is configured.

Unified Event Bus:
- `/run/user/1000/jarvis/events.sock` (NDJSON, multi-client broadcast +
  bidirectional action callbacks and control-center status updates).
"""
from __future__ import annotations

import asyncio
import datetime as dt
import json
import os
import re
import signal
import socket
import sqlite3
import subprocess
import time
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

import httpx

from jarvis_brain.activity_timeline import ActivityTimelineCollector, record_event
from jarvis_brain.flow_gate import BreakpointFlush, FlowEvent, FlowGate

RUNTIME_DIR = Path("/run/user/1000/jarvis")
EVENTS_SOCK = RUNTIME_DIR / "events.sock"
WAKE_SOCK = RUNTIME_DIR / "wake.sock"
HUD_SOCK = RUNTIME_DIR / "hud.sock"
WATCHERS_JSON = RUNTIME_DIR / "watchers.json"

DATA_DIR = Path.home() / ".local" / "share" / "jarvis"
REMINDERS_PATH = DATA_DIR / "reminders.json"
SENTINEL_STATE_PATH = DATA_DIR / "sentinel_state.json"

STEAM_APPS_DIR = Path.home() / ".local" / "share" / "Steam" / "steamapps"
DOWNLOADS_DIR = Path.home() / "Downloads"
HERMES_ENV_PATH = Path("/home/md/.hermes/.env")
KANBAN_DB_PATH = Path("/home/md/.hermes/kanban.db")
GOOGLE_TOKEN_PATH = Path("/home/md/.hermes/google_token.json")
JUNE_CRON_DIRS = (
    Path("/home/md/.hermes/cron/outputs"),
    DATA_DIR / "cron_inbox",
)

STRATA_HOST = "127.0.0.1"
STRATA_PORT = 8080
CDP_HOST = "127.0.0.1"
CDP_PORT = 9223

MEM_LOW_GIB_THRESHOLD = 3.5
GPU_TEMP_HIGH_C_THRESHOLD = 84.0
DESK_RETURN_IDLE_S = 20 * 60
MORNING_BRIEF_IDLE_S = 45 * 60
SCHEDULE_POLL_INTERVAL_S = 240.0
VITALS_ALERT_COOLDOWN_S = 300.0
RESTART_COOLDOWN_S = 180.0

DEFAULT_CLOUD_MODEL = os.environ.get("SENTINEL_CLOUD_MODEL", "gemini-3.5-flash-lite")

_PARTIAL_SUFFIXES = (".crdownload", ".part", ".tmp")
_VDF_KV_RE = re.compile(r'"([^"]+)"\s+"([^"]*)"')
_MEETING_URL_RE = re.compile(
    r"https?://(?:"
    r"meet\.google\.com/[^\s\"'<>]+"
    r"|(?:\w+\.)?zoom\.us/(?:j|my|s)/[^\s\"'<>]+"
    r"|teams\.microsoft\.com/l/meetup-join/[^\s\"'<>]+"
    r"|docs\.google\.com/(?:document|spreadsheets|presentation)/[^\s\"'<>]+"
    r")",
    re.IGNORECASE,
)


def _format_eta(eta_s: Optional[int]) -> str:
    if eta_s is None or eta_s < 0:
        return "calculating..."
    if eta_s < 60:
        return f"{int(eta_s)}s left"
    mins = round(eta_s / 60.0)
    if mins < 60:
        return f"{mins}m left"
    hrs = mins // 60
    rem = mins % 60
    return f"{hrs}h {rem}m left" if rem else f"{hrs}h left"


def _load_env_var(name: str, env_path: Path = HERMES_ENV_PATH) -> str:
    val = os.environ.get(name, "").strip()
    if val:
        return val
    if not env_path.exists():
        return ""
    try:
        for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if s.startswith(f"{name}="):
                return s.split("=", 1)[1].strip().strip('"').strip("'")
    except OSError:
        pass
    return ""


def _tcp_alive(host: str, port: int, timeout: float = 0.25) -> tuple[bool, int]:
    """Raw TCP connect liveness probe (zero HTTP requests)."""
    t0 = time.monotonic()
    try:
        with socket.create_connection((host, port), timeout=timeout):
            latency_ms = int(round((time.monotonic() - t0) * 1000))
            return True, latency_ms
    except OSError:
        return False, -1


def _parse_iso_or_epoch(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        pass
    try:
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        parsed = dt.datetime.fromisoformat(text)
        if parsed.tzinfo is None:
            parsed = parsed.astimezone()
        return parsed.timestamp()
    except ValueError:
        return None


def emit_event(
    payload: dict[str, Any],
    sock_path: Path = EVENTS_SOCK,
    timeout: float = 0.25,
) -> bool:
    """Fire-and-forget NDJSON helper for publishing into `/run/user/1000/jarvis/events.sock`."""
    if not sock_path.exists():
        return False
    msg = dict(payload)
    msg.setdefault("ts", time.time())
    line = (json.dumps(msg, separators=(",", ":")) + "\n").encode("utf-8")
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(timeout)
            s.connect(str(sock_path))
            s.sendall(line)
        return True
    except OSError:
        return False


def _send_wake_announce(
    speak_text: str,
    title: str = "Jarvis",
    *,
    earcon: bool = False,
    sock_path: Path = WAKE_SOCK,
) -> bool:
    if not speak_text or not sock_path.exists():
        return False
    payload = {"announce": speak_text, "title": title, "earcon": bool(earcon)}
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(0.25)
            s.connect(str(sock_path))
            s.sendall((json.dumps(payload) + "\n").encode("utf-8"))
        return True
    except OSError:
        return False


def _send_hud_payload(payload: dict[str, Any], sock_path: Path = HUD_SOCK) -> bool:
    if not sock_path.exists():
        return False
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(0.25)
            s.connect(str(sock_path))
            s.sendall((json.dumps(payload) + "\n").encode("utf-8"))
        return True
    except OSError:
        return False


def extract_meeting_urls(event: dict[str, Any]) -> list[str]:
    """Extract Meet/Zoom/Teams/Docs URLs from a calendar event dict."""
    parts: list[str] = []
    for key in ("hangoutLink", "meeting_url", "location", "description", "url"):
        val = event.get(key)
        if val:
            parts.append(str(val))
    conf = event.get("conferenceData") or {}
    if isinstance(conf, dict):
        for ep in conf.get("entryPoints") or []:
            if isinstance(ep, dict) and ep.get("uri"):
                parts.append(str(ep["uri"]))
    seen: set[str] = set()
    urls: list[str] = []
    for match in _MEETING_URL_RE.findall("\n".join(parts)):
        cleaned = match.rstrip(".,;)")
        if cleaned not in seen:
            seen.add(cleaned)
            urls.append(cleaned)
    return urls


def make_card(
    *,
    card_id: str,
    variant: str,
    title: str,
    body: str,
    source: str = "sentinel",
    tier: str = "actionable",
    auto_hide_ms: int = 18000,
    actions: Optional[list[dict[str, Any]]] = None,
    meta: Optional[dict[str, Any]] = None,
    extra: Optional[dict[str, Any]] = None,
    ts: Optional[float] = None,
) -> dict[str, Any]:
    """Construct a schema-aligned SmartCard payload for `events.sock`."""
    card: dict[str, Any] = {
        "type": "card",
        "variant": variant,
        "id": card_id,
        "ts": time.time() if ts is None else float(ts),
        "source": source,
        "tier": tier,
        "title": title,
        "body": body,
        "auto_hide_ms": auto_hide_ms,
        "meta": meta or {},
        "actions": actions if actions is not None else [],
    }
    if extra:
        card.update(extra)
    return card


# ---------------------------------------------------------------------------
# Monitor 1: Downloads & Watchers (Steam .acf + ~/Downloads + watchers.json)
# ---------------------------------------------------------------------------


def parse_steam_acf(text: str) -> dict[str, str]:
    """Parse flat key/value pairs from a Steam appmanifest_*.acf VDF file."""
    return {k: v for k, v in _VDF_KV_RE.findall(text)}


class DownloadsMonitor:
    """Zero-LLM watcher for Steam manifests, partial browser downloads, and visual watchers."""

    def __init__(
        self,
        steam_dir: Path = STEAM_APPS_DIR,
        downloads_dir: Path = DOWNLOADS_DIR,
        watchers_path: Path = WATCHERS_JSON,
        enable_steam: Optional[bool] = None,
    ) -> None:
        self.steam_dir = Path(steam_dir)
        self.downloads_dir = Path(downloads_dir)
        self.watchers_path = Path(watchers_path)
        if enable_steam is None:
            self.enable_steam = (
                os.environ.get("JARVIS_STEAM_ALERTS") == "1"
                or self.steam_dir != Path(STEAM_APPS_DIR)
            )
        else:
            self.enable_steam = bool(enable_steam)
        self._steam_prev: dict[str, tuple[float, int, str]] = {}
        self._steam_active: dict[str, str] = {}
        self._dl_prev: dict[str, tuple[float, int]] = {}
        self._dl_active: dict[str, str] = {}

    def poll(self, now: Optional[float] = None) -> tuple[list[dict[str, Any]], list[FlowEvent]]:
        """Return `(progress_cards, completion_flow_events)`."""
        t = time.time() if now is None else float(now)
        progress_cards: list[dict[str, Any]] = []
        completions: list[FlowEvent] = []

        if self.enable_steam:
            self._poll_steam(t, progress_cards, completions)
        self._poll_downloads(t, progress_cards, completions)
        self._poll_watchers(t, progress_cards)
        return progress_cards, completions

    def _poll_steam(
        self,
        now: float,
        progress_cards: list[dict[str, Any]],
        completions: list[FlowEvent],
    ) -> None:
        if not self.steam_dir.exists():
            return
        seen_ids: set[str] = set()
        for path in sorted(self.steam_dir.glob("appmanifest_*.acf")):
            try:
                kv = parse_steam_acf(path.read_text(encoding="utf-8", errors="ignore"))
            except OSError:
                continue
            appid = kv.get("appid") or path.stem.replace("appmanifest_", "")
            name = kv.get("name") or f"App {appid}"
            try:
                state_flags = int(kv.get("StateFlags", "0") or 0)
                downloaded = int(kv.get("BytesDownloaded", "0") or 0)
                total = int(kv.get("BytesToDownload", "0") or 0)
            except ValueError:
                continue
            seen_ids.add(appid)

            is_downloading = (state_flags & 1024) != 0 or (total > 0 and 0 < downloaded < total)
            is_complete = (
                (total > 0 and downloaded >= total)
                or (state_flags == 4 and appid in self._steam_active)
            )
            if is_downloading and total > 0:
                speed_mbps = 0.0
                prev = self._steam_prev.get(appid)
                if prev is not None:
                    prev_ts, prev_bytes, _ = prev
                    elapsed = now - prev_ts
                    if elapsed > 0.2 and downloaded >= prev_bytes:
                        speed_mbps = (downloaded - prev_bytes) / elapsed / (1024 * 1024)
                        if speed_mbps > 2000.0:
                            speed_mbps = 0.0
                self._steam_prev[appid] = (now, downloaded, name)
                self._steam_active[appid] = name
                ratio = max(0.0, min(1.0, downloaded / float(total)))
                eta_s: Optional[int] = None
                if speed_mbps > 0.05:
                    rem_mb = max(0.0, (total - downloaded) / (1024 * 1024))
                    eta_s = int(round(rem_mb / speed_mbps))
                eta_text = _format_eta(eta_s)
                progress_cards.append(
                    make_card(
                        card_id=f"dl-steam-{appid}",
                        variant="progress",
                        title=f"Steam: {name}",
                        body=f"{speed_mbps:.1f} MB/s · {eta_text}" if speed_mbps > 0 else eta_text,
                        source="sentinel",
                        tier="ambient",
                        auto_hide_ms=0,
                        actions=[{"id": "dismiss", "label": "Hide"}],
                        meta={"kind": "steam", "appid": appid, "name": name},
                        extra={
                            "progress": round(ratio, 4),
                            "percent": int(round(ratio * 100)),
                            "speed_mbps": round(speed_mbps, 2),
                            "eta_s": eta_s if eta_s is not None else -1,
                            "eta_text": eta_text,
                            "state": "active",
                        },
                        ts=now,
                    )
                )
            elif is_complete and appid in self._steam_active:
                done_name = self._steam_active.pop(appid)
                self._steam_prev.pop(appid, None)
                card = make_card(
                    card_id=f"dl-steam-done-{appid}",
                    variant="briefing",
                    title=f"Steam download finished: {done_name}",
                    body=f"{done_name} is ready to play.",
                    source="sentinel",
                    tier="actionable",
                    auto_hide_ms=20000,
                    actions=[
                        {"id": "open", "label": "Launch", "url": f"steam://rungameid/{appid}"},
                        {"id": "dismiss", "label": "Dismiss"},
                    ],
                    meta={"kind": "steam", "appid": appid, "state": "done"},
                    ts=now,
                )
                completions.append(
                    FlowEvent(
                        event_id=f"dl-steam-done-{appid}",
                        tier="actionable",
                        title=f"{done_name} finished downloading",
                        body=card["body"],
                        speak_text=f"Your Steam download for {done_name} just finished.",
                        source="sentinel",
                        dedup_key=f"steam_done:{appid}",
                        card=card,
                        ts=now,
                    )
                )

        # Clean stale tracking entries for removed manifests
        for stale in list(self._steam_prev.keys()):
            if stale not in seen_ids:
                self._steam_prev.pop(stale, None)

    def _poll_downloads(
        self,
        now: float,
        progress_cards: list[dict[str, Any]],
        completions: list[FlowEvent],
    ) -> None:
        if not self.downloads_dir.exists():
            return
        active_now: set[str] = set()
        for path in sorted(self.downloads_dir.iterdir()):
            if not path.is_file():
                continue
            if not any(path.name.endswith(suf) for suf in _PARTIAL_SUFFIXES):
                continue
            key = path.name
            active_now.add(key)
            try:
                size = path.stat().st_size
            except OSError:
                continue
            speed_mbps = 0.0
            prev = self._dl_prev.get(key)
            if prev is not None:
                prev_ts, prev_size = prev
                elapsed = now - prev_ts
                if elapsed > 0.2 and size >= prev_size:
                    speed_mbps = (size - prev_size) / elapsed / (1024 * 1024)
            self._dl_prev[key] = (now, size)
            display_name = key
            for suf in _PARTIAL_SUFFIXES:
                if display_name.endswith(suf):
                    display_name = display_name[: -len(suf)]
                    break
            self._dl_active[key] = display_name
            size_mb = size / (1024 * 1024)
            progress_cards.append(
                make_card(
                    card_id=f"dl-file-{hash(key) & 0xFFFFFFFF:x}",
                    variant="progress",
                    title=f"Downloading: {display_name}",
                    body=f"{size_mb:.1f} MB · {speed_mbps:.1f} MB/s" if speed_mbps > 0 else f"{size_mb:.1f} MB",
                    source="sentinel",
                    tier="ambient",
                    auto_hide_ms=0,
                    actions=[{"id": "dismiss", "label": "Hide"}],
                    meta={"kind": "download", "filename": key},
                    extra={
                        "progress": -1.0,
                        "percent": -1,
                        "speed_mbps": round(speed_mbps, 2),
                        "eta_s": -1,
                        "eta_text": "downloading...",
                        "state": "active",
                    },
                    ts=now,
                )
            )

        for key in list(self._dl_active.keys()):
            if key not in active_now:
                final_name = self._dl_active.pop(key)
                self._dl_prev.pop(key, None)
                final_path = self.downloads_dir / final_name
                if final_path.exists():
                    card = make_card(
                        card_id=f"dl-file-done-{hash(key) & 0xFFFFFFFF:x}",
                        variant="briefing",
                        title=f"Download finished: {final_name}",
                        body=f"Saved to Downloads/{final_name}.",
                        source="sentinel",
                        tier="actionable",
                        auto_hide_ms=18000,
                        actions=[
                            {"id": "open", "label": "Open", "url": str(final_path)},
                            {"id": "dismiss", "label": "Dismiss"},
                        ],
                        meta={"kind": "download", "path": str(final_path), "state": "done"},
                        ts=now,
                    )
                    completions.append(
                        FlowEvent(
                            event_id=card["id"],
                            tier="actionable",
                            title=f"{final_name} finished downloading",
                            body=card["body"],
                            speak_text=f"{final_name} finished downloading.",
                            source="sentinel",
                            dedup_key=f"dl_done:{key}",
                            card=card,
                            ts=now,
                        )
                    )

    def _poll_watchers(self, now: float, progress_cards: list[dict[str, Any]]) -> None:
        if not self.watchers_path.exists():
            return
        try:
            data = json.loads(self.watchers_path.read_text(encoding="utf-8"))
        except Exception:
            return
        items = data.get("watchers", []) if isinstance(data, dict) else (data if isinstance(data, list) else [])
        for w in items:
            if not isinstance(w, dict):
                continue
            if w.get("active") is False:
                continue
            w_status = str(w.get("status") or "active").strip().lower()
            if w_status not in {"active", "watching", "running", "armed", "monitoring"}:
                continue
            wid = str(w.get("id") or "watch")
            label = str(w.get("label") or w.get("query") or "Visual watcher")
            progress = float(w.get("progress", -1.0) or -1.0)
            progress_cards.append(
                make_card(
                    card_id=f"watch-{wid}",
                    variant="progress",
                    title=f"Watching: {label}",
                    body=str(w.get("status") or "monitoring ROI"),
                    source="sentinel",
                    tier="ambient",
                    auto_hide_ms=0,
                    actions=[{"id": "dismiss", "label": "Hide"}],
                    meta={"kind": "watcher", "watcher_id": wid},
                    extra={
                        "progress": progress,
                        "percent": int(round(progress * 100)) if 0.0 <= progress <= 1.0 else -1,
                        "speed_mbps": 0.0,
                        "eta_s": -1,
                        "eta_text": str(w.get("eta_text") or "watching"),
                        "state": "active",
                    },
                    ts=now,
                )
            )


# ---------------------------------------------------------------------------
# Monitor 2: Schedule, Priority Mail & June Cron Ingestion
# ---------------------------------------------------------------------------


def _parse_gws_json_output(raw: str) -> Optional[dict[str, Any]]:
    """Strip leading keyring banner lines (e.g. 'Using keyring backend: keyring') and parse JSON."""
    text = (raw or "").strip()
    if not text:
        return None
    idx_obj = text.find("{")
    idx_arr = text.find("[")
    candidates = [i for i in (idx_obj, idx_arr) if i >= 0]
    if not candidates:
        return None
    start = min(candidates)
    try:
        parsed = json.loads(text[start:])
        if isinstance(parsed, dict):
            return parsed
        if isinstance(parsed, list):
            return {"items": parsed}
    except (json.JSONDecodeError, ValueError):
        return None
    return None


def _run_gws_json(args: list[str], timeout_s: float = 8.0) -> Optional[dict[str, Any]]:
    """Run June's live `gws` CLI (0 LLM, rides `~/.config/gws/credentials.enc`) and return parsed JSON."""
    try:
        proc = subprocess.run(
            ["gws", *args],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return None
    if proc.returncode != 0:
        return None
    return _parse_gws_json_output(proc.stdout)


class ScheduleMailMonitor:
    """Lightweight 3-5 min Google Calendar/Gmail check (via June's `gws`) + June cron output reader."""

    def __init__(
        self,
        *,
        poll_interval_s: float = SCHEDULE_POLL_INTERVAL_S,
        cron_dirs: tuple[Path, ...] = JUNE_CRON_DIRS,
        calendar_fetcher: Optional[Callable[[], list[dict[str, Any]]]] = None,
        mail_fetcher: Optional[Callable[[], list[dict[str, Any]]]] = None,
    ) -> None:
        self.poll_interval_s = float(poll_interval_s)
        self.cron_dirs = tuple(Path(p) for p in cron_dirs)
        self._calendar_fetcher = calendar_fetcher
        self._mail_fetcher = mail_fetcher
        self._last_poll_ts: float = 0.0
        self._seen_cron_files: dict[str, float] = {}
        self.cached_events: list[dict[str, Any]] = []
        self.cached_priority_mail: list[dict[str, Any]] = []
        self.cached_cron_items: list[dict[str, Any]] = []

    def _default_calendar_fetch(self) -> list[dict[str, Any]]:
        now_utc = dt.datetime.now(dt.timezone.utc)
        time_min = now_utc.isoformat().replace("+00:00", "Z")
        time_max = (now_utc + dt.timedelta(hours=48)).isoformat().replace("+00:00", "Z")
        params = {
            "calendarId": "primary",
            "timeMin": time_min,
            "timeMax": time_max,
            "singleEvents": True,
            "orderBy": "startTime",
            "maxResults": 10,
        }
        data = _run_gws_json(["calendar", "events", "list", "--params", json.dumps(params)])
        if isinstance(data, dict):
            return [ev for ev in (data.get("items") or []) if isinstance(ev, dict)]
        return []

    def _default_mail_fetch(self) -> list[dict[str, Any]]:
        list_params = {
            "userId": "me",
            "q": "is:unread (is:important OR category:primary) newer_than:2d",
            "maxResults": 5,
        }
        data = _run_gws_json(["gmail", "users", "messages", "list", "--params", json.dumps(list_params)])
        if not isinstance(data, dict):
            return []
        refs = [m for m in (data.get("messages") or []) if isinstance(m, dict) and m.get("id")][:3]
        out: list[dict[str, Any]] = []
        for ref in refs:
            mid = str(ref["id"])
            get_params = {
                "userId": "me",
                "id": mid,
                "format": "metadata",
                "metadataHeaders": ["From", "Subject", "Date"],
            }
            msg = _run_gws_json(
                ["gmail", "users", "messages", "get", "--params", json.dumps(get_params)],
                timeout_s=6.0,
            )
            if not isinstance(msg, dict):
                continue
            headers_raw = (msg.get("payload") or {}).get("headers") or []
            headers: dict[str, str] = {}
            for h in headers_raw:
                if isinstance(h, dict) and h.get("name"):
                    headers[str(h["name"]).lower()] = str(h.get("value") or "")
            out.append(
                {
                    "id": mid,
                    "subject": headers.get("subject", "(No subject)"),
                    "from": headers.get("from", ""),
                    "date": headers.get("date", ""),
                    "snippet": str(msg.get("snippet") or ""),
                }
            )
        return out

    def ingest_cron_outputs(self) -> list[dict[str, Any]]:
        """Read new JSON/MD/TXT files written by June's cron jobs."""
        new_items: list[dict[str, Any]] = []
        for cdir in self.cron_dirs:
            if not cdir.exists():
                continue
            for path in sorted(cdir.iterdir()):
                if not path.is_file() or path.suffix.lower() not in {".json", ".md", ".txt"}:
                    continue
                try:
                    mtime = path.stat().st_mtime
                except OSError:
                    continue
                prev_mtime = self._seen_cron_files.get(str(path))
                if prev_mtime is not None and mtime <= prev_mtime:
                    continue
                self._seen_cron_files[str(path)] = mtime
                try:
                    raw = path.read_text(encoding="utf-8", errors="ignore").strip()
                except OSError:
                    continue
                if not raw:
                    continue
                if path.suffix.lower() == ".json":
                    try:
                        parsed = json.loads(raw)
                        title = str(parsed.get("title") or path.stem)
                        body = str(parsed.get("summary") or parsed.get("body") or raw[:240])
                    except Exception:
                        title, body = path.stem, raw[:240]
                else:
                    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
                    title = lines[0].lstrip("# ").strip()[:80] if lines else path.stem
                    body = " ".join(lines[1:])[:240] if len(lines) > 1 else raw[:240]
                item = {"id": f"cron-{path.stem}", "title": title, "body": body, "ts": mtime, "path": str(path)}
                new_items.append(item)
                self.cached_cron_items.append(item)
        self.cached_cron_items = self.cached_cron_items[-10:]
        return new_items

    def poll(self, now: Optional[float] = None, *, force: bool = False) -> dict[str, list[dict[str, Any]]]:
        t = time.time() if now is None else float(now)
        cron_new = self.ingest_cron_outputs()
        if not force and self._last_poll_ts > 0 and (t - self._last_poll_ts) < self.poll_interval_s:
            return {"events": self.cached_events, "priority_mail": self.cached_priority_mail, "cron_new": cron_new}

        self._last_poll_ts = t
        cal_fn = self._calendar_fetcher or self._default_calendar_fetch
        mail_fn = self._mail_fetcher or self._default_mail_fetch
        try:
            self.cached_events = list(cal_fn() or [])
        except Exception:
            pass
        try:
            self.cached_priority_mail = list(mail_fn() or [])
        except Exception:
            pass
        return {"events": self.cached_events, "priority_mail": self.cached_priority_mail, "cron_new": cron_new}


# ---------------------------------------------------------------------------
# Monitor 3: Missed-Notifications Digestor
# ---------------------------------------------------------------------------


def _unwrap_dbus_value(val: Any) -> Any:
    return getattr(val, "value", val)


def parse_dbus_notify_body(body: list[Any]) -> Optional[dict[str, Any]]:
    """Decode a freedesktop ``org.freedesktop.Notifications.Notify`` D-Bus body ``(susssasa{sv}i)``."""
    if not isinstance(body, (list, tuple)) or len(body) < 5:
        return None
    app = str(body[0] or "").strip()
    summary = str(body[3] or "").strip()
    text = str(body[4] or "").strip()
    if app.lower() in {"jarvis", "jarvis apex", "june"}:
        return None
    if not summary and not text:
        return None

    raw_hints = body[6] if len(body) > 6 and isinstance(body[6], dict) else {}
    hints = {str(k): _unwrap_dbus_value(v) for k, v in raw_hints.items()}

    urg_raw = hints.get("urgency", 1)
    try:
        urg_int = int(urg_raw)
    except (TypeError, ValueError):
        urg_int = 1
    urgency = {0: "low", 1: "normal", 2: "critical"}.get(urg_int, "normal")

    transient = bool(
        hints.get("transient")
        or hints.get("x-canonical-private-synchronous")
        or hints.get("synchronous")
    )
    return {
        "app": app or "System",
        "summary": summary,
        "body": text,
        "urgency": urgency,
        "transient": transient,
    }


@dataclass
class _MissedEntry:
    app: str
    summary: str
    body: str
    urgency: str
    count: int
    first_ts: float
    last_ts: float


class MissedNotificationsDigestor:
    """Buffers and deduplicates notifications arriving while user is suppressed/away."""

    def __init__(self) -> None:
        self._buffer: dict[tuple[str, str], _MissedEntry] = {}

    @property
    def count(self) -> int:
        return sum(e.count for e in self._buffer.values())

    @property
    def unique_count(self) -> int:
        return len(self._buffer)

    def ingest_notification(
        self,
        app: str,
        summary: str,
        body: str = "",
        *,
        urgency: str = "normal",
        transient: bool = False,
        suppressed: bool = True,
        ts: Optional[float] = None,
    ) -> bool:
        """Record a notification if suppressed; ignores ephemeral transient/low-urgency toasts."""
        if not suppressed or transient or str(urgency or "normal").lower() == "low":
            return False
        t = time.time() if ts is None else float(ts)
        app_clean = (app or "System").strip()
        sum_clean = (summary or "(no subject)").strip()
        body_clean = (body or "").strip()
        key = (app_clean.lower(), sum_clean.lower())
        existing = self._buffer.get(key)
        if existing is not None:
            existing.count += 1
            existing.body = body_clean or existing.body
            existing.last_ts = t
            if urgency == "critical":
                existing.urgency = "critical"
        else:
            self._buffer[key] = _MissedEntry(
                app=app_clean,
                summary=sum_clean,
                body=body_clean,
                urgency=urgency,
                count=1,
                first_ts=t,
                last_ts=t,
            )
        return True

    def build_digest_and_clear(self, now: Optional[float] = None) -> Optional[FlowEvent]:
        """Collapse all buffered notifications into one crisp briefing SmartCard."""
        if not self._buffer:
            return None
        t = time.time() if now is None else float(now)
        entries = sorted(
            self._buffer.values(),
            key=lambda e: (0 if e.urgency == "critical" else 1, -e.last_ts),
        )
        total = sum(e.count for e in entries)
        summary_items: list[str] = []
        for e in entries[:6]:
            prefix = f"{e.app} ({e.count})" if e.count > 1 else e.app
            line = f"{prefix}: {e.summary}"
            if e.body:
                line = f"{line} — {e.body[:70]}"
            summary_items.append(line)
        if len(entries) > 6:
            summary_items.append(f"+{len(entries) - 6} more notification groups")

        top_apps = list(dict.fromkeys(e.app for e in entries))[:3]
        apps_phrase = ", ".join(top_apps)
        body = " · ".join(summary_items[:3])
        spoken = (
            f"You missed {total} notification{'s' if total != 1 else ''} from {apps_phrase}."
        )
        card = make_card(
            card_id=f"digest-{int(t)}",
            variant="briefing",
            title=f"{total} missed notification{'s' if total != 1 else ''}",
            body="" if summary_items else body,
            source="sentinel",
            tier="actionable",
            auto_hide_ms=25000,
            actions=[{"id": "dismiss", "label": "Dismiss"}],
            meta={"kind": "missed_digest", "total": total, "unique": len(entries)},
            extra={"summary_items": summary_items},
            ts=t,
        )
        self._buffer.clear()
        return FlowEvent(
            event_id=card["id"],
            tier="actionable",
            title=card["title"],
            body=body,
            speak_text=spoken,
            source="sentinel",
            dedup_key="missed_notifications_digest",
            card=card,
            ts=t,
        )


# ---------------------------------------------------------------------------
# Monitor 4: System Vitals & Self-Healer (ZERO HTTP calls to Strata :8080!)
# ---------------------------------------------------------------------------


def read_mem_available_gib(meminfo_path: Path = Path("/proc/meminfo")) -> float:
    try:
        for line in meminfo_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                kb = int(line.split()[1])
                return round(kb / (1024.0 * 1024.0), 2)
    except Exception:
        pass
    return -1.0


def read_gpu_temp_c() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            timeout=1.5,
            text=True,
        ).strip()
        first = out.splitlines()[0].strip()
        return float(first)
    except Exception:
        return -1.0


def check_systemd_unit_active(unit: str) -> bool:
    try:
        proc = subprocess.run(
            ["systemctl", "--user", "is-active", "--quiet", unit],
            timeout=1.5,
        )
        return proc.returncode == 0
    except Exception:
        return False


def restart_systemd_unit(unit: str) -> bool:
    try:
        proc = subprocess.run(
            ["systemctl", "--user", "restart", unit],
            timeout=5.0,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return proc.returncode == 0
    except Exception:
        return False


class SystemVitalsMonitor:
    """Checks RAM, GPU temp, Strata TCP liveness, CDP TCP liveness, and aux daemons."""

    def __init__(
        self,
        *,
        mem_threshold_gib: float = MEM_LOW_GIB_THRESHOLD,
        gpu_temp_threshold_c: float = GPU_TEMP_HIGH_C_THRESHOLD,
        alert_cooldown_s: float = VITALS_ALERT_COOLDOWN_S,
        restart_cooldown_s: float = RESTART_COOLDOWN_S,
        auto_heal: bool = True,
        mem_reader: Optional[Callable[[], float]] = None,
        gpu_temp_reader: Optional[Callable[[], float]] = None,
        strata_probe: Optional[Callable[[], tuple[bool, int]]] = None,
        cdp_probe: Optional[Callable[[], tuple[bool, int]]] = None,
        unit_checker: Optional[Callable[[str], bool]] = None,
        unit_restarter: Optional[Callable[[str], bool]] = None,
    ) -> None:
        self.mem_threshold_gib = float(mem_threshold_gib)
        self.gpu_temp_threshold_c = float(gpu_temp_threshold_c)
        self.alert_cooldown_s = float(alert_cooldown_s)
        self.restart_cooldown_s = float(restart_cooldown_s)
        self.auto_heal = bool(auto_heal)
        self._mem_reader = mem_reader or read_mem_available_gib
        self._gpu_temp_reader = gpu_temp_reader or read_gpu_temp_c
        # Raw TCP connect probe ONLY — ZERO HTTP requests to Strata :8080!
        self._strata_probe = strata_probe or (lambda: _tcp_alive(STRATA_HOST, STRATA_PORT, 0.25))
        self._cdp_probe = cdp_probe or (lambda: _tcp_alive(CDP_HOST, CDP_PORT, 0.2))
        self._unit_checker = unit_checker or check_systemd_unit_active
        self._unit_restarter = unit_restarter or restart_systemd_unit
        self._last_alert_ts: dict[str, float] = {}
        self._last_restart_ts: dict[str, float] = {}

    def _can_alert(self, key: str, now: float) -> bool:
        prev = self._last_alert_ts.get(key, 0.0)
        if prev > 0 and (now - prev) < self.alert_cooldown_s:
            return False
        self._last_alert_ts[key] = now
        return True

    def _maybe_heal_unit(self, unit: str, now: float) -> bool:
        if not self.auto_heal:
            return False
        prev = self._last_restart_ts.get(unit, 0.0)
        if prev > 0 and (now - prev) < self.restart_cooldown_s:
            return False
        self._last_restart_ts[unit] = now
        return bool(self._unit_restarter(unit))

    def poll(self, now: Optional[float] = None) -> tuple[dict[str, Any], list[FlowEvent]]:
        t = time.time() if now is None else float(now)
        mem_gib = float(self._mem_reader())
        gpu_temp = float(self._gpu_temp_reader())
        strata_ok, strata_ms = self._strata_probe()
        cdp_ok, cdp_ms = self._cdp_probe()
        edge_ok = bool(self._unit_checker("jarvis-edge.service"))
        hud_ok = bool(self._unit_checker("jarvis-hud.service"))

        alerts: list[str] = []
        events: list[FlowEvent] = []

        if 0.0 <= mem_gib < self.mem_threshold_gib:
            msg = f"Low RAM: {mem_gib:.1f} GiB available (threshold {self.mem_threshold_gib:.1f} GiB)"
            alerts.append(msg)
            if self._can_alert("low_ram", t):
                card = make_card(
                    card_id="vital-low-ram",
                    variant="alert",
                    title="Low Memory Warning",
                    body=msg,
                    source="sentinel",
                    tier="critical",
                    auto_hide_ms=20000,
                    actions=[{"id": "dismiss", "label": "Dismiss"}],
                    meta={"kind": "vital", "metric": "mem_avail_gib", "value": mem_gib},
                    ts=t,
                )
                events.append(
                    FlowEvent(
                        event_id="vital-low-ram",
                        tier="critical",
                        title="Low memory warning",
                        body=msg,
                        speak_text=f"Heads up, free RAM is down to {mem_gib:.1f} gigs.",
                        source="sentinel",
                        dedup_key="vital:low_ram",
                        card=card,
                        ts=t,
                    )
                )

        if gpu_temp > self.gpu_temp_threshold_c:
            msg = f"RTX 3060 hot: {gpu_temp:.0f}°C (threshold {self.gpu_temp_threshold_c:.0f}°C)"
            alerts.append(msg)
            if self._can_alert("gpu_temp", t):
                card = make_card(
                    card_id="vital-gpu-temp",
                    variant="alert",
                    title="GPU Thermal Alert",
                    body=msg,
                    source="sentinel",
                    tier="critical",
                    auto_hide_ms=20000,
                    actions=[{"id": "dismiss", "label": "Dismiss"}],
                    meta={"kind": "vital", "metric": "gpu_temp_c", "value": gpu_temp},
                    ts=t,
                )
                events.append(
                    FlowEvent(
                        event_id="vital-gpu-temp",
                        tier="critical",
                        title="GPU thermal alert",
                        body=msg,
                        speak_text=f"Heads up, your GPU just hit {gpu_temp:.0f} degrees.",
                        source="sentinel",
                        dedup_key="vital:gpu_temp",
                        card=card,
                        ts=t,
                    )
                )

        if not strata_ok:
            alerts.append("Strata :8080 unreachable")

        edge_detail = ""
        if not edge_ok:
            healed = self._maybe_heal_unit("jarvis-edge.service", t)
            edge_detail = "restarting" if healed else "down"
            alerts.append(f"jarvis-edge {edge_detail}")

        hud_detail = ""
        if not hud_ok:
            healed = self._maybe_heal_unit("jarvis-hud.service", t)
            hud_detail = "restarting" if healed else "down"
            alerts.append(f"jarvis-hud {hud_detail}")

        health_payload: dict[str, Any] = {
            "type": "service_health",
            "ts": t,
            "source": "sentinel",
            "services": {
                "strata": {
                    "ok": strata_ok,
                    "latency_ms": strata_ms if strata_ok else -1,
                    "detail": "" if strata_ok else "port 8080 unreachable",
                },
                "edge": {"ok": edge_ok, "detail": edge_detail},
                "sentinel": {"ok": True, "detail": ""},
                "cdp": {
                    "ok": cdp_ok,
                    "latency_ms": cdp_ms if cdp_ok else -1,
                    "detail": "" if cdp_ok else "port 9223 closed",
                },
                "hud": {"ok": hud_ok, "detail": hud_detail},
            },
            "vitals": {
                "mem_avail_gib": mem_gib,
                "gpu_temp_c": gpu_temp,
                "alerts": alerts,
            },
        }
        return health_payload, events


# ---------------------------------------------------------------------------
# Monitor 5: Presence & Transition Detector
# ---------------------------------------------------------------------------


def _detect_screen_locked() -> bool:
    try:
        proc = subprocess.run(["pgrep", "-x", "hyprlock"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=1.0)
        return proc.returncode == 0
    except Exception:
        return False


def _detect_dpms_off() -> bool:
    try:
        raw = subprocess.check_output(["hyprctl", "monitors", "-j"], timeout=1.0, text=True)
        monitors = json.loads(raw)
        if not monitors:
            return False
        return all(not bool(m.get("dpmsStatus", True)) for m in monitors if isinstance(m, dict))
    except Exception:
        return False


class PresenceDetector:
    """Detects screen unlock, DPMS wake, desk return (>20m idle), and morning brief."""

    def __init__(
        self,
        *,
        desk_return_idle_s: float = DESK_RETURN_IDLE_S,
        morning_brief_idle_s: float = MORNING_BRIEF_IDLE_S,
        lock_detector: Optional[Callable[[], bool]] = None,
        dpms_off_detector: Optional[Callable[[], bool]] = None,
    ) -> None:
        self.desk_return_idle_s = float(desk_return_idle_s)
        self.morning_brief_idle_s = float(morning_brief_idle_s)
        self._lock_detector = lock_detector or _detect_screen_locked
        self._dpms_off_detector = dpms_off_detector or _detect_dpms_off
        self.is_locked: bool = False
        self.is_dpms_off: bool = False
        self.last_active_ts: float = time.time()
        self._last_brief_date: str = ""
        self._away_started_ts: Optional[float] = None

    @property
    def is_away(self) -> bool:
        return self.is_locked or self.is_dpms_off

    def update(self, now: Optional[float] = None, *, idle_s: Optional[float] = None) -> list[str]:
        t = time.time() if now is None else float(now)
        locked = bool(self._lock_detector())
        dpms_off = bool(self._dpms_off_detector())
        transitions: list[str] = []

        was_away = self.is_away
        now_away = locked or dpms_off
        if now_away and not was_away:
            self._away_started_ts = t

        effective_idle = float(idle_s) if idle_s is not None else (
            (t - self._away_started_ts) if self._away_started_ts is not None else max(0.0, t - self.last_active_ts)
        )

        if self.is_locked and not locked:
            transitions.append("screen_unlock")
        if self.is_dpms_off and not dpms_off:
            transitions.append("dpms_wake")

        if (was_away and not now_away) or ("screen_unlock" in transitions) or ("dpms_wake" in transitions):
            today = dt.datetime.fromtimestamp(t).strftime("%Y-%m-%d")
            if effective_idle >= self.desk_return_idle_s:
                transitions.append("desk_return")
            if self._last_brief_date != today or effective_idle >= self.morning_brief_idle_s:
                transitions.append("morning_brief_due")
                self._last_brief_date = today
            self._away_started_ts = None
            self.last_active_ts = t
        elif not now_away:
            self.last_active_ts = t

        self.is_locked = locked
        self.is_dpms_off = dpms_off
        return transitions


# ---------------------------------------------------------------------------
# Monitor 6: Personal Reminders Ticker
# ---------------------------------------------------------------------------


class RemindersTicker:
    """Reads `~/.local/share/jarvis/reminders.json` and fires exact wall-clock reminders."""

    def __init__(self, reminders_path: Path = REMINDERS_PATH) -> None:
        self.reminders_path = Path(reminders_path)
        self._fired_ids: set[str] = set()
        self._snoozed_until: dict[str, float] = {}

    def _load_raw(self) -> list[dict[str, Any]]:
        if not self.reminders_path.exists():
            return []
        try:
            data = json.loads(self.reminders_path.read_text(encoding="utf-8"))
        except Exception:
            return []
        if isinstance(data, list):
            return [r for r in data if isinstance(r, dict)]
        if isinstance(data, dict):
            items = data.get("reminders") or []
            return [r for r in items if isinstance(r, dict)]
        return []

    def snooze(self, reminder_id: str, minutes: float = 5.0, now: Optional[float] = None) -> float:
        t = time.time() if now is None else float(now)
        wake_ts = t + max(1.0, float(minutes) * 60.0)
        rid = str(reminder_id).removeprefix("rem-card-")
        self._fired_ids.discard(rid)
        self._snoozed_until[rid] = wake_ts
        return wake_ts

    def dismiss(self, reminder_id: str) -> None:
        rid = str(reminder_id).removeprefix("rem-card-")
        self._fired_ids.add(rid)
        self._snoozed_until.pop(rid, None)

    def poll(self, now: Optional[float] = None) -> tuple[list[dict[str, Any]], list[FlowEvent]]:
        t = time.time() if now is None else float(now)
        ticks: list[dict[str, Any]] = []
        events: list[FlowEvent] = []
        for idx, rem in enumerate(self._load_raw()):
            status = str(rem.get("state") or rem.get("status") or "pending").lower()
            if status in {"done", "cancelled", "canceled", "dismissed"}:
                continue
            rid = str(rem.get("id") or f"r-{idx}")
            text = str(rem.get("text") or rem.get("title") or "Reminder").strip()
            due_ts = (
                _parse_iso_or_epoch(rem.get("due_ts"))
                or _parse_iso_or_epoch(rem.get("due"))
                or _parse_iso_or_epoch(rem.get("when_iso"))
                or _parse_iso_or_epoch(rem.get("when"))
            )
            if due_ts is None:
                continue
            effective_due = self._snoozed_until.get(rid, due_ts)
            if rid in self._fired_ids:
                continue
            if t >= effective_due:
                self._fired_ids.add(rid)
                self._snoozed_until.pop(rid, None)
                tick = {
                    "type": "reminder_tick",
                    "id": rid,
                    "text": text,
                    "due_ts": effective_due,
                    "state": "due",
                    "ts": t,
                    "source": "sentinel",
                    "tier": "critical",
                }
                ticks.append(tick)
                card = make_card(
                    card_id=f"rem-card-{rid}",
                    variant="briefing",
                    title="Reminder",
                    body=text,
                    source="sentinel",
                    tier="critical",
                    auto_hide_ms=0,
                    actions=[
                        {"id": "snooze", "label": "Snooze 5m", "minutes": 5},
                        {"id": "dismiss", "label": "Done"},
                    ],
                    meta={"kind": "reminder", "reminder_id": rid, "due_ts": effective_due},
                    ts=t,
                )
                events.append(
                    FlowEvent(
                        event_id=card["id"],
                        tier="critical",
                        title=f"Reminder: {text}",
                        body=text,
                        speak_text=f"Reminder: {text}.",
                        source="sentinel",
                        dedup_key=f"reminder:{rid}",
                        card=card,
                        ts=t,
                    )
                )
        return ticks, events


# ---------------------------------------------------------------------------
# Silent Pre-Emptive Background Prep (Tier-2 Cloud Flash-Lite ONLY)
# ---------------------------------------------------------------------------


class CloudLitePrep:
    """Optional Tier-2 Cloud (Gemini Flash-Lite) summarizer with zero Strata load."""

    def __init__(self, api_key: Optional[str] = None, model: str = DEFAULT_CLOUD_MODEL) -> None:
        self.api_key = _load_env_var("GOOGLE_API_KEY") if api_key is None else api_key
        self.model = model
        self._staged_meeting_ids: set[str] = set()
        self._nudged_meeting_ids: set[str] = set()

    async def summarize(self, prompt: str, fallback: str) -> str:
        """Call Gemini Flash-Lite ONLY (never touches localhost:8080)."""
        if not self.api_key:
            return fallback
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{urllib.parse.quote(self.model)}:generateContent"
        if ":8080" in url or "127.0.0.1" in url or "localhost" in url:
            return fallback
        try:
            async with httpx.AsyncClient(timeout=4.0) as client:
                resp = await client.post(
                    url,
                    params={"key": self.api_key},
                    json={
                        "contents": [{"parts": [{"text": prompt}]}],
                        "generationConfig": {"maxOutputTokens": 120, "temperature": 0.2},
                    },
                )
            if resp.status_code >= 300:
                return fallback
            data = resp.json()
            text = (
                data.get("candidates", [{}])[0]
                .get("content", {})
                .get("parts", [{}])[0]
                .get("text", "")
                .strip()
            )
            return text or fallback
        except Exception:
            return fallback

    async def build_morning_brief(
        self,
        *,
        events: list[dict[str, Any]],
        priority_mail: list[dict[str, Any]],
        cron_items: list[dict[str, Any]],
        finished_downloads: list[str],
        now: Optional[float] = None,
    ) -> FlowEvent:
        t = time.time() if now is None else float(now)
        bits: list[str] = []
        summary_items: list[str] = []
        if events:
            bits.append(f"{len(events)} thing{'s' if len(events) != 1 else ''} on your calendar")
            for ev in events[:2]:
                summary_items.append(f"Calendar: {ev.get('summary') or ev.get('title') or 'Event'}")
        if priority_mail:
            bits.append(f"{len(priority_mail)} priority email{'s' if len(priority_mail) != 1 else ''}")
            for m in priority_mail[:2]:
                summary_items.append(f"Mail: {m.get('subject') or 'Unread email'}")
        if finished_downloads:
            bits.append(f"{', '.join(finished_downloads[:2])} finished downloading")
            summary_items.append(f"Downloads done: {', '.join(finished_downloads[:3])}")
        for c in cron_items[:2]:
            summary_items.append(f"Brief: {c.get('title') or 'Update'}")

        if not bits:
            fallback = "Desk's clear — no urgent mail or meetings right now."
        else:
            fallback = "Morning — " + ", ".join(bits) + "."

        if self.api_key and summary_items:
            prompt = (
                "Write ONE crisp, casual spoken sentence summarizing these desktop updates "
                "(no markdown, max 25 words):\n" + "\n".join(summary_items)
            )
            spoken = await self.summarize(prompt, fallback)
        else:
            spoken = fallback

        actions: list[dict[str, Any]] = [{"id": "dismiss", "label": "Dismiss"}]
        if priority_mail:
            actions.insert(0, {"id": "open", "label": "Open Mail", "url": "https://mail.google.com"})
        card = make_card(
            card_id=f"morning-brief-{int(t)}",
            variant="briefing",
            title="Welcome Back Brief",
            body=spoken,
            source="sentinel",
            tier="actionable",
            auto_hide_ms=30000,
            actions=actions,
            meta={"kind": "morning_brief"},
            extra={"summary_items": summary_items},
            ts=t,
        )
        return FlowEvent(
            event_id=card["id"],
            tier="actionable",
            title="Welcome back brief",
            body=spoken,
            speak_text=spoken,
            source="sentinel",
            dedup_key="morning_brief",
            card=card,
            ts=t,
        )

    def check_pre_meetings(
        self,
        events: list[dict[str, Any]],
        now: Optional[float] = None,
    ) -> list[FlowEvent]:
        """Stage Join & Mute card at 10m before event; nudge critically at 5m."""
        t = time.time() if now is None else float(now)
        out: list[FlowEvent] = []
        for idx, ev in enumerate(events):
            if not isinstance(ev, dict):
                continue
            eid = str(ev.get("id") or f"ev-{idx}")
            title = str(ev.get("summary") or ev.get("title") or "Upcoming meeting")
            start_raw = ev.get("start_ts") or ev.get("start")
            if isinstance(start_raw, dict):
                start_raw = start_raw.get("dateTime") or start_raw.get("date")
            start_ts = _parse_iso_or_epoch(start_raw)
            if start_ts is None:
                continue
            mins_until = (start_ts - t) / 60.0
            if mins_until < -1.0 or mins_until > 10.5:
                continue
            urls = extract_meeting_urls(ev)
            join_url = urls[0] if urls else ""

            actions: list[dict[str, Any]] = []
            if join_url:
                actions.append({"id": "open", "label": "Join & Mute", "url": join_url, "mute_notifications": True})
            actions.append({"id": "snooze", "label": "Snooze 5m", "minutes": 5})
            actions.append({"id": "dismiss", "label": "Dismiss"})

            if mins_until <= 5.0 and eid not in self._nudged_meeting_ids:
                self._nudged_meeting_ids.add(eid)
                self._staged_meeting_ids.add(eid)
                mins_int = max(1, int(round(mins_until)))
                card = make_card(
                    card_id=f"meeting-{eid}",
                    variant="briefing",
                    title=f"{title} in {mins_int}m",
                    body=join_url or "Starts soon.",
                    source="sentinel",
                    tier="critical",
                    auto_hide_ms=0,
                    actions=actions,
                    meta={"kind": "pre_meeting", "event_id": eid, "url": join_url, "urls": urls},
                    ts=t,
                )
                out.append(
                    FlowEvent(
                        event_id=card["id"],
                        tier="critical",
                        title=f"{title} in {mins_int} minutes",
                        body=card["body"],
                        speak_text=f"{title} starts in {mins_int} minutes.",
                        source="sentinel",
                        dedup_key=f"meeting:{eid}",
                        card=card,
                        ts=t,
                    )
                )
            elif 5.0 < mins_until <= 10.5 and eid not in self._staged_meeting_ids:
                self._staged_meeting_ids.add(eid)
                mins_int = max(5, int(round(mins_until)))
                card = make_card(
                    card_id=f"meeting-{eid}",
                    variant="briefing",
                    title=f"Up next: {title} ({mins_int}m)",
                    body=join_url or "Pre-meeting card staged.",
                    source="sentinel",
                    tier="actionable",
                    auto_hide_ms=60000,
                    actions=actions,
                    meta={"kind": "pre_meeting", "event_id": eid, "url": join_url, "urls": urls},
                    ts=t,
                )
                out.append(
                    FlowEvent(
                        event_id=card["id"],
                        tier="actionable",
                        title=f"{title} in {mins_int} minutes",
                        body=card["body"],
                        speak_text=f"{title} is coming up in {mins_int} minutes.",
                        source="sentinel",
                        dedup_key=f"meeting:{eid}",
                        card=card,
                        ts=t,
                    )
                )
        return out

    def build_shadow_research_event(
        self,
        *,
        title: str,
        summary: str,
        url: str = "",
        workspace: str = "special:jarvis",
        sources: Optional[list[str]] = None,
        now: Optional[float] = None,
    ) -> FlowEvent:
        t = time.time() if now is None else float(now)
        actions: list[dict[str, Any]] = []
        if url:
            actions.append({"id": "open", "label": "Open Tab", "url": url})
        actions.append({"id": "summon", "label": "Summon Shadow", "workspace": workspace})
        actions.append({"id": "dismiss", "label": "Dismiss"})
        card = make_card(
            card_id=f"research-{int(t * 1000) & 0xFFFFFF:x}",
            variant="briefing",
            title=title,
            body=summary,
            source="sentinel",
            tier="actionable",
            auto_hide_ms=30000,
            actions=actions,
            meta={"kind": "shadow_research", "url": url, "workspace": workspace, "sources": sources or []},
            extra={"summary_items": sources or []},
            ts=t,
        )
        return FlowEvent(
            event_id=card["id"],
            tier="actionable",
            title=title,
            body=summary,
            speak_text=f"Finished looking up {title}.",
            source="sentinel",
            dedup_key=f"research:{title.lower()[:40]}",
            card=card,
            ts=t,
        )


# ---------------------------------------------------------------------------
# Unified Unix Socket Event Bus (`events.sock`)
# ---------------------------------------------------------------------------


class EventBus:
    """Multi-client NDJSON Unix domain socket hub with broadcast and action routing."""

    def __init__(
        self,
        sock_path: Path = EVENTS_SOCK,
        on_message: Optional[Callable[[dict[str, Any], asyncio.StreamWriter], Awaitable[None]]] = None,
    ) -> None:
        self.sock_path = Path(sock_path)
        self._on_message = on_message
        self._clients: set[asyncio.StreamWriter] = set()
        self._client_roles: dict[asyncio.StreamWriter, str] = {}
        self._server: Optional[asyncio.AbstractServer] = None

    async def start(self) -> None:
        self.sock_path.parent.mkdir(parents=True, exist_ok=True)
        if self.sock_path.exists():
            try:
                self.sock_path.unlink()
            except OSError:
                pass
        self._server = await asyncio.start_unix_server(self._handle_client, path=str(self.sock_path))
        os.chmod(self.sock_path, 0o600)

    async def stop(self) -> None:
        for writer in list(self._clients):
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass
        self._clients.clear()
        self._client_roles.clear()
        if self._server is not None:
            self._server.close()
            try:
                await self._server.wait_closed()
            except Exception:
                pass
            self._server = None
        if self.sock_path.exists():
            try:
                self.sock_path.unlink()
            except OSError:
                pass

    async def send_to(self, writer: asyncio.StreamWriter, payload: dict[str, Any]) -> bool:
        line = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        try:
            writer.write(line)
            await writer.drain()
            return True
        except Exception:
            self._clients.discard(writer)
            self._client_roles.pop(writer, None)
            return False

    async def broadcast(
        self,
        payload: dict[str, Any],
        *,
        exclude: Optional[asyncio.StreamWriter] = None,
    ) -> int:
        line = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        sent = 0
        dead: list[asyncio.StreamWriter] = []
        for writer in list(self._clients):
            if exclude is not None and writer is exclude:
                continue
            try:
                writer.write(line)
                await writer.drain()
                sent += 1
            except Exception:
                dead.append(writer)
        for writer in dead:
            self._clients.discard(writer)
            self._client_roles.pop(writer, None)
            try:
                writer.close()
            except Exception:
                pass
        return sent

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self._clients.add(writer)
        try:
            while True:
                raw = await reader.readline()
                if not raw:
                    break
                text = raw.decode("utf-8", errors="ignore").strip()
                if not text:
                    continue
                try:
                    msg = json.loads(text)
                except json.JSONDecodeError:
                    continue
                if not isinstance(msg, dict):
                    continue
                if msg.get("type") == "subscribe":
                    self._client_roles[writer] = str(msg.get("role") or "client")
                    await self.send_to(writer, {"type": "subscribed", "ok": True, "ts": time.time()})
                    continue
                if self._on_message is not None:
                    await self._on_message(msg, writer)
                else:
                    await self.broadcast(msg)
        except Exception:
            pass
        finally:
            self._clients.discard(writer)
            self._client_roles.pop(writer, None)
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass


class KanbanVoiceMonitor:
    """Zero-LLM read-only watcher for voice-escalated Hermes Kanban tasks (`created_by = 'jarvis-voice'`)."""

    def __init__(self, db_path: Path = KANBAN_DB_PATH, *, poll_interval_s: float = 6.0) -> None:
        self.db_path = Path(db_path)
        self.poll_interval_s = float(poll_interval_s)
        self._last_poll_ts: float = 0.0
        self._notified: dict[str, str] = {}
        self._primed: bool = False

    def _read_voice_tasks(self) -> list[dict[str, Any]]:
        if not self.db_path.is_file():
            return []
        try:
            conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True, timeout=0.5)
            conn.row_factory = sqlite3.Row
            try:
                rows = conn.execute(
                    "SELECT id, title, status, result, last_failure_error, completed_at "
                    "FROM tasks WHERE created_by = 'jarvis-voice' "
                    "ORDER BY created_at DESC LIMIT 20"
                ).fetchall()
                return [dict(r) for r in rows]
            finally:
                conn.close()
        except Exception:
            return []

    def poll(self, now: Optional[float] = None) -> tuple[list[dict[str, Any]], list[FlowEvent]]:
        t = time.time() if now is None else float(now)
        if self._last_poll_ts > 0.0 and (t - self._last_poll_ts) < self.poll_interval_s:
            return [], []
        self._last_poll_ts = t

        rows = self._read_voice_tasks()
        if not self._primed:
            self._primed = True
            for r in rows:
                st = str(r.get("status") or "").lower()
                if st in ("done", "review", "blocked", "archived"):
                    self._notified[str(r.get("id") or "")] = st
            return [], []

        job_updates: list[dict[str, Any]] = []
        events: list[FlowEvent] = []
        for r in rows:
            tid = str(r.get("id") or "")
            if not tid:
                continue
            st = str(r.get("status") or "").lower()
            if st not in ("done", "review", "blocked"):
                continue
            if self._notified.get(tid) == st:
                continue
            self._notified[tid] = st

            title = str(r.get("title") or tid).strip()
            raw_summary = str(r.get("result") or r.get("last_failure_error") or "").strip()
            summary = raw_summary[:280] if raw_summary else f"Task {title} is now {st}."
            label = "Done" if st == "done" else ("Needs review" if st == "review" else "Blocked")
            hud_status = "done" if st == "done" else ("ready" if st == "review" else "failed")

            job_updates.append(
                {
                    "type": "job_update",
                    "kind": "kanban",
                    "job_id": tid,
                    "title": title[:42],
                    "detail": label,
                    "status": hud_status,
                }
            )
            card = make_card(
                card_id=f"kanban-{tid}-{st}",
                variant="briefing" if st != "blocked" else "alert",
                title=f"Kanban {label}: {title[:48]}",
                body=summary,
                source="kanban",
                tier="actionable",
                auto_hide_ms=22000,
                actions=[
                    {"id": "copy", "label": "Copy", "value": summary},
                    {"id": "dismiss", "label": "Dismiss"},
                ],
                meta={"task_id": tid, "status": st},
                ts=t,
            )
            speak = (
                f"Finished {title}. {summary[:140]}"
                if st == "done"
                else f"Heads up, {title} needs your input on Kanban."
            )
            events.append(
                FlowEvent(
                    event_id=card["id"],
                    tier="actionable",
                    title=card["title"],
                    body=summary,
                    speak_text=speak,
                    source="kanban",
                    dedup_key=f"kanban:{tid}:{st}",
                    card=card,
                    ts=t,
                )
            )
        return job_updates, events


# ---------------------------------------------------------------------------
# Main Sentinel Orchestrator
# ---------------------------------------------------------------------------


class SentinelDaemon:
    """Coordinates all 6 zero-LLM monitors, FlowGate, CloudLitePrep, and EventBus."""

    def __init__(
        self,
        *,
        sock_path: Path = EVENTS_SOCK,
        wake_sock: Path = WAKE_SOCK,
        hud_sock: Path = HUD_SOCK,
        flow_gate: Optional[FlowGate] = None,
        downloads: Optional[DownloadsMonitor] = None,
        schedule_mail: Optional[ScheduleMailMonitor] = None,
        digestor: Optional[MissedNotificationsDigestor] = None,
        vitals: Optional[SystemVitalsMonitor] = None,
        presence: Optional[PresenceDetector] = None,
        reminders: Optional[RemindersTicker] = None,
        kanban: Optional[KanbanVoiceMonitor] = None,
        prep: Optional[CloudLitePrep] = None,
        tick_interval_s: float = 2.0,
        vitals_interval_s: float = 15.0,
        enable_dbus_notifications: bool = False,
        enable_timeline: bool = False,
        announce_fn: Optional[Callable[[str, str, bool], bool]] = None,
        hud_fn: Optional[Callable[[dict[str, Any]], bool]] = None,
    ) -> None:
        self.tick_interval_s = float(tick_interval_s)
        self.vitals_interval_s = float(vitals_interval_s)
        self.enable_dbus_notifications = bool(enable_dbus_notifications)
        self.enable_timeline = bool(enable_timeline)
        self.sentinel_enabled: bool = True
        self.timeline: Optional[ActivityTimelineCollector] = None

        self.presence = presence or PresenceDetector()
        self.flow_gate = flow_gate or FlowGate(away_detector=lambda: self.presence.is_away)
        self.downloads = downloads or DownloadsMonitor()
        self.schedule_mail = schedule_mail or ScheduleMailMonitor()
        self.digestor = digestor or MissedNotificationsDigestor()
        self.vitals = vitals or SystemVitalsMonitor()
        self.reminders = reminders or RemindersTicker()
        self.kanban = kanban or KanbanVoiceMonitor()
        self.prep = prep or CloudLitePrep()

        self._announce_fn = announce_fn or (
            lambda text, title, earcon: _send_wake_announce(text, title, earcon=earcon, sock_path=wake_sock)
        )
        self._hud_fn = hud_fn or (lambda payload: _send_hud_payload(payload, sock_path=hud_sock))

        self.bus = EventBus(sock_path=sock_path, on_message=self._handle_bus_message)
        self.active_cards: dict[str, dict[str, Any]] = {}
        self._progress_card_sigs: dict[str, tuple[Any, ...]] = {}
        self.last_service_health: Optional[dict[str, Any]] = None
        self.last_flow_state: Optional[dict[str, Any]] = None
        self._last_vitals_ts: float = 0.0
        self._recent_finished_downloads: list[str] = []
        self._spoken_log: list[str] = []
        self._action_handlers: list[Callable[[dict[str, Any]], Any]] = []

    def register_action_handler(self, fn: Callable[[dict[str, Any]], Any]) -> None:
        self._action_handlers.append(fn)

    async def _dispatch_flow_event(self, event: FlowEvent, *, now: Optional[float] = None) -> None:
        decision = self.flow_gate.evaluate(event, now=now)
        if decision.show_card and event.card is not None:
            self.active_cards[event.card["id"]] = event.card
            await self.bus.broadcast(event.card)
            self._hud_fn(event.card)
        elif decision.show_badge and event.card is not None and event.tier == "ambient":
            self.active_cards[event.card["id"]] = event.card
            await self.bus.broadcast(event.card)
        if decision.speak and event.speak_text:
            self._spoken_log.append(event.speak_text)
            self._announce_fn(event.speak_text, event.title, decision.play_earcon)

    async def _deliver_flush(self, flush: BreakpointFlush) -> None:
        for card in flush.cards:
            self.active_cards[card["id"]] = card
            await self.bus.broadcast(card)
            self._hud_fn(card)
        if flush.spoken_summary:
            self._spoken_log.append(flush.spoken_summary)
            self._announce_fn(flush.spoken_summary, "Jarvis Brief", flush.play_earcon)

    async def _handle_bus_message(self, msg: dict[str, Any], writer: asyncio.StreamWriter) -> None:
        mtype = str(msg.get("type") or "")
        now = time.time()

        if mtype == "get_state":
            await self.bus.send_to(
                writer,
                {"type": "quiet_mode", "enabled": self.flow_gate.quiet_mode, "ts": now, "source": "sentinel"},
            )
            await self.bus.send_to(
                writer,
                {"type": "sentinel_enabled", "enabled": self.sentinel_enabled, "ts": now, "source": "sentinel"},
            )
            if self.last_service_health:
                await self.bus.send_to(writer, self.last_service_health)
            if self.last_flow_state:
                await self.bus.send_to(writer, self.last_flow_state)
            for card in list(self.active_cards.values()):
                await self.bus.send_to(writer, card)
            return

        if mtype == "quiet_mode":
            enabled = bool(msg.get("enabled", False))
            self.flow_gate.set_quiet_mode(enabled)
            await self.bus.broadcast({"type": "quiet_mode", "enabled": enabled, "ts": now, "source": msg.get("source", "hud")})
            await self._publish_flow_state(now)
            return

        if mtype == "sentinel_enabled":
            self.sentinel_enabled = bool(msg.get("enabled", True))
            await self.bus.broadcast({"type": "sentinel_enabled", "enabled": self.sentinel_enabled, "ts": now, "source": msg.get("source", "hud")})
            return

        if mtype == "get_pending_confirm":
            pending = sorted(
                (
                    c
                    for c in self.active_cards.values()
                    if isinstance(c, dict) and (c.get("variant") == "confirm" or c.get("requires_confirm"))
                ),
                key=lambda c: float(c.get("ts") or 0.0),
                reverse=True,
            )
            if pending:
                top = pending[0]
                await self.bus.send_to(
                    writer,
                    {
                        "type": "pending_confirm",
                        "card_id": str(top.get("id") or ""),
                        "title": str(top.get("title") or ""),
                        "ts": now,
                    },
                )
            else:
                await self.bus.send_to(
                    writer,
                    {"type": "pending_confirm", "card_id": "", "title": "", "ts": now},
                )
            return

        if mtype == "action":
            action = str(msg.get("action") or "").lower()
            card_id = str(msg.get("card_id") or "")
            payload = msg.get("payload") if isinstance(msg.get("payload"), dict) else {}
            # Fan out to ALL clients (so safety_gate / hud / mind all receive the action callback).
            await self.bus.broadcast(msg)
            ok = True
            detail = "forwarded"
            dismiss_after_ack: Optional[dict[str, Any]] = None
            if action in ("confirm", "cancel") and card_id and card_id in self.active_cards:
                self.active_cards.pop(card_id, None)
                dismiss_after_ack = {"type": "card_dismiss", "id": card_id, "ts": now, "source": "sentinel"}
                self._hud_fn({"type": "card_clear", "id": card_id})
                detail = f"{action}ed"
            elif action == "dismiss":
                if card_id:
                    self.active_cards.pop(card_id, None)
                    if card_id.startswith("rem-card-"):
                        self.reminders.dismiss(card_id)
                    await self.bus.broadcast({"type": "card_dismiss", "id": card_id, "ts": now, "source": "sentinel"})
                detail = "dismissed"
            elif action == "snooze":
                mins = float(payload.get("minutes", 5) or 5)
                if card_id:
                    self.active_cards.pop(card_id, None)
                    await self.bus.broadcast({"type": "card_dismiss", "id": card_id, "ts": now, "source": "sentinel"})
                    if card_id.startswith("rem-card-"):
                        wake_ts = self.reminders.snooze(card_id, minutes=mins, now=now)
                        rid = card_id.removeprefix("rem-card-")
                        await self.bus.broadcast(
                            {
                                "type": "reminder_tick",
                                "id": rid,
                                "text": str(payload.get("text") or "Snoozed reminder"),
                                "due_ts": wake_ts,
                                "state": "snoozed",
                                "ts": now,
                                "source": "sentinel",
                                "tier": "ambient",
                            }
                        )
                detail = f"snoozed_{int(mins)}m"
            elif action == "open" and payload.get("mute_notifications"):
                self.flow_gate.set_quiet_mode(True)
                await self.bus.broadcast({"type": "quiet_mode", "enabled": True, "ts": now, "source": "sentinel"})
                detail = "opened_and_muted"
            for handler in self._action_handlers:
                try:
                    handler(msg)
                except Exception:
                    pass
            await self.bus.broadcast(
                {
                    "type": "action_ack",
                    "action": action,
                    "card_id": card_id,
                    "ok": ok,
                    "detail": detail,
                    "ts": now,
                }
            )
            if dismiss_after_ack is not None:
                await self.bus.broadcast(dismiss_after_ack)
            return

        if mtype == "card":
            cid = str(msg.get("id") or "")
            if cid:
                self.active_cards[cid] = msg
            await self.bus.broadcast(msg, exclude=writer)
            if msg.get("variant") == "confirm" or msg.get("requires_confirm"):
                self._hud_fn(msg)
            return

        if mtype == "card_dismiss":
            cid = str(msg.get("id") or "")
            if cid:
                self.active_cards.pop(cid, None)
            await self.bus.broadcast(msg, exclude=writer)
            return

        # Broadcast any other event (e.g. walkthrough_advance, reminder_tick) to peers.
        await self.bus.broadcast(msg, exclude=writer)

    async def _publish_flow_state(self, now: float) -> dict[str, Any]:
        snap = self.flow_gate.snapshot(now)
        payload = snap.to_dict(queued_count=self.flow_gate.queued_count)
        self.last_flow_state = payload
        await self.bus.broadcast(payload)
        return payload

    async def run_tick(self, now: Optional[float] = None, *, force_vitals: bool = False) -> None:
        """Execute one zero-LLM monitoring cycle across all 6 monitors."""
        t = time.time() if now is None else float(now)
        if not self.sentinel_enabled:
            return

        transitions = self.presence.update(t)
        snap = self.flow_gate.snapshot(t)
        bp_trigger = self.flow_gate.detect_breakpoint(
            snap,
            external_trigger="desk_unlock" if ("screen_unlock" in transitions or "dpms_wake" in transitions) else None,
            now=t,
        )

        # Monitor 1: Downloads & Watchers
        progress_cards, dl_completions = self.downloads.poll(t)
        active_dl_ids = {c["id"] for c in progress_cards}
        for cid in list(self.active_cards.keys()):
            if (cid.startswith("dl-steam-") or cid.startswith("dl-file-") or cid.startswith("watch-")) and (
                cid not in active_dl_ids and "-done-" not in cid
            ):
                self.active_cards.pop(cid, None)
                self._progress_card_sigs.pop(cid, None)
                await self.bus.broadcast({"type": "card_dismiss", "id": cid, "ts": t, "source": "sentinel"})
        has_priority_card = any(
            isinstance(c, dict)
            and (c.get("variant") in ("confirm", "alert") or bool(c.get("requires_confirm")))
            for c in self.active_cards.values()
        )
        for pcard in progress_cards:
            pcid = pcard["id"]
            if pcid.startswith("watch-") and has_priority_card:
                self.active_cards[pcid] = pcard
                continue
            sig = (
                pcard.get("title"),
                pcard.get("body"),
                pcard.get("percent"),
                pcard.get("eta_text"),
                pcard.get("state"),
            )
            self.active_cards[pcid] = pcard
            if self._progress_card_sigs.get(pcid) != sig:
                self._progress_card_sigs[pcid] = sig
                await self.bus.broadcast(pcard)
        for ev in dl_completions:
            self._recent_finished_downloads.append(ev.title)
            await self._dispatch_flow_event(ev, now=t)

        # Monitor 2: Schedule, Priority Mail & June Cron
        sched = self.schedule_mail.poll(t)
        for ev in self.prep.check_pre_meetings(sched["events"], now=t):
            await self._dispatch_flow_event(ev, now=t)
        for cron_item in sched["cron_new"]:
            ccard = make_card(
                card_id=cron_item["id"],
                variant="briefing",
                title=cron_item["title"],
                body=cron_item["body"],
                source="sentinel",
                tier="actionable",
                auto_hide_ms=25000,
                actions=[{"id": "dismiss", "label": "Dismiss"}],
                meta={"kind": "june_cron", "path": cron_item.get("path", "")},
                ts=t,
            )
            await self._dispatch_flow_event(
                FlowEvent(
                    event_id=ccard["id"],
                    tier="actionable",
                    title=ccard["title"],
                    body=ccard["body"],
                    speak_text="",
                    source="sentinel",
                    dedup_key=f"cron:{ccard['id']}",
                    card=ccard,
                    ts=t,
                ),
                now=t,
            )

        # Monitor 4: System Vitals & Self-Healer (rate-limited, ZERO Strata HTTP!)
        if force_vitals or self._last_vitals_ts == 0.0 or (t - self._last_vitals_ts) >= self.vitals_interval_s:
            self._last_vitals_ts = t
            health, vital_events = self.vitals.poll(t)
            self.last_service_health = health
            await self.bus.broadcast(health)
            for ev in vital_events:
                await self._dispatch_flow_event(ev, now=t)

        # Monitor 6: Personal Reminders Ticker
        ticks, rem_events = self.reminders.poll(t)
        for tick in ticks:
            await self.bus.broadcast(tick)
        for ev in rem_events:
            await self._dispatch_flow_event(ev, now=t)

        # Monitor 7: Voice-escalated Hermes Kanban Tasks (read-only SQLite, 0 LLM)
        kb_jobs, kb_events = self.kanban.poll(t)
        for jb in kb_jobs:
            await self.bus.broadcast(jb)
            self._hud_fn(jb)
        for ev in kb_events:
            await self._dispatch_flow_event(ev, now=t)

        # Morning / Desk-Return Brief (only when there is actually something to report)
        if "morning_brief_due" in transitions:
            has_brief_content = bool(
                sched["events"]
                or sched["priority_mail"]
                or self.schedule_mail.cached_cron_items
                or self._recent_finished_downloads
            )
            if has_brief_content:
                brief_ev = await self.prep.build_morning_brief(
                    events=sched["events"],
                    priority_mail=sched["priority_mail"],
                    cron_items=self.schedule_mail.cached_cron_items,
                    finished_downloads=self._recent_finished_downloads,
                    now=t,
                )
                self._recent_finished_downloads.clear()
                await self._dispatch_flow_event(brief_ev, now=t)

        # Monitor 3 + Breakpoint Flush on natural breakpoint exit
        if bp_trigger:
            digest = self.digestor.build_digest_and_clear(now=t)
            if digest is not None:
                self.flow_gate.enqueue(digest)
            flush = self.flow_gate.flush_breakpoint(trigger=bp_trigger, now=t)
            if flush is not None:
                await self._deliver_flush(flush)

        await self._publish_flow_state(t)

    async def ingest_notification(
        self,
        app: str,
        summary: str,
        body: str = "",
        *,
        urgency: str = "normal",
        transient: bool = False,
        now: Optional[float] = None,
    ) -> bool:
        """Accept a D-Bus notification; digest silently only when unseen (away/fullscreen/call/quiet)."""
        t = time.time() if now is None else float(now)
        if self.enable_timeline and not transient:
            try:
                record_event("notification", app=app, title=summary, detail=body)
            except Exception:
                pass
        snap = self.flow_gate.snapshot(t)
        return self.digestor.ingest_notification(
            app,
            summary,
            body,
            urgency=urgency,
            transient=transient,
            suppressed=snap.notifications_unseen,
            ts=t,
        )

    async def emit_shadow_research(
        self,
        *,
        title: str,
        summary: str,
        url: str = "",
        workspace: str = "special:jarvis",
        sources: Optional[list[str]] = None,
    ) -> None:
        ev = self.prep.build_shadow_research_event(
            title=title, summary=summary, url=url, workspace=workspace, sources=sources
        )
        await self._dispatch_flow_event(ev)

    async def _watch_dbus_notifications(self, stop: asyncio.Event) -> None:
        """Monitor ``org.freedesktop.Notifications.Notify`` via structured D-Bus wire protocol."""
        if not self.enable_dbus_notifications:
            return
        try:
            from dbus_fast import BusType, Message, MessageType
            from dbus_fast.aio import MessageBus
        except Exception:
            return

        bus = None
        try:
            bus = await MessageBus(bus_type=BusType.SESSION).connect()
            loop = asyncio.get_running_loop()

            def _on_message(msg: Any) -> bool:
                if msg.message_type != MessageType.METHOD_CALL:
                    return False
                if msg.interface == "org.freedesktop.Notifications" and msg.member == "Notify":
                    parsed = parse_dbus_notify_body(msg.body)
                    if parsed is not None:
                        loop.create_task(
                            self.ingest_notification(
                                parsed["app"],
                                parsed["summary"],
                                parsed["body"],
                                urgency=parsed["urgency"],
                                transient=parsed["transient"],
                            )
                        )
                return True

            await bus.call(
                Message(
                    destination="org.freedesktop.DBus",
                    path="/org/freedesktop/DBus",
                    interface="org.freedesktop.DBus.Monitoring",
                    member="BecomeMonitor",
                    signature="asu",
                    body=[
                        ["type='method_call',interface='org.freedesktop.Notifications',member='Notify'"],
                        0,
                    ],
                )
            )
            bus.add_message_handler(_on_message)
            await stop.wait()
        except asyncio.CancelledError:
            raise
        except Exception:
            return
        finally:
            if bus is not None:
                try:
                    bus.disconnect()
                except Exception:
                    pass

    async def serve(self, stop_event: Optional[asyncio.Event] = None) -> None:
        await self.bus.start()
        stop = stop_event if stop_event is not None else asyncio.Event()
        if stop_event is None:
            loop = asyncio.get_running_loop()
            for sig in (signal.SIGINT, signal.SIGTERM):
                try:
                    loop.add_signal_handler(sig, stop.set)
                except NotImplementedError:
                    pass
        dbus_task = asyncio.create_task(self._watch_dbus_notifications(stop))
        timeline_task: Optional[asyncio.Task[None]] = None
        if self.enable_timeline:
            self.timeline = ActivityTimelineCollector()
            timeline_task = asyncio.create_task(self.timeline.run())
        try:
            while not stop.is_set():
                await self.run_tick()
                try:
                    await asyncio.wait_for(stop.wait(), timeout=self.tick_interval_s)
                except asyncio.TimeoutError:
                    pass
        finally:
            stop.set()
            dbus_task.cancel()
            if self.timeline is not None:
                self.timeline.stop()
            if timeline_task is not None:
                timeline_task.cancel()
            self.flow_gate.close()
            await self.bus.stop()


def main() -> None:
    daemon = SentinelDaemon(enable_dbus_notifications=True, enable_timeline=True)
    daemon.flow_gate.typing_monitor.start()
    asyncio.run(daemon.serve())


if __name__ == "__main__":
    main()

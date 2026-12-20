"""Context-primed vocabulary bias, domain STT post-processing, and micro-noise filtering."""
from __future__ import annotations

import json
import os
import re
import shutil
import socket
import sqlite3
import subprocess
import time
import urllib.request
from pathlib import Path

KEYTERMS_REFRESH_INTERVAL_SEC = 20.0
BRAVE_CDP_URL = "http://127.0.0.1:9223/json/list"
MNEMOSYNE_DIR = Path.home() / ".hermes" / "state" / "mnemosyne"
DESKTOP_APP_DIRS: tuple[Path, ...] = (
    Path("/usr/share/applications"),
    Path.home() / ".local" / "share" / "applications",
)

CORE_KEYTERMS: tuple[str, ...] = (
    "Jarvis",
    "June",
    "Mini-June",
    "Strata",
    "Hermes",
    "Omarchy",
    "Quickshell",
    "Hyprland",
    "serpent",
    "viper",
    "mnemosyne",
    "agy",
    "LiveKit",
    "Tailscale",
    "PipeWire",
    "WirePlumber",
    "kitty",
    "Brave",
    "Chromium",
    "Antigravity",
    "OpenCode",
    "pytest",
    "FastAPI",
)

_TITLE_STOPWORDS = frozenset({
    "the", "and", "for", "with", "from", "that", "this", "new", "tab", "page",
    "home", "file", "untitled", "window", "app", "linux", "arch", "http", "https",
})

_WAKE_PREFIX_RE = re.compile(
    r"^\s*(?:hey\s+jarvis|jarvis|ok(?:ay)?\s+jarvis|hey\s+june|hrs|h\.r\.s\.?|vis|harvis)"
    r"(?=(?:\s|[,.:;-])+\S)[\s,.:;-]+",
    re.IGNORECASE,
)

_NUM_SLIP_MAP = {
    "won": "one",
    "wan": "one",
    "to": "two",
    "too": "two",
    "tree": "three",
    "free": "three",
    "for": "four",
    "floor": "four",
    "core": "four",
    "code": "four",
    "fine": "five",
    "fife": "five",
    "hive": "five",
    "vibe": "five",
    "sex": "six",
    "sicks": "six",
    "ate": "eight",
    "height": "eight",
    "nein": "nine",
    "line": "nine",
    "mine": "nine",
}

_NUM_OR_SLIP_PAT = (
    "one|two|three|four|five|six|seven|eight|nine|[1-9]|"
    + "|".join(_NUM_SLIP_MAP.keys())
)

_WORKSPACE_SLIP_RE = re.compile(
    rf"\b(?:workspace|north\s+phase|work\s+space|vorkspace|work\s+place)\s+({_NUM_OR_SLIP_PAT})\b",
    re.IGNORECASE,
)

_JARVIS_SPLIT_RE = re.compile(r"\bjar\s+vis\b", re.IGNORECASE)
_JARVIS_SLIP_RE = re.compile(r"\bjar(?:u|vu)s\b", re.IGNORECASE)
_NEW_CHART_RE = re.compile(r"\bnew\s+chart\b", re.IGNORECASE)
_AGY_VERB_RE = re.compile(
    r"\b(spawn|revert|run|use|stop|halt|cancel|ask|tell|check|with|via|launch|start|kill|for)\s+a\s+g\b",
    re.IGNORECASE,
)
_AGY_NOUN_RE = re.compile(
    r"\ba\s+g\s+(edit|task|run|diff|patch|agent|session|prompt|status)\b",
    re.IGNORECASE,
)
_STRATA_RE = re.compile(r"\bstrada\b", re.IGNORECASE)
_QUICKSHELL_RE = re.compile(r"\bquick\s+shell\b", re.IGNORECASE)
_HYPRLAND_RE = re.compile(r"\bhyper\s+land\b", re.IGNORECASE)
_OMARCHY_RE = re.compile(r"\bo\s+march\s+y\b", re.IGNORECASE)
_UNDO_SLIP_RE = re.compile(r"^\s*(?:and\s+do|on\s+do|an\s+do|unto)\s+(?:that|it)\b", re.IGNORECASE)
_SHADOW_SLIP_RE = re.compile(r"^\s*(?:same|cent|sent)\s+(?:to\s+)?shadow\b", re.IGNORECASE)
_ANTIGRAVITY_SLIP_RE = re.compile(r"\banti[\s-]*(?:derivative|gravity)\b", re.IGNORECASE)
_TOWARDS_SPACE_RE = re.compile(
    rf"\btowards?\s+(?:space|phase)\s+({_NUM_OR_SLIP_PAT})\b",
    re.IGNORECASE,
)
_WS_FOUR_SLIP_RE = re.compile(
    r"\b(?:workspace|vorkspace|work\s+space|north\s+phase|work\s+place)\s+(?:core|code|for)\b",
    re.IGNORECASE,
)
_WS_THREE_SLIP_RE = re.compile(r"\b(?:work\s+this\s+day|workspace\s+day)\b", re.IGNORECASE)
_HANDOFF_SLIP_RE = re.compile(r"\b(write|create|make|draft|generate)\s+(a|the)\s+handle\b", re.IGNORECASE)
_MULTI_SPACE_RE = re.compile(r"\s{2,}")

FOLLOWUP_SHORT_WHITELIST = frozenset({
    "yes", "no", "yeah", "yep", "nope", "stop", "cancel", "undo",
    "play", "pause", "next", "mute", "open", "confirm", "again",
    "more", "why", "wait", "done", "thanks",
})

_VALID_SHORT_WORDS = FOLLOWUP_SHORT_WHITELIST | frozenset({
    "ok", "okay", "go", "hi", "hey", "unmute", "back", "up", "down",
    "hold", "help", "quit", "exit", "skip", "run", "close",
})

_NOISE_FILLERS = frozenset({
    "uh", "um", "umm", "uhh", "uh-huh", "mm", "mmm", "hm", "hmm", "hmmm",
    "ah", "eh", "oh", "er", "erm", "mhm", "shh", "tsk",
})

_LIVE_SOURCES_CACHE: dict[str, tuple[float, list[str]]] = {}


def _fetch_brave_cdp_titles(cdp_url: str = BRAVE_CDP_URL, timeout_s: float = 0.015) -> list[str]:
    """Fetch active Brave CDP :9223 tab titles gracefully with ultra-tight timeout."""
    try:
        req = urllib.request.Request(cdp_url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read(131072)
        tabs = json.loads(raw.decode("utf-8", errors="replace"))
        if not isinstance(tabs, list):
            return []
        titles: list[str] = []
        for tab in tabs:
            if not isinstance(tab, dict):
                continue
            if tab.get("type") not in (None, "page"):
                continue
            title = str(tab.get("title") or "").strip()
            if title:
                titles.append(title)
        return titles
    except Exception:
        return []


def _fetch_desktop_app_names(
    app_dirs: tuple[Path, ...] = DESKTOP_APP_DIRS,
    *,
    max_apps: int = 80,
) -> list[str]:
    """Read visible installed `.desktop` app names fast without spawning subprocesses."""
    names: list[str] = []
    seen: set[str] = set()
    for d in app_dirs:
        try:
            if not d.is_dir():
                continue
            for entry in os.scandir(d):
                if not entry.name.endswith(".desktop") or len(names) >= max_apps:
                    continue
                try:
                    name = ""
                    nodisplay = False
                    with open(entry.path, "r", encoding="utf-8", errors="replace") as fh:
                        in_entry = False
                        for line in fh:
                            s = line.strip()
                            if s == "[Desktop Entry]":
                                in_entry = True
                                continue
                            if in_entry and s.startswith("["):
                                break
                            if not in_entry:
                                continue
                            if s.startswith("NoDisplay=") and s.split("=", 1)[1].strip().lower() == "true":
                                nodisplay = True
                                break
                            if s.startswith("Name=") and not name:
                                name = s.split("=", 1)[1].strip()
                    if nodisplay or not name or len(name) > 36:
                        continue
                    key = name.lower()
                    if key not in seen:
                        seen.add(key)
                        names.append(name)
                except OSError:
                    continue
        except OSError:
            continue
    return names


def _fetch_mnemosyne_names(mnemosyne_dir: Path = MNEMOSYNE_DIR, *, max_terms: int = 40) -> list[str]:
    """Best-effort read-only lookup of recent mnemosyne/contact proper names."""
    terms: list[str] = []
    seen: set[str] = set()

    def _keep(raw: str) -> None:
        tok = raw.strip()
        if not (2 <= len(tok) <= 28) or tok.lower() in _TITLE_STOPWORDS:
            return
        key = tok.lower()
        if key not in seen and len(terms) < max_terms:
            seen.add(key)
            terms.append(tok)

    try:
        if not mnemosyne_dir.exists():
            return []
        if mnemosyne_dir.is_dir():
            for db_path in sorted(mnemosyne_dir.glob("*.db")) + sorted(mnemosyne_dir.glob("*.sqlite")):
                try:
                    uri = f"file:{db_path}?mode=ro"
                    with sqlite3.connect(uri, uri=True, timeout=0.02) as conn:
                        cur = conn.execute(
                            "SELECT name FROM sqlite_master WHERE type='table' LIMIT 6"
                        )
                        tables = [row[0] for row in cur.fetchall()]
                        for tbl in tables:
                            if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", tbl):
                                continue
                            cols = [r[1] for r in conn.execute(f"PRAGMA table_info({tbl})").fetchall()]
                            text_cols = [c for c in cols if c.lower() in ("name", "entity", "subject", "key", "title", "contact")]
                            for col in text_cols[:2]:
                                for (val,) in conn.execute(f"SELECT {col} FROM {tbl} ORDER BY rowid DESC LIMIT 20"):
                                    if isinstance(val, str):
                                        _keep(val)
                except Exception:
                    continue
            for txt_file in list(mnemosyne_dir.glob("*.json"))[:6] + list(mnemosyne_dir.glob("*.md"))[:6]:
                try:
                    blob = txt_file.read_text(encoding="utf-8", errors="replace")[:8192]
                    for m in re.findall(r"\b[A-Z][a-z]{2,18}\b", blob):
                        _keep(m)
                except OSError:
                    continue
    except Exception:
        return []
    return terms


def _get_cached_source(key: str, ttl_sec: float, loader, *, force_refresh: bool = False) -> list[str]:
    now = time.monotonic()
    cached = _LIVE_SOURCES_CACHE.get(key)
    if not force_refresh and cached is not None and (now - cached[0]) < ttl_sec:
        return cached[1]
    vals = loader()
    _LIVE_SOURCES_CACHE[key] = (now, vals)
    return vals


def _fetch_hyprland_clients_json() -> list[dict]:
    """Fast (<15ms) non-blocking Hyprland client discovery with graceful fallback."""
    sig = os.environ.get("HYPRLAND_INSTANCE_SIGNATURE")
    xdg = os.environ.get("XDG_RUNTIME_DIR", "/run/user/1000")
    if sig:
        sock_path = Path(xdg) / "hypr" / sig / ".socket.sock"
        if sock_path.exists():
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                    s.settimeout(0.015)
                    s.connect(str(sock_path))
                    s.sendall(b"j/clients")
                    chunks: list[bytes] = []
                    while True:
                        data = s.recv(65536)
                        if not data:
                            break
                        chunks.append(data)
                parsed = json.loads(b"".join(chunks).decode("utf-8", errors="replace"))
                if isinstance(parsed, list):
                    return parsed
            except Exception:
                pass

    if shutil.which("hyprctl"):
        try:
            res = subprocess.run(
                ["hyprctl", "clients", "-j"],
                capture_output=True,
                text=True,
                timeout=0.02,
            )
            if res.returncode == 0 and res.stdout:
                parsed = json.loads(res.stdout)
                if isinstance(parsed, list):
                    return parsed
        except Exception:
            pass
    return []


def collect_dynamic_keyterms(
    projects_dir: Path = Path.home() / "Projects",
    *,
    force_refresh: bool = False,
    cache_ttl_sec: float = KEYTERMS_REFRESH_INTERVAL_SEC,
    cdp_url: str = BRAVE_CDP_URL,
    desktop_dirs: tuple[Path, ...] = DESKTOP_APP_DIRS,
    mnemosyne_dir: Path = MNEMOSYNE_DIR,
) -> list[str]:
    """Collect deduplicated core terms, ~/Projects, Hyprland titles, Brave CDP tabs, .desktop apps, and mnemosyne names."""
    terms: list[str] = []
    seen: set[str] = set()

    def _add(term: str) -> None:
        clean = term.strip()
        if not clean:
            return
        key = clean.lower()
        if key not in seen:
            seen.add(key)
            terms.append(clean)

    def _add_title_tokens(title: str, max_tokens: int = 4) -> None:
        added = 0
        for tok in re.findall(r"[A-Za-z][A-Za-z0-9_-]{2,23}", title):
            if tok.lower() in _TITLE_STOPWORDS:
                continue
            _add(tok)
            added += 1
            if added >= max_tokens:
                break

    for t in CORE_KEYTERMS:
        _add(t)

    try:
        if projects_dir.is_dir():
            for child in sorted(projects_dir.iterdir(), key=lambda p: p.name.lower()):
                if child.is_dir() and not child.name.startswith("."):
                    _add(child.name)
    except Exception:
        pass

    for client in _fetch_hyprland_clients_json():
        if not isinstance(client, dict):
            continue
        for k in ("class", "initialClass"):
            val = str(client.get(k, "") or "").strip()
            if val and len(val) <= 32:
                _add(val)
        _add_title_tokens(str(client.get("title", "") or ""), max_tokens=4)

    # Live Brave CDP :9223 tab titles (cached 20s, non-blocking, skips gracefully if unavailable)
    cdp_titles = _get_cached_source(
        f"cdp:{cdp_url}",
        cache_ttl_sec,
        lambda: _fetch_brave_cdp_titles(cdp_url=cdp_url),
        force_refresh=force_refresh,
    )
    for title in cdp_titles[:16]:
        _add_title_tokens(title, max_tokens=4)

    # Installed .desktop app names (cached at least 60s unless forced)
    desktop_key = "desktop:" + "|".join(str(p) for p in desktop_dirs)
    desktop_names = _get_cached_source(
        desktop_key,
        max(cache_ttl_sec, 60.0),
        lambda: _fetch_desktop_app_names(desktop_dirs),
        force_refresh=force_refresh,
    )
    for app_name in desktop_names:
        _add(app_name)

    # Recent mnemosyne / contact names (cached 20s, read-only, skips gracefully if missing)
    mnemo_names = _get_cached_source(
        f"mnemo:{mnemosyne_dir}",
        cache_ttl_sec,
        lambda: _fetch_mnemosyne_names(mnemosyne_dir),
        force_refresh=force_refresh,
    )
    for name in mnemo_names:
        _add(name)

    return terms


def clean_transcript(text: str) -> str:
    """Fix clipped wake-word prefix artifacts and known domain phonetic slips."""
    if not text:
        return ""
    s = text.strip()
    if not s:
        return ""

    s = _WAKE_PREFIX_RE.sub("", s, count=1).strip()

    s = _UNDO_SLIP_RE.sub("undo that", s)
    s = _SHADOW_SLIP_RE.sub("send to shadow", s)
    s = _ANTIGRAVITY_SLIP_RE.sub("Antigravity", s)
    s = _NEW_CHART_RE.sub("new chat", s)
    s = _TOWARDS_SPACE_RE.sub(r"to workspace \1", s)
    s = _WS_FOUR_SLIP_RE.sub("workspace four", s)
    s = _WS_THREE_SLIP_RE.sub("workspace three", s)
    s = _HANDOFF_SLIP_RE.sub(r"\1 \2 handoff", s)

    def _ws_replace(m: re.Match[str]) -> str:
        raw_num = m.group(1).lower()
        mapped = _NUM_SLIP_MAP.get(raw_num, raw_num)
        return f"workspace {mapped}"

    s = _WORKSPACE_SLIP_RE.sub(_ws_replace, s)
    s = _JARVIS_SPLIT_RE.sub("Jarvis", s)
    s = _JARVIS_SLIP_RE.sub("Jarvis", s)
    s = _AGY_VERB_RE.sub(r"\1 agy", s)
    s = _AGY_NOUN_RE.sub(r"agy \1", s)
    s = _STRATA_RE.sub("Strata", s)
    s = _QUICKSHELL_RE.sub("Quickshell", s)
    s = _HYPRLAND_RE.sub("Hyprland", s)
    s = _OMARCHY_RE.sub("Omarchy", s)
    s = _MULTI_SPACE_RE.sub(" ", s).strip()
    return s


def is_short_noise_followup(text: str, voiced_ms: float) -> bool:
    """Short-Noise Guard: drop 1-word follow-up transcripts with voiced_ms < 240ms
    unless the word is in FOLLOWUP_SHORT_WHITELIST.
    """
    stripped = re.sub(r"^[\W_]+|[\W_]+$", "", (text or "").strip())
    if not stripped:
        return True
    norm = stripped.lower()
    if " " in norm:
        return False
    if norm in FOLLOWUP_SHORT_WHITELIST:
        return False
    return voiced_ms < 240.0


def is_noise_artifact(text: str, voiced_ms: float = 0.0, *, in_followup: bool = False) -> bool:
    """Return True for single-char, short-noise follow-ups, or micro-noise transcripts unless valid command."""
    stripped = re.sub(r"^[\W_]+|[\W_]+$", "", (text or "").strip())
    if not stripped:
        return True

    norm = stripped.lower()
    if in_followup and 0.0 < voiced_ms < 240.0 and " " not in norm:
        return norm not in FOLLOWUP_SHORT_WHITELIST

    if norm in _VALID_SHORT_WORDS:
        return False

    if norm in _NOISE_FILLERS:
        return True

    if len(norm) == 1:
        return True

    if 0.0 < voiced_ms < 420.0 and " " not in norm and len(norm) <= 2:
        return True

    return False

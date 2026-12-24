"""Zero-OCR <2ms deterministic native OS state readers for Jarvis Apex.

Provides:
- Steam Live Reader: parses `~/.local/share/Steam/steamapps/appmanifest_*.acf` +
  `content_log.txt` for exact StateFlags, BytesDownloaded, BytesToDownload,
  rolling byte-delta MB/s & ETA (zero OCR hallucinations).
- Browser Downloads & `~/Downloads` Reader: tracks active `.crdownload`/`.part`
  files + rolling growth rate.
- Active Media & Browser Tab Reader: exact URL, tab title, playback state &
  timestamps via Brave CDP (:9223) + MPRIS2.
- System Vitals Reader: `/proc/meminfo` & loadavg (zero LLM, <1ms).

Every reader degrades gracefully to empty/idle dicts when files, busctl, or
CDP :9223 are not live.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Optional

import httpx

CDP_PORT = 9223
DEFAULT_STEAMAPPS_DIR = Path.home() / ".local" / "share" / "Steam" / "steamapps"
DEFAULT_STEAM_CONTENT_LOG = Path.home() / ".local" / "share" / "Steam" / "logs" / "content_log.txt"
DEFAULT_DOWNLOADS_DIR = Path.home() / "Downloads"
_PARTIAL_SUFFIXES = (".crdownload", ".part", ".tmp", ".download")

# Rolling byte-delta histories for accurate MB/s & ETA across polls.
# Key -> list[(timestamp_s, bytes_downloaded)]
_STEAM_RATE_STATE: dict[str, list[tuple[float, int]]] = {}
_BROWSER_DL_RATE_STATE: dict[str, list[tuple[float, int]]] = {}

# Tiny cache for ambient one-liner so ambient_context stays <2ms in the hot path.
_AMBIENT_CACHE: dict[str, Any] = {"ts": 0.0, "text": ""}
_AMBIENT_TTL_S = 2.0

# Steam StateFlags bitmask constants
_STEAM_FLAG_INVALID = 0
_STEAM_FLAG_UNINSTALLED = 1
_STEAM_FLAG_UPDATE_REQUIRED = 2
_STEAM_FLAG_FULLY_INSTALLED = 4
_STEAM_FLAG_UPDATE_RUNNING = 1024
_STEAM_FLAG_UPDATE_PAUSED = 256
_STEAM_FLAG_UPDATE_STARTED = 512
_STEAM_FLAG_UPDATE_QUEUED = 128

_ACF_TOKEN_RE = re.compile(r'"((?:\\.|[^"\\])*)"|(\{)|(\})')
_CONTENT_LOG_RATE_RE = re.compile(
    r"Current download rate:\s*([\d.]+)\s*(Mbps|MB/s|KB/s|Gbps)",
    re.IGNORECASE,
)


def reset_rate_caches() -> None:
    """Clear rolling byte-delta state and ambient cache (useful for tests)."""
    _STEAM_RATE_STATE.clear()
    _BROWSER_DL_RATE_STATE.clear()
    _AMBIENT_CACHE["ts"] = 0.0
    _AMBIENT_CACHE["text"] = ""


def parse_acf(text: str) -> dict[str, Any]:
    """Parse a Valve KeyValues (.acf / .vdf) file into a nested dict."""
    tokens: list[tuple[str, str]] = []
    for m in _ACF_TOKEN_RE.finditer(text or ""):
        if m.group(1) is not None:
            val = m.group(1).replace(r"\"", '"').replace(r"\\", "\\")
            tokens.append(("str", val))
        elif m.group(2) is not None:
            tokens.append(("{", "{"))
        elif m.group(3) is not None:
            tokens.append(("}", "}"))

    def _parse_obj(idx: int) -> tuple[dict[str, Any], int]:
        obj: dict[str, Any] = {}
        n = len(tokens)
        while idx < n:
            kind, val = tokens[idx]
            if kind == "}":
                return obj, idx + 1
            if kind != "str":
                idx += 1
                continue
            key = val
            idx += 1
            if idx >= n:
                break
            nkind, nval = tokens[idx]
            if nkind == "{":
                sub, idx = _parse_obj(idx + 1)
                obj[key] = sub
            elif nkind == "str":
                obj[key] = nval
                idx += 1
            else:
                idx += 1
        return obj, idx

    parsed, _ = _parse_obj(0)
    return parsed


def _record_and_compute_rate(
    state: dict[str, list[tuple[float, int]]],
    key: str,
    cur_bytes: int,
    now_s: float,
    *,
    window_s: float = 30.0,
    max_samples: int = 12,
) -> float:
    """Append (now_s, cur_bytes) and return smoothed bytes/sec over recent window."""
    samples = state.setdefault(key, [])
    # Reset if file/download restarted smaller than previous sample
    if samples and cur_bytes < samples[-1][1]:
        samples.clear()
    if not samples or now_s > samples[-1][0]:
        samples.append((now_s, cur_bytes))
    cutoff = now_s - window_s
    while len(samples) > 2 and samples[0][0] < cutoff:
        samples.pop(0)
    while len(samples) > max_samples:
        samples.pop(0)

    if len(samples) < 2:
        return 0.0
    t0, b0 = samples[0]
    t1, b1 = samples[-1]
    dt = t1 - t0
    db = b1 - b0
    if dt <= 0.01 or db <= 0:
        return 0.0
    return db / dt


def _parse_steam_log_rate_mbps(log_path: Optional[Path]) -> float:
    """Read tail of Steam content_log.txt for latest reported download rate in MB/s."""
    path = log_path or DEFAULT_STEAM_CONTENT_LOG
    if not path.is_file():
        return 0.0
    try:
        size = path.stat().st_size
        with path.open("rb") as fh:
            if size > 8192:
                fh.seek(size - 8192)
            tail = fh.read().decode("utf-8", errors="replace")
    except OSError:
        return 0.0

    matches = _CONTENT_LOG_RATE_RE.findall(tail)
    if not matches:
        return 0.0
    raw_val, unit = matches[-1]
    try:
        val = float(raw_val)
    except ValueError:
        return 0.0
    u = unit.lower()
    if u == "mb/s":
        return val
    if u == "mbps":
        return val / 8.0
    if u == "gbps":
        return (val * 1000.0) / 8.0
    if u == "kb/s":
        return val / 1024.0
    return 0.0


def _classify_steam_status(flags: int, dl_bytes: int, total_bytes: int) -> str:
    if flags & _STEAM_FLAG_UPDATE_PAUSED:
        return "paused"
    if flags & _STEAM_FLAG_UPDATE_RUNNING:
        return "downloading" if (total_bytes > 0 and dl_bytes < total_bytes) else "staging"
    if flags & _STEAM_FLAG_UPDATE_STARTED:
        if total_bytes > 0 and dl_bytes < total_bytes:
            return "downloading"
        return "staging"
    if flags & _STEAM_FLAG_UPDATE_QUEUED:
        return "queued"
    if (flags & _STEAM_FLAG_FULLY_INSTALLED) and not (flags & _STEAM_FLAG_UPDATE_REQUIRED):
        return "installed"
    if total_bytes > 0 and 0 < dl_bytes < total_bytes:
        return "downloading"
    if flags & _STEAM_FLAG_UPDATE_REQUIRED:
        return "update_required"
    return "idle"


def _format_eta(eta_s: Optional[float]) -> str:
    if eta_s is None or eta_s <= 0:
        return ""
    if eta_s < 60:
        return f"{int(round(eta_s))}s"
    if eta_s < 3600:
        return f"{eta_s / 60.0:.1f} min"
    hrs = int(eta_s // 3600)
    mins = int(round((eta_s % 3600) / 60.0))
    return f"{hrs}h {mins}m"


def _int_field(d: dict[str, Any], key: str, default: int = 0) -> int:
    try:
        return int(d.get(key, default) or default)
    except (TypeError, ValueError):
        return default


def read_steam_downloads(
    *,
    steamapps_dir: Optional[Path] = None,
    download_log_path: Optional[Path] = None,
    state: Optional[dict[str, list[tuple[float, int]]]] = None,
    now: Optional[float] = None,
    include_installed: bool = False,
) -> list[dict[str, Any]]:
    """Read Steam appmanifest_*.acf files and compute live MB/s & ETA via byte delta."""
    apps_dir = Path(steamapps_dir) if steamapps_dir is not None else DEFAULT_STEAMAPPS_DIR
    if not apps_dir.is_dir():
        return []

    rate_state = _STEAM_RATE_STATE if state is None else state
    now_s = time.time() if now is None else float(now)
    log_rate_mbps = _parse_steam_log_rate_mbps(download_log_path)

    results: list[dict[str, Any]] = []
    try:
        manifests = sorted(apps_dir.glob("appmanifest_*.acf"))
    except OSError:
        return []

    for mf in manifests:
        try:
            raw = mf.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        parsed = parse_acf(raw)
        app_state = parsed.get("AppState")
        if not isinstance(app_state, dict):
            continue

        appid = str(app_state.get("appid") or mf.stem.replace("appmanifest_", ""))
        name = str(app_state.get("name") or f"App {appid}").strip()
        flags = _int_field(app_state, "StateFlags", _STEAM_FLAG_INVALID)
        bytes_dl = _int_field(app_state, "BytesDownloaded", 0)
        bytes_to_dl = _int_field(app_state, "BytesToDownload", 0)
        bytes_staged = _int_field(app_state, "BytesStaged", 0)
        bytes_to_stage = _int_field(app_state, "BytesToStage", 0)

        status = _classify_steam_status(flags, bytes_dl, bytes_to_dl)
        if status == "installed" and not include_installed:
            rate_state.pop(appid, None)
            continue

        is_active = status in ("downloading", "staging", "paused", "queued", "update_required")
        progress_pct = 0.0
        if bytes_to_dl > 0:
            progress_pct = min(100.0, max(0.0, (bytes_dl / bytes_to_dl) * 100.0))
        elif bytes_to_stage > 0:
            progress_pct = min(100.0, max(0.0, (bytes_staged / bytes_to_stage) * 100.0))
        elif status == "installed":
            progress_pct = 100.0

        speed_bps = 0.0
        if status in ("downloading", "staging"):
            tracked_bytes = bytes_dl if bytes_to_dl > 0 else bytes_staged
            speed_bps = _record_and_compute_rate(rate_state, appid, tracked_bytes, now_s)
        else:
            rate_state.pop(appid, None)

        speed_mbps = speed_bps / (1024.0 * 1024.0)
        speed_source = "acf_delta"
        if speed_mbps <= 0.0 and status == "downloading" and log_rate_mbps > 0.0:
            speed_mbps = log_rate_mbps
            speed_bps = speed_mbps * 1024.0 * 1024.0
            speed_source = "content_log"

        remaining_bytes = max(0, bytes_to_dl - bytes_dl) if bytes_to_dl > 0 else 0
        eta_s: Optional[float] = None
        if status == "downloading" and remaining_bytes > 0 and speed_bps > 0:
            eta_s = remaining_bytes / speed_bps

        results.append(
            {
                "source": "steam",
                "appid": appid,
                "name": name,
                "status": status,
                "active": is_active,
                "state_flags": flags,
                "bytes_downloaded": bytes_dl,
                "bytes_to_download": bytes_to_dl,
                "bytes_staged": bytes_staged,
                "bytes_to_stage": bytes_to_stage,
                "downloaded_mb": round(bytes_dl / (1024.0 * 1024.0), 2),
                "total_mb": round(bytes_to_dl / (1024.0 * 1024.0), 2),
                "progress_pct": round(progress_pct, 1),
                "speed_mbps": round(speed_mbps, 2),
                "speed_source": speed_source if speed_mbps > 0 else "none",
                "eta_s": round(eta_s, 1) if eta_s is not None else None,
                "eta_min": round(eta_s / 60.0, 1) if eta_s is not None else None,
                "eta_text": _format_eta(eta_s),
            }
        )

    # Sort active downloads first
    rank = {"downloading": 0, "staging": 1, "paused": 2, "queued": 3, "update_required": 4, "installed": 5}
    results.sort(key=lambda r: (rank.get(r["status"], 9), r["name"].lower()))
    return results


def read_partial_downloads(
    *,
    downloads_dir: Optional[Path] = None,
    state: Optional[dict[str, list[tuple[float, int]]]] = None,
    now: Optional[float] = None,
) -> list[dict[str, Any]]:
    """Track active partial browser downloads (`.crdownload`, `.part`, `.tmp`, `.download`)."""
    dl_dir = Path(downloads_dir) if downloads_dir is not None else DEFAULT_DOWNLOADS_DIR
    if not dl_dir.is_dir():
        return []

    rate_state = _BROWSER_DL_RATE_STATE if state is None else state
    now_s = time.time() if now is None else float(now)

    active_keys: set[str] = set()
    items: list[dict[str, Any]] = []
    try:
        entries = sorted(dl_dir.iterdir(), key=lambda p: p.name.lower())
    except OSError:
        return []

    for entry in entries:
        try:
            if not entry.is_file():
                continue
            low_name = entry.name.lower()
            if not any(low_name.endswith(sfx) for sfx in _PARTIAL_SUFFIXES):
                continue
            st = entry.stat()
        except OSError:
            continue

        key = str(entry)
        active_keys.add(key)
        size_b = int(st.st_size)
        speed_bps = _record_and_compute_rate(rate_state, key, size_b, now_s)
        speed_mbps = speed_bps / (1024.0 * 1024.0)

        display_name = entry.name
        for sfx in _PARTIAL_SUFFIXES:
            if display_name.lower().endswith(sfx):
                display_name = display_name[: -len(sfx)]
                break

        age_since_mod_s = max(0.0, now_s - st.st_mtime)
        status = "downloading" if (speed_bps > 0 or age_since_mod_s < 15.0) else "stalled"
        items.append(
            {
                "source": "browser",
                "name": display_name or entry.name,
                "filename": entry.name,
                "path": key,
                "status": status,
                "active": True,
                "bytes_downloaded": size_b,
                "downloaded_mb": round(size_b / (1024.0 * 1024.0), 2),
                "speed_mbps": round(speed_mbps, 2),
                "age_since_mod_s": round(age_since_mod_s, 1),
            }
        )

    # Prune completed/deleted files from rolling state
    for stale_key in list(rate_state.keys()):
        if stale_key not in active_keys:
            rate_state.pop(stale_key, None)

    return items


def read_all_downloads(
    *,
    steamapps_dir: Optional[Path] = None,
    download_log_path: Optional[Path] = None,
    downloads_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Return combined Steam + browser partial downloads with crisp summary."""
    steam = read_steam_downloads(steamapps_dir=steamapps_dir, download_log_path=download_log_path)
    browser = read_partial_downloads(downloads_dir=downloads_dir)
    active_steam = [d for d in steam if d["status"] in ("downloading", "staging")]
    active_count = len(active_steam) + len([b for b in browser if b["status"] == "downloading"])

    parts: list[str] = []
    for d in active_steam[:2]:
        seg = f"Steam {d['name']} {d['progress_pct']:.0f}%"
        if d["speed_mbps"] > 0:
            seg += f" {d['speed_mbps']:.1f} MB/s"
        if d["eta_text"]:
            seg += f" ({d['eta_text']} left)"
        parts.append(seg)
    for b in browser[:2]:
        if b["speed_mbps"] > 0:
            parts.append(f"Download {b['name'][:28]} {b['downloaded_mb']:.1f} MB ({b['speed_mbps']:.1f} MB/s)")
        else:
            parts.append(f"Download {b['name'][:28]} {b['downloaded_mb']:.1f} MB ({b['status']})")

    summary = "; ".join(parts) if parts else "No active downloads."
    return {
        "ok": True,
        "kind": "downloads",
        "active_count": active_count,
        "steam": steam,
        "browser": browser,
        "summary": summary,
    }


def read_browser_tabs(*, cdp_port: int = CDP_PORT, timeout_s: float = 0.25) -> dict[str, Any]:
    """List live Brave/Chromium tabs via CDP :9223 (gracefully empty when unavailable)."""
    try:
        resp = httpx.get(f"http://127.0.0.1:{int(cdp_port)}/json/list", timeout=timeout_s)
        if resp.status_code != 200:
            return {"ok": True, "cdp_live": False, "tabs": [], "summary": "Browser CDP unavailable."}
        raw = resp.json()
        if not isinstance(raw, list):
            return {"ok": True, "cdp_live": False, "tabs": [], "summary": "Unexpected CDP response."}
        tabs: list[dict[str, str]] = []
        for entry in raw:
            if not isinstance(entry, dict) or entry.get("type") != "page":
                continue
            tabs.append(
                {
                    "id": str(entry.get("id") or ""),
                    "title": str(entry.get("title") or "").strip(),
                    "url": str(entry.get("url") or "").strip(),
                    "ws_url": str(entry.get("webSocketDebuggerUrl") or ""),
                }
            )
        summary = f"{len(tabs)} tab(s)" + (f" — active: {tabs[0]['title'][:60]}" if tabs else "")
        return {"ok": True, "cdp_live": True, "count": len(tabs), "tabs": tabs, "summary": summary}
    except Exception:
        return {"ok": True, "cdp_live": False, "count": 0, "tabs": [], "summary": "Browser CDP not running."}


def _busctl_get_prop(bus: str, prop: str, timeout_s: float = 0.25) -> str:
    try:
        return subprocess.check_output(
            [
                "busctl",
                "--user",
                "get-property",
                bus,
                "/org/mpris/MediaPlayer2",
                "org.mpris.MediaPlayer2.Player",
                prop,
            ],
            timeout=timeout_s,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return ""


def _parse_mpris_string_prop(raw: str) -> str:
    m = re.search(r'"([^"]*)"', raw or "")
    return m.group(1) if m else ""


def _parse_mpris_int_prop(raw: str) -> int:
    parts = (raw or "").split()
    if len(parts) >= 2:
        try:
            return int(parts[-1])
        except ValueError:
            return 0
    return 0


def _parse_mpris_metadata(raw: str) -> dict[str, Any]:
    """Extract xesam:title, xesam:artist, mpris:length from busctl Metadata dump."""
    meta: dict[str, Any] = {}
    if not raw:
        return meta
    tm = re.search(r'"xesam:title"\s+s\s+"((?:\\.|[^"\\])*)"', raw)
    if tm:
        meta["title"] = tm.group(1).replace(r"\"", '"')
    am = re.search(r'"xesam:artist"\s+as\s+\d+\s+"((?:\\.|[^"\\])*)"', raw)
    if am:
        meta["artist"] = am.group(1).replace(r"\"", '"')
    lm = re.search(r'"mpris:length"\s+[xti]\s+(\d+)', raw)
    if lm:
        try:
            meta["length_s"] = round(int(lm.group(1)) / 1_000_000.0, 1)
        except ValueError:
            pass
    um = re.search(r'"xesam:url"\s+s\s+"((?:\\.|[^"\\])*)"', raw)
    if um:
        meta["url"] = um.group(1)
    return meta


def read_active_media(*, cdp_port: int = CDP_PORT) -> dict[str, Any]:
    """Read active media playback state & timestamps via MPRIS2 + optional CDP tab match."""
    players: list[dict[str, Any]] = []
    if shutil.which("busctl"):
        try:
            out = subprocess.check_output(
                ["busctl", "--user", "list", "--no-legend"],
                timeout=0.35,
                text=True,
                stderr=subprocess.DEVNULL,
            )
            for line in out.splitlines():
                parts = line.split()
                if not parts or not parts[0].startswith("org.mpris.MediaPlayer2."):
                    continue
                bus = parts[0]
                status = _parse_mpris_string_prop(_busctl_get_prop(bus, "PlaybackStatus")) or "Unknown"
                meta = _parse_mpris_metadata(_busctl_get_prop(bus, "Metadata"))
                pos_us = _parse_mpris_int_prop(_busctl_get_prop(bus, "Position"))
                player_entry: dict[str, Any] = {
                    "bus": bus,
                    "app": bus.replace("org.mpris.MediaPlayer2.", "").split(".")[0],
                    "status": status,
                    "title": meta.get("title", ""),
                    "artist": meta.get("artist", ""),
                    "url": meta.get("url", ""),
                    "position_s": round(pos_us / 1_000_000.0, 1) if pos_us > 0 else 0.0,
                    "length_s": meta.get("length_s"),
                }
                players.append(player_entry)
        except Exception:
            pass

    active = next((p for p in players if p["status"] == "Playing"), None)
    if active is None and players:
        active = players[0]

    # Enrich with matching browser tab if CDP is live
    tabs_info = read_browser_tabs(cdp_port=cdp_port, timeout_s=0.15)
    active_tab = tabs_info["tabs"][0] if tabs_info.get("tabs") else None
    if active and active_tab and not active.get("url"):
        title_low = (active.get("title") or "").lower()
        for t in tabs_info["tabs"]:
            if title_low and title_low in t.get("title", "").lower():
                active["url"] = t.get("url", "")
                active["tab_title"] = t.get("title", "")
                break

    playing = bool(active and active["status"] == "Playing")
    if active:
        label = active["title"] or active["app"]
        if active["artist"]:
            label = f"{label} — {active['artist']}"
        pos_str = ""
        if active.get("length_s"):
            pos_str = f" ({int(active['position_s'])}s/{int(active['length_s'])}s)"
        summary = f"{active['status']}: {label}{pos_str}"
    else:
        summary = "No active media players."

    return {
        "ok": True,
        "kind": "media",
        "playing": playing,
        "active": active,
        "players": players,
        "cdp_live": bool(tabs_info.get("cdp_live")),
        "summary": summary,
    }


def read_system_vitals() -> dict[str, Any]:
    """Read fast zero-subprocess memory/swap/load vitals from /proc."""
    mem: dict[str, int] = {}
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore").splitlines():
            if ":" not in line:
                continue
            k, v = line.split(":", 1)
            toks = v.strip().split()
            if toks and toks[0].isdigit():
                mem[k.strip()] = int(toks[0])  # KiB
    except OSError:
        pass

    mem_avail_gib = round(mem.get("MemAvailable", 0) / (1024 * 1024), 2)
    mem_total_gib = round(mem.get("MemTotal", 0) / (1024 * 1024), 2)
    swap_total_mb = mem.get("SwapTotal", 0) / 1024.0
    swap_free_mb = mem.get("SwapFree", 0) / 1024.0
    swap_used_mb = round(max(0.0, swap_total_mb - swap_free_mb), 1)

    load1 = 0.0
    try:
        load1 = float(Path("/proc/loadavg").read_text(encoding="utf-8").split()[0])
    except Exception:
        pass

    summary = f"RAM {mem_avail_gib:.1f}/{mem_total_gib:.1f} GiB free, swap {swap_used_mb:.0f} MB, load {load1:.2f}"
    return {
        "ok": True,
        "kind": "system",
        "mem_available_gib": mem_avail_gib,
        "mem_total_gib": mem_total_gib,
        "swap_used_mb": swap_used_mb,
        "load_1m": load1,
        "summary": summary,
    }


def read_workspaces() -> dict[str, Any]:
    """Deterministic <10ms Hyprland workspace + window inventory via `hyprctl`."""
    try:
        active_ws = json.loads(
            subprocess.check_output(["hyprctl", "activeworkspace", "-j"], timeout=0.6, text=True)
        )
        active_win = json.loads(
            subprocess.check_output(["hyprctl", "activewindow", "-j"], timeout=0.6, text=True)
        )
        clients = json.loads(
            subprocess.check_output(["hyprctl", "clients", "-j"], timeout=0.8, text=True)
        )
    except Exception as exc:
        return {"ok": False, "kind": "workspaces", "error": f"hyprctl failed: {exc}", "workspaces": []}

    active_ws_id = int((active_ws or {}).get("id") or 0)
    active_addr = str((active_win or {}).get("address") or "")
    by_ws: dict[str, dict[str, Any]] = {}
    shadow_windows: list[dict[str, Any]] = []

    for c in clients if isinstance(clients, list) else []:
        if not isinstance(c, dict):
            continue
        ws = c.get("workspace") or {}
        ws_id = int(ws.get("id") or 0)
        ws_name = str(ws.get("name") or str(ws_id))
        entry = {
            "class": str(c.get("class") or c.get("initialClass") or "unknown"),
            "title": str(c.get("title") or "")[:90],
            "address": str(c.get("address") or ""),
            "active": bool(active_addr and str(c.get("address") or "") == active_addr),
        }
        if ws_name.startswith("special:"):
            shadow_windows.append({**entry, "workspace": ws_name})
            continue
        bucket = by_ws.setdefault(
            ws_name,
            {
                "id": ws_id,
                "name": ws_name,
                "active": (ws_id == active_ws_id),
                "windows": [],
            },
        )
        bucket["windows"].append(entry)

    workspaces = sorted(by_ws.values(), key=lambda w: (int(w["id"]), str(w["name"])))
    summary_parts = []
    for ws in workspaces:
        apps = ", ".join(w["class"] for w in ws["windows"][:6]) or "empty"
        mark = "*" if ws["active"] else ""
        summary_parts.append(f"ws{ws['name']}{mark}: {apps}")
    summary = " | ".join(summary_parts) if summary_parts else "No open windows."
    return {
        "ok": True,
        "kind": "workspaces",
        "active_workspace": active_ws_id,
        "active_window": {
            "class": str((active_win or {}).get("class") or ""),
            "title": str((active_win or {}).get("title") or "")[:90],
        },
        "workspaces": workspaces,
        "shadow_windows": shadow_windows,
        "summary": summary,
    }


def get_live_status(kind: str = "downloads") -> dict[str, Any]:
    """Unified zero-OCR live status dispatcher for MCP tool `jarvis_live_status`."""
    k = (kind or "downloads").strip().lower()
    if k in ("workspaces", "windows", "desktop", "apps"):
        return read_workspaces()
    if k == "downloads":
        return read_all_downloads()
    if k == "media":
        return read_active_media()
    if k == "tabs":
        return read_browser_tabs()
    if k == "system":
        vitals = read_system_vitals()
        dls = read_all_downloads()
        vitals["active_downloads"] = dls["active_count"]
        return vitals
    return {
        "ok": False,
        "error": f"Unknown status kind: {kind!r}. Use workspaces|downloads|media|tabs|system.",
    }


def format_ambient_native_summary(
    *,
    steamapps_dir: Optional[Path] = None,
    downloads_dir: Optional[Path] = None,
    include_mpris: bool = False,
    use_cache: bool = True,
) -> str:
    """Return a ultra-compact ambient one-liner ONLY when a download or media is active."""
    now = time.monotonic()
    if use_cache and steamapps_dir is None and downloads_dir is None and not include_mpris:
        if (now - float(_AMBIENT_CACHE["ts"])) < _AMBIENT_TTL_S:
            return str(_AMBIENT_CACHE["text"])

    parts: list[str] = []
    steam = read_steam_downloads(steamapps_dir=steamapps_dir)
    for d in steam:
        if d["status"] == "downloading":
            item = f"{d['name'][:18]} {d['progress_pct']:.0f}%"
            if d["speed_mbps"] > 0:
                item += f" {d['speed_mbps']:.0f}MB/s"
            if d["eta_min"] is not None:
                item += f" {d['eta_min']:.0f}m"
            parts.append(f'dl="{item}"')
            break

    if not parts:
        browser = read_partial_downloads(downloads_dir=downloads_dir)
        for b in browser:
            if b["status"] == "downloading":
                item = f"{b['name'][:18]} {b['downloaded_mb']:.0f}MB"
                if b["speed_mbps"] > 0:
                    item += f" {b['speed_mbps']:.1f}MB/s"
                parts.append(f'dl="{item}"')
                break

    if include_mpris:
        media = read_active_media()
        active = media.get("active")
        if active and active.get("status") == "Playing":
            title = (active.get("title") or active.get("app") or "media")[:22].replace('"', "'")
            parts.append(f'media="{title}"')

    line = "|".join(parts)
    if use_cache and steamapps_dir is None and downloads_dir is None and not include_mpris:
        _AMBIENT_CACHE["ts"] = now
        _AMBIENT_CACHE["text"] = line
    return line

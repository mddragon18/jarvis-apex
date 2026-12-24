"""Ambient Deixis Context Capsule for Jarvis Apex (<20 ms idle, <160 ms w/ hover).

Builds a compact, token-lean ambient desktop snapshot injected ONLY into the user
turn (never the system prompt) so Strata's KV prompt cache stays 100% intact.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any, Optional

from jarvis_skydive.native_readers import format_ambient_native_summary
from jarvis_skydive.perception_3speed import find_element_at, perceive

_DEICTIC_RE = re.compile(
    r"\b(?:this|that|here|there|it|these|those|error|button|link|thing|"
    r"selected|copied|clipboard|cursor|pointing)\b",
    re.IGNORECASE,
)

_SELECTION_EXPLICIT_RE = re.compile(
    r"\b(?:highlighted|selected|selection|this)\b",
    re.IGNORECASE,
)
_SELECTION_FRESH_SEC = 90.0
_SELECTION_CACHE: dict[str, Any] = {"hash": "", "changed_mono": 0.0}


def reset_selection_cache() -> None:
    """Reset the primary-selection freshness cache (useful for deterministic tests)."""
    _SELECTION_CACHE["hash"] = ""
    _SELECTION_CACHE["changed_mono"] = 0.0


def filter_fresh_primary_selection(
    primary_sel: str,
    utterance: str = "",
    *,
    now_mono: Optional[float] = None,
    fresh_sec: float = _SELECTION_FRESH_SEC,
) -> str:
    """Include `wl-paste --primary` ONLY if it changed within `fresh_sec` (default 90s)
    OR the utterance explicitly references 'highlighted', 'selected', 'selection', or 'this'."""
    text = (primary_sel or "").strip()
    if not text:
        _SELECTION_CACHE["hash"] = ""
        _SELECTION_CACHE["changed_mono"] = 0.0
        return ""
    now = time.monotonic() if now_mono is None else float(now_mono)
    digest = hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:16]
    if digest != _SELECTION_CACHE["hash"]:
        _SELECTION_CACHE["hash"] = digest
        _SELECTION_CACHE["changed_mono"] = now
        return text
    age_s = now - float(_SELECTION_CACHE["changed_mono"])
    if age_s <= fresh_sec or bool(_SELECTION_EXPLICIT_RE.search(utterance or "")):
        return text
    return ""

_TERMINAL_CLASSES = frozenset(
    {
        "kitty",
        "alacritty",
        "ghostty",
        "com.mitchellh.ghostty",
        "foot",
        "wezterm",
        "org.wezfurlong.wezterm",
        "org.omarchy.herdr",
    }
)

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{12,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{16,}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{12,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._-]{16,}", re.IGNORECASE),
    re.compile(r"\b[0-9a-fA-F]{40,}\b"),
)


def has_deictic_cue(utterance: str) -> bool:
    """Return True if the utterance contains deictic/visual/clipboard cues."""
    if not utterance:
        return False
    return bool(_DEICTIC_RE.search(utterance))


def redact_secrets(text: str) -> str:
    """Redact common API keys, tokens, and 40+ char hex secrets."""
    if not text:
        return ""
    cleaned = re.sub(r"[\r\n\t\x00-\x1f\x7f]+", " ", text).strip()
    for pat in _SECRET_PATTERNS:
        cleaned = pat.sub("[REDACTED]", cleaned)
    return cleaned


async def _run_cmd(args: list[str], *, timeout_s: float) -> Optional[str]:
    """Run a lightweight subprocess without blocking the event loop."""
    proc: Optional[asyncio.subprocess.Process] = None
    try:
        proc = await asyncio.create_subprocess_exec(
            *args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
        if proc.returncode != 0:
            return None
        return stdout.decode("utf-8", errors="replace")
    except (asyncio.TimeoutError, OSError, ValueError):
        if proc is not None and proc.returncode is None:
            try:
                proc.kill()
                await proc.wait()
            except Exception:
                pass
        return None


async def _hypr_json_async(subcmd: str, *, timeout_s: float = 0.08) -> Any:
    raw = await _run_cmd(["hyprctl", subcmd, "-j"], timeout_s=timeout_s)
    if not raw:
        return {} if subcmd in ("activewindow", "cursorpos") else []
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {} if subcmd in ("activewindow", "cursorpos") else []


async def _wl_paste(primary: bool, *, timeout_s: float = 0.08, max_chars: int = 160) -> str:
    if not shutil.which("wl-paste"):
        return ""
    # Explicitly request UTF-8 plain text so binary PNG screenshots on the clipboard never pollute LLM prompts
    base = ["wl-paste", "--no-newline"]
    if primary:
        base.insert(1, "--primary")
    raw = await _run_cmd([*base, "--type", "text/plain;charset=utf-8"], timeout_s=timeout_s)
    if raw is None:
        raw = await _run_cmd([*base, "--type", "text/plain"], timeout_s=timeout_s)
    if not raw:
        return ""
    if "\x00" in raw or "\ufffd" in raw[:64] or raw[:12].lstrip().startswith("PNG"):
        return ""
    return redact_secrets(raw)[:max_chars].strip()


def _find_deepest_child_pid(root_pid: int) -> int:
    """Walk /proc/<pid>/task/*/children to find the deepest active shell/child PID."""
    if root_pid <= 0:
        return 0
    cur = root_pid
    seen = {root_pid}
    for _ in range(6):
        task_dir = Path(f"/proc/{cur}/task")
        if not task_dir.exists():
            break
        children: list[int] = []
        try:
            for tid_dir in task_dir.iterdir():
                cfile = tid_dir / "children"
                if not cfile.exists():
                    continue
                for tok in cfile.read_text(encoding="utf-8", errors="ignore").split():
                    if tok.isdigit():
                        cpid = int(tok)
                        if cpid not in seen:
                            children.append(cpid)
        except OSError:
            break
        if not children:
            break
        cur = children[-1]
        seen.add(cur)
    return cur


def _read_git_branch(cwd: Path) -> str:
    """Read .git/HEAD directly from filesystem without spawning a git subprocess."""
    cur = cwd
    for _ in range(10):
        git_entry = cur / ".git"
        if git_entry.is_dir():
            head_file = git_entry / "HEAD"
        elif git_entry.is_file():
            try:
                content = git_entry.read_text(encoding="utf-8", errors="ignore").strip()
                if content.startswith("gitdir:"):
                    gdir = Path(content[7:].strip())
                    if not gdir.is_absolute():
                        gdir = (cur / gdir).resolve()
                    head_file = gdir / "HEAD"
                else:
                    head_file = None
            except OSError:
                head_file = None
        else:
            head_file = None

        if head_file is not None and head_file.is_file():
            try:
                head = head_file.read_text(encoding="utf-8", errors="ignore").strip()
                if head.startswith("ref: refs/heads/"):
                    return head[16:].strip()
                if head.startswith("ref: "):
                    return head[5:].strip().split("/")[-1]
                return head[:7]
            except OSError:
                return ""
        if cur.parent == cur:
            break
        cur = cur.parent
    return ""


def _inspect_terminal_context(active_win: dict) -> dict[str, str]:
    """Inspect terminal child cwd and git branch via /proc + .git/HEAD (<2ms)."""
    cls = str(active_win.get("class") or "").lower()
    init_title = str(active_win.get("initialTitle") or "").lower()
    tags = [str(t).lower() for t in (active_win.get("tags") or [])]
    is_term = (
        cls in _TERMINAL_CLASSES
        or any(t in cls for t in ("kitty", "alacritty", "ghostty", "foot", "wezterm"))
        or any("terminal" in t for t in tags)
        or init_title in ("ghostty", "kitty", "alacritty", "foot", "wezterm")
    )
    if not is_term:
        return {}

    pid = int(active_win.get("pid") or 0)
    if pid <= 0:
        return {}

    target_pid = _find_deepest_child_pid(pid)
    cwd_link = Path(f"/proc/{target_pid}/cwd")
    try:
        cwd_str = os.readlink(cwd_link)
    except OSError:
        try:
            cwd_str = os.readlink(Path(f"/proc/{pid}/cwd"))
        except OSError:
            return {}

    cwd_path = Path(cwd_str)
    branch = _read_git_branch(cwd_path)
    home = str(Path.home())
    display_cwd = cwd_str
    if display_cwd == home:
        display_cwd = "~"
    elif display_cwd.startswith(home + "/"):
        display_cwd = "~" + display_cwd[len(home) :]

    out = {"cwd": display_cwd}
    if branch:
        out["branch"] = branch
    return out


def _short_app_name(cls: str, title: str) -> str:
    c = cls.strip()
    if c.startswith("org.omarchy."):
        c = c[len("org.omarchy.") :]
    elif c.endswith("-browser"):
        c = c[: -len("-browser")]
    elif "." in c and len(c) > 16:
        parts = [p for p in c.split(".") if p and p not in ("com", "org", "io", "ai", "app", "desktop")]
        if parts:
            c = parts[-1]
    c_short = c[:18] if c else "win"
    t = title.strip()
    if "youtube" in t.lower():
        return f"{c_short}(YouTube)"
    return c_short


def _build_workspaces_summary(clients: list[dict]) -> str:
    """Build compact 1-line workspace map + shadow count (max 180 chars)."""
    if not isinstance(clients, list):
        return ""
    by_ws: dict[int, list[str]] = {}
    shadow_count = 0
    for c in clients:
        if not isinstance(c, dict):
            continue
        ws = c.get("workspace") or {}
        ws_name = str(ws.get("name") or "")
        if ws_name == "special:jarvis":
            shadow_count += 1
            continue
        ws_id = ws.get("id")
        if not isinstance(ws_id, int) or ws_id <= 0:
            continue
        app = _short_app_name(str(c.get("class") or ""), str(c.get("title") or ""))
        bucket = by_ws.setdefault(ws_id, [])
        if app not in bucket and len(bucket) < 2:
            bucket.append(app)

    parts = [f"ws{ws_id}:{'+'.join(apps)}" for ws_id, apps in sorted(by_ws.items())]
    if shadow_count:
        parts.append(f"shadow:{shadow_count}")
    summary = " | ".join(parts)
    if len(summary) > 180:
        summary = summary[:177] + "..."
    return summary


async def _gather_cursor_element(
    cx: int, cy: int, *, budget_s: float = 0.12
) -> Optional[dict[str, Any]]:
    try:
        res = await asyncio.wait_for(perceive(scope="active", mode="auto"), timeout=budget_s)
        hit = find_element_at(res.elements, cx, cy)
        if hit is None:
            return None
        return {
            "role": hit.role,
            "label": hit.label[:48],
            "source": hit.source,
            "cx": hit.cx,
            "cy": hit.cy,
        }
    except Exception:
        return None


async def gather_ambient_context(
    utterance: str = "",
    *,
    include_cursor_element: bool = True,
    timeout_s: float = 0.15,
) -> dict[str, Any]:
    """Collect ambient desktop context in parallel within a strict latency budget."""
    t0 = time.perf_counter()
    sub_timeout = min(0.08, max(0.03, timeout_s * 0.6))

    aw_task = asyncio.create_task(_hypr_json_async("activewindow", timeout_s=sub_timeout))
    cur_task = asyncio.create_task(_hypr_json_async("cursorpos", timeout_s=sub_timeout))
    clients_task = asyncio.create_task(_hypr_json_async("clients", timeout_s=sub_timeout))
    prim_task = asyncio.create_task(_wl_paste(True, timeout_s=0.08, max_chars=160))
    clip_task = asyncio.create_task(_wl_paste(False, timeout_s=0.08, max_chars=100))

    done = await asyncio.gather(
        aw_task,
        cur_task,
        clients_task,
        prim_task,
        clip_task,
        return_exceptions=True,
    )

    raw_aw = done[0] if isinstance(done[0], dict) else {}
    raw_cur = done[1] if isinstance(done[1], dict) else {}
    raw_clients = done[2] if isinstance(done[2], list) else []
    raw_primary_sel = done[3] if isinstance(done[3], str) else ""
    clipboard_prev = done[4] if isinstance(done[4], str) else ""

    if clipboard_prev and clipboard_prev == raw_primary_sel:
        clipboard_prev = ""
    primary_sel = filter_fresh_primary_selection(raw_primary_sel, utterance)

    ws_info = raw_aw.get("workspace") or {}
    active_window = {
        "class": str(raw_aw.get("class") or ""),
        "title": str(raw_aw.get("title") or "")[:70],
        "workspace": ws_info.get("id") if ws_info.get("id") is not None else ws_info.get("name", ""),
        "pid": int(raw_aw.get("pid") or 0),
        "address": str(raw_aw.get("address") or ""),
    }

    cx = int(raw_cur.get("x", 0) or 0)
    cy = int(raw_cur.get("y", 0) or 0)
    cursor = [cx, cy] if raw_cur else []

    term_ctx = _inspect_terminal_context(raw_aw) if raw_aw else {}
    ws_summary = _build_workspaces_summary(raw_clients)

    native_status = ""
    try:
        native_status = format_ambient_native_summary(include_mpris=False, use_cache=True)
    except Exception:
        native_status = ""

    cursor_element: Optional[dict[str, Any]] = None
    remaining_s = timeout_s - (time.perf_counter() - t0)
    if include_cursor_element and has_deictic_cue(utterance) and cursor and remaining_s > 0.02:
        cursor_element = await _gather_cursor_element(
            cx, cy, budget_s=min(0.12, max(0.04, remaining_s))
        )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "active_window": active_window,
        "cursor": cursor,
        "workspaces_summary": ws_summary,
        "terminal_context": term_ctx,
        "native_status": native_status,
        "primary_selection": primary_sel,
        "clipboard_preview": clipboard_prev,
        "cursor_element": cursor_element,
        "elapsed_ms": elapsed_ms,
    }


def format_ambient_prefix(
    ctx: dict,
    *,
    device_id: str = "serpent",
    sim: float = 1.0,
    conf: float = 0.92,
) -> str:
    """Format ambient context into a <=95-token bracketed prefix line for the user turn."""
    parts: list[str] = [f"dev={device_id}"]

    aw = ctx.get("active_window") or {}
    ws = aw.get("workspace")
    if ws not in ("", None):
        parts.append(f"ws={ws}")

    wcls = str(aw.get("class") or "").strip()
    wtitle = str(aw.get("title") or "").strip()
    if wcls or wtitle:
        short_t = wtitle[:28].replace('"', "'")
        if wcls and short_t:
            parts.append(f'win={wcls}:"{short_t}"')
        elif wcls:
            parts.append(f"win={wcls}")
        else:
            parts.append(f'win="{short_t}"')

    term = ctx.get("terminal_context") or {}
    cwd = str(term.get("cwd") or "").strip()
    branch = str(term.get("branch") or "").strip()
    if cwd:
        if len(cwd) > 36:
            cwd = "..." + cwd[-33:]
        parts.append(f"cwd={cwd}({branch})" if branch else f"cwd={cwd}")

    cursor = ctx.get("cursor") or []
    if len(cursor) == 2:
        parts.append(f"cursor=({int(cursor[0])},{int(cursor[1])})")

    hover = ctx.get("cursor_element")
    if isinstance(hover, dict) and (hover.get("label") or hover.get("role")):
        hrole = str(hover.get("role") or "el")
        hlbl = str(hover.get("label") or "")[:24].replace('"', "'")
        parts.append(f'hover={hrole}:"{hlbl}"')

    sel = str(ctx.get("primary_selection") or "").strip()
    if sel:
        parts.append(f'sel="{sel[:48].replace(chr(34), chr(39))}"')

    clip = str(ctx.get("clipboard_preview") or "").strip()
    if clip and clip != sel:
        parts.append(f'clip="{clip[:36].replace(chr(34), chr(39))}"')

    ws_map = str(ctx.get("workspaces_summary") or "").strip()
    if ws_map:
        compact_map = ws_map.replace(" | ", ",")[:80]
        parts.append(f"map={compact_map}")

    native_status = str(ctx.get("native_status") or "").strip()
    if native_status:
        parts.append(native_status[:64])

    parts.append(f"sim={sim:.2f}")
    parts.append(f"conf={conf:.2f}")

    line = "[" + "|".join(parts) + "]"
    if len(line) > 380:
        # Trim map/clip first if unusually long
        trimmed = [p for p in parts if not p.startswith("clip=") and not p.startswith("map=")]
        line = "[" + "|".join(trimmed) + "]"
        if len(line) > 380:
            line = line[:376] + "...]"
    return line

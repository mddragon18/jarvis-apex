"""Closed-loop post-action verifier for Jarvis Apex desktop actions.

Before every click/double_click/type/key, snapshots & hashes a 160x160 patch
around (tx, ty) + active window title + CDP DOM count; re-checks ~250ms after
execution so Jarvis NEVER silently whiffs an action.

Returns:
    {
        "ok": bool,
        "verified_change": bool,
        "method": "cdp" | "atspi" | "omniparser" | "cloud_ground" | "coords" | "wtype" | ...,
        "signals": {...},
    }
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import httpx
import numpy as np

from jarvis_skydive.screencast_ring import SHM_LATEST, capture_fresh_frame, read_latest_meta

DEFAULT_PATCH_SIZE = 160
DEFAULT_VERIFY_DELAY_MS = 250.0
DEFAULT_MAD_THRESHOLD = 1.8
CDP_PORT = 9223

_BROWSER_CLASSES = frozenset(
    {
        "chromium",
        "google-chrome",
        "brave-browser",
        "brave-origin",
        "vivaldi-stable",
        "electron",
        "code",
    }
)


@dataclass
class ActionSnapshot:
    tx: int
    ty: int
    patch_size: int
    patch_hash: str = ""
    patch_thumb: Optional[np.ndarray] = None
    window_address: str = ""
    window_title: str = ""
    window_class: str = ""
    cdp_dom_count: int = -1
    ts: float = field(default_factory=time.time)


def _get_active_window() -> dict[str, Any]:
    try:
        out = subprocess.check_output(["hyprctl", "activewindow", "-j"], timeout=0.5, text=True)
        parsed = json.loads(out)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _count_cdp_dom_sync(active_win: dict[str, Any], *, cdp_port: int = CDP_PORT, timeout_s: float = 0.2) -> int:
    """Count interactive DOM elements on the active browser page via CDP :9223."""
    win_cls = str(active_win.get("class") or "").lower()
    if win_cls and win_cls not in _BROWSER_CLASSES:
        return -1
    try:
        resp = httpx.get(f"http://127.0.0.1:{int(cdp_port)}/json/list", timeout=timeout_s)
        if resp.status_code != 200:
            return -1
        pages = [p for p in resp.json() if p.get("type") == "page" and p.get("webSocketDebuggerUrl")]
        if not pages:
            return -1
        # Lazy websockets query via short sync runner only when needed
        from jarvis_skydive.perception_3speed import _select_best_cdp_page

        chosen = _select_best_cdp_page(pages, str(active_win.get("title") or ""))
        ws_url = str(chosen["webSocketDebuggerUrl"])

        async def _eval_count() -> int:
            import websockets

            async with websockets.connect(ws_url, open_timeout=0.18, close_timeout=0.1) as ws:
                await ws.send(
                    json.dumps(
                        {
                            "id": 1,
                            "method": "Runtime.evaluate",
                            "params": {
                                "expression": "document.querySelectorAll('*').length",
                                "returnByValue": True,
                            },
                        }
                    )
                )
                raw = await asyncio.wait_for(ws.recv(), timeout=0.2)
                msg = json.loads(raw)
                val = msg.get("result", {}).get("result", {}).get("value")
                return int(val) if isinstance(val, (int, float)) else -1

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(_eval_count())
        # If called inside a running loop, skip sync nested run (use async helper instead)
        if loop.is_running():
            return -1
        return -1
    except Exception:
        return -1


async def _count_cdp_dom_async(active_win: dict[str, Any], *, cdp_port: int = CDP_PORT) -> int:
    win_cls = str(active_win.get("class") or "").lower()
    if win_cls and win_cls not in _BROWSER_CLASSES:
        return -1
    try:
        async with httpx.AsyncClient(timeout=0.18) as client:
            resp = await client.get(f"http://127.0.0.1:{int(cdp_port)}/json/list")
            if resp.status_code != 200:
                return -1
            pages = [p for p in resp.json() if p.get("type") == "page" and p.get("webSocketDebuggerUrl")]
            if not pages:
                return -1
        from jarvis_skydive.perception_3speed import _select_best_cdp_page

        chosen = _select_best_cdp_page(pages, str(active_win.get("title") or ""))
        ws_url = str(chosen["webSocketDebuggerUrl"])
        import websockets

        async with websockets.connect(ws_url, open_timeout=0.18, close_timeout=0.1) as ws:
            await ws.send(
                json.dumps(
                    {
                        "id": 1,
                        "method": "Runtime.evaluate",
                        "params": {
                            "expression": "document.querySelectorAll('*').length",
                            "returnByValue": True,
                        },
                    }
                )
            )
            raw = await asyncio.wait_for(ws.recv(), timeout=0.2)
            msg = json.loads(raw)
            val = msg.get("result", {}).get("result", {}).get("value")
            return int(val) if isinstance(val, (int, float)) else -1
    except Exception:
        return -1


def extract_patch(
    image: np.ndarray,
    tx: int,
    ty: int,
    *,
    patch_size: int = DEFAULT_PATCH_SIZE,
    meta: Optional[dict[str, Any]] = None,
) -> tuple[str, np.ndarray]:
    """Crop a `patch_size x patch_size` region around logical `(tx, ty)` and hash it."""
    ih, iw = image.shape[:2]
    scale_x = float((meta or {}).get("scale_x", 1.0) or 1.0)
    scale_y = float((meta or {}).get("scale_y", 1.0) or 1.0)

    cx = int(round(tx / scale_x)) if tx >= 0 else iw // 2
    cy = int(round(ty / scale_y)) if ty >= 0 else ih // 2
    hw = max(4, int(round((patch_size / 2.0) / scale_x)))
    hh = max(4, int(round((patch_size / 2.0) / scale_y)))

    x1 = max(0, min(iw - 1, cx - hw))
    y1 = max(0, min(ih - 1, cy - hh))
    x2 = max(x1 + 1, min(iw, cx + hw))
    y2 = max(y1 + 1, min(ih, cy + hh))

    import cv2

    patch = image[y1:y2, x1:x2]
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) if patch.ndim == 3 else patch
    thumb = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    digest = hashlib.sha256(gray.tobytes()).hexdigest()[:16]
    return digest, thumb


def _load_frame(
    frame_path: Optional[Path] = None,
    meta: Optional[dict[str, Any]] = None,
    *,
    force_fresh: bool = False,
) -> tuple[Optional[np.ndarray], dict[str, Any]]:
    import cv2

    eff_meta = dict(meta) if meta is not None else (read_latest_meta() or {})
    if frame_path is not None:
        img = cv2.imread(str(frame_path))
        return img, eff_meta
    try:
        path, fresh_meta = capture_fresh_frame(max_age_ms=0.0 if force_fresh else 250.0)
        img = cv2.imread(str(path))
        return img, fresh_meta
    except Exception:
        if SHM_LATEST.exists():
            return cv2.imread(str(SHM_LATEST)), eff_meta
        return None, eff_meta


def capture_action_snapshot(
    tx: int = -1,
    ty: int = -1,
    *,
    patch_size: int = DEFAULT_PATCH_SIZE,
    active_win: Optional[dict[str, Any]] = None,
    cdp_dom_count: Optional[int] = None,
    cdp_port: int = CDP_PORT,
    frame_path: Optional[Path] = None,
    frame_array: Optional[np.ndarray] = None,
    meta: Optional[dict[str, Any]] = None,
    force_fresh: bool = False,
) -> ActionSnapshot:
    """Capture a pre/post action verification snapshot (sync)."""
    win = active_win if active_win is not None else _get_active_window()
    eff_tx, eff_ty = int(tx), int(ty)
    if eff_tx < 0 or eff_ty < 0:
        at = win.get("at") or [0, 0]
        sz = win.get("size") or [0, 0]
        if len(at) == 2 and len(sz) == 2 and sz[0] > 0 and sz[1] > 0:
            eff_tx = int(at[0] + sz[0] // 2)
            eff_ty = int(at[1] + sz[1] // 2)

    if frame_array is not None:
        img: Optional[np.ndarray] = frame_array
        eff_meta = dict(meta or {})
    else:
        img, eff_meta = _load_frame(frame_path=frame_path, meta=meta, force_fresh=force_fresh)

    p_hash = ""
    p_thumb: Optional[np.ndarray] = None
    if img is not None and img.size > 0:
        p_hash, p_thumb = extract_patch(img, eff_tx, eff_ty, patch_size=patch_size, meta=eff_meta)

    dom_cnt = (
        int(cdp_dom_count)
        if cdp_dom_count is not None
        else _count_cdp_dom_sync(win, cdp_port=cdp_port)
    )
    return ActionSnapshot(
        tx=eff_tx,
        ty=eff_ty,
        patch_size=patch_size,
        patch_hash=p_hash,
        patch_thumb=p_thumb,
        window_address=str(win.get("address") or ""),
        window_title=str(win.get("title") or ""),
        window_class=str(win.get("class") or ""),
        cdp_dom_count=dom_cnt,
    )


async def capture_action_snapshot_async(
    tx: int = -1,
    ty: int = -1,
    *,
    patch_size: int = DEFAULT_PATCH_SIZE,
    active_win: Optional[dict[str, Any]] = None,
    cdp_dom_count: Optional[int] = None,
    cdp_port: int = CDP_PORT,
    frame_path: Optional[Path] = None,
    frame_array: Optional[np.ndarray] = None,
    meta: Optional[dict[str, Any]] = None,
    force_fresh: bool = False,
) -> ActionSnapshot:
    """Async snapshot capture including non-blocking CDP DOM element count."""
    win = active_win if active_win is not None else await asyncio.to_thread(_get_active_window)
    dom_cnt = (
        int(cdp_dom_count)
        if cdp_dom_count is not None
        else await _count_cdp_dom_async(win, cdp_port=cdp_port)
    )
    return await asyncio.to_thread(
        capture_action_snapshot,
        tx,
        ty,
        patch_size=patch_size,
        active_win=win,
        cdp_dom_count=dom_cnt,
        cdp_port=cdp_port,
        frame_path=frame_path,
        frame_array=frame_array,
        meta=meta,
        force_fresh=force_fresh,
    )


def compare_snapshots(
    before: ActionSnapshot,
    after: ActionSnapshot,
    *,
    method: str = "unknown",
    mad_threshold: float = DEFAULT_MAD_THRESHOLD,
) -> dict[str, Any]:
    """Compare two ActionSnapshots and report whether a real UI change occurred."""
    window_changed = (
        (before.window_address and after.window_address and before.window_address != after.window_address)
        or (before.window_title != after.window_title)
    )
    dom_delta = 0
    if before.cdp_dom_count >= 0 and after.cdp_dom_count >= 0:
        dom_delta = after.cdp_dom_count - before.cdp_dom_count

    patch_mad = 0.0
    patch_changed = False
    if before.patch_thumb is not None and after.patch_thumb is not None:
        patch_mad = float(np.mean(np.abs(after.patch_thumb - before.patch_thumb)))
        patch_changed = (before.patch_hash != after.patch_hash) and (patch_mad >= mad_threshold)

    verified = bool(window_changed or dom_delta != 0 or patch_changed)
    return {
        "ok": True,
        "verified_change": verified,
        "method": method,
        "signals": {
            "window_changed": bool(window_changed),
            "dom_delta": int(dom_delta),
            "patch_changed": bool(patch_changed),
            "patch_mad": round(patch_mad, 3),
            "before_hash": before.patch_hash,
            "after_hash": after.patch_hash,
            "before_title": before.window_title[:64],
            "after_title": after.window_title[:64],
        },
    }


async def verify_action_change(
    before: ActionSnapshot,
    *,
    delay_ms: float = DEFAULT_VERIFY_DELAY_MS,
    method: str = "unknown",
    mad_threshold: float = DEFAULT_MAD_THRESHOLD,
    snapshot_fn: Optional[Callable[[], ActionSnapshot]] = None,
    cdp_port: int = CDP_PORT,
) -> dict[str, Any]:
    """Wait `delay_ms` after action, take an after-snapshot, and return verification dict."""
    if delay_ms > 0:
        await asyncio.sleep(delay_ms / 1000.0)
    if snapshot_fn is not None:
        after = snapshot_fn()
    else:
        after = await capture_action_snapshot_async(
            before.tx,
            before.ty,
            patch_size=before.patch_size,
            cdp_port=cdp_port,
            force_fresh=True,
        )
    return compare_snapshots(before, after, method=method, mad_threshold=mad_threshold)

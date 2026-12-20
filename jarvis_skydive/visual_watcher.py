"""Zero-LLM-Token Background ROI Visual Watcher Manager for Jarvis Apex.

Monitors screen/ROI frames from `/dev/shm/jarvis_latest.jpg` using pure CPU
mean-absolute-difference (MAD) gating and lazy RapidOCR:
- Static screens (MAD <= 2.5) incur ZERO RapidOCR invocations (0% wasted CPU).
- Supports `"appear"`, `"disappear"`, and `"change"` modes with zero LLM tokens.
- Persists watcher state atomically at `/run/user/1000/jarvis/watchers.json`.
"""
from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

import cv2
import numpy as np

from jarvis_skydive.human_override import send_hud
from jarvis_skydive.perception_3speed import _get_rapid_ocr
from jarvis_skydive.screencast_ring import SHM_LATEST, SHM_META, capture_fresh_frame, notify_screencast

WATCHERS_PATH = Path("/run/user/1000/jarvis/watchers.json")
WAKE_SOCK = Path("/run/user/1000/jarvis/wake.sock")

OCR_DIFF_THRESHOLD = 2.5
CHANGE_DIFF_THRESHOLD = 6.0
CHANGE_RATIO_THRESHOLD = 0.005
OCR_RATIO_THRESHOLD = 0.003


def _changed_pixel_ratio(a: np.ndarray, b: np.ndarray, pixel_delta: int = 18) -> float:
    """Compute ratio of pixels differing by more than pixel_delta between grayscale arrays a and b."""
    if a.shape != b.shape:
        b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
    diff = cv2.absdiff(a.astype(np.int16), b.astype(np.int16))
    return float(np.mean(diff > pixel_delta))


def _compute_mad(frame_a: np.ndarray, frame_b: np.ndarray) -> float:
    """Compute Mean Absolute Difference (0..255) between two grayscale arrays."""
    if frame_a.shape != frame_b.shape:
        frame_b = cv2.resize(frame_b, (frame_a.shape[1], frame_a.shape[0]), interpolation=cv2.INTER_AREA)
    diff = cv2.absdiff(frame_a, frame_b)
    return float(np.mean(diff))


def _ocr_contains_text(img_bgr: np.ndarray, target_text: str) -> tuple[bool, str]:
    """Run RapidOCR on an image crop and check for case-insensitive substring match."""
    if img_bgr.size == 0:
        return False, ""
    h, w = img_bgr.shape[:2]
    if w > 1920:
        scale = w / 1920.0
        img_bgr = cv2.resize(img_bgr, (1920, max(1, int(round(h / scale)))), interpolation=cv2.INTER_LINEAR)

    ocr = _get_rapid_ocr()
    res, _ = ocr(img_bgr)
    if not res:
        return False, ""

    needle = target_text.strip().lower()
    terms = [t.strip().lower() for t in target_text.split("|") if t.strip()]
    texts: list[str] = []
    for item in res:
        if len(item) >= 2 and item[1]:
            txt = str(item[1]).strip()
            if txt:
                texts.append(txt)
    joined = " | ".join(texts)
    joined_lower = joined.lower()
    if not terms:
        return bool(texts), joined
    for term in terms:
        if term in joined_lower:
            return True, joined
    return False, joined


def _lookup_window_roi(window_title: str) -> Optional[tuple[int, int, int, int]]:
    if not window_title:
        return None
    try:
        out = subprocess.check_output(["hyprctl", "clients", "-j"], timeout=0.8, text=True)
        clients = json.loads(out)
        q = window_title.strip().lower()
        for c in clients if isinstance(clients, list) else []:
            if q in str(c.get("title") or "").lower():
                at = c.get("at") or [0, 0]
                sz = c.get("size") or [0, 0]
                if int(sz[0]) > 20 and int(sz[1]) > 20:
                    return (int(at[0]), int(at[1]), int(sz[0]), int(sz[1]))
    except Exception:
        pass
    return None


def _is_window_on_active_workspace(window_title: str) -> bool:
    """Check if any window matching window_title is currently on the active Hyprland workspace."""
    if not window_title.strip():
        return True
    try:
        ws_out = subprocess.check_output(["hyprctl", "activeworkspace", "-j"], timeout=0.6, text=True)
        active_ws = json.loads(ws_out)
        active_ws_id = int(active_ws.get("id", -1))
        
        clients_out = subprocess.check_output(["hyprctl", "clients", "-j"], timeout=0.6, text=True)
        clients = json.loads(clients_out)
        
        q = window_title.strip().lower()
        for c in clients if isinstance(clients, list) else []:
            title = str(c.get("title") or "").lower()
            cls = str(c.get("class") or "").lower()
            if q in title or q in cls:
                ws = c.get("workspace") or {}
                if int(ws.get("id", -1)) == active_ws_id:
                    return True
        return False
    except Exception:
        return True


def _notify_wake_announce(summary: str, title: str = "Jarvis Watcher") -> bool:
    if not WAKE_SOCK.exists():
        return False
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(0.2)
            s.connect(str(WAKE_SOCK))
            s.sendall((json.dumps({"announce": summary, "title": title}) + "\n").encode("utf-8"))
        return True
    except OSError:
        return False


class VisualWatcherManager:
    """Manages zero-LLM-token background ROI visual watchers."""

    def __init__(
        self,
        *,
        state_path: Path = WATCHERS_PATH,
        frame_path: Path = SHM_LATEST,
        meta_path: Path = SHM_META,
    ) -> None:
        self._state_path = state_path
        self._frame_path = frame_path
        self._meta_path = meta_path
        self._watchers: dict[str, dict[str, Any]] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._last_screencast_wake: float = 0.0
        self._load_state()

    def _load_state(self) -> None:
        if not self._state_path.exists():
            return
        try:
            data = json.loads(self._state_path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                for item in data:
                    if isinstance(item, dict) and item.get("id"):
                        self._watchers[str(item["id"])] = item
        except Exception:
            pass

    def _save_state(self) -> None:
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._state_path.with_name(f"{self._state_path.name}.{os.getpid()}.tmp")
        # Keep active watchers + up to 20 most recent completed/cancelled
        all_items = list(self._watchers.values())
        active = [w for w in all_items if w.get("status") == "active"]
        hist = [w for w in all_items if w.get("status") != "active"][-20:]
        tmp.write_text(json.dumps(active + hist, indent=2), encoding="utf-8")
        os.replace(tmp, self._state_path)

    def _read_crop_sync(
        self, roi: Optional[tuple[int, int, int, int]], poll_sec: float
    ) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Read current frame (BGR + grayscale) cropped to logical ROI."""
        meta: dict[str, Any] = {}
        if self._frame_path == SHM_LATEST:
            _, meta = capture_fresh_frame(max_age_ms=max(400.0, poll_sec * 800.0))
        elif self._meta_path.exists():
            try:
                meta = json.loads(self._meta_path.read_text(encoding="utf-8"))
            except Exception:
                meta = {}

        if not self._frame_path.exists():
            return None, None
        img = cv2.imread(str(self._frame_path))
        if img is None:
            return None, None

        if roi is not None:
            rx, ry, rw, rh = roi
            sx = float(meta.get("scale_x", 1.0) or 1.0)
            sy = float(meta.get("scale_y", 1.0) or 1.0)
            x1 = max(0, int(round(rx / sx)))
            y1 = max(0, int(round(ry / sy)))
            x2 = min(img.shape[1], int(round((rx + rw) / sx)))
            y2 = min(img.shape[0], int(round((ry + rh) / sy)))
            if x2 - x1 >= 8 and y2 - y1 >= 8:
                img = img[y1:y2, x1:x2]

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return img, gray

    def _maybe_wake_screencast(self) -> None:
        if self._frame_path != SHM_LATEST:
            return
        now = time.monotonic()
        if (now - self._last_screencast_wake) >= 15.0:
            self._last_screencast_wake = now
            notify_screencast({"cmd": "wake", "fps": 1, "ttl_s": 30})

    async def _emit_trigger(
        self,
        record: dict[str, Any],
        event: dict[str, Any],
        on_trigger: Callable[[dict[str, Any]], Awaitable[None]] | None,
    ) -> None:
        summary = event["summary"]
        title = f"Visual Watcher ({record['mode']})"
        send_hud(
            {
                "type": "island",
                "active": True,
                "mode": "idle",
                "text": summary[:64],
                "auto_hide_ms": 5000,
            }
        )
        if on_trigger is not None:
            await on_trigger(event)
            return

        try:
            from jarvis_brain.alert_router import route_alert

            await route_alert(title, summary, source="visual_watcher", speak_text=summary)
        except Exception:
            _notify_wake_announce(summary, title=title)

    def _is_cancelled_on_disk(self, watcher_id: str) -> bool:
        if not self._state_path.exists():
            return False
        try:
            data = json.loads(self._state_path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                for item in data:
                    if isinstance(item, dict) and str(item.get("id") or "") == watcher_id:
                        return str(item.get("status") or "").lower() == "cancelled"
        except Exception:
            pass
        return False

    async def _watch_loop(
        self,
        watcher_id: str,
        on_trigger: Callable[[dict[str, Any]], Awaitable[None]] | None,
    ) -> None:
        rec = self._watchers[watcher_id]
        mode = rec["mode"]
        target_text = rec["target_text"]
        roi_list = rec.get("roi")
        roi = tuple(roi_list) if roi_list else None
        poll_sec = max(0.02, float(rec["poll_sec"]))
        deadline = float(rec["started_ts"]) + float(rec["timeout_sec"])

        prev_gray: Optional[np.ndarray] = None
        baseline_gray: Optional[np.ndarray] = None
        consec_changes = 0

        window_title = rec.get("window_title", "")
        try:
            while time.time() < deadline and rec.get("status") == "active":
                if window_title and self._frame_path == SHM_LATEST:
                    if not _is_window_on_active_workspace(window_title):
                        await asyncio.sleep(poll_sec)
                        continue
                if self._is_cancelled_on_disk(watcher_id):
                    rec["status"] = "cancelled"
                    rec.setdefault("finished_ts", time.time())
                    return
                self._maybe_wake_screencast()
                img_bgr, gray = await asyncio.to_thread(self._read_crop_sync, roi, poll_sec)
                if img_bgr is None or gray is None:
                    await asyncio.sleep(poll_sec)
                    continue

                rec["frames_checked"] = int(rec.get("frames_checked", 0)) + 1

                if mode == "change":
                    if baseline_gray is None:
                        baseline_gray = gray
                    else:
                        mad = _compute_mad(baseline_gray, gray)
                        ratio = _changed_pixel_ratio(baseline_gray, gray)
                        if mad > CHANGE_DIFF_THRESHOLD or ratio >= CHANGE_RATIO_THRESHOLD:
                            consec_changes += 1
                            if consec_changes >= 2:
                                rec["status"] = "triggered"
                                rec["triggered_ts"] = time.time()
                                self._save_state()
                                event = {
                                    "watcher_id": watcher_id,
                                    "mode": mode,
                                    "target_text": target_text,
                                    "mad": round(mad, 3),
                                    "ratio": round(ratio, 4),
                                    "summary": f"Visual change detected in ROI (MAD={mad:.1f}, ratio={ratio:.3f})",
                                    "ocr_runs": rec.get("ocr_runs", 0),
                                    "frames_checked": rec["frames_checked"],
                                }
                                await self._emit_trigger(rec, event, on_trigger)
                                return
                        else:
                            consec_changes = 0
                elif mode == "settle":
                    if prev_gray is None:
                        prev_gray = gray
                        saw_activity = False
                        last_change_ts = time.monotonic()
                        start_loop_ts = time.monotonic()
                    else:
                        mad = _compute_mad(prev_gray, gray)
                        ratio = _changed_pixel_ratio(prev_gray, gray)
                        if mad > 1.8 or ratio >= 0.003:
                            saw_activity = True
                            last_change_ts = time.monotonic()
                            prev_gray = gray
                            if target_text.strip():
                                rec["ocr_runs"] = int(rec.get("ocr_runs", 0)) + 1
                                found, ocr_text = await asyncio.to_thread(_ocr_contains_text, img_bgr, target_text)
                                if found:
                                    rec["status"] = "triggered"
                                    rec["triggered_ts"] = time.time()
                                    rec["matched_text"] = ocr_text[:200]
                                    self._save_state()
                                    event = {
                                        "watcher_id": watcher_id,
                                        "mode": mode,
                                        "target_text": target_text,
                                        "matched_text": ocr_text[:200],
                                        "summary": "Watched completion text appeared",
                                        "ocr_runs": rec["ocr_runs"],
                                        "frames_checked": rec["frames_checked"],
                                    }
                                    await self._emit_trigger(rec, event, on_trigger)
                                    return
                        else:
                            # Frame is still
                            now_mono = time.monotonic()
                            settle_sec = float(rec.get("settle_sec", 5.0))
                            if saw_activity and (now_mono - last_change_ts) >= settle_sec:
                                rec["status"] = "triggered"
                                rec["triggered_ts"] = time.time()
                                self._save_state()
                                event = {
                                    "watcher_id": watcher_id,
                                    "mode": mode,
                                    "target_text": target_text,
                                    "summary": f"Activity finished and settled ({settle_sec:.0f}s idle)",
                                    "ocr_runs": rec.get("ocr_runs", 0),
                                    "frames_checked": rec["frames_checked"],
                                }
                                await self._emit_trigger(rec, event, on_trigger)
                                return
                            elif not saw_activity and (now_mono - start_loop_ts) >= max(settle_sec * 2.5, 12.0):
                                if target_text.strip():
                                    rec["ocr_runs"] = int(rec.get("ocr_runs", 0)) + 1
                                    found, ocr_text = await asyncio.to_thread(_ocr_contains_text, img_bgr, target_text)
                                    if found:
                                        rec["status"] = "triggered"
                                        rec["triggered_ts"] = time.time()
                                        rec["matched_text"] = ocr_text[:200]
                                        self._save_state()
                                        event = {
                                            "watcher_id": watcher_id,
                                            "mode": mode,
                                            "target_text": target_text,
                                            "matched_text": ocr_text[:200],
                                            "summary": "Already finished (matched completion text)",
                                            "ocr_runs": rec["ocr_runs"],
                                            "frames_checked": rec["frames_checked"],
                                        }
                                        await self._emit_trigger(rec, event, on_trigger)
                                        return
                else:
                    # "appear" or "disappear": gate RapidOCR behind MAD > 2.5 or ratio >= 0.003
                    should_ocr = prev_gray is None
                    mad = 0.0
                    ratio = 0.0
                    if prev_gray is not None:
                        mad = _compute_mad(prev_gray, gray)
                        ratio = _changed_pixel_ratio(prev_gray, gray)
                        should_ocr = mad > OCR_DIFF_THRESHOLD or ratio >= OCR_RATIO_THRESHOLD

                    if should_ocr:
                        prev_gray = gray
                        rec["ocr_runs"] = int(rec.get("ocr_runs", 0)) + 1
                        found, ocr_text = await asyncio.to_thread(_ocr_contains_text, img_bgr, target_text)
                        triggered = (mode == "appear" and found) or (mode == "disappear" and not found)
                        if triggered:
                            rec["status"] = "triggered"
                            rec["triggered_ts"] = time.time()
                            rec["matched_text"] = ocr_text[:200]
                            self._save_state()
                            verb = "appeared" if mode == "appear" else "disappeared"
                            label = target_text or "text"
                            event = {
                                "watcher_id": watcher_id,
                                "mode": mode,
                                "target_text": target_text,
                                "matched_text": ocr_text[:200],
                                "mad": round(mad, 3),
                                "summary": f"Watched text '{label}' {verb}",
                                "ocr_runs": rec["ocr_runs"],
                                "frames_checked": rec["frames_checked"],
                            }
                            await self._emit_trigger(rec, event, on_trigger)
                            return

                await asyncio.sleep(poll_sec)

            if rec.get("status") == "active":
                rec["status"] = "timed_out"
                rec["finished_ts"] = time.time()
                self._save_state()
        except asyncio.CancelledError:
            if rec.get("status") == "active":
                rec["status"] = "cancelled"
                rec["finished_ts"] = time.time()
                self._save_state()
            raise
        finally:
            self._tasks.pop(watcher_id, None)

    def start_watcher(
        self,
        target_text: str = "",
        mode: str = "appear",
        roi: Optional[tuple[int, int, int, int]] = None,
        window_title: str = "",
        poll_sec: float = 2.0,
        timeout_sec: float = 600.0,
        settle_sec: float = 5.0,
        on_trigger: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    ) -> dict[str, Any]:
        """Start an async zero-LLM background visual watcher."""
        norm_mode = mode.strip().lower()
        if norm_mode not in ("appear", "disappear", "change", "settle"):
            return {"ok": False, "error": f"Unsupported mode {mode!r}; expected appear|disappear|change|settle"}
        if norm_mode in ("appear", "disappear") and not target_text.strip():
            return {"ok": False, "error": f"mode={norm_mode!r} requires non-empty target_text"}

        resolved_roi = roi
        if resolved_roi is None and window_title:
            resolved_roi = _lookup_window_roi(window_title)

        wid = f"w-{uuid.uuid4().hex[:8]}"
        now = time.time()
        record: dict[str, Any] = {
            "id": wid,
            "mode": norm_mode,
            "target_text": target_text,
            "roi": list(resolved_roi) if resolved_roi is not None else None,
            "window_title": window_title,
            "poll_sec": float(poll_sec),
            "timeout_sec": float(timeout_sec),
            "settle_sec": float(settle_sec),
            "status": "active",
            "started_ts": now,
            "ocr_runs": 0,
            "frames_checked": 0,
        }
        self._watchers[wid] = record
        self._save_state()
        self._maybe_wake_screencast()

        task = asyncio.create_task(self._watch_loop(wid, on_trigger))
        self._tasks[wid] = task
        return {"ok": True, "watcher": dict(record)}

    def list_watchers(self) -> list[dict[str, Any]]:
        """Return all known watchers (active first)."""
        items = [dict(w) for w in self._watchers.values()]
        items.sort(key=lambda w: (0 if w.get("status") == "active" else 1, -float(w.get("started_ts", 0.0))))
        return items

    def cancel_watcher(self, watcher_id: str = "") -> dict[str, Any]:
        """Cancel a specific watcher by ID, or all active watchers if watcher_id is empty."""
        cancelled: list[str] = []
        targets = [watcher_id] if watcher_id else list(self._watchers.keys())
        for wid in targets:
            rec = self._watchers.get(wid)
            if not rec:
                continue
            task = self._tasks.pop(wid, None)
            if task is not None and not task.done():
                task.cancel()
            if rec.get("status") == "active":
                rec["status"] = "cancelled"
                rec["finished_ts"] = time.time()
                cancelled.append(wid)
        if cancelled:
            self._save_state()
        if watcher_id and not cancelled and watcher_id not in self._watchers:
            return {"ok": False, "error": f"Unknown watcher {watcher_id!r}", "cancelled": []}
        return {"ok": True, "cancelled": cancelled, "count": len(cancelled)}

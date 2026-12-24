"""Speed-3 Fast Cloud Eyes & Visual Grounding via Gemini Flash (`GOOGLE_API_KEY`).

Keeps Strata 100% `vision=off` (0 MiB extra VRAM, 0% contention on Strata) while
giving Jarvis true visual understanding and unlabeled icon grounding on demand.

Includes:
- Privacy Shield `should_block_cloud_vision(active_win, url="")` blocking password
  managers, incognito/private browser windows, banking URLs, and user-flagged apps.
- `jarvis_see_screen(question, scope="active"|"screen"|"cursor"|"lasso", roi=None)`
  reading freshest `/dev/shm/jarvis_latest.jpg`, cropping cleanly, resizing <=1280px
  JPEG q82, calling Gemini Flash / Flash-Lite.
- `locate_element(crop_jpg, query)` returning normalized [ymin, xmin, ymax, xmax]
  0-1000 coordinates mapped cleanly back to exact logical monitor coords.
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import cv2
import httpx
import numpy as np

from jarvis_skydive.screencast_ring import capture_fresh_frame

DEFAULT_VISION_MODEL = os.environ.get("JARVIS_VISION_MODEL", "gemini-3.5-flash-lite")
DEFAULT_MAX_EDGE = 1280
DEFAULT_JPEG_QUALITY = 82
CURSOR_PATCH_SIZE = 512
PRIVACY_APPS_FILE = Path.home() / ".local" / "share" / "jarvis" / "privacy_apps.json"

_PASSWORD_MANAGER_HINTS = (
    "bitwarden",
    "1password",
    "keepassxc",
    "keepass",
    "dashlane",
    "lastpass",
    "protonpass",
    "proton pass",
    "enpass",
    "nordpass",
    "secret-tool",
)

_PRIVATE_WINDOW_RE = re.compile(
    r"\b(?:incognito|inprivate|private\s+browsing|private\s+window|tor\s+browser)\b",
    re.IGNORECASE,
)

_SENSITIVE_URL_RE = re.compile(
    r"(?:"
    r"chase\.com|bankofamerica\.com|wellsfargo\.com|citibank\.com|citi\.com|"
    r"capitalone\.com|discover\.com|americanexpress\.com|amex\.com|"
    r"paypal\.com|venmo\.com|stripe\.com/dashboard|fidelity\.com|schwab\.com|"
    r"vanguard\.com|robinhood\.com|coinbase\.com|kraken\.com|binance\.com|"
    r"revolut\.com|wise\.com|monzo\.com|hdfcbank|icicibank|sbi\.co\.in|"
    r"online\s+banking|internet\s+banking|credit\s+card\s+statement|"
    r"accounts\.google\.com/signin|vault\.bitwarden|"
    r"\b(?:bank|banking|checkout|payment\s+method|billing\s+info|seed\s+phrase|recovery\s+key)\b"
    r")",
    re.IGNORECASE,
)


def _load_user_privacy_apps() -> list[str]:
    items: list[str] = []
    env_raw = os.environ.get("JARVIS_CLOUD_VISION_BLOCK_APPS", "").strip()
    if env_raw:
        items.extend(tok.strip().lower() for tok in env_raw.split(",") if tok.strip())
    if PRIVACY_APPS_FILE.is_file():
        try:
            data = json.loads(PRIVACY_APPS_FILE.read_text(encoding="utf-8"))
            if isinstance(data, list):
                items.extend(str(x).strip().lower() for x in data if str(x).strip())
        except Exception:
            pass
    return items


def should_block_cloud_vision(
    active_win: dict[str, Any] | str | None,
    *,
    url: str = "",
    extra_blocked_apps: Optional[Sequence[str]] = None,
) -> tuple[bool, str]:
    """Return (blocked, reason) if the window/URL is sensitive for cloud vision."""
    if isinstance(active_win, str):
        cls = active_win.lower()
        icls = ""
        title = active_win.lower()
        win_url = url.lower()
    elif isinstance(active_win, dict):
        cls = str(active_win.get("class") or "").lower()
        icls = str(active_win.get("initialClass") or "").lower()
        title = str(active_win.get("title") or "").lower()
        win_url = (url or str(active_win.get("url") or "")).lower()
    else:
        cls = icls = title = ""
        win_url = url.lower()

    combined_app = f"{cls} {icls} {title}"
    combined_all = f"{combined_app} {win_url}"

    for hint in _PASSWORD_MANAGER_HINTS:
        if hint in combined_app:
            return True, f"password_manager:{hint}"

    if _PRIVATE_WINDOW_RE.search(title) or _PRIVATE_WINDOW_RE.search(cls):
        return True, "private_window"

    m_sens = _SENSITIVE_URL_RE.search(combined_all)
    if m_sens:
        return True, f"sensitive:{m_sens.group(0).strip()[:32]}"

    blocked = list(_load_user_privacy_apps())
    if extra_blocked_apps:
        blocked.extend(str(x).strip().lower() for x in extra_blocked_apps if str(x).strip())
    for app_hint in blocked:
        if app_hint and app_hint in combined_app:
            return True, f"user_blocked:{app_hint}"

    return False, ""


def _resize_max_edge(img: np.ndarray, max_edge: int = DEFAULT_MAX_EDGE) -> np.ndarray:
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= max_edge or max_edge <= 0:
        return img
    scale = max_edge / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def prepare_crop_jpeg(
    image: Path | str | np.ndarray,
    *,
    scope: str = "active",
    active_win: Optional[dict[str, Any]] = None,
    cursor: Optional[Sequence[int]] = None,
    roi: Optional[Sequence[int]] = None,
    meta: Optional[dict[str, Any]] = None,
    max_edge: int = DEFAULT_MAX_EDGE,
    quality: int = DEFAULT_JPEG_QUALITY,
) -> tuple[bytes, dict[str, Any]]:
    """Crop frame to `active` | `screen` | `cursor` | `lasso`, resize <=1280px, JPEG q82."""
    if isinstance(image, (str, Path)):
        img = cv2.imread(str(image))
        if img is None:
            raise ValueError(f"Could not read image frame: {image}")
    else:
        img = image

    ih, iw = img.shape[:2]
    scale_x = float((meta or {}).get("scale_x", 1.0) or 1.0)
    scale_y = float((meta or {}).get("scale_y", 1.0) or 1.0)
    logical_full_w = float((meta or {}).get("logical_w", iw * scale_x))
    logical_full_h = float((meta or {}).get("logical_h", ih * scale_y))

    x1, y1, x2, y2 = 0, 0, iw, ih
    eff_scope = (scope or "active").strip().lower()

    if eff_scope == "lasso" and roi is not None and len(roi) == 4:
        rx, ry, rw, rh = [float(v) for v in roi]
        if rw > 8 and rh > 8:
            px1 = max(0, min(iw - 1, int(round(rx / scale_x))))
            py1 = max(0, min(ih - 1, int(round(ry / scale_y))))
            px2 = max(px1 + 1, min(iw, int(round((rx + rw) / scale_x))))
            py2 = max(py1 + 1, min(ih, int(round((ry + rh) / scale_y))))
            x1, y1, x2, y2 = px1, py1, px2, py2
    elif eff_scope == "cursor" and cursor is not None and len(cursor) >= 2:
        cx_px = float(cursor[0]) / scale_x
        cy_px = float(cursor[1]) / scale_y
        half_w = (CURSOR_PATCH_SIZE / 2.0) / scale_x
        half_h = (CURSOR_PATCH_SIZE / 2.0) / scale_y
        px1 = int(round(cx_px - half_w))
        py1 = int(round(cy_px - half_h))
        px2 = int(round(cx_px + half_w))
        py2 = int(round(cy_px + half_h))
        # Clamp patch cleanly inside frame while keeping full size where possible
        if px1 < 0:
            px2 = min(iw, px2 - px1)
            px1 = 0
        if py1 < 0:
            py2 = min(ih, py2 - py1)
            py1 = 0
        if px2 > iw:
            px1 = max(0, px1 - (px2 - iw))
            px2 = iw
        if py2 > ih:
            py1 = max(0, py1 - (py2 - ih))
            py2 = ih
        if px2 - px1 >= 16 and py2 - py1 >= 16:
            x1, y1, x2, y2 = px1, py1, px2, py2
    elif eff_scope == "active" and active_win and active_win.get("size"):
        ax, ay = active_win.get("at", [0, 0])
        aw, ah = active_win.get("size", [0, 0])
        if aw > 40 and ah > 40:
            px1 = max(0, min(iw - 1, int(round(float(ax) / scale_x))))
            py1 = max(0, min(ih - 1, int(round(float(ay) / scale_y))))
            px2 = max(px1 + 1, min(iw, int(round((float(ax) + float(aw)) / scale_x))))
            py2 = max(py1 + 1, min(ih, int(round((float(ay) + float(ah)) / scale_y))))
            if px2 - px1 > 20 and py2 - py1 > 20:
                x1, y1, x2, y2 = px1, py1, px2, py2

    cropped = img[y1:y2, x1:x2]
    resized = _resize_max_edge(cropped, max_edge=max_edge)
    ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("Failed to encode crop JPEG")

    crop_info = {
        "scope": eff_scope,
        "logical_x": round(x1 * scale_x, 2),
        "logical_y": round(y1 * scale_y, 2),
        "logical_w": round((x2 - x1) * scale_x, 2),
        "logical_h": round((y2 - y1) * scale_y, 2),
        "full_logical_w": round(logical_full_w, 2),
        "full_logical_h": round(logical_full_h, 2),
        "img_w": int(resized.shape[1]),
        "img_h": int(resized.shape[0]),
    }
    return buf.tobytes(), crop_info


def map_norm_box_to_monitor(
    box_norm: Sequence[float],
    crop_info: Optional[dict[str, Any]] = None,
) -> dict[str, int]:
    """Map Gemini normalized [ymin, xmin, ymax, xmax] (0-1000) back to logical monitor coords."""
    if len(box_norm) != 4:
        raise ValueError(f"Expected 4 box coords [ymin, xmin, ymax, xmax], got {box_norm!r}")
    ymin, xmin, ymax, xmax = [max(0.0, min(1000.0, float(v))) for v in box_norm]
    if ymin > ymax:
        ymin, ymax = ymax, ymin
    if xmin > xmax:
        xmin, xmax = xmax, xmin

    info = crop_info or {"logical_x": 0.0, "logical_y": 0.0, "logical_w": 2560.0, "logical_h": 1440.0}
    ox = float(info.get("logical_x", 0.0))
    oy = float(info.get("logical_y", 0.0))
    cw = max(1.0, float(info.get("logical_w", 2560.0)))
    ch = max(1.0, float(info.get("logical_h", 1440.0)))

    x1 = int(round(ox + (xmin / 1000.0) * cw))
    y1 = int(round(oy + (ymin / 1000.0) * ch))
    x2 = int(round(ox + (xmax / 1000.0) * cw))
    y2 = int(round(oy + (ymax / 1000.0) * ch))
    return {
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
        "cx": int(round((x1 + x2) / 2.0)),
        "cy": int(round((y1 + y2) / 2.0)),
        "w": max(1, x2 - x1),
        "h": max(1, y2 - y1),
    }


def _get_api_key(override: Optional[str] = None) -> str:
    if override:
        return override.strip()
    env_key = (os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY") or "").strip()
    if env_key:
        return env_key
    try:
        from jarvis_brain.escalation_router import load_google_api_key

        return load_google_api_key().strip()
    except Exception:
        return ""


async def _call_gemini_vision(
    jpeg_bytes: bytes,
    prompt: str,
    *,
    model: Optional[str] = None,
    timeout_s: float = 12.0,
    api_key: Optional[str] = None,
    response_mime_type: str = "",
) -> str:
    key = _get_api_key(api_key)
    if not key:
        raise RuntimeError("GOOGLE_API_KEY is not set for cloud vision")

    mdl = model or DEFAULT_VISION_MODEL
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{mdl}:generateContent"
    gen_cfg: dict[str, Any] = {"temperature": 0.1, "maxOutputTokens": 400}
    if response_mime_type:
        gen_cfg["responseMimeType"] = response_mime_type

    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {
                        "inline_data": {
                            "mime_type": "image/jpeg",
                            "data": base64.b64encode(jpeg_bytes).decode("ascii"),
                        }
                    },
                ]
            }
        ],
        "generationConfig": gen_cfg,
    }
    last_exc: Optional[Exception] = None
    data: dict[str, Any] = {}
    async with httpx.AsyncClient(timeout=timeout_s) as client:
        for attempt in range(2):
            try:
                resp = await client.post(url, headers={"x-goog-api-key": key}, json=payload)
                if resp.status_code in (429, 500, 502, 503, 504) and attempt == 0:
                    await asyncio.sleep(0.35)
                    continue
                resp.raise_for_status()
                data = resp.json()
                last_exc = None
                break
            except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as exc:
                last_exc = exc
                if attempt == 0:
                    await asyncio.sleep(0.35)
                    continue
                raise
    if last_exc is not None:
        raise last_exc

    candidates = data.get("candidates") or []
    if not candidates:
        return ""
    parts = (candidates[0].get("content") or {}).get("parts") or []
    texts = [str(p.get("text") or "") for p in parts if isinstance(p, dict) and p.get("text")]
    return "\n".join(texts).strip()


def _parse_locate_json(raw_text: str) -> Optional[dict[str, Any]]:
    text = (raw_text or "").strip()
    if not text:
        return None
    # Strip optional markdown code fences
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    else:
        brace = re.search(r"\{.*\}", text, re.DOTALL)
        if brace:
            text = brace.group(0).strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    box = obj.get("box_2d") or obj.get("box")
    if not isinstance(box, list) or len(box) != 4:
        return None
    try:
        norm = [float(v) for v in box]
    except (TypeError, ValueError):
        return None
    if any(v < -10 or v > 1010 for v in norm):
        return None
    norm = [max(0.0, min(1000.0, v)) for v in norm]
    return {"box_norm": norm, "label": str(obj.get("label") or "").strip()}


def _get_active_win_and_cursor() -> tuple[dict[str, Any], Optional[list[int]]]:
    import subprocess

    active_win: dict[str, Any] = {}
    cursor: Optional[list[int]] = None
    try:
        out = subprocess.check_output(["hyprctl", "activewindow", "-j"], timeout=0.5, text=True)
        parsed = json.loads(out)
        if isinstance(parsed, dict):
            active_win = parsed
    except Exception:
        pass
    try:
        out = subprocess.check_output(["hyprctl", "cursorpos", "-j"], timeout=0.5, text=True)
        parsed = json.loads(out)
        if isinstance(parsed, dict) and "x" in parsed and "y" in parsed:
            cursor = [int(parsed["x"]), int(parsed["y"])]
    except Exception:
        pass
    return active_win, cursor


def _get_visible_workspace_windows(active_win: Optional[dict[str, Any]] = None) -> list[dict[str, Any]]:
    """Return mapped windows on the active workspace, sorted left-to-right, for VLM OS grounding."""
    import subprocess

    try:
        raw = subprocess.check_output(["hyprctl", "clients", "-j"], timeout=0.5, text=True)
        clients = json.loads(raw)
    except Exception:
        return []
    if not isinstance(clients, list):
        return []

    active_addr = str((active_win or {}).get("address") or "").lower()
    target_ws_id = ((active_win or {}).get("workspace") or {}).get("id")
    if target_ws_id is None:
        try:
            ws_raw = subprocess.check_output(["hyprctl", "activeworkspace", "-j"], timeout=0.5, text=True)
            target_ws_id = json.loads(ws_raw).get("id")
        except Exception:
            target_ws_id = None

    windows: list[dict[str, Any]] = []
    for c in clients:
        if not isinstance(c, dict) or not c.get("mapped", True) or c.get("hidden"):
            continue
        ws_id = (c.get("workspace") or {}).get("id")
        if target_ws_id is not None and ws_id != target_ws_id:
            continue
        at = c.get("at") or [0, 0]
        size = c.get("size") or [0, 0]
        windows.append(
            {
                "class": str(c.get("class") or c.get("initialClass") or "").strip(),
                "title": str(c.get("title") or c.get("initialTitle") or "").strip()[:80],
                "at": [int(at[0]), int(at[1])] if len(at) >= 2 else [0, 0],
                "size": [int(size[0]), int(size[1])] if len(size) >= 2 else [0, 0],
                "active": bool(active_addr and str(c.get("address") or "").lower() == active_addr),
            }
        )
    windows.sort(key=lambda w: (w["at"][0], w["at"][1]))
    return windows


def _format_window_grounding_lines(
    scope: str,
    active_win: Optional[dict[str, Any]],
    visible_windows: Sequence[dict[str, Any]],
) -> str:
    """Build deterministic OS window context so cloud vision never misidentifies known desktop apps."""
    lines: list[str] = []
    if active_win and (active_win.get("class") or active_win.get("title")):
        acls = str(active_win.get("class") or active_win.get("initialClass") or "").strip()
        atitle = str(active_win.get("title") or "").strip()[:80]
        asize = active_win.get("size") or []
        size_s = f" ({asize[0]}x{asize[1]})" if len(asize) >= 2 else ""
        lines.append(f'Focused window: app="{acls}" title="{atitle}"{size_s}')
    if visible_windows:
        parts = []
        for idx, w in enumerate(visible_windows[:8], start=1):
            focus_tag = " [FOCUSED]" if w.get("active") else ""
            parts.append(
                f'[{idx}] app="{w["class"]}" title="{w["title"]}" '
                f'at=({w["at"][0]},{w["at"][1]}) size={w["size"][0]}x{w["size"][1]}{focus_tag}'
            )
        lines.append("Workspace windows (left-to-right): " + "; ".join(parts))
    if not lines:
        return ""
    scope_note = (
        "The image is cropped to the FOCUSED window only."
        if (scope or "").strip().lower() == "active"
        else "The image shows the full screen or requested region."
    )
    return (
        "OS window ground truth (trust these exact app names over visual guesses; "
        "do NOT call an IDE/desktop app a 'web browser' if the window class says otherwise):\n"
        + "\n".join(lines)
        + f"\n{scope_note}\n"
    )


async def jarvis_see_screen(
    question: str = "What is currently on this screen? Answer concisely in 1-2 short spoken sentences.",
    scope: str = "active",
    roi: Optional[Sequence[int]] = None,
    *,
    active_win: Optional[dict[str, Any]] = None,
    visible_windows: Optional[list[dict[str, Any]]] = None,
    cursor: Optional[Sequence[int]] = None,
    url: str = "",
    force: bool = False,
    api_key: Optional[str] = None,
    max_age_ms: float = 400.0,
    _gemini_fn: Optional[Callable[..., Any]] = None,
    _frame_loader: Optional[Callable[[], tuple[Path | np.ndarray, dict[str, Any]]]] = None,
) -> dict[str, Any]:
    """Answer a visual question about the freshest screen crop via Gemini Flash."""
    t0 = time.perf_counter()
    if active_win is None or (scope == "cursor" and cursor is None):
        det_win, det_cur = await asyncio.to_thread(_get_active_win_and_cursor)
        if active_win is None:
            active_win = det_win
        if cursor is None:
            cursor = det_cur
    if visible_windows is None:
        visible_windows = await asyncio.to_thread(_get_visible_workspace_windows, active_win)

    if not force:
        blocked, reason = should_block_cloud_vision(active_win, url=url)
        if blocked:
            return {
                "ok": False,
                "privacy_blocked": True,
                "reason": reason,
                "answer": "Privacy shield's on for that window — want me to look anyway?",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

    try:
        if _frame_loader is not None:
            img_src, meta = _frame_loader()
        else:
            img_src, meta = await asyncio.to_thread(capture_fresh_frame, max_age_ms)
        crop_jpg, crop_info = await asyncio.to_thread(
            prepare_crop_jpeg,
            img_src,
            scope=scope,
            active_win=active_win,
            cursor=cursor,
            roi=roi,
            meta=meta,
        )
    except Exception as exc:
        return {
            "ok": False,
            "error": f"capture_failed: {exc}",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    grounding = _format_window_grounding_lines(scope, active_win, visible_windows)
    prompt = (
        f"You are Jarvis's fast visual cortex looking at a cropped desktop screenshot ({scope}). "
        "Reply accurately and concisely in plain English (no markdown). Do NOT invent unreadable numbers.\n"
        f"{grounding}"
        f"Question: {question.strip()}"
    )
    caller = _gemini_fn or _call_gemini_vision
    try:
        answer = await caller(crop_jpg, prompt, api_key=api_key)
    except Exception as exc:
        return {
            "ok": False,
            "error": f"vision_api_failed: {exc}",
            "crop": crop_info,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    active_summary = (
        {
            "class": str(active_win.get("class") or ""),
            "title": str(active_win.get("title") or "")[:80],
        }
        if active_win
        else {}
    )
    return {
        "ok": bool(answer),
        "answer": answer,
        "scope": scope,
        "active_window": active_summary,
        "visible_windows": [
            {"class": w["class"], "title": w["title"], "active": w["active"]}
            for w in visible_windows[:8]
        ],
        "crop": crop_info,
        "jpeg_bytes": len(crop_jpg),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


async def locate_element(
    crop_jpg: bytes,
    query: str,
    *,
    crop_info: Optional[dict[str, Any]] = None,
    active_win: Optional[dict[str, Any]] = None,
    url: str = "",
    force: bool = False,
    api_key: Optional[str] = None,
    _gemini_fn: Optional[Callable[..., Any]] = None,
) -> Optional[dict[str, Any]]:
    """Ground a UI element or icon via Gemini Flash -> [ymin, xmin, ymax, xmax] mapped to monitor coords."""
    if not crop_jpg or not query.strip():
        return None

    if not force and (active_win or url):
        blocked, reason = should_block_cloud_vision(active_win, url=url)
        if blocked:
            return {"ok": False, "privacy_blocked": True, "reason": reason}

    prompt = (
        f'Locate the UI element matching: "{query.strip()}". '
        "Return STRICT JSON only: "
        '{"box_2d": [ymin, xmin, ymax, xmax], "label": "short name"} '
        "where coordinates are integers normalized 0 to 1000 relative to this image. "
        'If the element is not clearly visible, return {"box_2d": null, "label": ""}.'
    )
    caller = _gemini_fn or _call_gemini_vision
    try:
        raw = await caller(
            crop_jpg,
            prompt,
            api_key=api_key,
            response_mime_type="application/json",
        )
    except Exception:
        return None

    parsed = _parse_locate_json(raw)
    if not parsed:
        return None

    box_norm = parsed["box_norm"]
    out: dict[str, Any] = {
        "ok": True,
        "method": "cloud_ground",
        "box_norm": [int(round(v)) for v in box_norm],
        "label": parsed["label"] or query.strip(),
    }
    if crop_info is not None:
        out.update(map_norm_box_to_monitor(box_norm, crop_info))
    return out

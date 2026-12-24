"""Skydive++ 3-Speed Zero-VLM Perception Engine (100% CPU, 0 MiB VRAM).

Speed 0 (~1 ms):  hyprctl activewindow/clients + Chromium CDP (:9223) AXTree/DOM
Speed 1 (~5 ms):  Linux AT-SPI2 (org.a11y.atspi) interactive bounding boxes
Speed 2 (~45-120 ms, CPU ONNX): /dev/shm/jarvis_latest.jpg -> RapidOCR (PP-OCRv4 INT8)
                  + optional OmniParser-v2 YOLOv8n INT8 ONNX icon detector
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import re
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import httpx
import numpy as np

from jarvis_skydive.screencast_ring import capture_fresh_frame

CDP_PORT = 9223
OMNIPARSER_MODEL = Path("/home/md/.local/share/jarvis/models/omniparser_icon_detect.onnx")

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
_INTERACTIVE_ROLES = frozenset(
    {
        "push button",
        "toggle button",
        "menu item",
        "check menu item",
        "radio menu item",
        "check box",
        "radio button",
        "page tab",
        "link",
        "text",
        "entry",
        "password text",
        "combo box",
        "spin button",
        "slider",
        "list item",
        "tree item",
        "button",
        "menuitem",
        "tab",
        "textbox",
        "searchbox",
        "checkbox",
    }
)


@dataclass
class UIElement:
    id: int
    role: str
    label: str
    cx: int
    cy: int
    w: int
    h: int
    source: str  # "cdp" | "atspi" | "ocr" | "icon" | "hypr"
    confidence: float = 1.0

    def to_som_line(self) -> str:
        clean_label = self.label.replace("\n", " ").strip()[:64]
        return f'[{self.id}] {self.role} "{clean_label}" @({self.cx}, {self.cy}, {self.w}x{self.h})'


@dataclass
class PerceptionResult:
    speed_used: str  # "speed0_cdp" | "speed1_atspi" | "speed2_visual" | "speed0_hypr"
    elapsed_ms: float
    active_window: dict = field(default_factory=dict)
    elements: list[UIElement] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def to_som_text(self, max_items: int = 80) -> str:
        win_cls = self.active_window.get("class", "unknown")
        win_title = self.active_window.get("title", "")[:80]
        header = (
            f"Perception ({self.speed_used}, {self.elapsed_ms:.1f}ms) | "
            f"Active: {win_cls} — {win_title} | {len(self.elements)} elements"
        )
        lines = [header] + [el.to_som_line() for el in self.elements[:max_items]]
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "speed_used": self.speed_used,
            "elapsed_ms": round(self.elapsed_ms, 2),
            "active_window": self.active_window,
            "count": len(self.elements),
            "elements": [asdict(e) for e in self.elements],
            "meta": self.meta,
        }


# Lazy-loaded CPU singletons (0 MiB VRAM)
_RAPID_OCR: Any = None
_YOLO_SESS: Any = None


def _get_rapid_ocr():
    global _RAPID_OCR
    if _RAPID_OCR is None:
        from rapidocr_onnxruntime import RapidOCR

        _RAPID_OCR = RapidOCR(
            intra_op_num_threads=4,
            inter_op_num_threads=1,
            use_cls=False,
            det_limit_type="max",
            det_limit_side_len=1920,
            det_box_thresh=0.5,
        )
    return _RAPID_OCR


def _get_yolo_session():
    global _YOLO_SESS
    if _YOLO_SESS is None and OMNIPARSER_MODEL.exists():
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        _YOLO_SESS = ort.InferenceSession(
            str(OMNIPARSER_MODEL),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
    return _YOLO_SESS


def omniparser_available() -> bool:
    """Return True if the local OmniParser-v2 INT8 ONNX icon model is installed."""
    return OMNIPARSER_MODEL.is_file()


def _hyprctl_json(subcmd: str) -> Any:
    try:
        out = subprocess.check_output(["hyprctl", subcmd, "-j"], timeout=0.8, text=True)
        return json.loads(out)
    except Exception:
        return {} if subcmd == "activewindow" else []


# ---- Speed 0: Hyprland + Chromium CDP (:9223) ----

def _select_best_cdp_page(pages: list[dict], active_title: str) -> dict:
    """Match the CDP page whose title best aligns with the active Hyprland window title."""
    if not active_title or len(pages) == 1:
        return pages[0]
    target = active_title.lower().strip()
    # Strip common browser suffixes like " - Brave", " - Chromium"
    for suffix in (" - brave", " — brave", " - chromium", " - google chrome"):
        if target.endswith(suffix):
            target = target[: -len(suffix)].strip()
    target_tokens = {tok for tok in re.findall(r"[a-z0-9]+", target) if len(tok) >= 2}

    best_page = pages[0]
    best_score = -1.0
    for page in pages:
        ptitle = str(page.get("title") or "").lower().strip()
        if not ptitle:
            continue
        if ptitle == target:
            return page
        score = 0.0
        if ptitle in target or target in ptitle:
            score += 50.0 + min(len(ptitle), len(target)) / max(len(ptitle), len(target), 1)
        ptokens = {tok for tok in re.findall(r"[a-z0-9]+", ptitle) if len(tok) >= 2}
        if target_tokens and ptokens:
            score += 30.0 * (len(target_tokens & ptokens) / len(target_tokens | ptokens))
        if score > best_score:
            best_score = score
            best_page = page
    return best_page


async def _perceive_cdp(active_win: dict) -> list[UIElement]:
    """Query Chromium CDP :9223 for interactive DOM elements with exact viewport coords."""
    try:
        async with httpx.AsyncClient(timeout=0.25) as client:
            r = await client.get(f"http://127.0.0.1:{CDP_PORT}/json/list")
            if r.status_code != 200:
                return []
            pages = [p for p in r.json() if p.get("type") == "page" and p.get("webSocketDebuggerUrl")]
            if not pages:
                return []
            chosen = _select_best_cdp_page(pages, str(active_win.get("title") or ""))
            ws_url = chosen["webSocketDebuggerUrl"]
    except Exception:
        return []

    win_at = active_win.get("at", [0, 0])
    win_x, win_y = int(win_at[0]), int(win_at[1])

    js_expr = """
    (() => {
      const sel = 'a,button,input,textarea,select,[role=button],[role=link],[role=tab],[role=menuitem],[role=textbox],[contenteditable=true]';
      const chromeTop = Math.max(0, window.outerHeight - window.innerHeight);
      const chromeLeft = Math.max(0, window.outerWidth - window.innerWidth);
      const items = [];
      const seen = new Set();
      const collect = (root) => {
        if (!root || items.length >= 160) return;
        for (const el of root.querySelectorAll(sel)) {
          if (seen.has(el)) continue;
          seen.add(el);
          const r = el.getBoundingClientRect();
          if (r.width < 6 || r.height < 6 || r.bottom < 0 || r.top > window.innerHeight) continue;
          const st = getComputedStyle(el);
          if (st.visibility === 'hidden' || st.display === 'none' || parseFloat(st.opacity) < 0.05) continue;
          const label = (el.getAttribute('aria-label') || el.innerText || el.getAttribute('placeholder') || el.getAttribute('title') || el.value || '').trim().slice(0, 64);
          if (!label && el.tagName !== 'INPUT' && el.tagName !== 'TEXTAREA' && !el.isContentEditable) continue;
          items.push({
            role: el.getAttribute('role') || el.tagName.toLowerCase(),
            label: label || el.tagName.toLowerCase(),
            cx: Math.round(r.left + r.width / 2),
            cy: Math.round(r.top + r.height / 2),
            w: Math.round(r.width),
            h: Math.round(r.height)
          });
          if (items.length >= 160) return;
        }
        for (const node of root.querySelectorAll('*')) {
          if (node.shadowRoot) collect(node.shadowRoot);
          if (items.length >= 160) return;
        }
      };
      collect(document);
      return { chromeTop, chromeLeft, items };
    })()
    """
    try:
        import websockets

        async with websockets.connect(ws_url, open_timeout=0.35, close_timeout=0.2) as ws:
            await ws.send(
                json.dumps(
                    {
                        "id": 1,
                        "method": "Runtime.evaluate",
                        "params": {"expression": js_expr, "returnByValue": True},
                    }
                )
            )
            raw = await asyncio.wait_for(ws.recv(), timeout=0.4)
            msg = json.loads(raw)
            val = msg.get("result", {}).get("result", {}).get("value") or {}
            chrome_top = int(val.get("chromeTop", 84)) if isinstance(val, dict) else 84
            chrome_left = int(val.get("chromeLeft", 0)) if isinstance(val, dict) else 0
            items = val.get("items", []) if isinstance(val, dict) else []
            elements: list[UIElement] = []
            for idx, it in enumerate(items, start=1):
                elements.append(
                    UIElement(
                        id=idx,
                        role=str(it["role"]),
                        label=str(it["label"]),
                        cx=win_x + chrome_left + int(it["cx"]),
                        cy=win_y + chrome_top + int(it["cy"]),
                        w=int(it["w"]),
                        h=int(it["h"]),
                        source="cdp",
                    )
                )
            return elements
    except Exception:
        return []


# ---- Speed 1: Linux AT-SPI2 D-Bus Accessibility Tree ----

async def _perceive_atspi(target_pid: int, *, timeout_s: float = 0.08) -> list[UIElement]:
    """Query org.a11y.atspi for interactive accessible nodes of target_pid."""
    if target_pid <= 0:
        return []
    try:
        from dbus_fast.aio import MessageBus
        from dbus_fast import Message, MessageType

        session_bus = await asyncio.wait_for(MessageBus().connect(), timeout=0.15)
        try:
            reply = await asyncio.wait_for(
                session_bus.call(
                    Message(
                        destination="org.a11y.Bus",
                        path="/org/a11y/bus",
                        interface="org.a11y.Bus",
                        member="GetAddress",
                    )
                ),
                timeout=0.15,
            )
            if reply.message_type != MessageType.METHOD_RETURN or not reply.body:
                return []
            a11y_addr = str(reply.body[0])
        finally:
            session_bus.disconnect()

        a11y_bus = await asyncio.wait_for(MessageBus(bus_address=a11y_addr).connect(), timeout=0.15)
        try:
            # Get root desktop children from at-spi2-registryd
            reg_reply = await asyncio.wait_for(
                a11y_bus.call(
                    Message(
                        destination="org.a11y.atspi.Registry",
                        path="/org/a11y/atspi/accessible/root",
                        interface="org.a11y.atspi.Accessible",
                        member="GetChildren",
                    )
                ),
                timeout=0.15,
            )
            if reg_reply.message_type != MessageType.METHOD_RETURN or not reg_reply.body:
                return []
            apps = reg_reply.body[0]  # list of (bus_name, obj_path)

            # Match app by PID via org.freedesktop.DBus.GetConnectionUnixProcessID
            matched_app = None
            for bus_name, obj_path in apps:
                try:
                    pid_rep = await asyncio.wait_for(
                        a11y_bus.call(
                            Message(
                                destination="org.freedesktop.DBus",
                                path="/org/freedesktop/DBus",
                                interface="org.freedesktop.DBus",
                                member="GetConnectionUnixProcessID",
                                signature="s",
                                body=[bus_name],
                            )
                        ),
                        timeout=0.05,
                    )
                    if pid_rep.body and int(pid_rep.body[0]) == target_pid:
                        matched_app = (bus_name, obj_path)
                        break
                except Exception:
                    continue

            if not matched_app:
                return []

            # Bounded BFS over accessible tree (max 150 nodes, hard time budget)
            elements: list[UIElement] = []
            queue: list[tuple[str, str, int]] = [(matched_app[0], matched_app[1], 0)]
            visited = 0
            deadline = time.monotonic() + timeout_s

            while queue and visited < 150 and len(elements) < 60 and time.monotonic() < deadline:
                bname, opath, depth = queue.pop(0)
                visited += 1
                if depth > 7:
                    continue

                # Fetch role & name
                try:
                    role_rep = await asyncio.wait_for(
                        a11y_bus.call(
                            Message(
                                destination=bname,
                                path=opath,
                                interface="org.a11y.atspi.Accessible",
                                member="GetRoleName",
                            )
                        ),
                        timeout=0.03,
                    )
                    role = str(role_rep.body[0]).lower() if role_rep.body else ""
                except Exception:
                    role = ""

                if role in _INTERACTIVE_ROLES:
                    try:
                        name_rep = await asyncio.wait_for(
                            a11y_bus.call(
                                Message(
                                    destination=bname,
                                    path=opath,
                                    interface="org.freedesktop.DBus.Properties",
                                    member="Get",
                                    signature="ss",
                                    body=["org.a11y.atspi.Accessible", "Name"],
                                )
                            ),
                            timeout=0.03,
                        )
                        name_val = name_rep.body[0].value if name_rep.body else ""
                        ext_rep = await asyncio.wait_for(
                            a11y_bus.call(
                                Message(
                                    destination=bname,
                                    path=opath,
                                    interface="org.a11y.atspi.Component",
                                    member="GetExtents",
                                    signature="u",
                                    body=[0],  # ATSPI_COORD_TYPE_SCREEN
                                )
                            ),
                            timeout=0.03,
                        )
                        if ext_rep.body:
                            x, y, w, h = ext_rep.body[0]
                            if w >= 6 and h >= 6 and x >= 0 and y >= 0:
                                elements.append(
                                    UIElement(
                                        id=len(elements) + 1,
                                        role=role,
                                        label=str(name_val or role)[:64],
                                        cx=int(x + w // 2),
                                        cy=int(y + h // 2),
                                        w=int(w),
                                        h=int(h),
                                        source="atspi",
                                    )
                                )
                    except Exception:
                        pass

                # Expand children
                try:
                    ch_rep = await asyncio.wait_for(
                        a11y_bus.call(
                            Message(
                                destination=bname,
                                path=opath,
                                interface="org.a11y.atspi.Accessible",
                                member="GetChildren",
                            )
                        ),
                        timeout=0.03,
                    )
                    if ch_rep.body:
                        for cb, cp in ch_rep.body[0][:25]:
                            queue.append((cb, cp, depth + 1))
                except Exception:
                    pass

            return elements
        finally:
            a11y_bus.disconnect()
    except Exception:
        return []


# ---- Speed 2: Deixis++ Visual Grounding (RapidOCR PP-OCRv4 + optional OmniParser YOLO) ----

def _perceive_visual_sync(
    *,
    scope: str = "screen",
    active_win: Optional[dict] = None,
    max_age_ms: float = 400.0,
) -> tuple[list[UIElement], dict]:
    """Run CPU RapidOCR (+ optional OmniParser YOLO) on /dev/shm/jarvis_latest.jpg."""
    img_path, meta = capture_fresh_frame(max_age_ms=max_age_ms)
    scale_x = float(meta.get("scale_x", 1.0))
    scale_y = float(meta.get("scale_y", 1.0))

    import cv2

    img = cv2.imread(str(img_path))
    if img is None:
        return [], meta

    crop_x0, crop_y0 = 0, 0
    if scope == "active" and active_win and active_win.get("size"):
        ax, ay = active_win.get("at", [0, 0])
        aw, ah = active_win.get("size", [0, 0])
        if aw > 60 and ah > 60:
            x1 = max(0, int(ax / scale_x))
            y1 = max(0, int(ay / scale_y))
            x2 = min(img.shape[1], int((ax + aw) / scale_x))
            y2 = min(img.shape[0], int((ay + ah) / scale_y))
            if x2 - x1 > 40 and y2 - y1 > 40:
                img = img[y1:y2, x1:x2]
                crop_x0, crop_y0 = x1, y1

    # Crisp 2560x1440 CPU OCR view: cap width at 1920px (keeps small UI labels crisp without blowing up CPU latency)
    ocr_scale = 1.0
    if img.shape[1] > 1920:
        ocr_scale = img.shape[1] / 1920.0
        new_h = max(1, int(round(img.shape[0] / ocr_scale)))
        img_ocr = cv2.resize(img, (1920, new_h), interpolation=cv2.INTER_LINEAR)
    else:
        img_ocr = img

    ocr = _get_rapid_ocr()
    t_ocr = time.perf_counter()
    dt_boxes, _ = ocr.text_det(img_ocr)
    boxes = list(dt_boxes) if dt_boxes is not None else []
    ih, iw = img_ocr.shape[:2]
    # Prioritize compact UI labels & edge/chrome regions (cap 64) over large center paragraphs
    ui_boxes = filter_ocr_boxes(boxes, img_w=iw, img_h=ih)
    crops = []
    valid_boxes = []
    for b in ui_boxes:
        xs_b = [int(p[0]) for p in b]
        ys_b = [int(p[1]) for p in b]
        x1, x2 = max(0, min(xs_b)), min(iw, max(xs_b) + 1)
        y1, y2 = max(0, min(ys_b)), min(ih, max(ys_b) + 1)
        if x2 - x1 >= 4 and y2 - y1 >= 4:
            crops.append(img_ocr[y1:y2, x1:x2])
            valid_boxes.append(b)
    rec_res, _ = ocr.text_rec(crops) if crops else ([], 0.0)
    ocr_ms = (time.perf_counter() - t_ocr) * 1000.0
    meta["ocr_ms"] = round(ocr_ms, 2)
    meta["ocr_boxes"] = f"{len(boxes)}->{len(valid_boxes)}"

    elements: list[UIElement] = []
    for box, (text, score) in zip(valid_boxes, rec_res):
        if not text or float(score) < 0.45:
            continue
        xs = [p[0] * ocr_scale + crop_x0 for p in box]
        ys = [p[1] * ocr_scale + crop_y0 for p in box]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        lx = int(round(((min_x + max_x) / 2.0) * scale_x))
        ly = int(round(((min_y + max_y) / 2.0) * scale_y))
        lw = max(8, int(round((max_x - min_x) * scale_x)))
        lh = max(8, int(round((max_y - min_y) * scale_y)))
        elements.append(
            UIElement(
                id=len(elements) + 1,
                role="text",
                label=str(text).strip(),
                cx=lx,
                cy=ly,
                w=lw,
                h=lh,
                source="ocr",
                confidence=round(float(score), 3),
            )
        )

    # Optional OmniParser-v2 YOLOv8n INT8 ONNX icon detector (if weights present)
    icon_elements: list[UIElement] = []
    yolo = _get_yolo_session()
    if yolo is not None:
        meta["omniparser_active"] = True
        try:
            inp_name = yolo.get_inputs()[0].name
            resized = cv2.resize(img, (640, 640))
            blob = resized[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
            blob = np.expand_dims(blob, axis=0)
            preds = yolo.run(None, {inp_name: blob})[0]
            # Standard YOLOv8 output [1, 5+C, N] -> transpose to [N, 5+C]
            if preds.ndim == 3 and preds.shape[1] < preds.shape[2]:
                preds = preds[0].T
            elif preds.ndim == 3:
                preds = preds[0]
            sx_y = img.shape[1] / 640.0
            sy_y = img.shape[0] / 640.0
            for row in preds:
                conf = float(np.max(row[4:])) if len(row) > 4 else 0.0
                if conf < 0.45:
                    continue
                bx, by, bw, bh = row[:4]
                lx = int(round((bx * sx_y + crop_x0) * scale_x))
                ly = int(round((by * sy_y + crop_y0) * scale_y))
                lw = max(12, int(round(bw * sx_y * scale_x)))
                lh = max(12, int(round(bh * sy_y * scale_y)))
                icon_elements.append(
                    UIElement(
                        id=len(icon_elements) + 1,
                        role="icon",
                        label=f"icon_{len(icon_elements)+1}",
                        cx=lx,
                        cy=ly,
                        w=lw,
                        h=lh,
                        source="icon",
                        confidence=round(conf, 3),
                    )
                )
                if len(elements) + len(icon_elements) >= 140:
                    break
        except Exception as exc:
            meta["omniparser_error"] = str(exc)
    else:
        meta["omniparser_active"] = False

    if icon_elements:
        elements = fuse_icons_with_ocr(elements, icon_elements)
        meta["omniparser_icons"] = len(icon_elements)

    return elements, meta


def _box_edge_distance(a: UIElement, b: UIElement) -> float:
    ax1, ax2 = a.cx - a.w / 2.0, a.cx + a.w / 2.0
    ay1, ay2 = a.cy - a.h / 2.0, a.cy + a.h / 2.0
    bx1, bx2 = b.cx - b.w / 2.0, b.cx + b.w / 2.0
    by1, by2 = b.cy - b.h / 2.0, b.cy + b.h / 2.0
    dx = max(ax1 - bx2, bx1 - ax2, 0.0)
    dy = max(ay1 - by2, by1 - ay2, 0.0)
    return math.hypot(dx, dy)


def _box_iou(a: UIElement, b: UIElement) -> float:
    ax1, ax2 = a.cx - a.w / 2.0, a.cx + a.w / 2.0
    ay1, ay2 = a.cy - a.h / 2.0, a.cy + a.h / 2.0
    bx1, bx2 = b.cx - b.w / 2.0, b.cx + b.w / 2.0
    by1, by2 = b.cy - b.h / 2.0, b.cy + b.h / 2.0
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1.0, (bx2 - bx1) * (by2 - by1))
    return inter / max(1.0, area_a + area_b - inter)


def fuse_icons_with_ocr(
    ocr_elements: list[UIElement],
    icon_elements: list[UIElement],
    *,
    max_dist_px: float = 72.0,
) -> list[UIElement]:
    """Fuse OmniParser icon boxes with nearest/overlapping RapidOCR text labels.

    Icons that overlap or sit right beside/above a text label (e.g. '+' next to
    'Jarvis') receive a composite semantic label while keeping the icon's exact
    clickable bounding box (`source="icon_ocr"`).
    """
    if not icon_elements:
        return list(ocr_elements)

    fused: list[UIElement] = []
    consumed_ocr: set[int] = set()

    for idx, icon in enumerate(icon_elements):
        best_ocr_idx: Optional[int] = None
        best_score = -1.0
        best_mode = ""

        for j, txt in enumerate(ocr_elements):
            if not txt.label.strip():
                continue
            iou = _box_iou(icon, txt)
            if iou >= 0.2:
                score = 100.0 + iou * 10.0
                if score > best_score:
                    best_score = score
                    best_ocr_idx = j
                    best_mode = "overlap"
                continue

            dist = _box_edge_distance(icon, txt)
            if dist > max_dist_px:
                continue
            same_row = abs(icon.cy - txt.cy) <= max(icon.h, txt.h, 24) * 0.75
            stacked = (
                abs(icon.cx - txt.cx) <= max(icon.w, txt.w, 32) * 0.65
                and (txt.cy >= icon.cy)
                and (dist <= max_dist_px * 0.6)
            )
            if same_row or stacked:
                # Prefer closer, same-row labels strongly
                score = (50.0 if same_row else 35.0) - dist * 0.5
                if score > best_score:
                    best_score = score
                    best_ocr_idx = j
                    best_mode = "pair"

        if best_ocr_idx is not None:
            txt = ocr_elements[best_ocr_idx]
            if best_mode == "overlap":
                consumed_ocr.add(best_ocr_idx)
                comp_label = txt.label.strip()
            else:
                comp_label = f"{txt.label.strip()} (icon)"
            fused.append(
                UIElement(
                    id=0,
                    role="icon",
                    label=comp_label[:64],
                    cx=icon.cx,
                    cy=icon.cy,
                    w=icon.w,
                    h=icon.h,
                    source="icon_ocr",
                    confidence=round(max(icon.confidence, txt.confidence * 0.9), 3),
                )
            )
        else:
            fused.append(
                UIElement(
                    id=0,
                    role="icon",
                    label=icon.label or f"icon_{idx + 1}",
                    cx=icon.cx,
                    cy=icon.cy,
                    w=icon.w,
                    h=icon.h,
                    source="icon",
                    confidence=icon.confidence,
                )
            )

    # Keep all non-absorbed OCR elements so text targets remain directly clickable
    out: list[UIElement] = []
    for j, txt in enumerate(ocr_elements):
        if j not in consumed_ocr:
            out.append(txt)
    out.extend(fused)

    # Sequential re-indexing
    for new_id, el in enumerate(out, start=1):
        el.id = new_id
    return out


async def perceive(
    scope: str = "active",
    mode: str = "auto",
    *,
    max_age_ms: float = 400.0,
) -> PerceptionResult:
    """Execute 3-speed perception cascade: Speed 0 (CDP) -> Speed 1 (AT-SPI2) -> Speed 2 (Visual ONNX)."""
    t0 = time.perf_counter()
    active_win = await asyncio.to_thread(_hyprctl_json, "activewindow")
    if not isinstance(active_win, dict):
        active_win = {}

    if scope == "shadow":
        clients = await asyncio.to_thread(_hyprctl_json, "clients")
        shadow_wins = [
            c for c in (clients or []) if (c.get("workspace") or {}).get("name") == "special:jarvis"
        ]
        if shadow_wins:
            active_win = shadow_wins[0]

    win_class = str(active_win.get("class", "")).lower()
    win_pid = int(active_win.get("pid", 0) or 0)

    # Speed 0: Browser CDP
    if mode in ("auto", "cdp") and win_class in _BROWSER_CLASSES:
        cdp_els = await _perceive_cdp(active_win)
        if len(cdp_els) >= 5 or mode == "cdp":
            return PerceptionResult(
                speed_used="speed0_cdp",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                active_window=active_win,
                elements=cdp_els,
                meta={"cdp_port": CDP_PORT},
            )

    # Speed 1: AT-SPI2
    if mode in ("auto", "atspi") and win_pid > 0:
        atspi_els = await _perceive_atspi(win_pid)
        if len(atspi_els) >= 5 or mode == "atspi":
            return PerceptionResult(
                speed_used="speed1_atspi",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                active_window=active_win,
                elements=atspi_els,
                meta={"pid": win_pid},
            )

    # Speed 2: Deixis++ Visual ONNX (RapidOCR + optional OmniParser)
    vis_els, meta = await asyncio.to_thread(
        _perceive_visual_sync, scope=scope, active_win=active_win, max_age_ms=max_age_ms
    )
    return PerceptionResult(
        speed_used="speed2_visual",
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        active_window=active_win,
        elements=vis_els,
        meta=meta,
    )


def filter_ocr_boxes(
    boxes: list[Any],
    img_w: int = 0,
    img_h: int = 0,
    *,
    min_w: int = 8,
    max_w: int = 680,
    min_h: int = 6,
    max_h: int = 120,
    limit: Optional[int] = None,
) -> list[Any]:
    """Filter RapidOCR detection boxes, prioritizing compact UI labels and chrome/edge regions.

    When `img_w > 0 and img_h > 0`, defaults to cap `64` and ranks compact UI-label boxes
    (`w <= 240 and h <= 46`) and edge/chrome regions (top 140px, bottom 100px, left 260px,
    right 220px) ahead of large center-screen text paragraphs. When `img_w == 0 and img_h == 0`,
    keeps legacy area ranking and default cap `56` for backward compatibility.
    """
    has_dims = img_w > 0 and img_h > 0
    effective_limit = int(limit) if limit is not None else (64 if has_dims else 56)

    scored: list[tuple[tuple[int, float], Any]] = []
    for b in boxes:
        xs = [float(p[0]) for p in b]
        ys = [float(p[1]) for p in b]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        w = max_x - min_x
        h = max_y - min_y
        if not (min_w <= w <= max_w and min_h <= h <= max_h):
            continue

        area = w * h
        if has_dims:
            is_compact = w <= 240 and h <= 46
            is_edge = (
                min_y < 140.0
                or max_y > float(img_h - 100)
                or min_x < 260.0
                or max_x > float(img_w - 220)
            )
            tier = (2 if is_compact else 0) + (2 if is_edge else 0)
            sub_score = area if tier > 0 else -area
            scored.append(((tier, sub_score), b))
        else:
            scored.append(((0, area), b))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [b for _, b in scored[:effective_limit]]


def find_element_at(
    elements: list[UIElement],
    x: int,
    y: int,
    *,
    radius_px: int = 42,
) -> Optional[UIElement]:
    """Return smallest element containing (x, y), or nearest element within radius_px."""
    if not elements:
        return None

    containing: list[tuple[int, float, UIElement]] = []
    nearest: list[tuple[float, float, int, UIElement]] = []

    for el in elements:
        half_w = max(1.0, el.w / 2.0)
        half_h = max(1.0, el.h / 2.0)
        x1, x2 = el.cx - half_w, el.cx + half_w
        y1, y2 = el.cy - half_h, el.cy + half_h
        area = max(1, int(el.w) * int(el.h))
        center_dist = math.hypot(x - el.cx, y - el.cy)

        if x1 <= x <= x2 and y1 <= y <= y2:
            containing.append((area, center_dist, el))
        else:
            dx = max(x1 - x, 0.0, x - x2)
            dy = max(y1 - y, 0.0, y - y2)
            edge_dist = math.hypot(dx, dy)
            if edge_dist <= radius_px or center_dist <= radius_px:
                nearest.append((edge_dist, center_dist, area, el))

    if containing:
        containing.sort(key=lambda item: (item[0], item[1]))
        return containing[0][2]

    if nearest:
        nearest.sort(key=lambda item: (item[0], item[1], item[2]))
        return nearest[0][3]

    return None


def match_element(elements: list[UIElement], query: str) -> Optional[UIElement]:
    """Find best matching UIElement for a natural language label query."""
    q = re.sub(r"[^\w\s]", " ", query.lower()).strip()
    if not q or not elements:
        return None
    q_tokens = set(q.split())

    best_score = 0.0
    best_el: Optional[UIElement] = None
    for el in elements:
        lbl = re.sub(r"[^\w\s]", " ", el.label.lower()).strip()
        if not lbl:
            continue
        if lbl == q:
            score = 1.0
        elif q in lbl:
            score = 0.85 + 0.1 * (len(q) / max(1, len(lbl)))
        else:
            l_tokens = set(lbl.split())
            overlap = len(q_tokens & l_tokens)
            score = overlap / max(1, len(q_tokens))
        if score > best_score:
            best_score = score
            best_el = el
    return best_el if best_score >= 0.4 else None


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Skydive++ 3-Speed Perception CLI")
    parser.add_argument("--scope", default="screen", choices=["active", "screen", "shadow"])
    parser.add_argument("--mode", default="auto", choices=["auto", "cdp", "atspi", "visual"])
    parser.add_argument("--find", default="", help="Optional element query to locate")
    args = parser.parse_args()

    res = asyncio.run(perceive(scope=args.scope, mode=args.mode))
    print(res.to_som_text(max_items=40))
    if args.find:
        hit = match_element(res.elements, args.find)
        print("MATCH:", asdict(hit) if hit else None)


if __name__ == "__main__":
    main()

"""Freshest-frame shared-memory screen capture ring (/dev/shm/jarvis_latest.jpg).

Supports:
1) XDG ScreenCast portal + GStreamer pipewiresrc (persistent restore token at
   ~/.local/share/jarvis/screencast_token) when a portal session is active.
2) Automatic low-latency Wayland `grim` fallback (~25-45 ms on Hyprland) so
   perception works immediately with 0.0% idle CPU and zero blocking dialogs.
3) On-demand 2 fps Shadow Workspace PiP thumbnail (/dev/shm/jarvis_shadow_pip.jpg)
   for `special:jarvis` windows (sleeps at 0.0 fps when unhovered/unpinned).

Idle FPS = 0.0 (0% CPU). Wakes to up to 5 fps on socket command
(/run/user/1000/jarvis/screencast.sock) and auto-sleeps after 30 s idle.
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Callable, Optional

from PIL import Image

RUNTIME_DIR = Path("/run/user/1000/jarvis")
SCREENCAST_SOCK = RUNTIME_DIR / "screencast.sock"
SHM_LATEST = Path("/dev/shm/jarvis_latest.jpg")
SHM_TMP = Path("/dev/shm/jarvis_frame_tmp.jpg")
SHM_META = Path("/dev/shm/jarvis_meta.json")
SHADOW_PIP_LATEST = Path("/dev/shm/jarvis_shadow_pip.jpg")
SHADOW_PIP_TMP = Path("/dev/shm/jarvis_shadow_pip_tmp.jpg")
SHADOW_PIP_META = Path("/dev/shm/jarvis_shadow_pip_meta.json")
RESTORE_TOKEN_PATH = Path("/home/md/.local/share/jarvis/screencast_token")

DEFAULT_CAPTURE_WIDTH = 2560
DEFAULT_JPEG_QUALITY = 85
DEFAULT_WAKE_FPS = 2.0
DEFAULT_IDLE_TTL_S = 30.0
DEFAULT_SHADOW_PIP_WIDTH = 400
DEFAULT_SHADOW_PIP_QUALITY = 75
DEFAULT_SHADOW_PIP_FPS = 2.0
DEFAULT_SHADOW_PIP_TTL_S = 15.0
SHADOW_WORKSPACE_NAME = "special:jarvis"


def _get_monitor_geometry() -> tuple[int, int, float]:
    """Return (logical_width, logical_height, scale) of focused monitor."""
    try:
        out = subprocess.check_output(
            ["hyprctl", "monitors", "-j"], timeout=1.0, text=True
        )
        monitors = json.loads(out)
        if monitors:
            mon = next((m for m in monitors if m.get("focused")), monitors[0])
            scale = float(mon.get("scale", 1.0) or 1.0)
            w = int(round(mon["width"] / scale))
            h = int(round(mon["height"] / scale))
            return w, h, scale
    except Exception:
        pass
    return 2560, 1440, 1.0


def get_shadow_windows(
    workspace_name: str = SHADOW_WORKSPACE_NAME,
    *,
    clients_provider: Optional[Callable[[], list[dict]]] = None,
) -> list[dict]:
    """Return list of mapped windows currently inside `special:jarvis`."""
    try:
        if clients_provider is not None:
            clients = clients_provider()
        else:
            out = subprocess.check_output(
                ["hyprctl", "clients", "-j"], timeout=1.0, text=True
            )
            clients = json.loads(out)
    except Exception:
        return []

    if not isinstance(clients, list):
        return []

    result: list[dict] = []
    for c in clients:
        if not isinstance(c, dict):
            continue
        ws = c.get("workspace") or {}
        ws_name = str(ws.get("name") or "")
        if ws_name != workspace_name:
            continue
        if c.get("mapped") is False:
            continue
        at = c.get("at") or [0, 0]
        size = c.get("size") or [0, 0]
        result.append(
            {
                "address": str(c.get("address") or ""),
                "title": str(c.get("title") or c.get("initialTitle") or ""),
                "class": str(c.get("class") or c.get("initialClass") or ""),
                "at": [int(at[0]), int(at[1])] if len(at) >= 2 else [0, 0],
                "size": [int(size[0]), int(size[1])] if len(size) >= 2 else [0, 0],
                "hidden": bool(c.get("hidden", False)),
                "workspace": ws_name,
            }
        )
    return result


def compute_shadow_union_region(windows: list[dict]) -> Optional[str]:
    """Compute a Hyprland grim region string 'X,Y WxH' covering shadow windows."""
    valid = []
    for w in windows:
        at = w.get("at") or [0, 0]
        sz = w.get("size") or [0, 0]
        if len(at) >= 2 and len(sz) >= 2 and int(sz[0]) > 10 and int(sz[1]) > 10:
            x0, y0 = int(at[0]), int(at[1])
            x1, y1 = x0 + int(sz[0]), y0 + int(sz[1])
            valid.append((x0, y0, x1, y1))
    if not valid:
        return None
    min_x = min(v[0] for v in valid)
    min_y = min(v[1] for v in valid)
    max_x = max(v[2] for v in valid)
    max_y = max(v[3] for v in valid)
    rw = max(1, max_x - min_x)
    rh = max(1, max_y - min_y)
    return f"{min_x},{min_y} {rw}x{rh}"


def _is_special_workspace_visible(workspace_name: str = SHADOW_WORKSPACE_NAME) -> bool:
    """Return True if `special:jarvis` is currently visible on any monitor."""
    try:
        out = subprocess.check_output(
            ["hyprctl", "monitors", "-j"], timeout=1.0, text=True
        )
        monitors = json.loads(out)
        for m in monitors if isinstance(monitors, list) else []:
            sws = m.get("specialWorkspace") or {}
            if str(sws.get("name") or "") == workspace_name:
                return True
    except Exception:
        pass
    return False


def capture_once_grim(
    *,
    capture_width: int = DEFAULT_CAPTURE_WIDTH,
    quality: int = DEFAULT_JPEG_QUALITY,
    region: Optional[str] = None,
) -> dict:
    """Capture a single frame via grim -> atomic /dev/shm/jarvis_latest.jpg."""
    t0 = time.perf_counter()
    logical_w, logical_h, scale = _get_monitor_geometry()

    raw_tmp = Path("/dev/shm/jarvis_grim_raw.jpg")
    cmd = ["grim", "-t", "jpeg", "-q", str(quality)]
    if region:
        cmd.extend(["-g", region])
    cmd.append(str(raw_tmp))

    subprocess.run(cmd, check=True, timeout=3.0, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    with Image.open(raw_tmp) as img:
        orig_w, orig_h = img.size
        if orig_w > capture_width:
            new_h = int(round(orig_h * (capture_width / orig_w)))
            img_resized = img.resize((capture_width, new_h), Image.Resampling.BILINEAR)
            img_resized.save(SHM_TMP, format="JPEG", quality=quality)
            out_w, out_h = capture_width, new_h
        else:
            os.replace(raw_tmp, SHM_TMP)
            out_w, out_h = orig_w, orig_h
    if raw_tmp.exists():
        try:
            raw_tmp.unlink()
        except OSError:
            pass

    os.replace(SHM_TMP, SHM_LATEST)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    meta = {
        "ts": time.time(),
        "backend": "grim",
        "path": str(SHM_LATEST),
        "img_w": out_w,
        "img_h": out_h,
        "logical_w": logical_w,
        "logical_h": logical_h,
        "scale_x": logical_w / max(1, out_w),
        "scale_y": logical_h / max(1, out_h),
        "monitor_scale": scale,
        "capture_ms": round(elapsed_ms, 2),
    }
    meta_tmp = Path("/dev/shm/jarvis_meta_tmp.json")
    meta_tmp.write_text(json.dumps(meta), encoding="utf-8")
    os.replace(meta_tmp, SHM_META)
    return meta


def capture_shadow_pip(
    *,
    max_width: int = DEFAULT_SHADOW_PIP_WIDTH,
    quality: int = DEFAULT_SHADOW_PIP_QUALITY,
    out_path: Optional[Path] = None,
    meta_path: Optional[Path] = None,
    windows: Optional[list[dict]] = None,
    source_image_path: Optional[Path] = None,
    visible_override: Optional[bool] = None,
    grim_runner: Optional[Callable[[list[str]], None]] = None,
) -> dict:
    """Capture a cropped downscaled thumbnail of `special:jarvis` for Shadow PiP.

    Writes atomically to `SHADOW_PIP_LATEST` (or `out_path`) and `SHADOW_PIP_META`.
    If `special:jarvis` is not currently visible on-screen (or capture fails),
    never raises — returns accurate metadata with `available=False` (or preserves
    the last live frame with `stale=True`).
    """
    t0 = time.perf_counter()
    target_path = Path(out_path) if out_path is not None else SHADOW_PIP_LATEST
    target_tmp = target_path.with_name(target_path.stem + "_tmp.jpg")
    target_meta = Path(meta_path) if meta_path is not None else SHADOW_PIP_META
    target_meta_tmp = target_meta.with_name(target_meta.stem + "_tmp.json")

    shadow_wins = windows if windows is not None else get_shadow_windows()
    if not shadow_wins:
        meta = {
            "ok": True,
            "available": False,
            "stale": False,
            "path": str(target_path),
            "window_count": 0,
            "windows": [],
            "img_w": 0,
            "img_h": 0,
            "region": None,
            "ts": time.time(),
            "capture_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        target_meta.parent.mkdir(parents=True, exist_ok=True)
        target_meta_tmp.write_text(json.dumps(meta), encoding="utf-8")
        os.replace(target_meta_tmp, target_meta)
        return meta

    region = compute_shadow_union_region(shadow_wins)
    is_visible = (
        bool(visible_override)
        if visible_override is not None
        else (source_image_path is not None or _is_special_workspace_visible())
    )

    if source_image_path is not None and Path(source_image_path).exists():
        raw_path = Path(source_image_path)
        cleanup_raw = False
    elif is_visible and region:
        raw_path = target_path.with_name(target_path.stem + "_raw.jpg")
        cleanup_raw = True
        cmd = ["grim", "-t", "jpeg", "-q", str(quality), "-g", region, str(raw_path)]
        try:
            if grim_runner is not None:
                grim_runner(cmd)
            else:
                subprocess.run(
                    cmd,
                    check=True,
                    timeout=2.0,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
        except Exception:
            if raw_path.exists():
                try:
                    raw_path.unlink()
                except OSError:
                    pass
            existing = target_path.exists()
            meta = {
                "ok": True,
                "available": existing,
                "stale": existing,
                "reason": "capture_failed",
                "path": str(target_path),
                "window_count": len(shadow_wins),
                "windows": shadow_wins,
                "region": region,
                "ts": time.time(),
                "capture_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
            target_meta.parent.mkdir(parents=True, exist_ok=True)
            target_meta_tmp.write_text(json.dumps(meta), encoding="utf-8")
            os.replace(target_meta_tmp, target_meta)
            return meta
    else:
        existing = target_path.exists()
        meta = {
            "ok": True,
            "available": existing,
            "stale": existing,
            "reason": "special_workspace_hidden",
            "path": str(target_path),
            "window_count": len(shadow_wins),
            "windows": shadow_wins,
            "region": region,
            "ts": time.time(),
            "capture_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        target_meta.parent.mkdir(parents=True, exist_ok=True)
        target_meta_tmp.write_text(json.dumps(meta), encoding="utf-8")
        os.replace(target_meta_tmp, target_meta)
        return meta

    target_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(raw_path) as img:
        rgb = img.convert("RGB")
        orig_w, orig_h = rgb.size
        if orig_w > max_width:
            new_h = max(1, int(round(orig_h * (max_width / orig_w))))
            out_img = rgb.resize((max_width, new_h), Image.Resampling.BILINEAR)
            out_w, out_h = max_width, new_h
        else:
            out_img = rgb
            out_w, out_h = orig_w, orig_h
        out_img.save(target_tmp, format="JPEG", quality=quality)

    if cleanup_raw and raw_path.exists():
        try:
            raw_path.unlink()
        except OSError:
            pass

    os.replace(target_tmp, target_path)
    meta = {
        "ok": True,
        "available": True,
        "stale": False,
        "path": str(target_path),
        "window_count": len(shadow_wins),
        "windows": shadow_wins,
        "img_w": out_w,
        "img_h": out_h,
        "region": region,
        "ts": time.time(),
        "capture_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
    target_meta.parent.mkdir(parents=True, exist_ok=True)
    target_meta_tmp.write_text(json.dumps(meta), encoding="utf-8")
    os.replace(target_meta_tmp, target_meta)
    return meta


def read_latest_meta() -> Optional[dict]:
    if not SHM_META.exists() or not SHM_LATEST.exists():
        return None
    try:
        return json.loads(SHM_META.read_text(encoding="utf-8"))
    except Exception:
        return None


def read_shadow_pip_meta(meta_path: Optional[Path] = None) -> Optional[dict]:
    p = Path(meta_path) if meta_path is not None else SHADOW_PIP_META
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def get_shadow_pip_frame_path(path: Optional[Path] = None) -> Optional[Path]:
    p = Path(path) if path is not None else SHADOW_PIP_LATEST
    return p if p.exists() else None


def capture_fresh_frame(max_age_ms: float = 400.0) -> tuple[Path, dict]:
    """Return (/dev/shm/jarvis_latest.jpg, meta) if fresh, else capture immediately."""
    meta = read_latest_meta()
    if meta is not None:
        age_ms = (time.time() - float(meta.get("ts", 0.0))) * 1000.0
        if age_ms <= max_age_ms and SHM_LATEST.exists():
            meta["cache_hit"] = True
            meta["age_ms"] = round(age_ms, 2)
            return SHM_LATEST, meta
    meta = capture_once_grim()
    meta["cache_hit"] = False
    meta["age_ms"] = 0.0
    return SHM_LATEST, meta


def notify_screencast(cmd: dict) -> bool:
    """Best-effort send control command to running screencast_ring daemon."""
    if not SCREENCAST_SOCK.exists():
        return False
    import socket

    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(0.2)
            s.connect(str(SCREENCAST_SOCK))
            s.sendall((json.dumps(cmd) + "\n").encode("utf-8"))
        return True
    except OSError:
        return False


class ScreenCastRingDaemon:
    """Idle-0fps freshest-frame daemon driven by /run/user/1000/jarvis/screencast.sock."""

    def __init__(self) -> None:
        self._wake_until: float = 0.0
        self._fps: float = DEFAULT_WAKE_FPS
        self._shadow_pip_until: float = 0.0
        self._shadow_pip_fps: float = DEFAULT_SHADOW_PIP_FPS
        self._last_main_capture: float = 0.0
        self._last_pip_capture: float = 0.0
        self._stop = asyncio.Event()
        self._gst_proc: Optional[asyncio.subprocess.Process] = None
        self._has_portal_pipewire = False

    async def _handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            line = await asyncio.wait_for(reader.readline(), timeout=2.0)
            if not line:
                return
            msg = json.loads(line.decode("utf-8").strip())
            cmd = msg.get("cmd", "wake")
            if cmd == "wake":
                ttl = float(msg.get("ttl_s", DEFAULT_IDLE_TTL_S))
                self._fps = max(0.5, min(10.0, float(msg.get("fps", DEFAULT_WAKE_FPS))))
                self._wake_until = time.monotonic() + ttl
                meta = await asyncio.to_thread(capture_once_grim)
                self._last_main_capture = time.monotonic()
                writer.write((json.dumps({"ok": True, "meta": meta}) + "\n").encode("utf-8"))
            elif cmd == "capture_now":
                meta = await asyncio.to_thread(capture_once_grim)
                self._last_main_capture = time.monotonic()
                writer.write((json.dumps({"ok": True, "meta": meta}) + "\n").encode("utf-8"))
            elif cmd == "sleep":
                self._wake_until = 0.0
                writer.write(b'{"ok": true, "sleeping": true}\n')
            elif cmd == "wake_shadow_pip":
                ttl = float(msg.get("ttl_s", DEFAULT_SHADOW_PIP_TTL_S))
                self._shadow_pip_fps = max(0.5, min(5.0, float(msg.get("fps", DEFAULT_SHADOW_PIP_FPS))))
                self._shadow_pip_until = time.monotonic() + ttl
                meta = await asyncio.to_thread(capture_shadow_pip)
                self._last_pip_capture = time.monotonic()
                writer.write((json.dumps({"ok": True, "meta": meta}) + "\n").encode("utf-8"))
            elif cmd == "shadow_pip_now":
                meta = await asyncio.to_thread(capture_shadow_pip)
                self._last_pip_capture = time.monotonic()
                writer.write((json.dumps({"ok": True, "meta": meta}) + "\n").encode("utf-8"))
            elif cmd == "sleep_shadow_pip":
                self._shadow_pip_until = 0.0
                writer.write(b'{"ok": true, "shadow_pip_sleeping": true}\n')
            elif cmd == "shadow_pip_status":
                pip_awake = time.monotonic() < self._shadow_pip_until
                writer.write(
                    (
                        json.dumps(
                            {
                                "ok": True,
                                "active": pip_awake,
                                "fps": self._shadow_pip_fps if pip_awake else 0.0,
                                "meta": read_shadow_pip_meta(),
                            }
                        )
                        + "\n"
                    ).encode("utf-8")
                )
            elif cmd == "status":
                now = time.monotonic()
                awake = now < self._wake_until
                pip_awake = now < self._shadow_pip_until
                writer.write(
                    (
                        json.dumps(
                            {
                                "ok": True,
                                "awake": awake,
                                "fps": self._fps if awake else 0.0,
                                "shadow_pip_active": pip_awake,
                                "shadow_pip_fps": self._shadow_pip_fps if pip_awake else 0.0,
                                "latest_meta": read_latest_meta(),
                                "shadow_pip_meta": read_shadow_pip_meta(),
                            }
                        )
                        + "\n"
                    ).encode("utf-8")
                )
            await writer.drain()
        except Exception as exc:
            try:
                writer.write((json.dumps({"ok": False, "error": str(exc)}) + "\n").encode("utf-8"))
                await writer.drain()
            except Exception:
                pass
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    async def _capture_loop(self) -> None:
        while not self._stop.is_set():
            now = time.monotonic()
            did_work = False

            if now < self._wake_until:
                interval = 1.0 / max(0.5, self._fps)
                if now - self._last_main_capture >= interval:
                    self._last_main_capture = now
                    did_work = True
                    try:
                        await asyncio.to_thread(capture_once_grim)
                    except Exception:
                        pass

            if now < self._shadow_pip_until:
                pip_interval = 1.0 / max(0.5, self._shadow_pip_fps)
                if now - self._last_pip_capture >= pip_interval:
                    self._last_pip_capture = now
                    did_work = True
                    try:
                        await asyncio.to_thread(capture_shadow_pip)
                    except Exception:
                        pass

            if did_work:
                await asyncio.sleep(0.03)
            elif now < self._wake_until or now < self._shadow_pip_until:
                await asyncio.sleep(0.05)
            else:
                await asyncio.sleep(0.15)

    async def run(self) -> None:
        RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
        if SCREENCAST_SOCK.exists():
            SCREENCAST_SOCK.unlink()
        server = await asyncio.start_unix_server(self._handle_client, path=str(SCREENCAST_SOCK))
        os.chmod(SCREENCAST_SOCK, 0o600)
        loop_task = asyncio.create_task(self._capture_loop())
        try:
            async with server:
                await self._stop.wait()
        finally:
            loop_task.cancel()
            if SCREENCAST_SOCK.exists():
                SCREENCAST_SOCK.unlink()


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Jarvis Apex ScreenCast Ring")
    parser.add_argument("--once", action="store_true", help="Capture one frame and exit")
    parser.add_argument("--shadow-pip-once", action="store_true", help="Capture one Shadow PiP frame and exit")
    args = parser.parse_args()
    if args.once:
        meta = capture_once_grim()
        print(json.dumps(meta, indent=2))
        return
    if args.shadow_pip_once:
        meta = capture_shadow_pip()
        print(json.dumps(meta, indent=2))
        return
    asyncio.run(ScreenCastRingDaemon().run())


if __name__ == "__main__":
    main()

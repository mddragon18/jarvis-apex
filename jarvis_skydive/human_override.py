"""Hardware Human Override Daemon (Skydive / Freefall / OpenSkydive parity).

1) Esc x 2 (<380 ms) Hardware Panic Switch via evdev:
   - Immediately clears Quickshell overlays & flashes "HALTED" badge for 800 ms
   - Stops active Hermes /v1/runs/{run_id}/stop
   - Signals livekit_worker audio flush & CUA virtual input release via /run/user/1000/jarvis/panic_flag
2) Physical Mouse Delta Auto-Yield (>40 px):
   - During any foreground CUA action (tracked in /run/user/1000/jarvis/cua_active.json),
     if raw physical mouse REL_X/REL_Y exceeds 40 px, immediately writes cua_yielded.json
     (<5 ms) and converts the pending click into a Guidance Mode glowing ring + label.
3) Hold-to-Talk (`SUPER+ALT+V`) via evdev:
   - Key-down emits `{"ptt": "down", ...}` to `/run/user/1000/jarvis/wake.sock`.
   - Key-up emits `{"ptt": "up", "held_ms": ..., "mode": "tap"|"hold", ...}` to `wake.sock`.
     Tap (<300 ms) = normal hands-free VAD turn; Hold (>=300 ms) = finalize immediately on key-up.
4) Physical Click-Event Hook (for multi-step GuidanceCanvas walkthroughs):
   - In-process callback (`on_click` / `register_click_callback`) + Unix NDJSON broadcast socket
     at `/run/user/1000/jarvis/click_events.sock` emitting:
     `{"type": "click", "x": int, "y": int, "button": "left"|"right"|"middle", "code": int, "ts": float, "ts_ms": float}`.
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import shutil
import socket
import subprocess
import time
from pathlib import Path
from typing import Callable, Optional

import evdev
from evdev import ecodes
import httpx

RUNTIME_DIR = Path("/run/user/1000/jarvis")
HUD_SOCK = RUNTIME_DIR / "hud.sock"
WAKE_SOCK = RUNTIME_DIR / "wake.sock"
CLICK_EVENT_SOCK = RUNTIME_DIR / "click_events.sock"
WALKTHROUGH_ACTIVE_FILE = RUNTIME_DIR / "walkthrough_active.json"
PANIC_FLAG = RUNTIME_DIR / "panic_flag"
ACTIVE_RUN_FILE = RUNTIME_DIR / "active_run.json"
CUA_ACTIVE_FILE = RUNTIME_DIR / "cua_active.json"
CUA_YIELDED_FILE = RUNTIME_DIR / "cua_yielded.json"

HERMES_BASE = "http://127.0.0.1:8642"
HERMES_ENV_PATH = Path("/home/md/.hermes/.env")

ESC_DOUBLE_TAP_MS = 380.0
MOUSE_YIELD_PX = 40.0
PTT_HOLD_THRESHOLD_MS = 300.0

_VIRTUAL_NAME_HINTS = ("ydotool", "uinput", "libei", "virtual", "jarvis", "dotool")
_SUPER_CODES = frozenset({ecodes.KEY_LEFTMETA, ecodes.KEY_RIGHTMETA})
_ALT_CODES = frozenset({ecodes.KEY_LEFTALT, ecodes.KEY_RIGHTALT})
_CLICK_BUTTON_MAP: dict[int, str] = {
    ecodes.BTN_LEFT: "left",
    ecodes.BTN_RIGHT: "right",
    ecodes.BTN_MIDDLE: "middle",
}


def send_hud(payload: dict) -> bool:
    """Non-blocking NDJSON push to Quickshell HUD socket."""
    if not HUD_SOCK.exists():
        return False
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(0.08)
            s.connect(str(HUD_SOCK))
            s.sendall((json.dumps(payload) + "\n").encode("utf-8"))
        return True
    except OSError:
        return False


def send_wake_event(payload: dict, sock_path: Optional[Path] = None) -> bool:
    """Non-blocking JSON-line push to `jarvis-edge` wake.sock (PTT down/up, etc.)."""
    target = sock_path or WAKE_SOCK
    if not target.exists():
        return False
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(0.08)
            s.connect(str(target))
            s.sendall((json.dumps(payload) + "\n").encode("utf-8"))
        return True
    except OSError:
        return False


def query_cursor_pos() -> tuple[int, int]:
    """Fast (<15 ms) Hyprland cursor position lookup with (0, 0) fallback."""
    sig = os.environ.get("HYPRLAND_INSTANCE_SIGNATURE")
    xdg = os.environ.get("XDG_RUNTIME_DIR", "/run/user/1000")
    if sig:
        sock_path = Path(xdg) / "hypr" / sig / ".socket.sock"
        if sock_path.exists():
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                    s.settimeout(0.015)
                    s.connect(str(sock_path))
                    s.sendall(b"j/cursorpos")
                    raw = s.recv(4096)
                data = json.loads(raw.decode("utf-8", errors="replace"))
                return int(data.get("x", 0)), int(data.get("y", 0))
            except Exception:
                pass
    if shutil.which("hyprctl"):
        try:
            out = subprocess.check_output(["hyprctl", "cursorpos", "-j"], timeout=0.03, text=True)
            data = json.loads(out)
            return int(data.get("x", 0)), int(data.get("y", 0))
        except Exception:
            pass
    return 0, 0


class ClickEventBroadcaster:
    """Multi-client NDJSON Unix socket broadcaster at `/run/user/1000/jarvis/click_events.sock`."""

    def __init__(self, sock_path: Path = CLICK_EVENT_SOCK) -> None:
        self.sock_path = sock_path
        self._server: Optional[asyncio.AbstractServer] = None
        self._clients: set[asyncio.StreamWriter] = set()

    async def start(self) -> None:
        self.sock_path.parent.mkdir(parents=True, exist_ok=True)
        if self.sock_path.exists():
            try:
                self.sock_path.unlink()
            except OSError:
                pass
        self._server = await asyncio.start_unix_server(self._handle_client, path=str(self.sock_path))
        os.chmod(self.sock_path, 0o600)

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self._clients.add(writer)
        try:
            while True:
                data = await reader.read(256)
                if not data:
                    break
        except (ConnectionResetError, BrokenPipeError, OSError):
            pass
        finally:
            self._clients.discard(writer)
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    def broadcast(self, event: dict) -> int:
        """Non-blocking broadcast of a click event dict to all connected subscribers."""
        if not self._clients:
            return 0
        line = (json.dumps(event) + "\n").encode("utf-8")
        dead: list[asyncio.StreamWriter] = []
        sent = 0
        for w in list(self._clients):
            try:
                w.write(line)
                sent += 1
            except (ConnectionResetError, BrokenPipeError, OSError, RuntimeError):
                dead.append(w)
        for w in dead:
            self._clients.discard(w)
        return sent

    async def close(self) -> None:
        for w in list(self._clients):
            try:
                w.close()
                await w.wait_closed()
            except Exception:
                pass
        self._clients.clear()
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


def _load_hermes_key() -> str:
    if not HERMES_ENV_PATH.exists():
        return ""
    for line in HERMES_ENV_PATH.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("API_SERVER_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def begin_foreground_cua(
    target_x: int,
    target_y: int,
    label: str = "Target",
    *,
    clear_yielded: bool = True,
) -> None:
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    if clear_yielded and CUA_YIELDED_FILE.exists():
        try:
            CUA_YIELDED_FILE.unlink()
        except OSError:
            pass
    CUA_ACTIVE_FILE.write_text(
        json.dumps(
            {
                "active": True,
                "target_x": target_x,
                "target_y": target_y,
                "label": label,
                "started_ts": time.time(),
            }
        ),
        encoding="utf-8",
    )


def end_foreground_cua() -> None:
    if CUA_ACTIVE_FILE.exists():
        try:
            CUA_ACTIVE_FILE.unlink()
        except OSError:
            pass


def check_cua_yielded() -> Optional[dict]:
    if not CUA_YIELDED_FILE.exists():
        return None
    try:
        return json.loads(CUA_YIELDED_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {"yielded": True}


def discover_physical_input_devices() -> tuple[list[evdev.InputDevice], list[evdev.InputDevice]]:
    """Find physical keyboards (KEY_ESC) and physical mice (REL_X + REL_Y), excluding virtual devices."""
    keyboards: list[evdev.InputDevice] = []
    mice: list[evdev.InputDevice] = []
    for path in evdev.list_devices():
        try:
            dev = evdev.InputDevice(path)
        except OSError:
            continue
        lname = (dev.name or "").lower()
        if any(h in lname for h in _VIRTUAL_NAME_HINTS):
            dev.close()
            continue
        caps = dev.capabilities()
        has_esc = ecodes.EV_KEY in caps and ecodes.KEY_ESC in caps[ecodes.EV_KEY]
        has_rel_xy = (
            ecodes.EV_REL in caps
            and ecodes.REL_X in caps[ecodes.EV_REL]
            and ecodes.REL_Y in caps[ecodes.EV_REL]
        )
        if has_esc:
            keyboards.append(dev)
        elif has_rel_xy:
            mice.append(dev)
        else:
            dev.close()
    return keyboards, mice


class HumanOverrideController:
    """Core state machine for Esc x 2 panic, >40px mouse-flick auto-yield, PTT (SUPER+ALT+V), and click hooks."""

    def __init__(
        self,
        *,
        esc_window_ms: float = ESC_DOUBLE_TAP_MS,
        mouse_yield_px: float = MOUSE_YIELD_PX,
        ptt_hold_threshold_ms: float = PTT_HOLD_THRESHOLD_MS,
        on_panic: Optional[Callable[[], None]] = None,
        on_yield: Optional[Callable[[dict], None]] = None,
        on_ptt: Optional[Callable[[dict], None]] = None,
        on_click: Optional[Callable[[dict], None]] = None,
        cursor_pos_fn: Optional[Callable[[], tuple[int, int]]] = None,
        click_broadcaster: Optional[ClickEventBroadcaster] = None,
        emit_wake: bool = True,
    ) -> None:
        self.esc_window_ms = esc_window_ms
        self.mouse_yield_px = mouse_yield_px
        self.ptt_hold_threshold_ms = ptt_hold_threshold_ms
        self.on_panic = on_panic
        self.on_yield = on_yield
        self.on_ptt = on_ptt
        self._click_callbacks: list[Callable[[dict], None]] = []
        if on_click is not None:
            self._click_callbacks.append(on_click)
        self._cursor_pos_fn = cursor_pos_fn or query_cursor_pos
        self._click_broadcaster = click_broadcaster
        self._emit_wake = emit_wake

        self._last_esc_ts: float = 0.0
        self._rel_dx: float = 0.0
        self._rel_dy: float = 0.0
        self._last_cua_started: float = 0.0
        self._api_key: str = _load_hermes_key()

        # Modifier & Hold-to-Talk (SUPER+ALT+V) state
        self._pressed_super: set[int] = set()
        self._pressed_alt: set[int] = set()
        self._ptt_active: bool = False
        self._ptt_down_ms: float = 0.0

    def register_click_callback(self, cb: Callable[[dict], None]) -> None:
        """Register an in-process listener invoked on every physical pointer click."""
        if cb not in self._click_callbacks:
            self._click_callbacks.append(cb)

    def unregister_click_callback(self, cb: Callable[[dict], None]) -> None:
        """Remove a previously registered pointer click callback."""
        try:
            self._click_callbacks.remove(cb)
        except ValueError:
            pass

    def _emit_ptt_event(self, payload: dict) -> None:
        if self._emit_wake:
            send_wake_event(payload)
        if self.on_ptt is not None:
            self.on_ptt(payload)

    def _emit_click_event(self, code: int, now_ms: float) -> dict:
        x, y = self._cursor_pos_fn()
        button = _CLICK_BUTTON_MAP.get(code, "left")
        ev = {
            "type": "click",
            "x": int(x),
            "y": int(y),
            "button": button,
            "code": int(code),
            "ts": time.time(),
            "ts_ms": round(now_ms, 2),
        }
        if self._click_broadcaster is not None:
            self._click_broadcaster.broadcast(ev)
        if WALKTHROUGH_ACTIVE_FILE.exists():
            send_hud(ev)
        for cb in list(self._click_callbacks):
            try:
                cb(ev)
            except Exception:
                pass
        return ev

    def process_key_event(self, code: int, value: int, now_ms: Optional[float] = None) -> bool:
        """Process a key/button event (value: 1=down, 0=up, 2=repeat).

        Returns True ONLY if Esc x 2 panic triggered (backward-compatible).
        Also handles `SUPER+ALT+V` PTT down/up and physical mouse button click hooks.
        """
        t_ms = now_ms if now_ms is not None else time.monotonic() * 1000.0

        # Track modifier state for SUPER+ALT+V
        if code in _SUPER_CODES:
            if value == 1:
                self._pressed_super.add(code)
            elif value == 0:
                self._pressed_super.discard(code)
                if self._ptt_active and not self._pressed_super:
                    self._finish_ptt(t_ms)
            return False

        if code in _ALT_CODES:
            if value == 1:
                self._pressed_alt.add(code)
            elif value == 0:
                self._pressed_alt.discard(code)
                if self._ptt_active and not self._pressed_alt:
                    self._finish_ptt(t_ms)
            return False

        # Hold-to-Talk: SUPER+ALT+V
        if code == ecodes.KEY_V:
            if value == 1 and self._pressed_super and self._pressed_alt and not self._ptt_active:
                self._ptt_active = True
                self._ptt_down_ms = t_ms
                self._emit_ptt_event({"ptt": "down", "ts": time.time(), "ts_ms": round(t_ms, 2)})
            elif value == 0 and self._ptt_active:
                self._finish_ptt(t_ms)
            return False

        # Physical pointer click hook (for multi-step GuidanceCanvas walkthroughs)
        if code in _CLICK_BUTTON_MAP and value == 1:
            self._emit_click_event(code, t_ms)
            return False

        # Esc x 2 hardware panic
        if code != ecodes.KEY_ESC or value != 1:
            return False
        delta = t_ms - self._last_esc_ts
        self._last_esc_ts = t_ms
        if 0.0 < delta <= self.esc_window_ms:
            self._last_esc_ts = 0.0
            self.trigger_panic(source="esc_x2")
            return True
        return False

    def _finish_ptt(self, now_ms: float) -> dict:
        self._ptt_active = False
        held_ms = max(0.0, now_ms - self._ptt_down_ms)
        mode = "hold" if held_ms >= self.ptt_hold_threshold_ms else "tap"
        payload = {
            "ptt": "up",
            "held_ms": round(held_ms, 2),
            "mode": mode,
            "ts": time.time(),
            "ts_ms": round(now_ms, 2),
        }
        self._emit_ptt_event(payload)
        return payload

    def trigger_panic(self, source: str = "esc_x2") -> dict:
        t0 = time.perf_counter()
        RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
        PANIC_FLAG.write_text(json.dumps({"ts": time.time(), "source": source}), encoding="utf-8")
        end_foreground_cua()
        send_hud({"type": "panic", "source": source, "flash_ms": 800})

        stopped_run = None
        if ACTIVE_RUN_FILE.exists():
            try:
                info = json.loads(ACTIVE_RUN_FILE.read_text(encoding="utf-8"))
                run_id = info.get("run_id")
                if run_id and self._api_key:
                    httpx.post(
                        f"{HERMES_BASE}/v1/runs/{run_id}/stop",
                        headers={"Authorization": f"Bearer {self._api_key}"},
                        json={},
                        timeout=1.5,
                    )
                    stopped_run = run_id
            except Exception:
                pass

        if self.on_panic:
            self.on_panic()
        return {
            "panic": True,
            "source": source,
            "stopped_run": stopped_run,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def process_rel_event(self, code: int, value: int) -> Optional[dict]:
        """Process physical mouse REL_X / REL_Y during active foreground CUA."""
        if not CUA_ACTIVE_FILE.exists():
            self._rel_dx = 0.0
            self._rel_dy = 0.0
            return None
        try:
            cua = json.loads(CUA_ACTIVE_FILE.read_text(encoding="utf-8"))
        except Exception:
            return None
        if not cua.get("active"):
            return None

        started = float(cua.get("started_ts", 0.0))
        if started != self._last_cua_started:
            self._last_cua_started = started
            self._rel_dx = 0.0
            self._rel_dy = 0.0

        if code == ecodes.REL_X:
            self._rel_dx += float(value)
        elif code == ecodes.REL_Y:
            self._rel_dy += float(value)
        else:
            return None

        dist = math.hypot(self._rel_dx, self._rel_dy)
        if dist >= self.mouse_yield_px:
            t0 = time.perf_counter()
            tx = int(cua.get("target_x", 0))
            ty = int(cua.get("target_y", 0))
            lbl = str(cua.get("label", "Target"))
            end_foreground_cua()
            self._rel_dx = 0.0
            self._rel_dy = 0.0

            # Auto-convert pending click into Guidance Mode glowing ring
            send_hud({"type": "ghost_cursor", "visible": False})
            send_hud(
                {
                    "type": "annotate",
                    "kind": "ring",
                    "x": tx,
                    "y": ty,
                    "w": 64,
                    "h": 64,
                    "label": f"Paused cursor — {lbl}",
                    "color": "#fbbf24",
                    "auto_expire_ms": 5000,
                }
            )
            payload = {
                "yielded": True,
                "distance_px": round(dist, 1),
                "target_x": tx,
                "target_y": ty,
                "label": lbl,
                "ts": time.time(),
                "yield_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
            CUA_YIELDED_FILE.write_text(json.dumps(payload), encoding="utf-8")
            if self.on_yield:
                self.on_yield(payload)
            return payload
        return None


async def _watch_device(dev: evdev.InputDevice, ctrl: HumanOverrideController) -> None:
    try:
        async for ev in dev.async_read_loop():
            if ev.type == ecodes.EV_KEY:
                ctrl.process_key_event(ev.code, ev.value)
            elif ev.type == ecodes.EV_REL:
                ctrl.process_rel_event(ev.code, ev.value)
    except OSError:
        pass
    finally:
        try:
            dev.close()
        except Exception:
            pass


async def run_daemon() -> None:
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    broadcaster = ClickEventBroadcaster()
    await broadcaster.start()
    ctrl = HumanOverrideController(click_broadcaster=broadcaster)
    keyboards, mice = discover_physical_input_devices()
    print(
        f"[jarvis-panic] Watching {len(keyboards)} keyboard(s) and {len(mice)} physical mouse device(s) "
        f"| click_sock={CLICK_EVENT_SOCK} | ptt=SUPER+ALT+V.",
        flush=True,
    )
    tasks = [asyncio.create_task(_watch_device(d, ctrl)) for d in keyboards + mice]
    try:
        if not tasks:
            print("[jarvis-panic] WARNING: No evdev devices accessible; idling.", flush=True)
            await asyncio.Event().wait()
        await asyncio.gather(*tasks)
    finally:
        await broadcaster.close()


def main() -> None:
    asyncio.run(run_daemon())


if __name__ == "__main__":
    main()

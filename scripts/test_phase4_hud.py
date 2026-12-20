#!/usr/bin/env python3
"""Phase 4 verification suite for Living Spatial HUD & Shadow PiP.

Covers:
- SmartCard payload parsing & normalization (confirm/briefing/progress/alert)
- Action callback round-trip (confirm/cancel/snooze/dismiss/open/summon/undo + aliases)
- Control Center state routing (quiet_mode, sentinel_enabled, calibrate_mic, service_health, reminders)
- Lasso ROI emission (region + point modes) to wake.sock & events.sock
- Shadow PiP frame capture, union geometry, resize, hidden fallback & screencast.sock RPC
- Walkthrough active flag file + walkthrough_advance emission + click_events.sock forwarding
- QML structural syntax & Phase 4 contract validation (balanced delimiters, <100ms walkthrough anim,
  click-through mask, breathing listening hairline, zero VRAM/shader bloat)
- Optional isolated Quickshell load check when Wayland display is available.
"""
from __future__ import annotations

import asyncio
import importlib.util
import io
import json
import os
import py_compile
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
HUD_DIR = ROOT / "quickshell_hud"
BRIDGE_PATH = HUD_DIR / "hud_bridge.py"
SCREENCAST_PATH = ROOT / "jarvis_skydive" / "screencast_ring.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _check_balanced_delimiters(text: str, filename: str) -> None:
    stack: list[tuple[str, int]] = []
    pairs = {"{": "}", "(": ")", "[": "]"}
    closers = set(pairs.values())
    in_str: str | None = None
    escaped = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_str:
                in_str = None
        else:
            if ch == "/" and i + 1 < n and text[i + 1] == "/":
                nl = text.find("\n", i)
                i = n if nl == -1 else nl
                continue
            if ch == "/" and i + 1 < n and text[i + 1] == "*":
                end = text.find("*/", i + 2)
                if end == -1:
                    raise AssertionError(f"{filename}: unterminated block comment")
                i = end + 2
                continue
            if ch in ('"', "'"):
                in_str = ch
            elif ch in pairs:
                stack.append((pairs[ch], i))
            elif ch in closers:
                if not stack or stack[-1][0] != ch:
                    raise AssertionError(f"{filename}: mismatched '{ch}' at index {i}")
                stack.pop()
        i += 1
    if stack:
        raise AssertionError(f"{filename}: unclosed delimiters: {stack[:5]}")


class TestPhase4SmartCardsAndBridge(unittest.TestCase):
    def setUp(self) -> None:
        self.bridge = _load_module("hud_bridge_p4", BRIDGE_PATH)
        self.bridge.clear_action_handlers()

    def test_compile_all_python_files(self) -> None:
        py_compile.compile(str(BRIDGE_PATH), doraise=True)
        py_compile.compile(str(SCREENCAST_PATH), doraise=True)

    def test_parse_smartcard_variants_and_progress_clamping(self) -> None:
        # Confirm card gets amber accent + default Confirm/Cancel actions
        confirm = self.bridge.parse_events_sock_payload(
            json.dumps({
                "type": "card",
                "id": "gate_1",
                "variant": "confirm",
                "title": "Send email to Alex?",
                "body": "Running 15 min late.",
                "requires_confirm": True,
            })
        )
        assert confirm is not None
        self.assertEqual(confirm["variant"], "confirm")
        self.assertEqual(confirm["accent"], "amber")
        self.assertEqual([a["id"] for a in confirm["actions"]], ["confirm", "cancel"])

        # Briefing card preserved intact
        brief = self.bridge.parse_events_sock_payload(
            json.dumps({
                "type": "card",
                "id": "brief_1",
                "variant": "briefing",
                "title": "Morning Brief",
                "summary_items": ["Class at 10", "Email from Prof"],
                "actions": [
                    {"id": "open", "label": "Open", "url": "https://mail.google.com"},
                    {"id": "snooze", "label": "Snooze 5m", "minutes": 5},
                    {"id": "dismiss", "label": "Dismiss"},
                ],
            })
        )
        assert brief is not None
        self.assertEqual(brief["variant"], "briefing")
        self.assertEqual(len(brief["summary_items"]), 2)

        # Progress card clamps progress to [0.0, 1.0]
        prog_hi = self.bridge.parse_events_sock_payload(
            json.dumps({"type": "card", "id": "dl_1", "variant": "progress", "progress": 1.4, "eta_text": "done"})
        )
        assert prog_hi is not None
        self.assertEqual(prog_hi["progress"], 1.0)

        prog_pct = self.bridge.parse_events_sock_payload(
            json.dumps({"type": "card", "id": "dl_2", "variant": "progress", "percent": 42, "eta_s": 180})
        )
        assert prog_pct is not None
        self.assertAlmostEqual(prog_pct["progress"], 0.42, places=3)

        # Invalid JSON returns None
        self.assertIsNone(self.bridge.parse_events_sock_payload("{bad json"))

    def test_smartcard_action_roundtrip_all_actions(self) -> None:
        actions = [
            ("confirm", "c1", ""),
            ("cancel", "c1", ""),
            ("snooze", "b1", "5"),
            ("dismiss", "b1", ""),
            ("open", "b2", "https://example.com"),
            ("summon", "s1", "0xabc123"),
            ("undo", "u1", "undo_42"),
            ("approve", "g2", ""),  # alias -> confirm
            ("revert_agy", "a1", "job_9"),  # alias -> undo
            ("summon_shadow", "s2", "0xdef"),  # alias -> summon
        ]
        expected_norm = {
            "approve": "confirm",
            "revert_agy": "undo",
            "summon_shadow": "summon",
        }
        handled: list[dict] = []
        self.bridge.register_action_handler("*", handled.append)

        with tempfile.TemporaryDirectory(prefix="jarvis_p4_act_") as tmp:
            tmp_dir = Path(tmp)
            tmp_events = tmp_dir / "events.sock"
            tmp_wake = tmp_dir / "wake.sock"
            events_rx: list[dict] = []
            wake_rx: list[dict] = []

            async def _run() -> None:
                async def _mk_handler(bucket: list[dict], reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
                    line = await reader.readline()
                    if line:
                        bucket.append(json.loads(line.decode("utf-8").strip()))
                    writer.close()
                    try:
                        await writer.wait_closed()
                    except (ConnectionResetError, BrokenPipeError):
                        pass

                esrv = await asyncio.start_unix_server(lambda r, w: _mk_handler(events_rx, r, w), path=str(tmp_events))
                wsrv = await asyncio.start_unix_server(lambda r, w: _mk_handler(wake_rx, r, w), path=str(tmp_wake))
                fake_proc = mock.MagicMock()
                fake_proc.wait.return_value = 0

                async with esrv, wsrv:
                    with (
                        mock.patch.object(self.bridge, "EVENTS_SOCK", tmp_events),
                        mock.patch.object(self.bridge, "WAKE_SOCK", tmp_wake),
                        mock.patch.object(self.bridge.subprocess, "Popen", return_value=fake_proc) as popen_mock,
                    ):
                        for act, cid, val in actions:
                            res = await asyncio.to_thread(
                                self.bridge.handle_stdin_command,
                                json.dumps({"card_action": act, "card_id": cid, "value": val}),
                            )
                            self.assertEqual(res, "card_action")
                        popen_mock.assert_called_once()
                        self.assertEqual(popen_mock.call_args.args[0], ["xdg-open", "https://example.com"])
                    await asyncio.sleep(0.05)

            asyncio.run(_run())
            self.assertEqual(len(events_rx), len(actions))
            self.assertEqual(len(handled), len(actions))
            for (act, cid, _), rx in zip(actions, events_rx):
                self.assertEqual(rx["type"], "action")
                self.assertEqual(rx["action"], expected_norm.get(act, act))
                self.assertEqual(rx["card_id"], cid)
                self.assertEqual(rx["source"], "hud")
            # open/snooze payload normalization
            open_ev = next(e for e in events_rx if e["action"] == "open")
            self.assertEqual(open_ev["payload"]["url"], "https://example.com")
            snooze_ev = next(e for e in events_rx if e["action"] == "snooze")
            self.assertEqual(snooze_ev["payload"]["minutes"], 5)
            # wake.sock also received cancel/summon/undo actions
            wake_actions = [w["action"] for w in wake_rx]
            self.assertIn("cancel", wake_actions)
            self.assertIn("summon", wake_actions)
            self.assertIn("undo", wake_actions)

    def test_lasso_roi_and_control_center_routing(self) -> None:
        with tempfile.TemporaryDirectory(prefix="jarvis_p4_cc_") as tmp:
            tmp_dir = Path(tmp)
            tmp_events = tmp_dir / "events.sock"
            tmp_wake = tmp_dir / "wake.sock"
            events_rx: list[dict] = []
            wake_rx: list[dict] = []

            async def _run() -> None:
                async def _mk_handler(bucket: list[dict], reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
                    line = await reader.readline()
                    if line:
                        bucket.append(json.loads(line.decode("utf-8").strip()))
                    writer.close()
                    try:
                        await writer.wait_closed()
                    except (ConnectionResetError, BrokenPipeError):
                        pass

                esrv = await asyncio.start_unix_server(lambda r, w: _mk_handler(events_rx, r, w), path=str(tmp_events))
                wsrv = await asyncio.start_unix_server(lambda r, w: _mk_handler(wake_rx, r, w), path=str(tmp_wake))
                buf = io.StringIO()

                async with esrv, wsrv:
                    with (
                        mock.patch.object(self.bridge, "EVENTS_SOCK", tmp_events),
                        mock.patch.object(self.bridge, "WAKE_SOCK", tmp_wake),
                        redirect_stdout(buf),
                    ):
                        r1 = await asyncio.to_thread(
                            self.bridge.handle_stdin_command,
                            json.dumps({"lasso_roi": {"x": 120.4, "y": 240.6, "w": 512, "h": 320, "mode": "region"}}),
                        )
                        r2 = await asyncio.to_thread(
                            self.bridge.handle_stdin_command,
                            json.dumps({"toggle_quiet": True}),
                        )
                        r3 = await asyncio.to_thread(
                            self.bridge.handle_stdin_command,
                            json.dumps({"toggle_sentinel": False}),
                        )
                        r4 = await asyncio.to_thread(
                            self.bridge.handle_stdin_command,
                            json.dumps({"calibrate_mic": True}),
                        )
                        self.assertEqual((r1, r2, r3, r4), ("lasso_roi", "forward", "toggle_sentinel", "calibrate_mic"))
                    await asyncio.sleep(0.05)

                emitted = [json.loads(line) for line in buf.getvalue().splitlines() if line.strip()]
                self.assertEqual(emitted[0]["type"], "calibration_state")
                self.assertTrue(emitted[0]["calibrating"])

            asyncio.run(_run())
            ev_types = [e["type"] for e in events_rx]
            self.assertIn("lasso_roi", ev_types)
            self.assertIn("quiet_mode", ev_types)
            self.assertIn("sentinel_enabled", ev_types)
            lasso_ev = next(e for e in events_rx if e["type"] == "lasso_roi")
            self.assertEqual(lasso_ev["roi"], [120, 241, 512, 320])
            self.assertEqual(lasso_ev["mode"], "region")
            self.assertTrue(any(w.get("type") == "lasso_roi" for w in wake_rx))
            self.assertTrue(any(w.get("calibrate_mic") is True for w in wake_rx))
            quiet_ev = next(e for e in events_rx if e["type"] == "quiet_mode")
            self.assertTrue(quiet_ev["enabled"])
            sent_ev = next(e for e in events_rx if e["type"] == "sentinel_enabled")
            self.assertFalse(sent_ev["enabled"])

    def test_walkthrough_active_flag_and_advance_event(self) -> None:
        with tempfile.TemporaryDirectory(prefix="jarvis_p4_wt_") as tmp:
            tmp_dir = Path(tmp)
            wt_file = tmp_dir / "walkthrough_active.json"
            tmp_events = tmp_dir / "events.sock"
            events_rx: list[dict] = []

            async def _run() -> None:
                async def _eh(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
                    line = await reader.readline()
                    if line:
                        events_rx.append(json.loads(line.decode("utf-8").strip()))
                    writer.close()
                    try:
                        await writer.wait_closed()
                    except (ConnectionResetError, BrokenPipeError):
                        pass

                esrv = await asyncio.start_unix_server(_eh, path=str(tmp_events))
                async with esrv:
                    with (
                        mock.patch.object(self.bridge, "WALKTHROUGH_ACTIVE_FILE", wt_file),
                        mock.patch.object(self.bridge, "EVENTS_SOCK", tmp_events),
                    ):
                        await asyncio.to_thread(
                            self.bridge.handle_stdin_command,
                            json.dumps({
                                "walkthrough_state": {
                                    "active": True,
                                    "walkthrough_id": "wt_demo",
                                    "step_index": 0,
                                    "total_steps": 3,
                                }
                            }),
                        )
                        self.assertTrue(wt_file.exists())
                        data = json.loads(wt_file.read_text(encoding="utf-8"))
                        self.assertTrue(data["active"])
                        self.assertEqual(data["walkthrough_id"], "wt_demo")
                        self.assertEqual(data["total_steps"], 3)

                        await asyncio.to_thread(
                            self.bridge.handle_stdin_command,
                            json.dumps({
                                "walkthrough_advance": {
                                    "walkthrough_id": "wt_demo",
                                    "step_index": 1,
                                    "total_steps": 3,
                                    "done": False,
                                }
                            }),
                        )
                        await asyncio.to_thread(
                            self.bridge.handle_stdin_command,
                            json.dumps({"walkthrough_state": {"active": False}}),
                        )
                        self.assertFalse(wt_file.exists())
                    await asyncio.sleep(0.05)

            asyncio.run(_run())
            self.assertEqual(len(events_rx), 1)
            self.assertEqual(events_rx[0]["type"], "walkthrough_advance")
            self.assertEqual(events_rx[0]["step_index"], 1)
            self.assertFalse(events_rx[0]["done"])


class TestPhase4ShadowPip(unittest.TestCase):
    def setUp(self) -> None:
        self.sc = _load_module("screencast_ring_p4", SCREENCAST_PATH)
        self.bridge = _load_module("hud_bridge_p4_pip", BRIDGE_PATH)

    def test_shadow_windows_filter_and_union_region(self) -> None:
        fake_clients = [
            {
                "address": "0x1",
                "title": "Brave Research",
                "class": "brave",
                "workspace": {"name": "special:jarvis"},
                "at": [100, 120],
                "size": [800, 600],
                "mapped": True,
            },
            {
                "address": "0x2",
                "title": "Regular Terminal",
                "class": "foot",
                "workspace": {"name": "2"},
                "at": [0, 0],
                "size": [1280, 720],
                "mapped": True,
            },
            {
                "address": "0x3",
                "title": "Secondary Shadow",
                "class": "kitty",
                "workspace": {"name": "special:jarvis"},
                "at": [920, 150],
                "size": [500, 620],
                "mapped": True,
            },
        ]
        wins = self.sc.get_shadow_windows(clients_provider=lambda: fake_clients)
        self.assertEqual(len(wins), 2)
        self.assertEqual([w["address"] for w in wins], ["0x1", "0x3"])
        region = self.sc.compute_shadow_union_region(wins)
        self.assertEqual(region, "100,120 1320x650")

    def test_capture_shadow_pip_resize_and_hidden_fallback(self) -> None:
        with tempfile.TemporaryDirectory(prefix="jarvis_p4_pip_") as tmp:
            tmp_dir = Path(tmp)
            src_img = tmp_dir / "src.jpg"
            out_img = tmp_dir / "pip.jpg"
            out_meta = tmp_dir / "pip_meta.json"
            Image.new("RGB", (1200, 600), (24, 32, 48)).save(src_img, format="JPEG")

            wins = [{"address": "0x1", "title": "Docs", "class": "brave", "at": [0, 0], "size": [1200, 600]}]
            meta = self.sc.capture_shadow_pip(
                max_width=400,
                out_path=out_img,
                meta_path=out_meta,
                windows=wins,
                source_image_path=src_img,
            )
            self.assertTrue(meta["ok"])
            self.assertTrue(meta["available"])
            self.assertFalse(meta["stale"])
            self.assertEqual(meta["img_w"], 400)
            self.assertEqual(meta["img_h"], 200)
            self.assertTrue(out_img.exists())

            # When special:jarvis is hidden, preserve last frame as stale=True cleanly
            meta_hidden = self.sc.capture_shadow_pip(
                max_width=400,
                out_path=out_img,
                meta_path=out_meta,
                windows=wins,
                visible_override=False,
            )
            self.assertTrue(meta_hidden["ok"])
            self.assertTrue(meta_hidden["available"])
            self.assertTrue(meta_hidden["stale"])
            self.assertEqual(meta_hidden["reason"], "special_workspace_hidden")

            # When no shadow windows exist -> available=False
            meta_empty = self.sc.capture_shadow_pip(
                max_width=400,
                out_path=out_img,
                meta_path=out_meta,
                windows=[],
            )
            self.assertTrue(meta_empty["ok"])
            self.assertFalse(meta_empty["available"])
            self.assertEqual(meta_empty["window_count"], 0)

    def test_bridge_shadow_pip_rpc_wake_and_sleep(self) -> None:
        with tempfile.TemporaryDirectory(prefix="jarvis_p4_sc_") as tmp:
            sc_sock = Path(tmp) / "screencast.sock"
            cmds: list[dict] = []

            async def _run() -> None:
                async def _sc_handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
                    line = await reader.readline()
                    if line:
                        msg = json.loads(line.decode("utf-8").strip())
                        cmds.append(msg)
                        if msg.get("cmd") == "wake_shadow_pip":
                            resp = {"ok": True, "meta": {"available": True, "path": "/dev/shm/jarvis_shadow_pip.jpg", "window_count": 1}}
                        else:
                            resp = {"ok": True, "shadow_pip_sleeping": True}
                        writer.write((json.dumps(resp) + "\n").encode("utf-8"))
                        try:
                            await writer.drain()
                        except ConnectionResetError:
                            pass
                    writer.close()
                    try:
                        await writer.wait_closed()
                    except (ConnectionResetError, BrokenPipeError):
                        pass

                srv = await asyncio.start_unix_server(_sc_handler, path=str(sc_sock))
                buf = io.StringIO()
                async with srv:
                    with mock.patch.object(self.bridge, "SCREENCAST_SOCK", sc_sock), redirect_stdout(buf):
                        await asyncio.to_thread(
                            self.bridge.handle_stdin_command,
                            json.dumps({"shadow_pip_active": True, "fps": 2.0}),
                        )
                        await asyncio.to_thread(
                            self.bridge.handle_stdin_command,
                            json.dumps({"shadow_pip_active": False}),
                        )
                emitted = [json.loads(line) for line in buf.getvalue().splitlines() if line.strip()]
                self.assertEqual(emitted[0]["type"], "shadow_pip_meta")
                self.assertTrue(emitted[0]["available"])

            asyncio.run(_run())
            self.assertEqual(cmds[0]["cmd"], "wake_shadow_pip")
            self.assertEqual(cmds[0]["fps"], 2.0)
            self.assertEqual(cmds[1]["cmd"], "sleep_shadow_pip")


class TestPhase4QmlContracts(unittest.TestCase):
    def test_all_qml_files_structural_and_phase4_contracts(self) -> None:
        qml_files = [
            "shell.qml",
            "SmartCard.qml",
            "DynamicIsland.qml",
            "JobDock.qml",
            "GuidanceCanvas.qml",
            "LassoOverlay.qml",
            "GhostCursor.qml",
        ]
        for fname in qml_files:
            path = HUD_DIR / fname
            self.assertTrue(path.is_file(), f"Missing {path}")
            content = path.read_text(encoding="utf-8")
            self.assertIn("import QtQuick", content, fname)
            _check_balanced_delimiters(content, fname)
            self.assertIsNone(
                re.search(r"font\.pixelSize:\s*\d+\.", content),
                f"{fname} has fractional font.pixelSize",
            )

        # SmartCard Phase 4 contracts
        sc = (HUD_DIR / "SmartCard.qml").read_text(encoding="utf-8")
        for tok in ("isConfirm", "isBriefing", "isProgress", "isAmber", "#f59e0b", "etaLabel", "progressValue", "summaryItems", "voiceHintText", "Copied ✓", "hitTarget"):
            self.assertIn(tok, sc, f"SmartCard missing {tok}")

        # DynamicIsland Phase 4 contracts (breathing hairline + Control Center)
        di = (HUD_DIR / "DynamicIsland.qml").read_text(encoding="utf-8")
        for tok in ("breathePulse", "controlCenterOpen", "serviceHealth", "activeItems", "calibrateMicRequested", "toggleSentinelRequested", "toggleControlCenterRequested", "openLassoRequested", "RightButton", "Strata", "Edge", "Sentinel", "CDP", "HUD", "Calibrate 10s", "Ask Jarvis or paste..."):
            self.assertIn(tok, di, f"DynamicIsland missing {tok}")

        # JobDock Phase 4 contracts (2 fps Shadow PiP + Summon/Close)
        jd = (HUD_DIR / "JobDock.qml").read_text(encoding="utf-8")
        for tok in ("shadowPipPath", "shadowPipAvailable", "shadowPipPinned", "shadowPipActiveChanged", "closeShadow", "summonShadow", "interval: 500", "2 fps", "Summon", "Close", "jobProgress"):
            self.assertIn(tok, jd, f"JobDock missing {tok}")

        # LassoOverlay Phase 4 contracts
        lo = (HUD_DIR / "LassoOverlay.qml").read_text(encoding="utf-8")
        for tok in ("lassoSelected", "lassoCancelled", "normalizeAndScale", "destination-out", "hitTarget", "flashRoi", "2560", "1440", "point", "region"):
            self.assertIn(tok, lo, f"LassoOverlay missing {tok}")

        # GuidanceCanvas Phase 4 contracts (<100ms transitions + self-advancing walkthrough)
        gc = (HUD_DIR / "GuidanceCanvas.qml").read_text(encoding="utf-8")
        for tok in ("walkthroughSteps", "walkthroughIndex", "walkthroughAdvanced", "walkthroughCompleted", "startWalkthrough", "advanceWalkthrough", "handlePointerClick", "destination-out"):
            self.assertIn(tok, gc, f"GuidanceCanvas missing {tok}")
        self.assertNotIn("#00e5ff", gc.lower())
        # Verify animation duration < 100ms for walkthrough transitions
        durations = [int(m) for m in re.findall(r"Behavior on anim\w+\s*\{\s*NumberAnimation\s*\{\s*duration:\s*(\d+)", gc)]
        self.assertTrue(len(durations) >= 4, "Missing animCx/animCy/animW/animH Behaviors")
        for d in durations:
            self.assertLess(d, 100, f"Walkthrough transition duration {d}ms >= 100ms")

        # shell.qml Phase 4 contracts
        sh = (HUD_DIR / "shell.qml").read_text(encoding="utf-8")
        for tok in ('"card_dismiss"', '"action_ack"', '"service_health"', '"quiet_mode"', '"sentinel_enabled"', '"reminder_tick"', '"walkthrough_start"', '"walkthrough_advance"', '"lasso_open"', '"toggle_control_center"', '"click"', '"shadow_pip_meta"', "LassoOverlay", "lassoOverlay.hitTarget", "root.lassoActive"):
            self.assertIn(tok, sh, f"shell.qml missing {tok}")

    def test_quickshell_isolated_load_if_wayland_available(self) -> None:
        qs_bin = shutil.which("quickshell")
        if not qs_bin:
            self.skipTest("quickshell binary not installed")
        xdg = os.environ.get("XDG_RUNTIME_DIR", "")
        wayland = os.environ.get("WAYLAND_DISPLAY", "")
        if not (xdg and wayland and Path(xdg).is_dir()):
            self.skipTest("No live Wayland display / XDG_RUNTIME_DIR in sandbox")

        with tempfile.TemporaryDirectory(prefix="jarvis_p4_qs_") as tmp:
            tmp_dir = Path(tmp)
            for qml in HUD_DIR.glob("*.qml"):
                shutil.copy2(qml, tmp_dir / qml.name)
            shell_path = tmp_dir / "shell.qml"
            src = shell_path.read_text(encoding="utf-8")
            src = src.replace("running: true", "running: false")
            inject = """
    Component.onCompleted: {
        handleCommand(JSON.stringify({type: "card", id: "c1", variant: "confirm", title: "Send email?", body: "Hi Alex", requires_confirm: true}));
        handleCommand(JSON.stringify({type: "service_health", services: {strata: {ok: true, latency_ms: 120}, edge: {ok: true}, sentinel: {ok: true}, cdp: {ok: true}}}));
        handleCommand(JSON.stringify({type: "reminder_tick", id: "r1", text: "Call home", state: "upcoming"}));
        handleCommand(JSON.stringify({type: "walkthrough_start", walkthrough_id: "wt1", steps: [{x: 100, y: 100, w: 60, h: 60, label: "Step 1"}, {x: 400, y: 200, w: 80, h: 60, label: "Step 2"}]}));
        handleCommand(JSON.stringify({type: "click", x: 100, y: 100, button: "left"}));
        handleCommand(JSON.stringify({type: "lasso_open"}));
        handleCommand(JSON.stringify({type: "toggle_control_center", open: true}));
        console.log("P4_QML_OK wtIdx=" + walkthroughIndex + " cc=" + controlCenterOpen + " rem=" + remindersList.length + " card=" + cardState.variant);
    }
"""
            src = src.replace("function sendBridge(payload) {", inject + "\n    function sendBridge(payload) {")
            shell_path.write_text(src, encoding="utf-8")
            try:
                proc = subprocess.run([qs_bin, "-p", str(shell_path)], capture_output=True, text=True, timeout=2.5)
                combined = proc.stdout + "\n" + proc.stderr
            except subprocess.TimeoutExpired as exc:
                combined = (exc.stdout or b"").decode(errors="ignore") + "\n" + (exc.stderr or b"").decode(errors="ignore")
            self.assertNotIn("ERROR:", combined, f"Quickshell error:\n{combined}")
            self.assertIn("Configuration Loaded", combined, combined)
            self.assertIn("P4_QML_OK wtIdx=1 cc=true rem=1 card=confirm", combined, combined)


if __name__ == "__main__":
    unittest.main(verbosity=2)

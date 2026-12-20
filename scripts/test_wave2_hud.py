#!/usr/bin/env python3
"""Wave 2B verification suite for Quickshell 3-tier HUD & hud_bridge.py.

Runs completely isolated from live /run/user/1000/jarvis/hud.sock and wake.sock.
"""
from __future__ import annotations

import asyncio
import importlib.util
import io
import json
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

ROOT = Path(__file__).resolve().parent.parent
HUD_DIR = ROOT / "quickshell_hud"
BRIDGE_PATH = HUD_DIR / "hud_bridge.py"


def _load_bridge():
    spec = importlib.util.spec_from_file_location("hud_bridge", BRIDGE_PATH)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _check_balanced_braces(text: str, filename: str) -> None:
    depth = 0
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
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth < 0:
                    raise AssertionError(f"{filename}: extra closing brace at index {i}")
        i += 1
    if depth != 0:
        raise AssertionError(f"{filename}: unbalanced braces (depth={depth})")


class TestHudBridge(unittest.TestCase):
    def test_compile_and_theme_payload(self) -> None:
        py_compile.compile(str(BRIDGE_PATH), doraise=True)
        mod = _load_bridge()
        theme = mod._read_theme_payload()
        self.assertEqual(theme["type"], "theme")
        for key in ("bg", "fg", "muted", "accent", "danger"):
            self.assertIn(key, theme)
            self.assertTrue(str(theme[key]).startswith("#"), f"{key}={theme[key]}")

    def test_stdin_copy_clipboard_and_open_path(self) -> None:
        mod = _load_bridge()

        written: list[bytes] = []
        fake_stdin = mock.MagicMock()
        fake_stdin.write.side_effect = lambda b: written.append(b)
        fake_proc = mock.MagicMock()
        fake_proc.stdin = fake_stdin
        fake_proc.wait.return_value = 0

        buf = io.StringIO()
        with (
            mock.patch.object(mod.subprocess, "Popen", return_value=fake_proc) as popen_mock,
            redirect_stdout(buf),
        ):
            res = mod.handle_stdin_command(json.dumps({"copy_clipboard": "hello apex"}))

        self.assertEqual(res, "copy_clipboard")
        popen_mock.assert_called_once()
        self.assertEqual(popen_mock.call_args.args[0], ["wl-copy"])
        self.assertEqual(b"".join(written), b"hello apex")
        fake_stdin.close.assert_called_once()
        emitted = json.loads(buf.getvalue().strip())
        self.assertEqual(emitted, {"type": "toast_copied", "ok": True})

        with mock.patch.object(mod.subprocess, "Popen", return_value=fake_proc) as popen_mock:
            res_open = mod.handle_stdin_command(json.dumps({"open_path": "https://example.com"}))
        self.assertEqual(res_open, "open_path")
        self.assertEqual(popen_mock.call_args.args[0], ["xdg-open", "https://example.com"])
        self.assertTrue(popen_mock.call_args.kwargs.get("start_new_session"))

    def test_stdin_forwards_all_control_commands_to_wake_sock(self) -> None:
        mod = _load_bridge()
        commands = [
            {"dismiss": True},
            {"text_input": "hello"},
            {"undo": True},
            {"toggle_quiet": True},
            {"revert_agy": "job_1"},
            {"summon_shadow": "0x123"},
            {"peek_shadow": True},
            {"cancel_watcher": "w_1"},
            {"force": True},
        ]

        with tempfile.TemporaryDirectory(prefix="jarvis_wave2_test_") as tmp:
            tmp_wake = Path(tmp) / "wake.sock"
            received: list[str] = []

            async def _run() -> None:
                async def _wake_handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
                    line = await reader.readline()
                    received.append(line.decode("utf-8").strip())
                    writer.close()
                    await writer.wait_closed()

                srv = await asyncio.start_unix_server(_wake_handler, path=str(tmp_wake))
                async with srv:
                    with mock.patch.object(mod, "WAKE_SOCK", tmp_wake):
                        for cmd in commands:
                            res = await asyncio.to_thread(mod.handle_stdin_command, json.dumps(cmd))
                            self.assertEqual(res, "forward")
                    await asyncio.sleep(0.05)

            asyncio.run(_run())
            self.assertEqual(len(received), len(commands))
            for expected, raw in zip(commands, received):
                self.assertEqual(json.loads(raw), expected)

    def test_bridge_startup_emits_ready_theme_and_requests_status(self) -> None:
        mod = _load_bridge()
        with tempfile.TemporaryDirectory(prefix="jarvis_wave2_bridge_") as tmp:
            tmp_dir = Path(tmp)
            tmp_hud = tmp_dir / "hud.sock"
            tmp_wake = tmp_dir / "wake.sock"
            wake_msgs: list[dict] = []

            async def _run() -> None:
                async def _wake_handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
                    line = await reader.readline()
                    if line:
                        wake_msgs.append(json.loads(line.decode("utf-8").strip()))
                    writer.close()
                    await writer.wait_closed()

                wake_srv = await asyncio.start_unix_server(_wake_handler, path=str(tmp_wake))
                buf = io.StringIO()
                stop = asyncio.Event()

                async def _stop_soon() -> None:
                    await asyncio.sleep(0.25)
                    stop.set()

                with (
                    mock.patch.object(mod, "RUNTIME_DIR", tmp_dir),
                    mock.patch.object(mod, "HUD_SOCK", tmp_hud),
                    mock.patch.object(mod, "WAKE_SOCK", tmp_wake),
                    redirect_stdout(buf),
                ):
                    async with wake_srv:
                        srv = await asyncio.start_unix_server(mod.handle_client, path=str(tmp_hud))
                        mod._emit({"type": "bridge_ready", "sock": str(tmp_hud)})
                        mod._emit(mod._read_theme_payload())
                        await asyncio.to_thread(
                            mod._forward_to_wake_sock, json.dumps({"request_status": True})
                        )
                        async with srv:
                            # Also verify client message forwarding on tmp_hud
                            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as cli:
                                cli.connect(str(tmp_hud))
                                cli.sendall((json.dumps({"type": "caption", "text": "test"}) + "\n").encode())
                            await _stop_soon()

                lines = [json.loads(ln) for ln in buf.getvalue().strip().splitlines() if ln.strip()]
                types = [m.get("type") for m in lines]
                self.assertIn("bridge_ready", types)
                self.assertIn("theme", types)
                self.assertIn("caption", types)
                self.assertEqual(wake_msgs, [{"request_status": True}])

            asyncio.run(_run())


class TestQmlComponents(unittest.TestCase):
    def test_qml_files_exist_valid_syntax_and_contracts(self) -> None:
        required_files = [
            "shell.qml",
            "DynamicIsland.qml",
            "SmartCard.qml",
            "JobDock.qml",
            "GuidanceCanvas.qml",
            "GhostCursor.qml",
        ]
        for fname in required_files:
            path = HUD_DIR / fname
            self.assertTrue(path.is_file(), f"Missing {path}")
            content = path.read_text(encoding="utf-8")
            self.assertIn("import QtQuick", content, fname)
            _check_balanced_braces(content, fname)
            self.assertIsNone(
                re.search(r"font\.pixelSize:\s*\d+\.", content),
                f"{fname} contains fractional font.pixelSize",
            )

        # Contract checks
        guidance = (HUD_DIR / "GuidanceCanvas.qml").read_text(encoding="utf-8")
        ghost = (HUD_DIR / "GhostCursor.qml").read_text(encoding="utf-8")
        self.assertNotIn("#00e5ff", guidance.lower())
        self.assertNotIn("#00e5ff", ghost.lower())
        self.assertIn("destination-out", guidance)
        self.assertIn("themeColors", guidance)
        self.assertIn("themeColors", ghost)

        island = (HUD_DIR / "DynamicIsland.qml").read_text(encoding="utf-8")
        for tok in (
            "statusMeta",
            "inputOpen",
            "liveCaption",
            "textSubmitted",
            "toggleInputRequested",
            "undoRequested",
            "toggleQuietRequested",
            "peekShadowRequested",
            "hoverChanged",
            "Ask Jarvis or paste...",
            "hitTarget",
        ):
            self.assertIn(tok, island)

        card = (HUD_DIR / "SmartCard.qml").read_text(encoding="utf-8")
        for tok in ("cardState", "copiedFlash", "actionTriggered", "dismissCardRequested", "Copied ✓", "hitTarget"):
            self.assertIn(tok, card)

        dock = (HUD_DIR / "JobDock.qml").read_text(encoding="utf-8")
        for tok in ("shadowWindows", "actionTriggered", "jobDismissed", "summonShadow", "peekShadow", "hitTarget"):
            self.assertIn(tok, dock)

        shell = (HUD_DIR / "shell.qml").read_text(encoding="utf-8")
        for msg_type in (
            '"caption"',
            '"card"',
            '"card_clear"',
            '"job_update"',
            '"job_remove"',
            '"open_input"',
            '"status_meta"',
            '"toast_copied"',
            '"agy_progress"',
        ):
            self.assertIn(msg_type, shell)
        self.assertIn("WlrKeyboardFocus.Exclusive", shell)
        self.assertIn("WlrKeyboardFocus.None", shell)
        self.assertIn("mask: Region", shell)

    def test_quickshell_real_load_and_exercise_isolated(self) -> None:
        qs_bin = shutil.which("quickshell")
        if not qs_bin:
            self.skipTest("quickshell binary not installed")

        with tempfile.TemporaryDirectory(prefix="jarvis_qs_verify_") as tmp:
            tmp_dir = Path(tmp)
            for qml in HUD_DIR.glob("*.qml"):
                shutil.copy2(qml, tmp_dir / qml.name)

            shell_path = tmp_dir / "shell.qml"
            src = shell_path.read_text(encoding="utf-8")
            # Disable hudBridge process so we NEVER touch live /run/user/1000/jarvis/hud.sock
            src = src.replace("running: true", "running: false")
            inject = """
    Component.onCompleted: {
        handleCommand(JSON.stringify({type: "theme", bg: "#101315", fg: "#cacccc", muted: "#4b4e55", accent: "#798186", danger: "#de6145"}));
        handleCommand(JSON.stringify({type: "status_meta", quiet_mode: true, audio_mode: "KEF", shadow_count: 2, shadow_windows: [{address: "0x1", class: "firefox", title: "Docs"}], can_undo: true, undo_label: "Undo"}));
        handleCommand(JSON.stringify({type: "job_update", job_id: "agy_1", kind: "agy", title: "agy", detail: "3 files", status: "running"}));
        handleCommand(JSON.stringify({type: "agy_progress", job_id: "agy_2", detail: "Ready", done: true}));
        handleCommand(JSON.stringify({type: "card", id: "c1", title: "Summary", body: "Tests passed.", code: "ok = True", actions: [{id: "copy", label: "Copy"}]}));
        handleCommand(JSON.stringify({type: "caption", text: "live transcript phrase"}));
        handleCommand(JSON.stringify({type: "annotate", id: "a1", kind: "box", x: 300, y: 240, w: 100, h: 50, from_x: 120, from_y: 120, label: "Play", step: "1", spotlight: true}));
        handleCommand(JSON.stringify({type: "ghost_cursor", visible: true, x: 320, y: 260, clicking: true, label: "Play"}));
        handleCommand(JSON.stringify({type: "toast_copied", ok: true}));
        handleCommand(JSON.stringify({type: "open_input"}));
        console.log("QML_VERIFY_OK jobs=" + jobs.length + " card=" + cardState.visible + " input=" + inputOpen + " copied=" + copiedFlash);
    }
"""
            src = src.replace("function sendBridge(payload) {", inject + "\n    function sendBridge(payload) {")
            shell_path.write_text(src, encoding="utf-8")

            try:
                proc = subprocess.run(
                    [qs_bin, "-p", str(shell_path)],
                    capture_output=True,
                    text=True,
                    timeout=2.2,
                )
                combined = proc.stdout + "\n" + proc.stderr
            except subprocess.TimeoutExpired as exc:
                combined = (exc.stdout or b"").decode(errors="ignore") + "\n" + (exc.stderr or b"").decode(errors="ignore")

            self.assertNotIn("ERROR:", combined, f"Quickshell error:\n{combined}")
            self.assertIn("Configuration Loaded", combined, f"Quickshell did not load:\n{combined}")
            self.assertIn("QML_VERIFY_OK jobs=2 card=true input=true copied=true", combined, combined)


if __name__ == "__main__":
    unittest.main(verbosity=2)

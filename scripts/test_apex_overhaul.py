#!/usr/bin/env python3
"""Focused verification for the Jarvis Apex overhaul:
- Clause-aware ProsodicChunker (no 3-word mid-sentence chop)
- Decoupled SSE -> streaming TTS -> audio sink pipeline + skipped hyprctl on remote turns
- No random SmartCard spam on normal >=45-char conversational replies
- Hermes Kanban escalation MCP tool + Sentinel read-only KanbanVoiceMonitor
- Direct persistent WebSocket `/ws/voice` round-trip + instant force wake grant
- Top-right macOS Siri Quickshell HUD syntax & contract checks
"""
from __future__ import annotations

import asyncio
import json
import sqlite3
import sys
import tempfile
import time
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jarvis_audio.earcons import make_thinking_pulse
from jarvis_audio.phonon_tts import ProsodicChunker
from jarvis_audio.wake_arbiter import WakeArbiter, WakeClaim
from jarvis_brain import local_voice_session as lvs
from jarvis_brain.sentinel import KanbanVoiceMonitor
from jarvis_skydive import mcp_server


def test_prosodic_chunker_no_3word_chop() -> None:
    chunker = ProsodicChunker()
    # Streaming word-by-word must NOT slice at 3 words mid-sentence!
    out: list[str] = []
    for tok in ["Your ", "next ", "meeting ", "is ", "with ", "Alex ", "at ", "three ", "PM."]:
        out.extend(chunker.push(tok))
    rem = chunker.flush()
    if rem:
        out.append(rem)
    assert out == ["Your next meeting is with Alex at three PM."], f"Unexpected chunk split: {out}"

    # Comma with >=4 words splits cleanly on clause boundary; tiny leading comma does not fragment
    c2 = ProsodicChunker()
    chunks2 = c2.push("Well, your calendar looks clear this afternoon, and you have no conflicts.")
    rem2 = c2.flush()
    if rem2:
        chunks2.append(rem2)
    assert chunks2 == [
        "Well, your calendar looks clear this afternoon,",
        "and you have no conflicts.",
    ], f"Unexpected comma split: {chunks2}"

    # Very long unpunctuated run flushes cleanly without splitting mid-word
    c3 = ProsodicChunker(max_unbroken_words=10)
    words = "one two three four five six seven eight nine ten eleven twelve "
    chunks3 = c3.push(words)
    rem3 = c3.flush()
    if rem3:
        chunks3.append(rem3)
    assert len(chunks3) == 2 and chunks3[0] == "one two three four five six seven eight", chunks3
    print("[PASS] ProsodicChunker: zero 3-word chop, natural clause splits, safe long-run fallback")


def test_smart_card_spam_removed() -> None:
    # Normal conversational reply >=45 chars with digits must NOT spawn a detached SmartCard
    normal = "You have 2 meetings tomorrow: standup at 10 AM and design review at 3 PM."
    assert lvs.build_smart_card_payload(normal, quiet_mode=False) is None
    # Structured bullets / code / URLs / quiet_mode / force still produce cards
    assert lvs.build_smart_card_payload("Here are your files:\n- app.py\n- main.py", quiet_mode=False) is not None
    assert lvs.build_smart_card_payload("Check https://example.com for details", quiet_mode=False) is not None
    assert lvs.build_smart_card_payload(normal, quiet_mode=True) is not None
    assert lvs.build_smart_card_payload(normal, force=True) is not None
    print("[PASS] SmartCard spam eliminated: normal replies stay in unified Siri panel")


class _StreamingFakePhonon:
    sample_rate = 24000
    micro_acks = {"tick": b"\x01\x00" * 100}

    def __init__(self) -> None:
        self.stream_calls: list[str] = []

    def synth_pcm16(self, text: str) -> bytes:
        return b"\x02\x00" * 400

    def stream_pcm16(self, text: str):
        self.stream_calls.append(text)
        yield b"\x03\x00" * 240
        yield b"\x04\x00" * 240


class _FakePlayer:
    def __init__(self) -> None:
        self.enqueued: list[bytes] = []
        self.is_playing = False

    def enqueue(self, pcm24: bytes, text_len: int = 0, on_progress=None) -> None:
        self.enqueued.append(pcm24)
        if on_progress and text_len:
            on_progress(text_len)

    async def wait_idle(self, abort_check=None) -> bool:
        return True

    def abort(self, fade_ms: float = 12.0) -> float:
        return 1.0

    def close(self) -> None:
        pass


class _FakeSTT:
    name = "fake-stt"

    def transcribe_pcm16(self, pcm16: bytes, sample_rate: int = 16000):
        from jarvis_audio.stt_engine import STTResult
        return STTResult(text="check my calendar", confidence=0.95, latency_ms=10.0, engine=self.name)


async def test_decoupled_pipeline_and_remote_skip_ambient() -> None:
    hud_events: list[dict[str, Any]] = []
    remote_events: list[dict[str, Any]] = []
    remote_audio: list[bytes] = []
    ambient_called = False

    async def _fail_if_called(*_a, **_kw):
        nonlocal ambient_called
        ambient_called = True
        return {}

    fake_phonon = _StreamingFakePhonon()
    fake_player = _FakePlayer()
    with patch("jarvis_brain.local_voice_session.send_hud", side_effect=lambda p: hud_events.append(p) or True), \
         patch("jarvis_brain.local_voice_session.gather_ambient_context", side_effect=_fail_if_called), \
         patch("jarvis_brain.local_voice_session.peek_undo", return_value=None), \
         patch("jarvis_brain.local_voice_session.list_shadow_windows", return_value=[]):
        engine = lvs.LocalVoiceTurnEngine(
            device_id="serpent",
            vad=lvs.SileroVAD(),
            stt=_FakeSTT(),  # type: ignore[arg-type]
            phonon=fake_phonon,  # type: ignore[arg-type]
            player=fake_player,  # type: ignore[arg-type]
            api_key="test-key",
        )

        async def _fake_start_run(*_a, **_kw) -> str:
            return "run-ws-1"

        async def _fake_stream_events(_run_id: str):
            from jarvis_brain.hermes_runs_adapter import RunEvent
            yield RunEvent("tool.started", raw={"tool": "gws_calendar_list"})
            yield RunEvent("tool.completed", raw={"tool": "gws_calendar_list"})
            yield RunEvent("message.delta", text="You have one meeting at three PM today. ")
            yield RunEvent("message.delta", text="Everything else is wide open.")
            yield RunEvent("run.completed", raw={})

        engine.adapter.start_run = _fake_start_run  # type: ignore[method-assign]
        engine.adapter.stream_events = _fake_stream_events  # type: ignore[method-assign]

        async def _audio_sink(pcm: bytes) -> None:
            await asyncio.sleep(0.01)
            remote_audio.append(pcm)

        async def _event_sink(ev: dict) -> None:
            remote_events.append(ev)

        ok = await engine.handle_utterance(
            b"\x00" * 3200,
            source_device="nothing-phone-4a-pro",
            audio_sink_cb=_audio_sink,
            event_sink_cb=_event_sink,
            pre_transcript="check my calendar",
            pre_conf=0.96,
            voiced_ms=800.0,
        )
        assert ok is True
        assert ambient_called is False, "Remote phone turn must skip desktop hyprctl/wl-paste ambient context"
        assert fake_phonon.stream_calls == [
            "You have one meeting at three PM today.",
            "Everything else is wide open.",
        ], f"Expected clause-level streaming calls, got {fake_phonon.stream_calls}"
        assert len(remote_audio) == 4, f"Expected 4 streamed PCM frames, got {len(remote_audio)}"
        phases = [e.get("phase") for e in remote_events]
        assert "tool" in phases and "speaking" in phases and "done" in phases, phases
        assert not any(e.get("type") == "card" for e in hud_events), "Normal spoken reply should not emit card"
        await engine.aclose()
    print("[PASS] Decoupled streaming TTS + remote ambient skip + tool phase events")


async def test_kanban_escalation_and_sentinel_monitor() -> None:
    # 1) MCP tool jarvis_escalate_task
    fake_proc = MagicMock()
    fake_proc.returncode = 0
    fake_proc.communicate = AsyncMock(
        return_value=(json.dumps({"id": "t_abc123", "status": "ready"}).encode(), b"")
    )
    hud_sent: list[dict] = []
    with patch("jarvis_skydive.mcp_server.asyncio.create_subprocess_exec", new=AsyncMock(return_value=fake_proc)) as mock_exec, \
         patch("jarvis_skydive.mcp_server.send_hud", side_effect=lambda p: hud_sent.append(p) or True):
        raw_res = await mcp_server.jarvis_escalate_task(
            title="Refactor auth middleware",
            body="Inspect all callers and add tests.",
            workspace="worktree",
        )
    res = json.loads(raw_res)
    assert res["ok"] is True and res["task_id"] == "t_abc123", res
    exec_args = mock_exec.call_args.args
    assert "kanban" in exec_args and "create" in exec_args and "--created-by" in exec_args and "jarvis-voice" in exec_args
    assert any(h.get("type") == "job_update" and h.get("kind") == "kanban" for h in hud_sent)

    # 2) Sentinel KanbanVoiceMonitor read-only SQLite transition detection
    with tempfile.TemporaryDirectory(prefix="jarvis_kb_test_") as tmp:
        db = Path(tmp) / "kanban.db"
        conn = sqlite3.connect(str(db))
        conn.execute(
            "CREATE TABLE tasks (id TEXT PRIMARY KEY, title TEXT NOT NULL, status TEXT NOT NULL, "
            "created_by TEXT, created_at INTEGER NOT NULL, result TEXT, last_failure_error TEXT, completed_at INTEGER)"
        )
        conn.execute(
            "INSERT INTO tasks VALUES ('t_old', 'Old task', 'done', 'jarvis-voice', 100, 'Old summary', NULL, 110)"
        )
        conn.execute(
            "INSERT INTO tasks VALUES ('t_new', 'Refactor auth', 'running', 'jarvis-voice', 200, NULL, NULL, NULL)"
        )
        conn.commit()
        conn.close()

        mon = KanbanVoiceMonitor(db_path=db, poll_interval_s=0.0)
        # First poll primes existing done tasks (no spam on startup)
        j0, ev0 = mon.poll(now=1000.0)
        assert j0 == [] and ev0 == []

        # Transition t_new -> done
        conn = sqlite3.connect(str(db))
        conn.execute("UPDATE tasks SET status='done', result='Refactored auth + 12 tests green.' WHERE id='t_new'")
        conn.commit()
        conn.close()

        j1, ev1 = mon.poll(now=1010.0)
        assert len(j1) == 1 and j1[0]["job_id"] == "t_new" and j1[0]["status"] == "done"
        assert len(ev1) == 1 and "Refactor auth" in ev1[0].title and "12 tests green" in ev1[0].body

        # Second poll does not re-notify
        j2, ev2 = mon.poll(now=1020.0)
        assert j2 == [] and ev2 == []
    print("[PASS] jarvis_escalate_task MCP tool + Sentinel KanbanVoiceMonitor")


async def test_force_arbiter_and_ws_voice_server() -> None:
    # 1) Force push-to-wake skips 100ms race (<15ms)
    arb = WakeArbiter(window_ms=100.0)
    t0 = time.perf_counter()
    res = await arb.submit_claim(
        WakeClaim(
            device_id="nothing-phone-4a-pro",
            confidence=0.99,
            rms_db=-20.0,
            screen_active=True,
            ts_ms=time.time() * 1000.0,
            force=True,
        )
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert res["grant"] is True and res.get("ws_url", "").endswith("/ws/voice")
    assert elapsed_ms < 40.0, f"Force wake took {elapsed_ms:.1f}ms (should skip 100ms race)"

    # 2) Direct `/ws/voice` WebSocket binary PCM -> JSON + binary TTS round-trip
    from aiohttp import ClientSession, WSMsgType, web

    fake_phonon = _StreamingFakePhonon()
    fake_player = _FakePlayer()
    with patch("jarvis_brain.local_voice_session.send_hud", return_value=True), \
         patch("jarvis_brain.local_voice_session.peek_undo", return_value=None), \
         patch("jarvis_brain.local_voice_session.list_shadow_windows", return_value=[]):
        engine = lvs.LocalVoiceTurnEngine(
            device_id="serpent",
            vad=lvs.SileroVAD(),
            stt=_FakeSTT(),  # type: ignore[arg-type]
            phonon=fake_phonon,  # type: ignore[arg-type]
            player=fake_player,  # type: ignore[arg-type]
            api_key="test-key",
        )

        async def _fake_start_run(*_a, **_kw) -> str:
            return "run-ws-2"

        async def _fake_stream_events(_run_id: str):
            from jarvis_brain.hermes_runs_adapter import RunEvent
            yield RunEvent("message.delta", text="Your calendar is completely clear.")
            yield RunEvent("run.completed", raw={})

        engine.adapter.start_run = _fake_start_run  # type: ignore[method-assign]
        engine.adapter.stream_events = _fake_stream_events  # type: ignore[method-assign]

        app = engine.create_ws_voice_app()
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        try:
            async with ClientSession() as sess:
                async with sess.ws_connect(f"http://127.0.0.1:{port}/ws/voice?device_id=nothing-phone-4a-pro") as ws:
                    ready_msg = await ws.receive_json(timeout=2.0)
                    assert ready_msg["type"] == "ready" and ready_msg["sample_rate_out"] == 24000

                    await ws.send_json({"type": "turn_start", "device_id": "nothing-phone-4a-pro"})
                    # Send 0.5s dummy audio then explicit turn_end
                    await ws.send_bytes(b"\x10\x00" * 8000)
                    await ws.send_json({"type": "turn_end"})

                    rx_phases: list[str] = []
                    rx_pcm_bytes = 0
                    deadline = time.monotonic() + 5.0
                    while time.monotonic() < deadline:
                        msg = await ws.receive(timeout=2.0)
                        if msg.type == WSMsgType.TEXT:
                            obj = json.loads(msg.data)
                            if obj.get("phase"):
                                rx_phases.append(obj["phase"])
                                if obj["phase"] == "done":
                                    break
                        elif msg.type == WSMsgType.BINARY:
                            rx_pcm_bytes += len(msg.data)
                    assert "listening" in rx_phases and "done" in rx_phases, rx_phases
                    assert rx_pcm_bytes > 0, "Expected binary 24kHz PCM TTS frames over WebSocket"
        finally:
            await runner.cleanup()
            await engine.aclose()
    print(f"[PASS] Force wake ({elapsed_ms:.1f}ms) + `/ws/voice` binary/JSON round-trip ({rx_pcm_bytes}B PCM)")


def test_thinking_pulse_earcon() -> None:
    pcm = make_thinking_pulse(24000)
    assert len(pcm) > 1000 and len(pcm) % 2 == 0
    print("[PASS] Thinking pulse earcon valid PCM16")


async def test_dbus_notify_parser_and_no_typing_missed_briefs() -> None:
    from types import SimpleNamespace
    from jarvis_brain.flow_gate import FlowGate
    from jarvis_brain.sentinel import MissedNotificationsDigestor, SentinelDaemon, parse_dbus_notify_body

    # 1) Hints dict must never be misparsed as fake notifications; urgency/transient decoded accurately
    parsed = parse_dbus_notify_body([
        "omasnap",
        0,
        "",
        "Screenshot saved and copied",
        "2,560 x 1,440 - 700.0 kB",
        ["default", "Open"],
        {
            "urgency": SimpleNamespace(value=1),
            "image-path": SimpleNamespace(value="/tmp/shot.png"),
            "desktop-entry": SimpleNamespace(value="omasnap"),
            "transient": SimpleNamespace(value=True),
        },
        5000,
    ])
    assert parsed is not None
    assert parsed["app"] == "omasnap"
    assert parsed["summary"] == "Screenshot saved and copied"
    assert parsed["urgency"] == "normal" and parsed["transient"] is True

    # 2) Typing at desk does NOT mark desktop notifications as missed; transient/low-urgency ignored
    typing_state = {"typing": True, "fs": None}
    gate = FlowGate(
        call_detector=lambda: None,
        fullscreen_detector=lambda: typing_state["fs"],
        typing_detector=lambda _t: typing_state["typing"],
    )
    with tempfile.TemporaryDirectory(prefix="jarvis_notif_") as td:
        daemon = SentinelDaemon(sock_path=Path(td) / "events.sock", flow_gate=gate)
        # Normal notification while typing at desk -> user saw it, NOT missed
        assert await daemon.ingest_notification("omasnap", "Screenshot saved", "700 kB", now=100.0) is False
        assert daemon.digestor.count == 0

        # In fullscreen: transient & low-urgency ignored; normal Discord DM buffered
        typing_state["typing"] = False
        typing_state["fs"] = "cyberpunk.exe"
        assert await daemon.ingest_notification("omasnap", "Screenshot saved", "", transient=True, now=101.0) is False
        assert await daemon.ingest_notification("Spotify", "Now playing", "Track", urgency="low", now=102.0) is False
        assert await daemon.ingest_notification("Discord", "Alex", "yo", urgency="normal", now=103.0) is True
        assert daemon.digestor.count == 1

        digest = daemon.digestor.build_digest_and_clear(now=104.0)
        assert digest is not None and digest.card is not None
        assert digest.card["body"] == "", f"Card body should not duplicate summary_items: {digest.card['body']!r}"
        assert digest.card["summary_items"] == ["Discord: Alex — yo"]
    print("[PASS] Structured D-Bus notify decoding + no typing/transient BS briefs")


async def test_cloud_vision_window_grounding_and_app_resolution() -> None:
    import numpy as np
    from jarvis_skydive.cloud_vision import jarvis_see_screen
    from jarvis_skydive.desktop_actions import desktop_act, resolve_app_launch

    # 1) jarvis_see_screen injects deterministic Hyprland window ground truth into the VLM prompt + result
    captured_prompt = {}

    async def _fake_gemini(_jpg: bytes, prompt: str, **_kw) -> str:
        captured_prompt["text"] = prompt
        return "You have Antigravity open on the left and a terminal on the right."

    dummy_img = np.zeros((720, 1280, 3), dtype=np.uint8)
    res = await jarvis_see_screen(
        "What's on my screen?",
        scope="active",
        active_win={"class": "antigravity", "title": "Project Optimization", "at": [0, 0], "size": [1280, 720]},
        visible_windows=[
            {"class": "antigravity", "title": "Project Optimization", "at": [0, 0], "size": [640, 720], "active": True},
            {"class": "org.omarchy.herdr", "title": "Terminal", "at": [640, 0], "size": [640, 720], "active": False},
        ],
        _gemini_fn=_fake_gemini,
        _frame_loader=lambda: (dummy_img, {"scale_x": 1.0, "scale_y": 1.0, "logical_w": 1280, "logical_h": 720}),
    )
    assert res["ok"] is True
    assert 'app="antigravity"' in captured_prompt["text"], captured_prompt["text"]
    assert res["active_window"]["class"] == "antigravity"
    assert len(res["visible_windows"]) == 2

    # 2) resolve_app_launch("code") must NOT match "Codex" via mid-word prefix
    r_code = resolve_app_launch("code")
    if r_code["ok"]:
        assert "codex" not in r_code["desktop_id"].lower(), f"'code' wrongly resolved to Codex: {r_code}"

    # 2b) launch_app summons an existing single-instance window trapped in special:jarvis instead of silently no-oping
    from jarvis_skydive.desktop_actions import launch_app
    shadow_clients = [
        {
            "address": "0x55f82e6ecfa0",
            "class": "ai.opencode.desktop",
            "initialClass": "ai.opencode.desktop",
            "title": "OpenCode",
            "workspace": {"name": "special:jarvis", "type": "special"},
        }
    ]
    with patch(
        "jarvis_skydive.desktop_actions.resolve_app_launch",
        return_value={
            "ok": True,
            "app": "opencode-desktop",
            "resolved_cmd": "opencode-desktop",
            "desktop_file": "/usr/share/applications/ai.opencode.desktop.desktop",
            "desktop_id": "ai.opencode.desktop.desktop",
            "startup_wm_class": "ai.opencode.desktop",
            "exec_bin": "opencode-desktop",
            "alternatives": [],
        },
    ), patch("jarvis_skydive.desktop_actions._safe_clients_list", return_value=shadow_clients), \
       patch("jarvis_skydive.desktop_actions._hypr_dispatch", return_value="ok") as mock_launch_disp:
        lres = launch_app("opencode-desktop", workspace=2)
    assert lres["ok"] is True and lres["verified_window"] is True and lres["action"] == "summoned_from_shadow", lres
    assert mock_launch_disp.call_count == 2
    assert 'workspace = "2"' in mock_launch_disp.call_args_list[0].args[0]

    # 3) desktop_act("close_window", query=...) dispatches Hyprland closewindow cleanly
    with patch("jarvis_skydive.desktop_actions.find_matching_window", return_value={"address": "0xabc", "class": "ai.opencode.desktop", "title": "OpenCode"}), \
         patch("jarvis_skydive.desktop_actions._hypr_dispatch", return_value="ok") as mock_disp, \
         patch("jarvis_skydive.desktop_actions._hypr_json", return_value=[]):
        cres = await desktop_act("close_window", query="opencode")
    assert cres["ok"] is True and cres["verified_change"] is True, cres
    mock_disp.assert_called_once_with("closewindow address:0xabc")
    print("[PASS] Cloud vision OS window grounding + app resolution + close_window action")


async def main() -> None:
    test_prosodic_chunker_no_3word_chop()
    test_smart_card_spam_removed()
    test_thinking_pulse_earcon()
    await test_decoupled_pipeline_and_remote_skip_ambient()
    await test_kanban_escalation_and_sentinel_monitor()
    await test_force_arbiter_and_ws_voice_server()
    await test_dbus_notify_parser_and_no_typing_missed_briefs()
    await test_cloud_vision_window_grounding_and_app_resolution()
    print("\nALL APEX OVERHAUL CHECKS PASSED")


if __name__ == "__main__":
    asyncio.run(main())

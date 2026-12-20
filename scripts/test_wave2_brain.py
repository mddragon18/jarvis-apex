#!/usr/bin/env python3
"""Focused Wave 2A verification suite (zero side-effects on live desktop/services)."""
from __future__ import annotations

import asyncio
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# ---- 1) Import Verification ----
import jarvis_agy.supervisor as agy_sup
import jarvis_audio.wake_arbiter as wake_arbiter
import jarvis_brain.alert_router as alert_router
import jarvis_brain.hermes_runs_adapter as hermes_adapter
import jarvis_brain.local_voice_session as lvs
import jarvis_brain.reflex_router as reflex_router
import jarvis_skydive.desktop_actions as desktop_actions
import jarvis_skydive.mcp_server as mcp_server


def test_reflex_router() -> None:
    router = reflex_router.ReflexRouter(api_key="test-key")

    cases = [
        ("undo", "system:undo", "undo"),
        ("undo that", "system:undo", "undo"),
        ("revert that", "system:undo", "undo"),
        ("silent mode", "mode:quiet_on", "tick"),
        ("quiet mode", "mode:quiet_on", "tick"),
        ("visual mode", "mode:quiet_on", "tick"),
        ("voice mode", "mode:quiet_off", "wake"),
        ("speak mode", "mode:quiet_off", "wake"),
        ("unmute jarvis", "mode:quiet_off", "wake"),
        ("HRS move to workspace two", "hypr:workspace:2", "tick"),
        ("Move to North Phase Three", "hypr:workspace:3", "tick"),
    ]
    for phrase, exp_action, exp_ack in cases:
        res = router.try_match_and_execute(phrase, dry_run=True)
        assert res.matched, f"Expected reflex match for {phrase!r}"
        assert res.action == exp_action, f"{phrase!r}: got {res.action!r}, expected {exp_action!r}"
        assert res.ack_key == exp_ack, f"{phrase!r}: got ack {res.ack_key!r}, expected {exp_ack!r}"

    compound = router.try_match_and_execute("undo that and open terminal", dry_run=True)
    assert not compound.matched, "Compound utterance must not match Tier-0 reflex"
    print("[PASS] ReflexRouter Wave 2A cases")


@dataclass
class _FakeSTTResult:
    text: str
    confidence: float = 0.93
    latency_ms: float = 12.0
    engine: str = "fake-stt"


class _FakeSTT:
    name = "fake-stt"

    def __init__(self, next_text: str = "") -> None:
        self.next_text = next_text
        self.calls = 0

    def refresh_keyterms(self, terms: list[str]) -> bool:
        return True

    def transcribe_partial_pcm16(self, pcm16: bytes, sample_rate: int = 16000) -> str:
        return self.next_text

    def transcribe_pcm16(self, pcm16: bytes, sample_rate: int = 16000) -> _FakeSTTResult:
        self.calls += 1
        return _FakeSTTResult(text=self.next_text)


class _FakePhonon:
    sample_rate = 24000
    micro_acks = {"tick": b"\x00\x01" * 100}

    def synth_pcm16(self, text: str) -> bytes:
        return b"\x01\x00" * max(240, len(text) * 40)


class _FakePlayer:
    def __init__(self) -> None:
        self.enqueued: list[bytes] = []
        self.aborts: int = 0
        self.is_playing: bool = False
        self.closed: bool = False

    def enqueue(self, pcm24: bytes, text_len: int = 0, on_progress=None) -> None:
        self.enqueued.append(pcm24)

    async def play_and_wait(self, pcm24: bytes, text_len: int = 0, on_progress=None, abort_check=None) -> bool:
        self.is_playing = True
        try:
            if on_progress is not None and text_len > 0:
                on_progress(text_len)
            await asyncio.sleep(0)
            return True
        finally:
            self.is_playing = False

    def abort(self, fade_ms: float = 12.0) -> float:
        self.aborts += 1
        self.is_playing = False
        return 0.5

    def close(self) -> None:
        self.closed = True


class _FakeResponse:
    def __init__(self, status_code: int = 200, json_body: dict | None = None, text: str = "") -> None:
        self.status_code = status_code
        self._json = json_body or {}
        self.text = text

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self) -> dict:
        return self._json


class _FakeStreamCtx:
    def __init__(self, lines: list[str]) -> None:
        self._lines = lines

    async def __aenter__(self) -> "_FakeStreamCtx":
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        return None

    def raise_for_status(self) -> None:
        return None

    async def aiter_lines(self):
        for ln in self._lines:
            yield ln


class _FakeAsyncClient:
    def __init__(self) -> None:
        self.posts: list[tuple[str, dict]] = []
        self.sse_lines: list[str] = []

    async def post(self, url: str, headers=None, json=None, timeout=None) -> _FakeResponse:
        self.posts.append((url, dict(json or {})))
        if url.endswith("/completions"):
            return _FakeResponse(200, {"choices": [{"text": "ok"}]})
        if url.endswith("/v1/runs"):
            return _FakeResponse(200, {"run_id": "run-test-1"})
        if url.endswith("/steer"):
            return _FakeResponse(200, {"status": "steered"})
        if url.endswith("/stop"):
            return _FakeResponse(200, {"status": "stopped"})
        return _FakeResponse(200, {})

    def stream(self, method: str, url: str, headers=None, timeout=None) -> _FakeStreamCtx:
        return _FakeStreamCtx(list(self.sse_lines))

    async def aclose(self) -> None:
        return None


async def test_hermes_adapter() -> None:
    adapter = hermes_adapter.HermesRunsVoiceAdapter(api_key="k", session_id="s-1")
    fake = _FakeAsyncClient()
    await adapter.aclose()
    adapter._client = fake  # type: ignore[assignment]

    # Ambient prefix + handoff note
    rid = await adapter.start_run(
        "explain this error",
        ambient_prefix="[dev=serpent|ws=2|win=kitty|sim=1.00|conf=0.95]",
        handoff_note="[Session rotated; recent context:\n- User: hi -> Jarvis: hello]",
    )
    assert rid == "run-test-1"
    sent_input = fake.posts[-1][1]["input"]
    assert sent_input.startswith("[dev=serpent|ws=2|win=kitty|sim=1.00|conf=0.95]")
    assert "[Session rotated;" in sent_input
    assert sent_input.endswith("explain this error")

    # Fallback default prefix when ambient_prefix omitted
    adapter.reset_active_run_state()
    assert adapter.active_run_id is None and not adapter.in_tool_call
    await adapter.start_run("ping", device_id="viper", active_window="Brave", sim=0.88, conf=0.91)
    assert fake.posts[-1][1]["input"].startswith("[dev=viper|win=Brave|sim=0.88|conf=0.91] ping")

    # mark_spoken_chars + spoken_prefix exact slicing
    adapter._accumulated_text = "Hello world, this is Jarvis speaking now."
    adapter._spoken_char_cursor = 0
    assert adapter.spoken_prefix == ""
    adapter.mark_spoken_chars(12)
    assert adapter.spoken_prefix == "Hello world,"
    adapter.mark_spoken_chars(999)
    assert adapter.spoken_prefix == "Hello world, this is Jarvis speaking now."

    # Speculative KV warmup: blocked while active_run_id != None
    assert await adapter.speculative_kv_warmup("switch to workspace two") is False
    adapter.reset_active_run_state()
    # Blocked when < 4 words
    assert await adapter.speculative_kv_warmup("only three words") is False
    # Succeeds on >= 4 words, then debounced for 1.0s
    assert await adapter.speculative_kv_warmup("check the build logs please") is True
    assert await adapter.speculative_kv_warmup("check the build logs right now") is False

    # Barge-in mid-tool -> steer
    adapter.active_run_id = "run-steer"
    adapter.in_tool_call = True
    res_steer = await adapter.handle_barge_in("use port 8080 instead")
    assert res_steer.action == "steered"
    assert adapter.active_run_id == "run-steer"

    # Barge-in during speech -> stop + capture spoken_prefix + reset state
    adapter.in_tool_call = False
    adapter._accumulated_text = "First part spoken. Second part unspoken."
    adapter._spoken_char_cursor = 18
    flushed = []
    res_stop = await adapter.handle_barge_in("wait stop", cancel_audio_cb=lambda: flushed.append(True))
    assert res_stop.action == "stopped"
    assert flushed == [True]
    assert res_stop.spoken_prefix == "First part spoken."
    assert adapter._pending_interrupt_prefix == "First part spoken."
    assert adapter.active_run_id is None
    print("[PASS] HermesRunsVoiceAdapter Wave 2A cases")


async def test_local_voice_engine() -> None:
    hud_events: list[dict[str, Any]] = []
    fake_stt = _FakeSTT("")
    fake_phonon = _FakePhonon()
    fake_player = _FakePlayer()
    fake_vad = lvs.SileroVAD()

    with patch("jarvis_brain.local_voice_session.send_hud", side_effect=lambda p: hud_events.append(p) or True), \
         patch("jarvis_brain.local_voice_session.list_shadow_windows", return_value=[{"address": "0x1", "class": "kitty", "title": "term"}]), \
         patch("jarvis_brain.local_voice_session.peek_undo", return_value={"id": "u1", "description": "Workspace 1 -> 2"}):
        engine = lvs.LocalVoiceTurnEngine(
            device_id="serpent",
            vad=fake_vad,
            stt=fake_stt,
            phonon=fake_phonon,  # type: ignore[arg-type]
            player=fake_player,  # type: ignore[arg-type]
            api_key="test-key",
        )
        fake_client = _FakeAsyncClient()
        await engine.adapter.aclose()
        engine.adapter._client = fake_client  # type: ignore[assignment]

        # Quiet mode toggle + earcon suppression
        assert engine.quiet_mode is False
        engine.play_earcon("wake")
        assert len(fake_player.enqueued) == 1
        assert engine.toggle_quiet_mode(True) is True
        engine.play_earcon("wake")
        assert len(fake_player.enqueued) == 1, "quiet_mode must suppress earcons"
        meta = engine.emit_status_meta()
        assert meta["type"] == "status_meta"
        assert meta["quiet_mode"] is True
        assert meta["shadow_count"] == 1
        assert meta["can_undo"] is True

        # Noise artifact ('D') with pre_transcript: zero STT decode, zero Hermes calls
        res_noise_idle = await engine.handle_utterance(
            b"\x00" * 3200,
            pre_transcript="D",
            voiced_ms=120.0,
            in_followup=False,
        )
        assert res_noise_idle is False
        assert fake_stt.calls == 0
        assert len(fake_client.posts) == 0

        res_noise_followup = await engine.handle_utterance(
            b"\x00" * 3200,
            pre_transcript="uh",
            voiced_ms=100.0,
            in_followup=True,
        )
        assert res_noise_followup is True, "Noise in follow-up must keep 15s window alive"
        assert len(fake_client.posts) == 0

        # Smart Card payload helper
        card_short = lvs.build_smart_card_payload("Done.", quiet_mode=False)
        assert card_short is None
        card_quiet = lvs.build_smart_card_payload("[SILENT] Saved to /tmp/out.txt", quiet_mode=True, undo_entry={"id": "u1"})
        assert card_quiet is not None
        assert card_quiet["body"] == "Saved to /tmp/out.txt"
        assert [a["id"] for a in card_quiet["actions"]] == ["copy", "undo"]

        # Session rotation handoff note
        engine._recent_exchanges.append(("check gpu", "0 MiB VRAM in use."))
        engine._turn_count = lvs.SESSION_MAX_TURNS
        old_sid = engine._session_id
        new_sid = engine.current_session_id()
        assert new_sid != old_sid or engine._pending_handoff_note != ""
        assert "0 MiB VRAM" in engine._pending_handoff_note

        # Hybrid inline text turn -> Hermes + Ambient Context + Smart Card
        fake_client.sse_lines = [
            "event: message.delta",
            'data: {"delta": "The file is at /home/md/Projects/jarvis-apex/README.md with 12 lines."}',
            "",
            "event: run.completed",
            "data: {}",
            "",
        ]
        hud_events.clear()
        with patch("jarvis_brain.local_voice_session.gather_ambient_context", return_value={
            "active_window": {"class": "kitty", "title": "zsh", "workspace": 2},
            "cursor": [100, 200],
            "workspaces_summary": "ws2:kitty",
            "terminal_context": {"cwd": "~/Projects/jarvis-apex", "branch": "main"},
            "primary_selection": "",
            "clipboard_preview": "",
            "cursor_element": None,
        }):
            ok_text = await engine.handle_text_turn("where is the readme")
        assert ok_text is True
        run_post = [p for u, p in fake_client.posts if u.endswith("/v1/runs")][-1]
        assert "cwd=~/Projects/jarvis-apex(main)" in run_post["input"]
        assert "Session rotated" in run_post["input"]
        assert any(e.get("type") == "card" for e in hud_events), "Expected Smart Card in quiet_mode"

        # Barge-in during tool call -> steer
        engine.toggle_quiet_mode(False)
        engine.adapter.active_run_id = "run-active-2"
        engine.adapter.in_tool_call = True
        fake_stt.next_text = "search only jarvis_brain"
        barge_res = await engine.handle_barge_in_utterance(b"\x00" * 6400, voiced_ms=600.0)
        assert barge_res == "steered"

        # Barge-in with halt word -> stopped
        engine.adapter.in_tool_call = False
        fake_stt.next_text = "stop"
        barge_stop = await engine.handle_barge_in_utterance(b"\x00" * 6400, voiced_ms=400.0)
        assert barge_stop == "stopped"

        # Barge-in with new command -> restarted (routes to reflex 'silent mode' here cleanly)
        engine.adapter.active_run_id = "run-active-3"
        engine.adapter._accumulated_text = "You have three pending tasks."
        engine.adapter._spoken_char_cursor = 15
        fake_stt.next_text = "silent mode"
        barge_restart = await engine.handle_barge_in_utterance(b"\x00" * 6400, voiced_ms=500.0)
        assert barge_restart == "restarted"
        assert engine.quiet_mode is True

        await engine.aclose()
    print("[PASS] LocalVoiceTurnEngine Wave 2A cases")


async def test_alert_router() -> None:
    fake_pw_call = [
        {
            "type": "PipeWire:Interface:Node",
            "info": {
                "state": "running",
                "props": {"media.class": "Stream/Input/Audio", "application.process.binary": "discord"},
            },
        }
    ]
    d_call = await alert_router.route_alert(
        "June",
        "Task complete",
        speak_text="Task complete",
        pw_dump_objects=fake_pw_call,
        active_win={"fullscreen": 0},
        dry_run=True,
    )
    assert d_call.suppressed is True and d_call.reason == "active_call:discord"

    d_game = await alert_router.route_alert(
        "June",
        "Task complete",
        speak_text="Task complete",
        pw_dump_objects=[],
        active_win={"fullscreen": 1, "class": "steam_app_1091500"},
        dry_run=True,
    )
    assert d_game.suppressed is True and d_game.reason == "fullscreen:steam_app_1091500"

    d_clear = await alert_router.route_alert(
        "June",
        "Tests passed",
        speak_text="Tests passed",
        pw_dump_objects=[],
        active_win={"fullscreen": 0, "class": "kitty"},
        dry_run=True,
    )
    assert d_clear.suppressed is False and d_clear.reason == "clear"
    assert "hud-card" in d_clear.delivered_channels
    assert "voice-announce" in d_clear.delivered_channels
    print("[PASS] alert_router Wave 2A cases")


async def test_mcp_and_skydive() -> None:
    tools = await mcp_server.mcp.list_tools()
    tool_names = {t.name for t in tools}
    required = {
        "jarvis_perceive",
        "jarvis_see_screen",
        "jarvis_annotate",
        "jarvis_locate_and_annotate",
        "jarvis_switch_workspace",
        "jarvis_move_window",
        "jarvis_launch_app",
        "jarvis_desktop_act",
        "jarvis_media_control",
        "jarvis_clear_overlay",
        "jarvis_shadow_exec",
        "jarvis_shadow_summon",
        "jarvis_shadow_banish",
        "jarvis_shadow_peek",
        "jarvis_undo",
        "jarvis_watch_screen",
        "jarvis_list_watchers",
        "jarvis_cancel_watcher",
        "jarvis_live_status",
        "jarvis_hud_card",
        "jarvis_recent_context",
        "jarvis_remind",
    }
    missing = required - tool_names
    assert not missing, f"Missing MCP tools: {missing}"

    sent_cards: list[dict] = []
    with patch("jarvis_skydive.mcp_server.send_hud", side_effect=lambda p: sent_cards.append(p) or True):
        res_raw = mcp_server.jarvis_hud_card(
            title="Build Ready",
            body="All 12 tests passed",
            code="pytest -q",
            open_path="/tmp/report.txt",
        )
        res = json.loads(res_raw)
        assert res["ok"] is True
        assert sent_cards[0]["type"] == "card"
        assert [a["id"] for a in sent_cards[0]["actions"]] == ["copy", "open_path"]

    recorded: list[tuple[str, str, dict]] = []
    with patch("jarvis_skydive.desktop_actions._hypr_json", side_effect=lambda sub: {"id": 1} if sub == "activeworkspace" else []), \
         patch("jarvis_skydive.desktop_actions._hypr_dispatch", return_value="ok"), \
         patch("jarvis_skydive.desktop_actions.record_undo", side_effect=lambda k, d, p: recorded.append((k, d, p)) or {}):
        sw = desktop_actions.switch_workspace_with_snapshot(3)
        assert sw["ok"] is True
        assert recorded and recorded[0][0] == "workspace_switch"
        assert recorded[0][2]["prev_workspace"] == 1

    print("[PASS] mcp_server + desktop_actions Wave 2A cases")


async def main() -> None:
    test_reflex_router()
    await test_hermes_adapter()
    await test_local_voice_engine()
    await test_alert_router()
    await test_mcp_and_skydive()
    print("\nALL WAVE 2A BRAIN TESTS PASSED!")


if __name__ == "__main__":
    asyncio.run(main())

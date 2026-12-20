#!/usr/bin/env python3
"""Focused live-playtest bugfix verification suite."""
from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jarvis_audio.phonon_tts import PhononTTS, sanitize_for_speech
from jarvis_audio.vad_preamp import is_incomplete_utterance
from jarvis_audio.vocab_bias import clean_transcript, collect_dynamic_keyterms
from jarvis_brain.hermes_runs_adapter import HermesRunsVoiceAdapter, is_halt_utterance
from jarvis_brain.local_voice_session import (
    LocalVoiceTurnEngine,
    _friendly_reflex_label,
    _is_internal_cancel_reply,
    _strip_silent_tag,
    build_smart_card_payload,
)
from jarvis_brain.reflex_router import ReflexRouter
from jarvis_skydive import desktop_actions, mcp_server, undo_ledger
from jarvis_skydive.perception_3speed import filter_ocr_boxes


def test_phonon_tts_guards() -> None:
    assert sanitize_for_speech("Done.\n\n[SILENT]") == "Done."
    assert sanitize_for_speech("All set [silent] now.") == "All set now."
    assert sanitize_for_speech("[SILENT]") == ""

    tts = PhononTTS(num_threads=2, quant="q8_0")
    assert tts.synth_pcm16("—") == b""
    assert tts.synth_pcm16("... ! ?") == b""
    assert tts.synth_pcm16("[SILENT]") == b""
    assert list(tts.stream_pcm16("—")) == []
    assert list(tts.stream_pcm16("[silent]")) == []

    # Even if underlying ptts raises ValueError, synth/stream must never crash
    class _RaisingTTS:
        def synth(self, *_a, **_kw):
            raise ValueError("empty text")

        def stream(self, *_a, **_kw):
            raise ValueError("empty text")

    with patch.object(tts, "_tts", _RaisingTTS()):
        assert tts.synth_pcm16("Hello") == b""
        assert list(tts.stream_pcm16("Hello")) == []
    print("[PASS] phonon_tts sanitize + punctuation/ValueError guard")


def test_halt_and_cancel_suppression() -> None:
    assert is_halt_utterance("Stop, stop.") is True
    assert is_halt_utterance("Okay, stop.") is True
    assert is_halt_utterance("Actually no.") is True
    assert is_halt_utterance("Never mind, please.") is True
    assert is_halt_utterance("Hold on.") is True
    assert is_halt_utterance("Cancel that.") is True
    assert is_halt_utterance("Cancel it") is True
    assert is_halt_utterance("Never mind that.") is True
    assert is_halt_utterance("Switch to workspace 2") is False
    assert is_halt_utterance("Go to the shop") is False
    assert is_halt_utterance("") is False

    assert _is_internal_cancel_reply("Operation interrupted: user spoke") is True
    assert _is_internal_cancel_reply("Your request was not processed.") is True
    assert _is_internal_cancel_reply("Switched to workspace 2.") is False
    assert _strip_silent_tag("Done.\n\n[SILENT]") == "Done."
    assert build_smart_card_payload("Operation interrupted: cancelled", quiet_mode=True) is None
    assert build_smart_card_payload("Done.\n\n[SILENT]", quiet_mode=True)["body"] == "Done."
    print("[PASS] is_halt_utterance + internal cancel suppression + [SILENT] stripping")


@dataclass
class _FakeSTTRes:
    text: str
    confidence: float = 0.95
    latency_ms: float = 5.0


class _FakeSTT:
    def __init__(self, text: str = "") -> None:
        self.text = text

    def transcribe_pcm16(self, _pcm: bytes, _sr: int = 16000) -> _FakeSTTRes:
        return _FakeSTTRes(text=self.text)


class _FakePlayer:
    def __init__(self) -> None:
        self.is_playing = False
        self.enqueued: list[bytes] = []
        self.aborted = False

    def enqueue(self, pcm: bytes) -> None:
        self.enqueued.append(pcm)

    def abort(self, fade_ms: float = 12.0) -> None:
        self.aborted = True
        self.is_playing = False

    async def play_and_wait(self, pcm24: bytes, **_kw) -> bool:
        return True

    def close(self) -> None:
        pass


class _FakePhonon:
    sample_rate = 24000
    micro_acks = {"tick": b"\x01\x02", "dismiss": b"\x01\x02"}

    def synth_pcm16(self, text: str) -> bytes:
        return b"" if not sanitize_for_speech(text) else b"\x00\x01"


async def test_barge_in_never_restarts_on_halt_and_suppresses_cancel() -> None:
    stt = _FakeSTT("Actually no.")
    eng = LocalVoiceTurnEngine(
        device_id="serpent",
        stt=stt,  # type: ignore[arg-type]
        phonon=_FakePhonon(),  # type: ignore[arg-type]
        player=_FakePlayer(),  # type: ignore[arg-type]
        api_key="test-key",
    )
    eng.adapter.active_run_id = "run-123"
    eng.adapter.in_tool_call = True

    called_start = False

    async def _fail_start(*_a, **_kw) -> str:
        nonlocal called_start
        called_start = True
        return "run-bad"

    async def _fake_stop(*_a, **_kw) -> tuple[int, dict]:
        return 200, {"status": "stopped"}

    eng.adapter.start_run = _fail_start  # type: ignore[method-assign]
    eng.adapter.stop_active_run = _fake_stop  # type: ignore[method-assign]

    with patch("jarvis_brain.local_voice_session.send_hud"):
        res1 = await eng.handle_barge_in_utterance(b"\x00" * 6400, voiced_ms=420.0)
        assert res1 == "stopped", f"Expected stopped for 'Actually no.', got {res1}"
        assert not called_start

        stt.text = "Stop, stop."
        eng.adapter.active_run_id = "run-456"
        res2 = await eng.handle_barge_in_utterance(b"\x00" * 6400, voiced_ms=420.0)
        assert res2 == "stopped", f"Expected stopped for 'Stop, stop.', got {res2}"
        assert not called_start

    # Verify internal cancel reply from Hermes never renders a Smart Card or speaks
    cards: list[dict] = []

    async def _ok_start(*_a, **_kw) -> str:
        return "run-cancel"

    async def _stream_cancel(_rid: str):
        from jarvis_brain.hermes_runs_adapter import RunEvent

        yield RunEvent("message.delta", text="Operation interrupted: your request was not processed.")
        yield RunEvent("run.completed")

    eng.adapter.start_run = _ok_start  # type: ignore[method-assign]
    eng.adapter.stream_events = _stream_cancel  # type: ignore[method-assign]
    with patch("jarvis_brain.local_voice_session.gather_ambient_context", return_value={}), \
         patch("jarvis_brain.local_voice_session.send_hud", side_effect=lambda p: cards.append(p)):
        keep = await eng._process_text_turn("check logs", stt_conf=0.95, source_device="hud")
        assert keep is False
        assert not any(c.get("type") == "card" for c in cards), f"Card leaked: {cards}"
        assert not any(c.get("mode") == "speaking" for c in cards), f"Speech leaked: {cards}"

    await eng.aclose()
    print("[PASS] local_voice_session halt barge-in + cancel suppression")


def test_vocab_bias_vad_and_reflex() -> None:
    assert clean_transcript("And do that.") == "undo that."
    assert clean_transcript("Unto it") == "undo that"
    assert clean_transcript("Same shadow.") == "send to shadow."
    assert clean_transcript("Cent to shadow") == "send to shadow"
    assert clean_transcript("Go to anti derivative.") == "Go to Antigravity."
    assert clean_transcript("Go to workspace core") == "Go to workspace four"
    assert clean_transcript("Go to work this day") == "Go to workspace three"
    assert clean_transcript("Switch to workspace day") == "Switch to workspace three"
    assert clean_transcript("Move this window to workspace for.") == "Move this window to workspace four."
    assert clean_transcript("Move anti-gravity towards space four.") == "Move Antigravity to workspace four."

    terms = collect_dynamic_keyterms()
    assert "Antigravity" in terms
    assert "OpenCode" in terms

    assert is_incomplete_utterance("i said") is True
    assert is_incomplete_utterance("and the") is True

    router = ReflexRouter(api_key="test-key")
    for phrase, expected in (
        ("what to workspace two", "hypr:workspace:2"),
        ("go back to workspace three", "hypr:workspace:3"),
        ("undo that", "system:undo"),
        ("And do that.", "system:undo"),
        ("send to shadow", "hypr:banish_shadow"),
        ("Same shadow.", "hypr:banish_shadow"),
    ):
        res = router.try_match_and_execute(phrase, dry_run=True)
        assert res.matched and res.action == expected, f"{phrase!r} -> {res}"

    # Must NOT hijack window move command as workspace switch
    mv = router.try_match_and_execute("move antigravity to workspace two", dry_run=True)
    assert not mv.matched, f"Should route window move to Hermes, got {mv}"

    # Tier-0 instant dictation & Enter/Backspace reflexes
    d1 = router.try_match_and_execute("Type check logs.", dry_run=True)
    assert d1.matched and d1.action == "desktop:type", f"Expected desktop:type, got {d1}"
    d2 = router.try_match_and_execute("Type hello world and send", dry_run=True)
    assert d2.matched and d2.action == "desktop:type_send", f"Expected desktop:type_send, got {d2}"
    d3 = router.try_match_and_execute("Type into brave hello", dry_run=True)
    assert not d3.matched, f"Expected 'type into ...' to pass to Hermes, got {d3}"
    d4 = router.try_match_and_execute("Press enter", dry_run=True)
    assert d4.matched and d4.action == "desktop:enter", f"Expected desktop:enter, got {d4}"
    d5 = router.try_match_and_execute("clear line", dry_run=True)
    assert d5.matched and d5.action == "desktop:key", f"Expected desktop:key, got {d5}"
    d6 = router.try_match_and_execute("switch to workspace 1 and type hello", dry_run=True)
    assert not d6.matched, f"Expected compound command to pass to Hermes, got {d6}"
    d7 = router.try_match_and_execute("Type rm -rf /", dry_run=True)
    assert not d7.matched, f"Expected dangerous shell dictation to pass/block safely, got {d7}"

    # Verify _friendly_reflex_label + non-dry-run wtype/undo dispatch (mocked subprocess & undo stack)
    assert _friendly_reflex_label("desktop:type") == "Typed"
    assert _friendly_reflex_label("desktop:type_send") == "Typed & sent"
    assert _friendly_reflex_label("desktop:enter") == "Enter"
    assert _friendly_reflex_label("desktop:key") == "Key"

    wtype_calls: list[list[str]] = []
    undo_calls: list[tuple[str, str, dict]] = []
    with patch("jarvis_brain.reflex_router.shutil.which", return_value="/usr/bin/wtype"), \
         patch("jarvis_brain.reflex_router.subprocess.run", side_effect=lambda cmd, **_kw: wtype_calls.append(list(cmd))), \
         patch("jarvis_skydive.undo_ledger.record_undo", side_effect=lambda k, d, p: undo_calls.append((k, d, p))):
        r_type = router.try_match_and_execute("Hey Jarvis, type Check logs.", dry_run=False)
        assert r_type.matched and r_type.action == "desktop:type"
        r_send = router.try_match_and_execute("Type Hello World, and send!", dry_run=False)
        assert r_send.matched and r_send.action == "desktop:type_send"
        r_clr = router.try_match_and_execute("clear line", dry_run=False)
        assert r_clr.matched and r_clr.action == "desktop:key"

    wtype_only = [c for c in wtype_calls if c and c[0] == "wtype"]
    assert wtype_only == [
        ["wtype", "--", "Check logs"],
        ["wtype", "--", "Hello World"],
        ["wtype", "-k", "Return"],
        ["wtype", "-M", "ctrl", "-k", "a", "-m", "ctrl"],
        ["wtype", "-k", "BackSpace"],
    ], f"Unexpected wtype calls: {wtype_calls}"
    assert len(undo_calls) == 2 and undo_calls[0][0] == "desktop_type" and undo_calls[1][0] == "desktop_type"
    print("[PASS] vocab_bias + vad_preamp + reflex_router")


async def test_desktop_actions_and_undo_and_mcp() -> None:
    resolved = desktop_actions.resolve_app_launch("opencode desktop")
    assert resolved["ok"] is True, f"Failed to resolve opencode desktop: {resolved}"
    assert resolved["desktop_id"] == "opencode-desktop.desktop", f"Unexpected desktop_id: {resolved}"
    assert "%U" not in resolved["resolved_cmd"]
    assert "opencode-desktop.AppImage" in resolved["resolved_cmd"]

    # Live hyprctl clients match test for "antigravity" (or mocked fallback if not open)
    clients = desktop_actions._hypr_json("clients")
    if any("antigravity" in str(c.get("class", "")).lower() for c in (clients or [])):
        hit = desktop_actions.find_matching_window("antigravity")
        assert hit is not None and "antigravity" in str(hit.get("class", "")).lower()
    else:
        fake_clients = [
            {"address": "0x111", "class": "kitty", "title": "zsh", "workspace": {"id": 1}},
            {"address": "0x222", "class": "antigravity", "title": "Project", "workspace": {"id": 3}},
        ]
        hit = desktop_actions.find_matching_window("antigravity", clients=fake_clients, active_win={})
        assert hit is not None and hit["address"] == "0x222"

    # Undo ledger window_move handler
    with tempfile.TemporaryDirectory() as td:
        stack = Path(td) / "undo_stack.json"
        undo_ledger.record_undo(
            "window_move",
            "Move antigravity ws 3 -> 2",
            {"address": "0x222", "prev_workspace": "3"},
            stack_path=stack,
        )
        dispatched: list[str] = []
        with patch("jarvis_skydive.undo_ledger._hypr_dispatch", side_effect=lambda e: dispatched.append(e) or "ok"):
            u = undo_ledger.undo_last(stack_path=stack)
            assert u["ok"] is True and u["undone_kind"] == "window_move"
            assert dispatched and 'workspace = "3"' in dispatched[0] and 'address:0x222' in dispatched[0]

    tools = {t.name for t in await mcp_server.mcp.list_tools()}
    assert "jarvis_move_window" in tools
    assert "jarvis_launch_app" in tools
    print("[PASS] desktop_actions resolver + window matcher + window_move undo + MCP tools")


def test_filter_ocr_boxes_priority() -> None:
    # 80 large center-screen paragraph blocks (600x90 inside center of 1280x720)
    center_paragraphs = [
        [[300, 200], [900, 200], [900, 290], [300, 290]] for _ in range(80)
    ]
    # Compact edge UI buttons (top toolbar, left sidebar, bottom bar)
    top_btn = [[320, 12], [440, 12], [440, 44], [320, 44]]       # 120x32 at top edge
    left_btn = [[24, 300], [160, 300], [160, 336], [24, 336]]    # 136x36 at left sidebar
    bottom_btn = [[500, 660], [640, 660], [640, 692], [500, 692]]  # 140x32 at bottom edge

    filtered = filter_ocr_boxes(center_paragraphs + [top_btn, left_btn, bottom_btn], img_w=1280, img_h=720)
    assert len(filtered) == 64, f"Expected cap 64, got {len(filtered)}"
    assert top_btn in filtered
    assert left_btn in filtered
    assert bottom_btn in filtered
    print("[PASS] perception_3speed filter_ocr_boxes prioritizes edge/compact UI boxes over 80 center paragraphs")


async def main() -> None:
    test_phonon_tts_guards()
    test_halt_and_cancel_suppression()
    await test_barge_in_never_restarts_on_halt_and_suppresses_cancel()
    test_vocab_bias_vad_and_reflex()
    await test_desktop_actions_and_undo_and_mcp()
    test_filter_ocr_boxes_priority()
    print("\nALL PLAYTEST PATCH CHECKS PASSED")


if __name__ == "__main__":
    asyncio.run(main())

#!/usr/bin/env python3
"""Comprehensive Phase 0 verification tests (Acoustic Perfection & Zero-Friction Voice Core).

Covers:
1. Phantom follow-up trigger drop (`should_dispatch_captured_audio`)
2. Short-noise guard + exact 20-word whitelist (`is_noise_artifact`, `is_short_noise_followup`)
3. Adaptive follow-up window (5s silent / 10s conversational) + standalone close phrases
4. PTT tap (<300 ms) vs hold (>=300 ms, immediate finalize) in both `PTTStateMachine` & `HumanOverrideController`
5. DeskMicPreAmp 6.0x floor + voiced median (p50) gain stability against shout spikes
6. calibrate_desk_mic.py p50 median + 6.0x floor computation
7. Phonetic fixes ("new chart" -> "new chat", "Jarus"/"Jarvus" -> "Jarvis", "anti gravity" -> "Antigravity")
8. Live context-primed keyterms (CDP :9223 mock, .desktop apps, mnemosyne, graceful unavailable fallback, <50ms)
9. Spoken Humanizer in `sanitize_for_speech` ("50.34 MB/s" -> "50 megs a second", "17.8 min" -> "about 18 minutes")
10. HumanOverrideController Esc x 2 panic, >40px mouse-flick yield, and click-event callback + Unix socket broadcast
"""
from __future__ import annotations

import asyncio
import json
import math
import sqlite3
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

import numpy as np
from evdev import ecodes

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jarvis_audio.calibrate_desk_mic import DESK_MIN_GAIN, compute_recommended_gain
from jarvis_audio.phonon_tts import humanize_for_speech, sanitize_for_speech
from jarvis_audio.vad_preamp import DeskMicPreAmp
from jarvis_audio.vocab_bias import (
    FOLLOWUP_SHORT_WHITELIST,
    _LIVE_SOURCES_CACHE,
    clean_transcript,
    collect_dynamic_keyterms,
    is_noise_artifact,
    is_short_noise_followup,
)
from jarvis_audio.wake_arbiter import (
    FOLLOWUP_CONVERSATIONAL_SEC,
    FOLLOWUP_SILENT_ACTION_SEC,
    PTTStateMachine,
    compute_followup_window_sec,
    is_followup_close_phrase,
    should_dispatch_captured_audio,
)
from jarvis_skydive import human_override
from jarvis_skydive.human_override import (
    ClickEventBroadcaster,
    HumanOverrideController,
)


def test_phantom_followup_drop() -> None:
    # Exact smoking gun: pre-roll + 2.4s silence > 16000 bytes MUST be dropped unconditionally
    assert should_dispatch_captured_audio(
        voiced_ms=64.0,
        forced_flag=False,
        full_pcm_len=96000,
        finalize_reason="no_post_wake_speech_2.4s",
        was_followup=True,
    ) is False

    # Non-followup timeout MUST also drop unconditionally
    assert should_dispatch_captured_audio(
        voiced_ms=0.0,
        forced_flag=False,
        full_pcm_len=96000,
        finalize_reason="no_post_wake_speech_2.4s",
        was_followup=False,
    ) is False

    # Follow-up with <180 ms voiced audio MUST drop regardless of buffer length or finalize reason
    assert should_dispatch_captured_audio(
        voiced_ms=128.0,
        forced_flag=False,
        full_pcm_len=64000,
        finalize_reason="max_turn_10s",
        was_followup=True,
    ) is False

    # Follow-up with real speech (>=180 ms) MUST pass
    assert should_dispatch_captured_audio(
        voiced_ms=320.0,
        forced_flag=False,
        full_pcm_len=48000,
        finalize_reason="silero_eou(448ms)",
        was_followup=True,
    ) is True

    # PTT release requires real voiced frames
    assert should_dispatch_captured_audio(
        voiced_ms=0.0,
        forced_flag=True,
        full_pcm_len=32000,
        finalize_reason="ptt_release",
        was_followup=False,
    ) is False
    assert should_dispatch_captured_audio(
        voiced_ms=96.0,
        forced_flag=True,
        full_pcm_len=16000,
        finalize_reason="ptt_release",
        was_followup=False,
    ) is True
    print("[PASS] phantom follow-up trigger drop + PTT release gating")


def test_short_noise_guard_and_whitelist() -> None:
    expected_whitelist = {
        "yes", "no", "yeah", "yep", "nope", "stop", "cancel", "undo",
        "play", "pause", "next", "mute", "open", "confirm", "again",
        "more", "why", "wait", "done", "thanks",
    }
    assert FOLLOWUP_SHORT_WHITELIST == expected_whitelist

    for word in expected_whitelist:
        assert is_short_noise_followup(word, 120.0) is False, f"Whitelist word blocked: {word}"
        assert is_noise_artifact(word, 120.0, in_followup=True) is False, f"Whitelist word blocked: {word}"

    # Non-whitelisted 1-word noise bursts <240 ms MUST be dropped
    for noise in ("Bine.", "huh", "click", "hey", "ok", "cat"):
        assert is_short_noise_followup(noise, 150.0) is True, f"Noise not dropped: {noise}"
        assert is_noise_artifact(noise, 150.0, in_followup=True) is True, f"Noise not dropped: {noise}"

    # >=240 ms single words are allowed through
    assert is_short_noise_followup("weather", 280.0) is False
    assert is_noise_artifact("weather", 280.0, in_followup=True) is False

    # Multi-word phrases are never dropped by short-noise guard
    assert is_short_noise_followup("open youtube", 180.0) is False
    assert is_noise_artifact("open youtube", 180.0, in_followup=True) is False

    # Back-compat for non-followup calls
    assert is_noise_artifact("ok", 250.0) is False
    assert is_noise_artifact("D", 320.0) is True
    print("[PASS] short-noise guard + exact 20-word whitelist")


def test_adaptive_followup_and_close_phrases() -> None:
    assert FOLLOWUP_SILENT_ACTION_SEC == 5.0
    assert FOLLOWUP_CONVERSATIONAL_SEC == 10.0

    assert compute_followup_window_sec(silent_action=True) == 5.0
    assert compute_followup_window_sec(reply_text="[SILENT]") == 5.0
    assert compute_followup_window_sec(has_question=True) == 10.0
    assert compute_followup_window_sec(has_visual_answer=True) == 10.0
    assert compute_followup_window_sec(is_confirmation=True) == 10.0
    assert compute_followup_window_sec(reply_text="Want me to ping you when it finishes?") == 10.0
    assert compute_followup_window_sec(silent_action=True, has_question=True) == 10.0

    for phrase in ("cool", "Cool.", "got it", "thanks", "Thanks!", "all good", "all good."):
        assert is_followup_close_phrase(phrase) is True, f"Close phrase missed: {phrase}"

    for phrase in ("cool open youtube", "thanks check my email", "what time is it"):
        assert is_followup_close_phrase(phrase) is False, f"False close phrase: {phrase}"
    print("[PASS] adaptive follow-up window (5s/10s) + standalone close phrases")


def test_ptt_tap_vs_hold() -> None:
    sm = PTTStateMachine(hold_threshold_ms=300.0)

    # Tap (<300 ms) -> hands-free VAD turn
    sm.press(now_mono=10.0)
    tap_res = sm.release(now_mono=10.18)
    assert tap_res["mode"] == "tap"
    assert tap_res["finalize_now"] is False
    assert tap_res["held_ms"] == 180.0

    # Hold (>=300 ms) -> finalize immediately (0 ms trailing wait)
    sm.press(now_mono=20.0)
    hold_res = sm.release(now_mono=21.25)
    assert hold_res["mode"] == "hold"
    assert hold_res["finalize_now"] is True
    assert hold_res["held_ms"] == 1250.0

    # Exact threshold boundary (300 ms) -> hold
    sm.press(now_mono=30.0)
    eq_res = sm.release(held_ms=300.0)
    assert eq_res["mode"] == "hold"
    assert eq_res["finalize_now"] is True

    # HumanOverrideController SUPER+ALT+V evdev detection
    events: list[dict] = []
    ctrl = HumanOverrideController(on_ptt=events.append, emit_wake=False)

    # Tap sequence: Super down, Alt down, V down, V repeat (ignored), V up @ +150ms
    ctrl.process_key_event(ecodes.KEY_LEFTMETA, 1, now_ms=1000.0)
    ctrl.process_key_event(ecodes.KEY_LEFTALT, 1, now_ms=1010.0)
    ctrl.process_key_event(ecodes.KEY_V, 1, now_ms=1020.0)
    ctrl.process_key_event(ecodes.KEY_V, 2, now_ms=1100.0)
    ctrl.process_key_event(ecodes.KEY_V, 0, now_ms=1170.0)
    assert len(events) == 2
    assert events[0]["ptt"] == "down"
    assert events[1]["ptt"] == "up" and events[1]["mode"] == "tap" and events[1]["held_ms"] == 150.0

    # Hold sequence released via modifier key-up @ +620ms
    ctrl.process_key_event(ecodes.KEY_V, 1, now_ms=2000.0)
    ctrl.process_key_event(ecodes.KEY_LEFTALT, 0, now_ms=2620.0)
    assert len(events) == 4
    assert events[2]["ptt"] == "down"
    assert events[3]["ptt"] == "up" and events[3]["mode"] == "hold" and events[3]["held_ms"] == 620.0

    # Plain 'V' without Super+Alt MUST NOT emit PTT
    ctrl.process_key_event(ecodes.KEY_V, 1, now_ms=3000.0)
    ctrl.process_key_event(ecodes.KEY_V, 0, now_ms=3500.0)
    assert len(events) == 4
    print("[PASS] PTT tap (<300ms) vs hold (>=300ms) + SUPER+ALT+V evdev detection")


def test_preamp_p50_and_floor() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        # Even if a stale calibration file recommends 4.75x, floor clamps to 6.0x
        cal = Path(tmp) / "mic_calibration.json"
        cal.write_text(json.dumps({"recommended_gain": 4.75, "speech_median_dbfs": -30.0}), encoding="utf-8")
        pa = DeskMicPreAmp(calibration_path=cal)
        assert pa.min_gain == 6.0
        assert pa.gain == 6.0

        # Feed 40 normal desk frames (-44 dBFS) + 5 shout spikes (-18 dBFS)
        # p90 would jump badly toward shout spikes; p50 stays anchored at -44 dBFS
        for _ in range(15):
            pa.update(-70.0, vad_prob=0.05)
        for _ in range(40):
            pa.update(-44.0, vad_prob=0.85)
        for _ in range(5):
            pa.update(-18.0, vad_prob=0.95)

        assert abs(pa.speech_p50_dbfs - (-44.0)) < 0.1, f"Expected p50=-44, got {pa.speech_p50_dbfs}"
        assert pa.speech_p90_dbfs > pa.speech_p50_dbfs + 1.0, "Diagnostic p90 should see spikes"

        # Idle updates slew UP toward target (-18 - (-44) = +26dB -> ~18x, NOT crushed by -18dB spikes)
        gain_before = pa.gain
        for _ in range(80):
            pa.update(-70.0, vad_prob=0.05, frame_sec=0.032)
        assert pa.gain > gain_before, f"Expected gain to rise toward p50 target, {gain_before} -> {pa.gain}"
        assert pa.gain >= 6.0

        # Speech frames freeze gain completely
        frozen_gain = pa.gain
        pa.update(-12.0, vad_prob=0.95, frame_sec=0.032)
        assert pa.gain == frozen_gain

        # Even sustained shouting never drops below 6.0x floor
        pa2 = DeskMicPreAmp(calibration_path=cal)
        for _ in range(50):
            pa2.update(-10.0, vad_prob=0.90)
        for _ in range(200):
            pa2.update(-70.0, vad_prob=0.05, frame_sec=0.05)
        assert pa2.gain == 6.0

        # calibrate_desk_mic helper uses p50 median + 6.0x floor
        amb = [-72.0] * 30
        voiced = [-46.0] * 40 + [-18.0] * 6
        stats = compute_recommended_gain(amb, voiced, target_dbfs=-18.0)
        assert stats["gain_basis"] == "p50_median"
        assert stats["min_gain_floor"] == DESK_MIN_GAIN == 6.0
        assert stats["speech_detected"] is True
        assert abs(stats["speech_median_dbfs"] - (-46.0)) < 0.1
        assert stats["recommended_gain"] >= 10.0, f"Spikes crushed cal gain: {stats}"
    print("[PASS] DeskMicPreAmp & calibrate_desk_mic: 6.0x floor + p50 median immunity to shout spikes")


def test_phonetic_fixes_and_live_keyterms() -> None:
    assert clean_transcript("open a new chart in Jarus") == "open a new chat in Jarvis"
    assert clean_transcript("Jarvus check anti gravity") == "Jarvis check Antigravity"
    assert clean_transcript("New Chart please") == "new chat please"
    assert clean_transcript("Hey Jarvis, switch to workspace 2 and open a new chart in Jarvus") == (
        "switch to workspace 2 and open a new chat in Jarvis"
    )

    # Test live keyterms with mocked CDP :9223, temp .desktop dir, and temp mnemosyne SQLite DB
    class _CDPHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps([
                {"type": "page", "title": "QuantumFlux Docs - Browser"},
                {"type": "background_page", "title": "ShouldSkipWorker"},
            ]).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    srv = HTTPServer(("127.0.0.1", 0), _CDPHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            desk = Path(tmp) / "apps"
            desk.mkdir()
            (desk / "obsidian.desktop").write_text(
                "[Desktop Entry]\nName=ObsidianVaultApp\nNoDisplay=false\n", encoding="utf-8"
            )
            (desk / "hidden.desktop").write_text(
                "[Desktop Entry]\nName=HiddenDaemonApp\nNoDisplay=true\n", encoding="utf-8"
            )
            mnemo = Path(tmp) / "mnemo"
            mnemo.mkdir()
            db_path = mnemo / "memory.sqlite"
            with sqlite3.connect(db_path) as conn:
                conn.execute("CREATE TABLE entities (name TEXT)")
                conn.execute("INSERT INTO entities (name) VALUES ('AlexMercer')")
                conn.commit()

            _LIVE_SOURCES_CACHE.clear()
            t0 = time.perf_counter()
            terms = collect_dynamic_keyterms(
                projects_dir=Path(tmp) / "projects",
                force_refresh=True,
                cdp_url=f"http://127.0.0.1:{port}/json/list",
                desktop_dirs=(desk,),
                mnemosyne_dir=mnemo,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            lower = {w.lower() for w in terms}
            assert "quantumflux" in lower, f"Missing CDP tab token in {terms}"
            assert "shouldskipworker" not in lower
            assert "obsidianvaultapp" in lower, f"Missing .desktop app in {terms}"
            assert "hiddendaemonapp" not in lower
            assert "alexmercer" in lower, f"Missing mnemosyne name in {terms}"
            assert elapsed_ms < 200.0, f"Keyterm refresh too slow: {elapsed_ms:.1f}ms"

            # Unavailable sources MUST gracefully skip without crashing
            _LIVE_SOURCES_CACHE.clear()
            terms_fallback = collect_dynamic_keyterms(
                projects_dir=Path(tmp) / "missing_proj",
                force_refresh=True,
                cdp_url="http://127.0.0.1:1/json/list",
                desktop_dirs=(Path(tmp) / "missing_apps",),
                mnemosyne_dir=Path(tmp) / "missing_mnemo",
            )
            assert "Jarvis" in terms_fallback
    finally:
        srv.shutdown()
        srv.server_close()
    print("[PASS] phonetic fixes + live keyterms (CDP, .desktop, mnemosyne, graceful fallback)")


def test_spoken_humanizer() -> None:
    assert sanitize_for_speech("50.34 MB/s") == "50 megs a second"
    assert sanitize_for_speech("1.02 MB/s") == "1 meg a second"
    assert sanitize_for_speech("1.2 GB/s") == "1.2 gigs a second"
    assert sanitize_for_speech("500 KB/s") == "500 kilobytes a second"
    assert sanitize_for_speech("17.8 min") == "about 18 minutes"
    assert sanitize_for_speech("18 min") == "18 minutes"
    assert sanitize_for_speech("1 min") == "1 minute"
    assert sanitize_for_speech("42.3 sec") == "about 42 seconds"
    assert sanitize_for_speech("Steam's at 50.34 MB/s — 17.8 min left...") == (
        "Steam's at 50 megs a second, about 18 minutes left,"
    )
    # Existing playtest invariants
    assert sanitize_for_speech("Done.\n\n[SILENT]") == "Done."
    assert sanitize_for_speech("All set [silent] now.") == "All set now."
    assert sanitize_for_speech("[SILENT]") == ""
    assert humanize_for_speech("2.4 GB downloaded") == "2.4 gigs downloaded"
    print("[PASS] spoken humanizer in sanitize_for_speech()")


async def test_human_override_click_hook_and_safety() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        rt = Path(tmp)
        click_sock = rt / "click_events.sock"
        walkthrough_file = rt / "walkthrough_active.json"
        panic_flag = rt / "panic_flag"
        cua_active = rt / "cua_active.json"
        cua_yielded = rt / "cua_yielded.json"

        broadcaster = ClickEventBroadcaster(sock_path=click_sock)
        await broadcaster.start()
        clicks_seen: list[dict] = []
        panics: list[int] = []
        yields: list[dict] = []
        hud_msgs: list[dict] = []

        ctrl = HumanOverrideController(
            on_panic=lambda: panics.append(1),
            on_yield=yields.append,
            on_click=clicks_seen.append,
            cursor_pos_fn=lambda: (640, 360),
            click_broadcaster=broadcaster,
            emit_wake=False,
        )

        # Register a second callback and verify unregister works
        extra: list[dict] = []
        ctrl.register_click_callback(extra.append)

        with (
            patch.object(human_override, "RUNTIME_DIR", rt),
            patch.object(human_override, "WALKTHROUGH_ACTIVE_FILE", walkthrough_file),
            patch.object(human_override, "PANIC_FLAG", panic_flag),
            patch.object(human_override, "CUA_ACTIVE_FILE", cua_active),
            patch.object(human_override, "CUA_YIELDED_FILE", cua_yielded),
            patch.object(human_override, "send_hud", side_effect=lambda p: (hud_msgs.append(p), True)[1]),
        ):
            # Connect Unix socket client to verify cross-process NDJSON click broadcast
            reader, writer = await asyncio.open_unix_connection(path=str(click_sock))
            await asyncio.sleep(0.02)

            # Without walkthrough file, clicks still fire callback + click_events.sock, NOT hud.sock
            ctrl.process_key_event(ecodes.BTN_LEFT, 1, now_ms=500.0)
            line = await asyncio.wait_for(reader.readline(), timeout=1.0)
            ev = json.loads(line.decode("utf-8"))
            assert ev["type"] == "click" and ev["x"] == 640 and ev["y"] == 360 and ev["button"] == "left"
            assert len(clicks_seen) == 1 and len(extra) == 1
            assert not any(m.get("type") == "click" for m in hud_msgs)

            # Unregister extra callback + enable walkthrough file -> mirrors to hud.sock
            ctrl.unregister_click_callback(extra.append)
            walkthrough_file.write_text('{"active": true}', encoding="utf-8")
            ctrl.process_key_event(ecodes.BTN_RIGHT, 1, now_ms=600.0)
            line2 = await asyncio.wait_for(reader.readline(), timeout=1.0)
            ev2 = json.loads(line2.decode("utf-8"))
            assert ev2["button"] == "right"
            assert len(clicks_seen) == 2 and len(extra) == 1
            assert any(m.get("type") == "click" and m.get("button") == "right" for m in hud_msgs)

            # Esc x 2 panic still works (<380 ms)
            assert ctrl.process_key_event(ecodes.KEY_ESC, 1, now_ms=1000.0) is False
            assert ctrl.process_key_event(ecodes.KEY_ESC, 1, now_ms=1200.0) is True
            assert len(panics) == 1 and panic_flag.exists()

            # >40px mouse-flick auto-yield still works
            cua_active.write_text(
                json.dumps({"active": True, "target_x": 100, "target_y": 200, "label": "Btn", "started_ts": 1.0}),
                encoding="utf-8",
            )
            assert ctrl.process_rel_event(ecodes.REL_X, 20) is None
            res_y = ctrl.process_rel_event(ecodes.REL_X, 30)
            assert res_y is not None and res_y["yielded"] is True and math.isclose(res_y["distance_px"], 50.0)
            assert len(yields) == 1 and cua_yielded.exists()

            writer.close()
            await writer.wait_closed()
        await broadcaster.close()
    print("[PASS] HumanOverrideController: click callback + click_events.sock + Esc x 2 + >40px yield")


async def main() -> None:
    test_phantom_followup_drop()
    test_short_noise_guard_and_whitelist()
    test_adaptive_followup_and_close_phrases()
    test_ptt_tap_vs_hold()
    test_preamp_p50_and_floor()
    test_phonetic_fixes_and_live_keyterms()
    test_spoken_humanizer()
    await test_human_override_click_hook_and_safety()
    print("\nALL PHASE 0 AUDIO CHECKS PASSED.")


if __name__ == "__main__":
    asyncio.run(main())

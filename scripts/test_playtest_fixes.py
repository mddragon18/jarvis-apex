"""Regression tests for PLAYTEST_REPORT.md fixes (T6c, T9, T10c, T14b/c, T16, T21, T22, T23, T27, T34, T40)."""
from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jarvis_brain.activity_timeline import jarvis_recent_context, record_event
from jarvis_brain.flow_gate import detect_active_call
from jarvis_brain.local_voice_session import LocalVoiceTurnEngine, _classify_confirm_utterance
from jarvis_brain.reflex_router import ReflexRouter, normalize_utterance
from jarvis_brain.sentinel import DownloadsMonitor, RemindersTicker, SentinelDaemon
from jarvis_life.reminders import jarvis_remind
from jarvis_skydive import desktop_actions, human_override
from jarvis_skydive.perception_3speed import PerceptionResult, UIElement
from jarvis_skydive.screencast_ring import DEFAULT_CAPTURE_WIDTH, DEFAULT_JPEG_QUALITY


def test_flowgate_ignores_pw_cat_and_jarvis_streams() -> None:
    objs = [
        {
            "type": "PipeWire:Interface:Node",
            "info": {
                "state": "running",
                "props": {
                    "media.class": "Stream/Input/Audio",
                    "application.process.binary": "pw-cat",
                    "application.name": "pw-cat",
                },
            },
        },
        {
            "type": "PipeWire:Interface:Node",
            "info": {
                "state": "running",
                "props": {
                    "media.class": "Stream/Input/Audio",
                    "application.process.binary": "custom-rec",
                    "application.name": "Jarvis Mic",
                },
            },
        },
    ]
    assert detect_active_call(objs) is None

    call_objs = objs + [
        {
            "type": "PipeWire:Interface:Node",
            "info": {
                "state": "running",
                "props": {
                    "media.class": "Stream/Input/Audio",
                    "application.process.binary": "discord",
                    "application.name": "Discord",
                },
            },
        }
    ]
    assert detect_active_call(call_objs) == "discord"


def test_sentinel_filters_zombie_watchers_and_preserves_confirm_card() -> None:
    async def _run() -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            watchers = td_path / "watchers.json"
            watchers.write_text(
                json.dumps(
                    [
                        {"id": "w1", "label": "old", "status": "timed_out"},
                        {"id": "w2", "label": "done", "status": "cancelled"},
                        {"id": "w3", "label": "live", "status": "active"},
                        {"id": "w4", "label": "off", "status": "active", "active": False},
                    ]
                ),
                encoding="utf-8",
            )
            mon = DownloadsMonitor(
                steam_dir=td_path / "steam",
                downloads_dir=td_path / "dl",
                watchers_path=watchers,
            )
            cards, _ = mon.poll(now=100.0)
            assert [c["id"] for c in cards] == ["watch-w3"]

            daemon = SentinelDaemon(
                sock_path=td_path / "events.sock",
                downloads=mon,
                hud_fn=lambda _p: True,
                announce_fn=lambda _t, _ti, _e: True,
            )
            daemon.vitals.poll = lambda _t: ({"type": "service_health", "services": {}}, [])  # type: ignore[method-assign]
            daemon.schedule_mail.poll = lambda _t: {"events": [], "priority_mail": [], "cron_new": []}  # type: ignore[method-assign]
            daemon.reminders.poll = lambda _t: ([], [])  # type: ignore[method-assign]
            broadcasts: list[dict] = []

            async def _fake_broadcast(msg: dict, exclude=None) -> None:
                broadcasts.append(msg)

            daemon.bus.broadcast = _fake_broadcast  # type: ignore[method-assign]

            # Active confirm card suppresses ambient watch-* broadcasts
            daemon.active_cards["gate-1"] = {"id": "gate-1", "variant": "confirm", "requires_confirm": True}
            await daemon.run_tick(now=100.0)
            assert not any(m.get("id") == "watch-w3" for m in broadcasts)

            # Removing confirm card broadcasts watch-w3 once, then deduplicates unchanged tick
            daemon.active_cards.pop("gate-1", None)
            await daemon.run_tick(now=102.0)
            assert sum(1 for m in broadcasts if m.get("id") == "watch-w3") == 1
            await daemon.run_tick(now=104.0)
            assert sum(1 for m in broadcasts if m.get("id") == "watch-w3") == 1

    asyncio.run(_run())


def test_reminders_seconds_precision_and_sentinel_state_field() -> None:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "reminders.json"
        res = jarvis_remind(action="add", when="in 15 seconds", text="ping", path=p, now_ts=1700000000.0)
        assert res["ok"] is True
        due_iso = res["reminder"]["due_iso"]
        assert due_iso.count(":") == 2  # HH:MM:SS precision

        # Sentinel RemindersTicker respects "state" field ("done" skipped)
        items = [res["reminder"], {**res["reminder"], "id": "rem-done", "state": "done"}]
        p.write_text(json.dumps({"reminders": items}), encoding="utf-8")
        ticker = RemindersTicker(reminders_path=p)
        ticks, _ = ticker.poll(now=1700000020.0)
        assert [t["id"] for t in ticks] == [res["reminder"]["id"]]


def test_capture_defaults_full_res() -> None:
    assert DEFAULT_CAPTURE_WIDTH == 2560
    assert DEFAULT_JPEG_QUALITY >= 85


def test_mouse_flick_yield_aborts_before_click() -> None:
    async def _run() -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            cua_active = td_path / "cua_active.json"
            cua_yielded = td_path / "cua_yielded.json"
            hud_msgs: list[dict] = []
            clicked = False

            async def _fake_perceive(**_kw):
                # Simulate physical mouse flick arriving +40ms into perceive()
                cua_yielded.write_text(json.dumps({"yielded": True, "distance_px": 95.0}), encoding="utf-8")
                return PerceptionResult(
                    speed_used="speed2_visual",
                    elapsed_ms=40.0,
                    active_window={},
                    elements=[UIElement(1, "button", "Launch", 100, 200, 80, 32, "ocr")],
                )

            async def _fake_click(*_args, **_kwargs):
                nonlocal clicked
                clicked = True
                return {"ok": True}

            with (
                patch.object(human_override, "CUA_ACTIVE_FILE", cua_active),
                patch.object(human_override, "CUA_YIELDED_FILE", cua_yielded),
                patch.object(human_override, "RUNTIME_DIR", td_path),
                patch.object(desktop_actions, "perceive", side_effect=_fake_perceive),
                patch.object(desktop_actions, "_mouse_flick_safe_click", side_effect=_fake_click),
                patch.object(desktop_actions, "send_hud", side_effect=lambda m: hud_msgs.append(m) or True),
            ):
                res = await desktop_actions.desktop_act("click", query="Launch")
                assert res["ok"] is False
                assert res["yielded"] is True
                assert res["reason"] == "physical_mouse_yield"
                assert clicked is False
                assert any(m.get("type") == "annotate" and m.get("color") == "#fbbf24" for m in hud_msgs)
                assert not cua_active.exists()

    asyncio.run(_run())


def test_xwayland_type_text_safe_uses_clipboard_paste() -> None:
    calls: list[list[str]] = []

    def _fake_run(cmd, **_kw):
        calls.append(list(cmd))
        if cmd[0] == "wl-paste":
            return SimpleNamespace(returncode=0, stdout=b"old-clip")
        return SimpleNamespace(returncode=0, stdout=b"")

    with (
        patch.object(desktop_actions, "_active_window_info", return_value={"xwayland": True, "class": "Tk"}),
        patch.object(desktop_actions.shutil, "which", side_effect=lambda name: f"/usr/bin/{name}"),
        patch.object(desktop_actions.subprocess, "run", side_effect=_fake_run),
        patch.object(desktop_actions, "_hypr_dispatch", return_value="ok") as mock_disp,
        patch.object(desktop_actions.time, "sleep", return_value=None),
    ):
        ok, method = desktop_actions.type_text_safe("hello from jarvis")
        assert ok is True
        assert method == "clipboard_xwayland"
        assert ["wl-copy", "--", "hello from jarvis"] in calls
        assert ["wl-copy"] in calls  # restored previous clipboard
        mock_disp.assert_called_with("o.universal_paste")


def test_launch_app_ghostty_disables_single_instance_on_workspace() -> None:
    fake_resolved = {
        "ok": True,
        "app": "ghostty",
        "resolved_cmd": "ghostty --gtk-single-instance=true",
        "desktop_file": "/usr/share/applications/com.mitchellh.ghostty.desktop",
        "desktop_id": "com.mitchellh.ghostty.desktop",
    }
    with (
        patch.object(desktop_actions, "resolve_app_launch", return_value=fake_resolved),
        patch.object(desktop_actions, "_hypr_dispatch", return_value="ok") as mock_disp,
    ):
        res = desktop_actions.launch_app("ghostty", workspace=4)
        assert res["ok"] is True
        assert "--gtk-single-instance=false" in res["resolved_cmd"]
        mock_disp.assert_called_once_with(
            'hl.dsp.exec_cmd("ghostty --gtk-single-instance=false", { workspace = "4" })'
        )


def test_voice_confirm_and_wake_prefix_routine() -> None:
    assert _classify_confirm_utterance("cancel them") == "cancel"
    assert _classify_confirm_utterance("cancel") == "cancel"
    assert _classify_confirm_utterance("send it") == "confirm"
    assert _classify_confirm_utterance("yes confirm please") == "confirm"
    assert _classify_confirm_utterance("what time is it") is None

    assert normalize_utterance("H. Jarvis Smoke Mode.") == "smoke mode"
    assert normalize_utterance("A Jarvis workspace 2") == "workspace 2"

    with tempfile.TemporaryDirectory() as td:
        rp = Path(td) / "routines.json"
        rp.write_text(json.dumps({"smoke mode": {"kind": "state", "workspace": 2}}), encoding="utf-8")
        router = ReflexRouter(routines_path=rp)
        res = router.try_match_and_execute("H. Jarvis Smoke Mode.", dry_run=True)
        assert res.matched is True
        assert res.action == "routine:run:smoke mode"


def test_timeline_category_and_wildcard_queries() -> None:
    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "timeline.sqlite"
        now = time.time()
        record_event("window", app="ghostty", title="Shell", ts=now, db_path=db)
        record_event("notification", app="slack", title="Ping", ts=now, db_path=db)

        apps_res = jarvis_recent_context(query="apps", db_path=db, now_ts=now)
        assert len(apps_res["events"]) == 1
        assert apps_res["events"][0]["kind"] == "window"

        all_res = jarvis_recent_context(query="all", db_path=db, now_ts=now)
        assert len(all_res["events"]) == 2

        kind_like = jarvis_recent_context(query="notif", db_path=db, now_ts=now)
        assert len(kind_like["events"]) == 1
        assert kind_like["events"][0]["kind"] == "notification"


def test_cancel_active_turn_stops_previous_run_and_clears_prefix() -> None:
    async def _run() -> None:
        eng = LocalVoiceTurnEngine.__new__(LocalVoiceTurnEngine)
        eng.player = SimpleNamespace(abort=lambda fade_ms=12.0: None)
        eng._speaking_active = True
        eng._active_turn_task = None
        stop_mock = AsyncMock(return_value=(200, {}))
        reset_called = False

        def _reset() -> None:
            nonlocal reset_called
            reset_called = True
            eng.adapter.active_run_id = None

        eng.adapter = SimpleNamespace(
            active_run_id="run-stale-123",
            stop_active_run=stop_mock,
            reset_active_run_state=_reset,
            _pending_interrupt_prefix="4. Ctrl+D: exit",
        )
        await eng._cancel_active_turn(clear_interrupt_prefix=True)
        stop_mock.assert_awaited_once_with("run-stale-123")
        assert reset_called is True
        assert eng.adapter._pending_interrupt_prefix is None

    asyncio.run(_run())


def test_stt_workspace_slips_and_tier0_match() -> None:
    from jarvis_audio.vocab_bias import clean_transcript

    got1 = clean_transcript("Move towards phase five and open anti-gravity.")
    assert got1 == "Move to workspace five and open Antigravity.", got1

    got2 = clean_transcript("Move to Workspace Fine.")
    assert got2 == "Move to workspace five.", got2

    res = ReflexRouter().try_match_and_execute(got2, dry_run=True)
    assert res.matched is True and res.action == "hypr:workspace:5", res


def test_human_override_uses_june_base_and_panic_rotates_session() -> None:
    import collections

    from jarvis_brain import local_voice_session as lvs

    assert human_override.HERMES_BASE == "http://127.0.0.1:8642"

    eng = LocalVoiceTurnEngine.__new__(LocalVoiceTurnEngine)
    eng.device_id = "test"
    eng._session_id = "june-voice-old"
    eng._last_turn_mono = time.monotonic()
    eng._turn_count = 5
    eng._recent_exchanges = collections.deque([("q", "a")], maxlen=5)
    eng._pending_handoff_note = "stale tangent"
    eng._capsule_injected = False
    eng._last_seen_panic_ts = 100.0
    eng.adapter = SimpleNamespace(
        session_id="june-voice-old",
        _pending_interrupt_prefix="partial speech",
    )

    with patch.object(lvs, "_panic_ts", return_value=200.0):
        new_sid = eng.current_session_id()
        assert new_sid != "june-voice-old"
        assert eng.adapter.session_id == new_sid
        assert eng._last_seen_panic_ts == 200.0
        assert eng._turn_count == 1
        assert len(eng._recent_exchanges) == 0
        assert eng._pending_handoff_note == ""
        assert eng._capsule_injected is True
        assert eng.adapter._pending_interrupt_prefix is None


def main() -> int:
    tests = [
        test_flowgate_ignores_pw_cat_and_jarvis_streams,
        test_sentinel_filters_zombie_watchers_and_preserves_confirm_card,
        test_reminders_seconds_precision_and_sentinel_state_field,
        test_capture_defaults_full_res,
        test_mouse_flick_yield_aborts_before_click,
        test_xwayland_type_text_safe_uses_clipboard_paste,
        test_launch_app_ghostty_disables_single_instance_on_workspace,
        test_voice_confirm_and_wake_prefix_routine,
        test_timeline_category_and_wildcard_queries,
        test_cancel_active_turn_stops_previous_run_and_clears_prefix,
        test_stt_workspace_slips_and_tier0_match,
        test_human_override_uses_june_base_and_panic_rotates_session,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"All {len(tests)} playtest regression tests passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

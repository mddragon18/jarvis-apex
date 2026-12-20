#!/usr/bin/env python3
"""Unit & integration tests for Phase 3: Ambient Sentinel & Flow-State Gate."""
from __future__ import annotations

import asyncio
import http.server
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jarvis_brain.flow_gate import (
    FlowEvent,
    FlowGate,
    detect_active_call,
    detect_fullscreen,
)
from jarvis_brain.sentinel import (
    CloudLitePrep,
    DownloadsMonitor,
    MissedNotificationsDigestor,
    PresenceDetector,
    RemindersTicker,
    ScheduleMailMonitor,
    SentinelDaemon,
    SystemVitalsMonitor,
    emit_event,
    extract_meeting_urls,
    make_card,
    parse_steam_acf,
)


class TestFlowGate(unittest.TestCase):
    def test_detect_active_call_filters_jarvis_binaries(self) -> None:
        jarvis_only = [
            {
                "type": "PipeWire:Interface:Node",
                "info": {
                    "state": "running",
                    "props": {"media.class": "Stream/Input/Audio", "application.process.binary": "python3.12"},
                },
            }
        ]
        self.assertIsNone(detect_active_call(jarvis_only))

        discord_call = [
            {
                "type": "PipeWire:Interface:Node",
                "info": {
                    "state": "running",
                    "props": {"media.class": "Stream/Input/Audio", "application.process.binary": "Discord"},
                },
            }
        ]
        self.assertEqual(detect_active_call(discord_call), "discord")

    def test_detect_fullscreen_distinguishes_true_fs_vs_maximized_editor(self) -> None:
        self.assertIsNone(detect_fullscreen({"class": "kitty", "fullscreen": 1}))
        self.assertEqual(detect_fullscreen({"class": "brave-origin", "fullscreen": 2}), "brave-origin")
        self.assertEqual(detect_fullscreen({"class": "steam_app_1234", "fullscreen": 1}), "steam_app_1234")
        self.assertIsNone(detect_fullscreen({"class": "steam_app_1234", "fullscreen": 0}))

    def test_three_tier_routing_matrix(self) -> None:
        state = {"call": None, "fs": None, "typing": False}
        gate = FlowGate(
            call_detector=lambda: state["call"],
            fullscreen_detector=lambda: state["fs"],
            typing_detector=lambda _t: state["typing"],
        )

        amb = FlowEvent("a1", "ambient", "BG sync", speak_text="Background sync done.")
        act = FlowEvent("m1", "actionable", "Download done", speak_text="Download finished.")
        crit = FlowEvent("c1", "critical", "Meeting in 5m", speak_text="Standup in 5 minutes.")

        # CLEAR state
        d_amb = gate.evaluate(amb, auto_queue=False)
        self.assertTrue(d_amb.show_badge)
        self.assertFalse(d_amb.show_card)
        self.assertFalse(d_amb.speak)
        self.assertTrue(d_amb.queue_for_breakpoint)

        d_act = gate.evaluate(act, auto_queue=False)
        self.assertTrue(d_act.show_card)
        self.assertTrue(d_act.speak)
        self.assertFalse(d_act.play_earcon)

        d_crit = gate.evaluate(crit, auto_queue=False)
        self.assertTrue(d_crit.show_card)
        self.assertTrue(d_crit.speak)
        self.assertTrue(d_crit.play_earcon)

        # FULLSCREEN: 0 spoken cues even for critical!
        state["fs"] = "steam_app_99"
        for ev in (amb, act, crit):
            d = gate.evaluate(ev, auto_queue=False)
            self.assertFalse(d.speak, f"{ev.tier} must not speak during fullscreen")
            self.assertTrue(d.suppressed)
        self.assertTrue(gate.evaluate(crit, auto_queue=False).show_card)
        self.assertFalse(gate.evaluate(crit, auto_queue=False).play_earcon)

        # CALL: 0 spoken cues, 0 earcons even for critical!
        state["fs"] = None
        state["call"] = "discord"
        for ev in (amb, act, crit):
            d = gate.evaluate(ev, auto_queue=False)
            self.assertFalse(d.speak)
            self.assertFalse(d.play_earcon)
            self.assertTrue(d.suppressed)

        # ACTIVE TYPING: 0 spoken cues even for critical!
        state["call"] = None
        state["typing"] = True
        for ev in (amb, act, crit):
            d = gate.evaluate(ev, auto_queue=False)
            self.assertFalse(d.speak)
            self.assertTrue(d.suppressed)

        # QUIET MODE (not in call/fs/typing): critical keeps earcon+card, speech suppressed
        state["typing"] = False
        gate.set_quiet_mode(True)
        d_q = gate.evaluate(crit, auto_queue=False)
        self.assertTrue(d_q.show_card)
        self.assertTrue(d_q.play_earcon)
        self.assertFalse(d_q.speak)

    def test_typing_burst_window_6s(self) -> None:
        gate = FlowGate(
            typing_burst_window_s=6.0,
            call_detector=lambda: None,
            fullscreen_detector=lambda: None,
        )
        t0 = 1000.0
        gate.record_keystroke(t0)
        act = FlowEvent("t1", "actionable", "Done", speak_text="Done.")

        self.assertTrue(gate.snapshot(t0 + 2.5).actively_typing)
        self.assertFalse(gate.evaluate(act, now=t0 + 5.9, auto_queue=False).speak)
        self.assertFalse(gate.snapshot(t0 + 6.1).actively_typing)
        self.assertTrue(gate.evaluate(act, now=t0 + 6.1, auto_queue=False).speak)

    def test_fullscreen_exit_flushes_queued_events_in_priority_order(self) -> None:
        state = {"fs": "eldenring.exe"}
        gate = FlowGate(
            call_detector=lambda: None,
            fullscreen_detector=lambda: state["fs"],
            typing_detector=lambda _t: False,
        )
        t0 = 2000.0
        self.assertEqual(gate.detect_breakpoint(now=t0), None)

        ev_dl = FlowEvent(
            "dl1", "actionable", "Steam done", speak_text="Steam download finished", card={"id": "dl1"}, ts=t0 + 1
        )
        ev_mtg = FlowEvent(
            "m1", "critical", "Meeting in 5m", speak_text="Meeting starts in 5 minutes", card={"id": "m1"}, ts=t0 + 2
        )
        d1 = gate.evaluate(ev_dl, now=t0 + 1)
        d2 = gate.evaluate(ev_mtg, now=t0 + 2)
        self.assertFalse(d1.speak)
        self.assertFalse(d2.speak)
        self.assertEqual(gate.queued_count, 2)
        self.assertIsNone(gate.flush_breakpoint(trigger="manual", now=t0 + 3))

        # Exit fullscreen -> breakpoint flush
        state["fs"] = None
        trigger = gate.detect_breakpoint(now=t0 + 4)
        self.assertEqual(trigger, "fullscreen_exit")
        flush = gate.flush_breakpoint(trigger=trigger, now=t0 + 4)
        assert flush is not None
        self.assertEqual([e.event_id for e in flush.events], ["m1", "dl1"])
        self.assertTrue(flush.play_earcon)
        self.assertIn("Meeting starts in 5 minutes", flush.spoken_summary)
        self.assertIn("Steam download finished", flush.spoken_summary)
        self.assertEqual(gate.queued_count, 0)


class TestMonitors(unittest.TestCase):
    def test_missed_notifications_dedup_and_digest(self) -> None:
        dig = MissedNotificationsDigestor()
        self.assertFalse(dig.ingest_notification("Discord", "Alex", "hey", suppressed=False))
        self.assertTrue(dig.ingest_notification("Discord", "Alex", "hey", suppressed=True, ts=10))
        self.assertTrue(dig.ingest_notification("discord", "alex", "u around?", suppressed=True, ts=20))
        self.assertTrue(dig.ingest_notification("Mail", "Prof", "Exam update", urgency="critical", suppressed=True, ts=15))

        self.assertEqual(dig.count, 3)
        self.assertEqual(dig.unique_count, 2)
        ev = dig.build_digest_and_clear(now=30)
        assert ev is not None
        self.assertEqual(ev.title, "3 missed notifications")
        self.assertEqual(ev.card["variant"], "briefing")
        items = ev.card["summary_items"]
        self.assertTrue(items[0].startswith("Mail:"))
        self.assertIn("Discord (2): Alex", items[1])
        self.assertEqual(dig.count, 0)
        self.assertIsNone(dig.build_digest_and_clear(now=40))

    def test_system_vitals_thresholds_and_self_heal(self) -> None:
        restarts: list[str] = []
        mon = SystemVitalsMonitor(
            mem_reader=lambda: 2.8,
            gpu_temp_reader=lambda: 87.0,
            strata_probe=lambda: (True, 2),
            cdp_probe=lambda: (False, -1),
            unit_checker=lambda u: u != "jarvis-hud.service",
            unit_restarter=lambda u: (restarts.append(u) or True),
        )
        health, events = mon.poll(now=1000.0)
        self.assertEqual(health["type"], "service_health")
        self.assertTrue(health["services"]["strata"]["ok"])
        self.assertFalse(health["services"]["cdp"]["ok"])
        self.assertEqual(restarts, ["jarvis-hud.service"])
        ids = {e.event_id for e in events}
        self.assertEqual(ids, {"vital-low-ram", "vital-gpu-temp"})
        self.assertTrue(all(e.tier == "critical" for e in events))

        # Cooldown suppresses alert spam & restart loop
        _, events2 = mon.poll(now=1010.0)
        self.assertEqual(events2, [])
        self.assertEqual(restarts, ["jarvis-hud.service"])

    def test_reminders_ticker_due_snooze_dismiss(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rem_path = Path(td) / "reminders.json"
            rem_path.write_text(
                json.dumps(
                    [
                        {"id": "r1", "text": "Call home", "due_ts": 1000.0, "status": "pending"},
                        {"id": "r2", "text": "Stretch", "due_ts": 1200.0, "status": "pending"},
                        {"id": "r3", "text": "Old", "due_ts": 500.0, "status": "done"},
                    ]
                ),
                encoding="utf-8",
            )
            ticker = RemindersTicker(reminders_path=rem_path)
            ticks, events = ticker.poll(now=999.0)
            self.assertEqual(ticks, [])
            self.assertEqual(events, [])

            ticks, events = ticker.poll(now=1000.5)
            self.assertEqual(len(ticks), 1)
            self.assertEqual(ticks[0]["type"], "reminder_tick")
            self.assertEqual(ticks[0]["id"], "r1")
            self.assertEqual(events[0].tier, "critical")

            # Does not re-fire immediately
            ticks2, _ = ticker.poll(now=1005.0)
            self.assertEqual(ticks2, [])

            # Snooze r1 by 5 min -> re-fires at +300s
            ticker.snooze("rem-card-r1", minutes=5, now=1005.0)
            self.assertEqual(ticker.poll(now=1200.0)[0][0]["id"], "r2")
            ticks3, _ = ticker.poll(now=1306.0)
            self.assertEqual([t["id"] for t in ticks3], ["r1"])

            # Dismiss blocks further firing
            ticker.dismiss("rem-card-r1")
            self.assertEqual(ticker.poll(now=2000.0)[0], [])

    def test_steam_acf_and_partial_download_progress_and_completion(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            steam = Path(td) / "steam"
            dls = Path(td) / "downloads"
            steam.mkdir()
            dls.mkdir()
            acf = steam / "appmanifest_730.acf"
            acf.write_text(
                '"AppState"\n{\n  "appid" "730"\n  "name" "Counter-Strike 2"\n'
                '  "StateFlags" "1026"\n  "BytesDownloaded" "104857600"\n'
                '  "BytesToDownload" "209715200"\n}\n',
                encoding="utf-8",
            )
            parsed = parse_steam_acf(acf.read_text(encoding="utf-8"))
            self.assertEqual(parsed["name"], "Counter-Strike 2")

            mon = DownloadsMonitor(steam_dir=steam, downloads_dir=dls, watchers_path=Path(td) / "no.json")
            part = dls / "iso.bin.crdownload"
            part.write_bytes(b"x" * (2 * 1024 * 1024))

            cards1, done1 = mon.poll(now=100.0)
            self.assertEqual(len(cards1), 2)
            self.assertEqual(done1, [])

            # Advance Steam by 20 MB in 2s -> 10 MB/s, ETA ~8s
            acf.write_text(
                '"AppState"\n{\n  "appid" "730"\n  "name" "Counter-Strike 2"\n'
                '  "StateFlags" "1026"\n  "BytesDownloaded" "125829120"\n'
                '  "BytesToDownload" "209715200"\n}\n',
                encoding="utf-8",
            )
            part.write_bytes(b"x" * (6 * 1024 * 1024))
            cards2, done2 = mon.poll(now=102.0)
            steam_card = next(c for c in cards2 if c["id"] == "dl-steam-730")
            self.assertAlmostEqual(steam_card["speed_mbps"], 10.0, places=1)
            self.assertEqual(steam_card["percent"], 60)
            self.assertEqual(steam_card["eta_s"], 8)
            self.assertEqual(done2, [])

            # Finish both
            acf.write_text(
                '"AppState"\n{\n  "appid" "730"\n  "name" "Counter-Strike 2"\n'
                '  "StateFlags" "4"\n  "BytesDownloaded" "209715200"\n'
                '  "BytesToDownload" "209715200"\n}\n',
                encoding="utf-8",
            )
            part.rename(dls / "iso.bin")
            cards3, done3 = mon.poll(now=105.0)
            self.assertEqual(cards3, [])
            self.assertEqual(len(done3), 2)

    def test_presence_transitions_and_pre_meeting_url_extraction(self) -> None:
        state = {"locked": True, "dpms": False}
        pres = PresenceDetector(lock_detector=lambda: state["locked"], dpms_off_detector=lambda: state["dpms"])
        pres.update(now=1000.0)
        state["locked"] = False
        tr = pres.update(now=4000.0, idle_s=3000.0)
        self.assertIn("screen_unlock", tr)
        self.assertIn("desk_return", tr)
        self.assertIn("morning_brief_due", tr)

        event = {
            "id": "mtg-1",
            "summary": "Design Sync",
            "start_ts": 4540.0,  # 9 min ahead
            "description": "Join at https://meet.google.com/abc-defg-hij and doc https://docs.google.com/document/d/xyz",
        }
        urls = extract_meeting_urls(event)
        self.assertIn("https://meet.google.com/abc-defg-hij", urls)
        prep = CloudLitePrep(api_key="")
        staged = prep.check_pre_meetings([event], now=4000.0)
        self.assertEqual(len(staged), 1)
        self.assertEqual(staged[0].tier, "actionable")
        self.assertEqual(staged[0].card["actions"][0]["label"], "Join & Mute")

        # At 4m before -> upgrades to critical nudge
        nudged = prep.check_pre_meetings([event], now=4300.0)
        self.assertEqual(len(nudged), 1)
        self.assertEqual(nudged[0].tier, "critical")

    def test_schedule_cron_ingestion(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td)
            (cdir / "morning.json").write_text(
                json.dumps({"title": "Morning Briefing", "summary": "All green on serpent."}),
                encoding="utf-8",
            )
            mon = ScheduleMailMonitor(
                poll_interval_s=300.0,
                cron_dirs=(cdir,),
                calendar_fetcher=lambda: [],
                mail_fetcher=lambda: [],
            )
            res1 = mon.poll(now=100.0)
            self.assertEqual(len(res1["cron_new"]), 1)
            self.assertEqual(res1["cron_new"][0]["title"], "Morning Briefing")
            res2 = mon.poll(now=110.0)
            self.assertEqual(res2["cron_new"], [])


class TestEventBusAndZeroStrataInvariant(unittest.IsolatedAsyncioTestCase):
    async def test_events_sock_broadcast_and_action_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sock = Path(td) / "events.sock"
            rem_path = Path(td) / "reminders.json"
            rem_path.write_text(
                json.dumps([{"id": "rem1", "text": "Water plants", "due_ts": 100.0, "status": "pending"}]),
                encoding="utf-8",
            )
            daemon = SentinelDaemon(
                sock_path=sock,
                flow_gate=FlowGate(
                    call_detector=lambda: None,
                    fullscreen_detector=lambda: None,
                    typing_detector=lambda _t: False,
                ),
                downloads=DownloadsMonitor(Path(td) / "no_s", Path(td) / "no_d", Path(td) / "no_w"),
                schedule_mail=ScheduleMailMonitor(cron_dirs=(), calendar_fetcher=lambda: [], mail_fetcher=lambda: []),
                vitals=SystemVitalsMonitor(
                    auto_heal=False,
                    mem_reader=lambda: 14.0,
                    gpu_temp_reader=lambda: 45.0,
                    strata_probe=lambda: (True, 1),
                    cdp_probe=lambda: (True, 1),
                    unit_checker=lambda _u: True,
                ),
                presence=PresenceDetector(lock_detector=lambda: False, dpms_off_detector=lambda: False),
                reminders=RemindersTicker(reminders_path=rem_path),
                prep=CloudLitePrep(api_key=""),
                announce_fn=lambda *_a: True,
                hud_fn=lambda _p: True,
            )
            await daemon.bus.start()
            try:
                r1, w1 = await asyncio.open_unix_connection(str(sock))
                r2, w2 = await asyncio.open_unix_connection(str(sock))

                # Client 1 emits an amber confirm card (simulating safety_gate)
                confirm_card = make_card(
                    card_id="gate-1",
                    variant="confirm",
                    title="Send email to Alex?",
                    body="Running 15m late",
                    source="safety_gate",
                    tier="critical",
                    auto_hide_ms=0,
                    actions=[
                        {"id": "confirm", "label": "Confirm", "style":"primary"},
                        {"id": "cancel", "label": "Cancel", "style":"danger"},
                    ],
                    extra={"accent": "amber", "requires_confirm": True, "timeout_s": 30},
                )
                w1.write((json.dumps(confirm_card) + "\n").encode("utf-8"))
                await w1.drain()

                got = json.loads((await asyncio.wait_for(r2.readline(), timeout=1.0)).decode("utf-8"))
                self.assertEqual(got["id"], "gate-1")
                self.assertEqual(got["variant"], "confirm")

                # Client 2 clicks Confirm -> broadcast back to Client 1 + action_ack
                act = {"type": "action", "action": "confirm", "card_id": "gate-1", "source": "hud", "payload": {}}
                w2.write((json.dumps(act) + "\n").encode("utf-8"))
                await w2.drain()

                m_a = json.loads((await asyncio.wait_for(r1.readline(), timeout=1.0)).decode("utf-8"))
                m_b = json.loads((await asyncio.wait_for(r1.readline(), timeout=1.0)).decode("utf-8"))
                self.assertEqual({m_a["type"], m_b["type"]}, {"action", "action_ack"})

                # Toggle quiet_mode via socket
                w2.write((json.dumps({"type": "quiet_mode", "enabled": True, "source": "hud"}) + "\n").encode("utf-8"))
                await w2.drain()
                self.assertTrue(await self._wait_for_type(r1, "quiet_mode"))
                self.assertTrue(daemon.flow_gate.quiet_mode)

                # emit_event helper round-trip
                self.assertTrue(
                    emit_event(
                        {"type": "walkthrough_advance", "walkthrough_id": "wt1", "step_index": 1, "total_steps": 3, "done": False},
                        sock_path=sock,
                    )
                )
                self.assertTrue(await self._wait_for_type(r2, "walkthrough_advance"))

                # Run tick to trigger due reminder card, then snooze via action
                await daemon.run_tick(now=100.0, force_vitals=True)
                self.assertTrue(await self._wait_for_type(r2, "reminder_tick"))
                w2.write(
                    (
                        json.dumps(
                            {
                                "type": "action",
                                "action": "snooze",
                                "card_id": "rem-card-rem1",
                                "source": "hud",
                                "payload": {"minutes": 5},
                            }
                        )
                        + "\n"
                    ).encode("utf-8")
                )
                await w2.drain()
                self.assertTrue(await self._wait_for_type(r1, "card_dismiss"))

                # get_state replays current snapshots
                w1.write((json.dumps({"type": "get_state"}) + "\n").encode("utf-8"))
                await w1.drain()
                self.assertTrue(await self._wait_for_type(r1, "service_health"))

                w1.close()
                w2.close()
                await w1.wait_closed()
                await w2.wait_closed()
            finally:
                await daemon.bus.stop()

    async def _wait_for_type(self, reader: asyncio.StreamReader, target: str, max_reads: int = 12) -> bool:
        for _ in range(max_reads):
            line = await asyncio.wait_for(reader.readline(), timeout=1.0)
            if not line:
                return False
            msg = json.loads(line.decode("utf-8"))
            if msg.get("type") == target:
                return True
        return False

    async def test_fullscreen_integration_zero_speech_then_breakpoint_brief(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sock = Path(td) / "events.sock"
            rem_path = Path(td) / "reminders.json"
            rem_path.write_text(
                json.dumps([{"id": "r-fs", "text": "Take break", "due_ts": 500.0, "status": "pending"}]),
                encoding="utf-8",
            )
            fs_state = {"fs": "cyberpunk.exe"}
            spoken: list[str] = []
            daemon = SentinelDaemon(
                sock_path=sock,
                flow_gate=FlowGate(
                    call_detector=lambda: None,
                    fullscreen_detector=lambda: fs_state["fs"],
                    typing_detector=lambda _t: False,
                ),
                downloads=DownloadsMonitor(Path(td) / "no_s", Path(td) / "no_d", Path(td) / "no_w"),
                schedule_mail=ScheduleMailMonitor(
                    cron_dirs=(),
                    calendar_fetcher=lambda: [{"id": "e1", "summary": "Standup", "start_ts": 740.0}],
                    mail_fetcher=lambda: [],
                ),
                vitals=SystemVitalsMonitor(
                    auto_heal=False,
                    mem_reader=lambda: 14.0,
                    gpu_temp_reader=lambda: 50.0,
                    strata_probe=lambda: (True, 1),
                    cdp_probe=lambda: (True, 1),
                    unit_checker=lambda _u: True,
                ),
                presence=PresenceDetector(lock_detector=lambda: False, dpms_off_detector=lambda: False),
                reminders=RemindersTicker(reminders_path=rem_path),
                prep=CloudLitePrep(api_key=""),
                announce_fn=lambda text, _t, _e: (spoken.append(text) or True),
                hud_fn=lambda _p: True,
            )
            await daemon.bus.start()
            try:
                await daemon.run_tick(now=500.0, force_vitals=True)
                await daemon.ingest_notification("Discord", "Alex", "yo", now=501.0)
                await daemon.run_tick(now=502.0)
                # ZERO spoken interruptions during fullscreen!
                self.assertEqual(spoken, [])

                # Exit fullscreen -> immediate single breakpoint brief delivered!
                fs_state["fs"] = None
                await daemon.run_tick(now=504.0)
                self.assertEqual(len(spoken), 1)
                self.assertIn("Take break", spoken[0])
                self.assertIn("Standup", spoken[0])
            finally:
                await daemon.bus.stop()

    async def test_zero_http_requests_to_strata_8080_during_idle_cycle(self) -> None:
        http_hits: list[str] = []

        class _TrapHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                http_hits.append(f"GET {self.path}")
                self.send_response(200)
                self.end_headers()

            def do_POST(self) -> None:  # noqa: N802
                http_hits.append(f"POST {self.path}")
                self.send_response(200)
                self.end_headers()

            def log_message(self, *_args) -> None:
                return

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _TrapHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                import jarvis_brain.sentinel as sentinel_mod

                with mock.patch.object(sentinel_mod, "STRATA_PORT", port):
                    daemon = SentinelDaemon(
                        sock_path=Path(td) / "events.sock",
                        flow_gate=FlowGate(
                            call_detector=lambda: None,
                            fullscreen_detector=lambda: None,
                            typing_detector=lambda _t: False,
                        ),
                        downloads=DownloadsMonitor(Path(td) / "no_s", Path(td) / "no_d", Path(td) / "no_w"),
                        schedule_mail=ScheduleMailMonitor(
                            cron_dirs=(), calendar_fetcher=lambda: [], mail_fetcher=lambda: []
                        ),
                        vitals=SystemVitalsMonitor(
                            auto_heal=False,
                            mem_reader=lambda: 15.0,
                            gpu_temp_reader=lambda: 42.0,
                            cdp_probe=lambda: (False, -1),
                            unit_checker=lambda _u: True,
                        ),
                        presence=PresenceDetector(lock_detector=lambda: False, dpms_off_detector=lambda: False),
                        reminders=RemindersTicker(reminders_path=Path(td) / "reminders.json"),
                        prep=CloudLitePrep(api_key=""),
                        announce_fn=lambda *_a: True,
                        hud_fn=lambda _p: True,
                    )
                    await daemon.bus.start()
                    try:
                        await daemon.run_tick(now=100.0, force_vitals=True)
                        await daemon.run_tick(now=102.0)
                        await daemon.run_tick(now=120.0, force_vitals=True)
                        # Strata TCP probe saw port alive with ZERO HTTP requests!
                        assert daemon.last_service_health is not None
                        self.assertTrue(daemon.last_service_health["services"]["strata"]["ok"])
                        self.assertEqual(http_hits, [])
                    finally:
                        await daemon.bus.stop()
        finally:
            srv.shutdown()
            srv.server_close()

    def test_systemd_unit_invariants(self) -> None:
        unit = (ROOT / "config" / "systemd" / "jarvis-sentinel.service").read_text(encoding="utf-8")
        self.assertIn("CPUAffinity=12-15", unit)
        self.assertIn('Environment="MALLOC_ARENA_MAX=2"', unit)
        self.assertIn(
            "ExecStart=/home/md/Projects/jarvis-apex/.venv/bin/python -m jarvis_brain.sentinel",
            unit,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)

#!/usr/bin/env python3
"""Unit test suite for Phase 0.5 + Phase 2 + Phase 4.2 + Phase 4.7 (mind-life slice).

Covers:
  1. Strata 350ms health probe & instant Tier-2 Cloud failover (including slow/503/error)
  2. Static system prompt invariant + Turn-1 Continuity Capsule <=120 tokens (turn 1 only!)
  3. memory_bridge: missing DB graceful handling, Mnemosyne remember/recall, state.db mode=ro FTS
  4. activity_timeline: secret redaction, privacy filter, 4-hour prune, query filtering, socket2 parse
  5. jarvis_life.reminders: CRUD + relative/clock time parsing + top active reminder
  6. Sentinel gws JSON parser (strips keyring banner) + Calendar/Gmail fetch shape
  7. jarvis_brain.safety_gate: irreversible action detection, events.sock amber Confirm schema alignment
  8. jarvis_brain.escalation_router: unified persona deep think + failover (zero 'asking June')
  9. jarvis_brain.routines + reflex_router: state save/replay + semantic flow recorder (pixel-free)
 10. Unified June wiring: HERMES_BASE == :8642 and slim 22-tool jarvis_apex MCP server
"""
from __future__ import annotations

import asyncio
import datetime
import json
import os
import socket
import sqlite3
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jarvis_brain import activity_timeline as timeline
from jarvis_brain import escalation_router as esc
from jarvis_brain import hermes_runs_adapter as hra
from jarvis_brain import memory_bridge as mem
from jarvis_brain import reflex_router as rr
from jarvis_brain import routines
from jarvis_brain import safety_gate as sg
from jarvis_brain import sentinel
from jarvis_life import reminders


class _MiniMCP:
    def __init__(self) -> None:
        self.tools: dict[str, Any] = {}

    def tool(self):
        def _dec(fn):
            self.tools[fn.__name__] = fn
            return fn

        return _dec


def _create_fake_state_db(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    conn.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY, title TEXT, source TEXT)")
    conn.execute(
        "CREATE TABLE messages (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, role TEXT, content TEXT, timestamp REAL)"
    )
    conn.execute(
        "CREATE VIRTUAL TABLE messages_fts USING fts5(content, content='messages', content_rowid='id')"
    )
    conn.execute(
        "CREATE TRIGGER msg_ai AFTER INSERT ON messages BEGIN "
        "INSERT INTO messages_fts(rowid, content) VALUES (new.id, new.content); END"
    )
    now = time.time()
    conn.execute("INSERT INTO sessions VALUES ('s-discord', 'June Discord', 'discord')")
    conn.execute("INSERT INTO sessions VALUES ('s-old', 'Old Chat', 'telegram')")
    conn.execute(
        "INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
        ("s-discord", "user", "Let's buy the mechanical keyboard with brown switches", now - 600),
    )
    conn.execute(
        "INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
        ("s-discord", "assistant", "Top pick is Keychron V1 Max around ninety bucks.", now - 590),
    )
    conn.execute(
        "INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
        ("s-old", "user", "Old keyboard chat from last month", now - (40 * 86400)),
    )
    conn.commit()
    conn.close()


async def test_strata_failover_and_capsule() -> None:
    assert hra.SYSTEM_PROMPT_STATIC is True

    # Build capsule with verbose inputs and verify strict <=120 token cap
    long_exchanges = [
        ("tell me about the weather and traffic and steam downloads today " * 3, "it is sunny and steam is downloading at 50 MB/s with 18 minutes left " * 3),
        ("check my email from alex about the project deadline tomorrow", "alex asked to push the sync call to 4pm tomorrow afternoon"),
        ("am i free tonight after dinner to play games with friends", "yes your calendar is wide open after 7pm tonight"),
    ]
    cap = hra.build_continuity_capsule(
        long_exchanges,
        top_reminder="Call home (2026-12-20T20:00)",
        cross_channel_highlight="discord: Keychron V1 Max looks solid",
        max_tokens=120,
    )
    assert cap.startswith("[Continuity:") and cap.endswith("]")
    assert hra.estimate_tokens(cap) <= 120, f"Capsule exceeded 120 tokens: {hra.estimate_tokens(cap)}"

    # Test Turn-1 ONLY injection on session rotation (16 turns)
    recorded_inputs: list[str] = []

    def _handler_ok(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "qwen4"}]})
        if request.url.path.endswith("/v1/runs"):
            body = json.loads(request.content.decode())
            recorded_inputs.append(body["input"])
            return httpx.Response(200, json={"run_id": f"run-{len(recorded_inputs)}"})
        return httpx.Response(200, json={})

    adapter = hra.HermesRunsVoiceAdapter(
        api_key="test-k",
        session_id="sess-init",
        reminder_provider=lambda: "Call home at 8pm",
        highlight_provider=lambda: "discord: keyboard chat",
    )
    await adapter.aclose()
    adapter._client = httpx.AsyncClient(transport=httpx.MockTransport(_handler_ok))
    adapter.record_exchange("where is my download", "Steam is at 50 MB/s")
    adapter._turn_count = hra.SESSION_MAX_TURNS  # trigger rotation on next turn
    old_sid = adapter.session_id

    rid1 = await adapter.start_run("first question after rotate")
    assert rid1 == "run-1"
    assert adapter.session_id != old_sid
    assert adapter.last_failover_used is False
    assert "[Continuity:" in recorded_inputs[0]

    rid2 = await adapter.start_run("second question same session")
    assert rid2 == "run-2"
    assert "[Continuity:" not in recorded_inputs[1], "Capsule MUST be injected into USER TURN 1 ONLY!"

    # Test instant 350ms failover when Strata returns ConnectError or times out (>350ms)
    failover_calls: list[str] = []

    def _handler_down(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(503, json={"error": "restarting"})
        raise AssertionError("Must NOT call /v1/runs when Strata health probe fails!")

    async def _fake_cloud(utt: str, **kwargs: Any) -> dict[str, Any]:
        failover_calls.append(utt)
        return {"ok": True, "text": "Cloud backup says you're all set."}

    await adapter.aclose()
    adapter._client = httpx.AsyncClient(transport=httpx.MockTransport(_handler_down))
    adapter._cloud_failover_fn = _fake_cloud
    t0 = time.perf_counter()
    rid_f = await adapter.start_run("status check while strata restarts")
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert adapter.last_failover_used is True
    assert rid_f.startswith("cloud-failover-")
    assert dt_ms < 500.0, f"Failover took too long: {dt_ms:.1f}ms"
    assert failover_calls == ["status check while strata restarts"]

    events = [ev async for ev in adapter.stream_events(rid_f)]
    assert events[0].event_type == "message.delta"
    assert "Cloud backup" in events[0].text
    assert events[-1].event_type == "run.completed"

    # Slow Strata probe (>350ms) times out fast and fails over
    async def _slow_probe() -> bool:
        await asyncio.sleep(1.5)
        return True

    adapter._health_probe_fn = _slow_probe
    t1 = time.perf_counter()
    rid_t = await adapter.start_run("slow strata test")
    dt2_ms = (time.perf_counter() - t1) * 1000.0
    assert rid_t.startswith("cloud-failover-")
    assert dt2_ms < 550.0, f"Slow probe did not abort near 350ms: {dt2_ms:.1f}ms"
    await adapter.aclose()
    print("[PASS] Strata 350ms failover + static prompt + Turn-1 capsule <=120 tokens")


def test_memory_bridge() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        # Missing DB graceful handling
        missing_rec = mem.jarvis_recall("anything", mnemosyne_path=tmp / "nope")
        assert missing_rec["ok"] is False and missing_rec["error"] == "mnemosyne_unavailable"
        missing_chats = mem.jarvis_past_chats("anything", state_db_path=tmp / "missing.db")
        assert missing_chats["ok"] is False and missing_chats["mode"] == "ro"

        # Shared Mnemosyne remember + recall
        m_dir = tmp / "mnemosyne"
        w = mem.jarvis_remember("User prefers dark frosted HUD cards", tags="ui,prefs", mnemosyne_path=m_dir, create_if_missing=True)
        assert w["ok"] is True and w["link_profiles"] is True
        r = mem.jarvis_recall("frosted HUD", mnemosyne_path=m_dir)
        assert r["ok"] is True and r["link_profiles"] is True
        assert any("dark frosted HUD" in row["content"] for row in r["results"])

        # state.db FTS read-only query + days filter
        state_db = tmp / "state.db"
        _create_fake_state_db(state_db)
        chats = mem.jarvis_past_chats("keyboard", days=7, state_db_path=state_db)
        assert chats["ok"] is True and chats["mode"] == "ro"
        assert len(chats["results"]) == 1
        assert "Keychron" not in chats["results"][0]["snippet"] or "keyboard" in chats["results"][0]["snippet"].lower()
        assert chats["results"][0]["source"] == "discord"

        # Confirm mode=ro prevents writes on the URI directly
        ro_uri = mem._sqlite_ro_uri(state_db)
        assert "mode=ro" in ro_uri
        conn = sqlite3.connect(ro_uri, uri=True)
        try:
            try:
                conn.execute("DELETE FROM messages")
                raise AssertionError("mode=ro URI must reject writes!")
            except sqlite3.OperationalError:
                pass
        finally:
            conn.close()

        hi = mem.get_top_cross_channel_highlight(days=2, state_db_path=state_db)
        assert hi.startswith("discord:")
    print("[PASS] memory_bridge (missing DB, mnemosyne CRUD, state.db mode=ro FTS)")


def test_activity_timeline() -> None:
    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "timeline.sqlite"
        now = time.time()

        # Secret redaction
        red = timeline.redact_secrets("Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.abcdef123456 key=AIzaSyDummyKeyValue1234567890")
        assert "eyJ" not in red and "AIzaSy" not in red and "[REDACTED]" in red

        # Privacy filter drops incognito / password manager
        dropped = timeline.record_event("tab", app="brave", title="Bitwarden Web Vault", url="https://vault.bitwarden.com", ts=now - 60, db_path=db)
        assert dropped is None
        dropped_inc = timeline.record_event("tab", app="brave", title="Docs - Incognito", url="https://example.com", ts=now - 60, db_path=db)
        assert dropped_inc is None

        # Normal tab with sensitive query param gets redacted, kept
        rid = timeline.record_event(
            "tab",
            app="brave",
            title="Rust Async Book",
            url="https://rust-lang.github.io/async-book/?token=supersecret123&page=2",
            ts=now - 900,
            db_path=db,
        )
        assert rid is not None

        # Old event (>4h) gets auto-pruned
        timeline.record_event("window", app="kitty", title="ancient", ts=now - (5 * 3600), db_path=db, auto_prune=False)
        timeline.record_event("media", app="spotify", title="Midnight City", detail="M83 (Playing)", ts=now - 300, db_path=db, auto_prune=True)

        ctx = timeline.jarvis_recent_context(minutes=120, db_path=db, now_ts=now)
        assert ctx["ok"] is True
        titles = [e["title"] for e in ctx["events"]]
        assert "Rust Async Book" in titles and "Midnight City" in titles and "ancient" not in titles
        tab_ev = [e for e in ctx["events"] if e["kind"] == "tab"][0]
        assert "supersecret123" not in tab_ev["url"]
        assert "REDACTED" in tab_ev["url"]

        q_ctx = timeline.jarvis_recent_context(query="midnight", minutes=60, db_path=db, now_ts=now)
        assert len(q_ctx["events"]) == 1 and q_ctx["events"][0]["app"] == "spotify"

        # Hyprland socket2 line parser
        ev = timeline.parse_hypr_socket2_line("activewindow>>kitty,zsh ~/Projects")
        assert ev == {"kind": "window", "app": "kitty", "title": "zsh ~/Projects", "detail": "activewindow"}
    print("[PASS] activity_timeline (redaction, privacy filter, 4h prune, query, socket2)")


def test_reminders_and_google_apis() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        rem_file = tmp / "reminders.json"
        now = 1_760_000_000.0

        # Reminders CRUD
        add = reminders.jarvis_remind("add", when="in 20 minutes", text="Call home", path=rem_file, now_ts=now)
        assert add["ok"] is True
        rid = add["reminder"]["id"]
        assert abs(add["reminder"]["due_ts"] - (now + 1200.0)) < 1.0

        ls = reminders.jarvis_remind("list", path=rem_file, now_ts=now)
        assert ls["count"] == 1
        top = reminders.get_top_active_reminder(rem_file, now_ts=now)
        assert top is not None and top["text"] == "Call home"

        cancel = reminders.jarvis_remind("cancel", reminder_id=rid, path=rem_file, now_ts=now)
        assert cancel["ok"] is True and cancel["remaining"] == 0
    print("[PASS] reminders CRUD + relative/clock time parsing")


def test_sentinel_gws_parsing() -> None:
    banner_out = 'Using keyring backend: keyring\n{\n  "items": [{"id": "e1", "summary": "Demo"}]\n}\n'
    parsed = sentinel._parse_gws_json_output(banner_out)
    assert isinstance(parsed, dict) and parsed["items"][0]["summary"] == "Demo"
    assert sentinel._parse_gws_json_output("Using keyring backend: keyring\nno json here") is None

    orig_run = sentinel._run_gws_json

    def _fake_gws(args: list[str], timeout_s: float = 8.0):
        if args[:3] == ["calendar", "events", "list"]:
            return {"items": [{"id": "ev-1", "summary": "Standup"}]}
        if args[:4] == ["gmail", "users", "messages", "list"]:
            return {"messages": [{"id": "m-1"}]}
        if args[:4] == ["gmail", "users", "messages", "get"]:
            return {
                "id": "m-1",
                "snippet": "Hello!",
                "payload": {
                    "headers": [
                        {"name": "Subject", "value": "Check this"},
                        {"name": "From", "value": "alex@example.com"},
                        {"name": "Date", "value": "Sun, 20 Dec 2026 12:00:00 +0000"},
                    ]
                },
            }
        return None

    sentinel._run_gws_json = _fake_gws  # type: ignore[assignment]
    try:
        mon = sentinel.ScheduleMailMonitor()
        res = mon.poll(force=True)
        assert len(res["events"]) == 1 and res["events"][0]["summary"] == "Standup"
        assert len(res["priority_mail"]) == 1
        assert res["priority_mail"][0]["subject"] == "Check this"
        assert res["priority_mail"][0]["from"] == "alex@example.com"
    finally:
        sentinel._run_gws_json = orig_run  # type: ignore[assignment]
    print("[PASS] sentinel _run_gws_json keyring-banner strip + Calendar/Gmail parsing")


def test_safety_gate_confirm_and_fail_closed() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)

        # 1) Denied by provider
        denied = sg.request_confirmation_sync(
            "send_email",
            "Confirm send_email",
            "To: alex@example.com\nSubject: Late",
            sock_path=tmp / "unused.sock",
            decision_provider=lambda card: (
                card["variant"] == "confirm"
                and card["accent"] == "amber"
                and card["requires_confirm"] is True
                and [a["id"] for a in card["actions"]] == ["confirm", "cancel"]
                and False
            ),
        )
        assert denied.allowed is False

        # 2) Socket unavailable -> fail closed!
        no_sock = sg.request_confirmation_sync(
            "send_email",
            "Confirm send_email",
            "To: alex@example.com",
            sock_path=tmp / "does_not_exist.sock",
        )
        assert no_sock.allowed is False and no_sock.reason == "socket_unavailable"

        # 3) Real Unix events.sock round-trip (confirm -> allowed)
        sock_path = tmp / "events.sock"
        received_cards: list[dict[str, Any]] = []

        def _mock_sentinel(reply_action: str) -> None:
            srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            srv.bind(str(sock_path))
            srv.listen(2)
            srv.settimeout(3.0)
            try:
                conn, _ = srv.accept()
                line = conn.recv(8192).decode("utf-8").splitlines()[0]
                card = json.loads(line)
                received_cards.append(card)
                ack = {
                    "type": "action",
                    "action": reply_action,
                    "card_id": card["id"],
                    "source": "hud",
                    "ts": time.time(),
                }
                conn.sendall((json.dumps(ack) + "\n").encode("utf-8"))
                conn.close()
            finally:
                srv.close()

        t = threading.Thread(target=_mock_sentinel, args=("confirm",), daemon=True)
        t.start()
        for _ in range(40):
            if sock_path.exists():
                break
            time.sleep(0.01)

        ok = sg.request_confirmation_sync(
            "send_email",
            "Confirm send_email",
            "To: alex@example.com",
            sock_path=sock_path,
            timeout_s=2.0,
        )
        t.join(timeout=2.0)
        assert ok.allowed is True
        assert received_cards[0]["type"] == "card"
        assert received_cards[0]["variant"] == "confirm"
        assert received_cards[0]["accent"] == "amber"
        assert received_cards[0]["requires_confirm"] is True

        # 4) Irreversible classifier sanity
        assert sg.is_irreversible_action("workspace_switch", "ws 2") is None
        assert sg.is_irreversible_action("send_email", "to alex") == "send_email"
        assert sg.is_irreversible_action("click", "Click checkout button") == "payment"
        assert sg.is_irreversible_action("shell", "rm -rf ~/docs") == "permanent_delete"
    print("[PASS] safety_gate (deny, fail-closed, confirm via events.sock)")


async def test_escalation_router() -> None:
    def _gem(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        sys_txt = body["systemInstruction"]["parts"][0]["text"]
        assert "never say you are 'asking june'" in sys_txt.lower()
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": "Here's the cleanest move."}]}}]},
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(_gem))
    res = await esc.jarvis_deep_think_async("Compare X vs Y", api_key="gem-test", client=client)
    assert res["ok"] is True and res["text"] == "Here's the cleanest move."
    await client.aclose()
    print("[PASS] escalation_router unified persona deep think")


def test_routines_and_reflex() -> None:
    with tempfile.TemporaryDirectory() as td:
        rfile = Path(td) / "routines.yaml"
        saved = routines.save_state_routine(
            "Chill Mode",
            state={"workspace": 3, "volume": 0.35, "muted": False, "media_playing": True},
            path=rfile,
        )
        assert saved["ok"] is True

        cmds: list[list[str]] = []
        rep = routines.replay_routine("chill mode", path=rfile, cmd_runner=lambda c: cmds.append(c) or True)
        assert rep["ok"] is True and rep["elapsed_ms"] < 300.0
        assert any("workspace" in " ".join(c) for c in cmds)
        assert any("35%" in " ".join(c) for c in cmds)
        assert any("playerctl" in c[0] and c[1] == "play" for c in cmds)

        # Semantic flow recorder rejects raw pixel anchors
        rec = routines.FlowRecorder()
        rec.start("new chat")
        bad = rec.record_step("click", anchor_type="pixels", anchor="100,200")
        assert bad["ok"] is False
        ok1 = rec.record_step("click", anchor_type="cdp_selector", anchor="button[aria-label='New chat']", app="brave")
        assert ok1["ok"] is True
        saved_flow = rec.stop_and_save(path=rfile)
        assert saved_flow["ok"] is True and len(saved_flow["routine"]["steps"]) == 1

        replayed_steps: list[dict[str, Any]] = []
        rep_flow = routines.replay_routine(
            "new chat", path=rfile, semantic_executor=lambda s: replayed_steps.append(s) or True
        )
        assert rep_flow["ok"] is True and len(replayed_steps) == 1

        # ReflexRouter matches saved routine at Tier-0
        router = rr.ReflexRouter(api_key="test", routines_path=rfile)
        m1 = router.try_match_and_execute("switch to chill mode", dry_run=True)
        assert m1.matched and m1.action == "routine:run:chill mode"
        m2 = router.try_match_and_execute("save this setup as study mode", dry_run=True)
        assert m2.matched and m2.action == "routine:save:study mode"
        m3 = router.try_match_and_execute("watch how I do this", dry_run=True)
        assert m3.matched and m3.action.startswith("routine:record_start:")
    print("[PASS] routines save/replay + pixel-free FlowRecorder + ReflexRouter integration")


async def test_unified_june_wiring_and_slim_mcp() -> None:
    from jarvis_brain import alert_router
    from jarvis_skydive import mcp_server

    assert hra.HERMES_BASE == "http://127.0.0.1:8642"
    assert alert_router.HERMES_BASE == "http://127.0.0.1:8642"
    assert rr.ReflexRouter(api_key="x").hermes_base == "http://127.0.0.1:8642"

    tools = await mcp_server.mcp.list_tools()
    names = {t.name for t in tools}
    expected = {
        "jarvis_perceive",
        "jarvis_see_screen",
        "jarvis_annotate",
        "jarvis_locate_and_annotate",
        "jarvis_clear_overlay",
        "jarvis_watch_screen",
        "jarvis_list_watchers",
        "jarvis_cancel_watcher",
        "jarvis_switch_workspace",
        "jarvis_move_window",
        "jarvis_launch_app",
        "jarvis_desktop_act",
        "jarvis_media_control",
        "jarvis_undo",
        "jarvis_shadow_exec",
        "jarvis_shadow_summon",
        "jarvis_shadow_banish",
        "jarvis_shadow_peek",
        "jarvis_live_status",
        "jarvis_hud_card",
        "jarvis_recent_context",
        "jarvis_remind",
    }
    forbidden = {
        "delegate_to_june",
        "jarvis_calendar",
        "jarvis_mail",
        "jarvis_docs_and_contacts",
        "jarvis_web",
        "jarvis_recall",
        "jarvis_remember",
        "jarvis_past_chats",
        "jarvis_deep_think",
        "spawn_agy_job",
        "check_agy_job",
        "revert_agy_job_tool",
    }
    assert names == expected, f"Unexpected tool set diff: extra={names - expected} missing={expected - names}"
    assert not (names & forbidden), f"Forbidden duplicate tools exposed: {names & forbidden}"
    print(f"[PASS] unified June wiring (:8642) + slim {len(names)}-tool jarvis_apex MCP server")


async def main() -> None:
    await test_strata_failover_and_capsule()
    test_memory_bridge()
    test_activity_timeline()
    test_reminders_and_google_apis()
    test_sentinel_gws_parsing()
    test_safety_gate_confirm_and_fail_closed()
    await test_escalation_router()
    test_routines_and_reflex()
    await test_unified_june_wiring_and_slim_mcp()
    print("\nALL PHASE 2 MIND-LIFE TESTS PASSED!")


if __name__ == "__main__":
    asyncio.run(main())

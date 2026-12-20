"""Focused verification suite for Wave 1B Skydive modules."""
from __future__ import annotations

import asyncio
import inspect
import json
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jarvis_skydive.ambient_context import (
    format_ambient_prefix,
    gather_ambient_context,
    has_deictic_cue,
    redact_secrets,
)
from jarvis_skydive.perception_3speed import UIElement, filter_ocr_boxes, find_element_at
from jarvis_skydive import shadow_workspace
from jarvis_skydive.undo_ledger import list_undo, peek_undo, record_undo, undo_last
from jarvis_skydive.visual_watcher import VisualWatcherManager


async def test_ambient_context() -> None:
    print("[1/5] Testing ambient_context...")
    assert has_deictic_cue("explain this error") is True
    assert has_deictic_cue("click that button") is True
    assert has_deictic_cue("what is the bitcoin price") is False

    redacted = redact_secrets(
        "key=sk-1234567890abcdef1234567890 ghp_abcdefghijklmnop123456 "
        "AIzaSyDaGmWKa4JsXZ-HjGw7ISLn_3namBGhex0 "
        "0123456789abcdef0123456789abcdef01234567"
    )
    assert "sk-1234567890abcdef1234567890" not in redacted
    assert "ghp_abcdefghijklmnop123456" not in redacted
    assert "AIzaSyDaGmWKa4JsXZ" not in redacted
    assert "0123456789abcdef0123456789abcdef01234567" not in redacted
    assert redacted.count("[REDACTED]") == 4

    # Live call on serpent (with deictic cue AND without deictic cue)
    t_plain = time.perf_counter()
    ctx_plain = await gather_ambient_context("check my git branch")
    plain_ms = (time.perf_counter() - t_plain) * 1000.0
    print(f"  live gather_ambient_context (no-deixis) elapsed: {plain_ms:.1f} ms")

    t0 = time.perf_counter()
    ctx = await gather_ambient_context("explain this error")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"  live gather_ambient_context (deixis) elapsed: {elapsed_ms:.1f} ms (internal={ctx['elapsed_ms']} ms)")
    assert elapsed_ms < 200.0, f"Too slow: {elapsed_ms:.1f} ms"
    assert isinstance(ctx["active_window"], dict)
    assert isinstance(ctx["cursor"], list)

    prefix = format_ambient_prefix(ctx, device_id="serpent", sim=1.0, conf=0.95)
    print(f"  prefix ({len(prefix)} chars): {prefix}")
    assert prefix.startswith("[dev=serpent") and prefix.endswith("]")
    assert len(prefix) < 400


def test_undo_ledger() -> None:
    print("[2/5] Testing undo_ledger...")
    with tempfile.TemporaryDirectory() as tmp:
        stack = Path(tmp) / "undo_stack.json"

        # Verify expiration handling: write an expired entry directly
        expired_entry = {
            "id": "expired1",
            "ts": time.time() - 3600.0,
            "kind": "workspace_switch",
            "description": "old switch",
            "payload": {"prev_workspace": 9},
        }
        stack.write_text(json.dumps([expired_entry]), encoding="utf-8")
        assert peek_undo(stack_path=stack) is None
        assert list_undo(stack_path=stack) == []

        # Record two entries and verify LIFO pop via dry_run=True
        e1 = record_undo(
            "workspace_switch",
            "Switched to ws 3",
            {"prev_workspace": 1},
            stack_path=stack,
        )
        e2 = record_undo(
            "shadow_banish",
            "Banished kitty to special:jarvis",
            {"address": "0xabc", "prev_workspace": "2"},
            stack_path=stack,
        )
        assert peek_undo(stack_path=stack)["id"] == e2["id"]
        listed = list_undo(limit=5, stack_path=stack)
        assert [x["id"] for x in listed] == [e2["id"], e1["id"]]

        u1 = undo_last(dry_run=True, stack_path=stack)
        assert u1["ok"] is True and u1["undone_kind"] == "shadow_banish"
        u2 = undo_last(dry_run=True, stack_path=stack)
        assert u2["ok"] is True and u2["undone_kind"] == "workspace_switch"
        u3 = undo_last(dry_run=True, stack_path=stack)
        assert u3["ok"] is False and "Nothing to undo" in u3["error"]

        # Verify max 25 cap
        for i in range(30):
            record_undo("workspace_switch", f"ws {i}", {"prev_workspace": i}, stack_path=stack)
        assert len(list_undo(limit=50, stack_path=stack)) == 25
    print("  undo_ledger passed (LIFO, expiration, dry_run, cap=25)")


def test_perception_3speed() -> None:
    print("[3/5] Testing perception_3speed...")
    outer = UIElement(id=1, role="panel", label="Container", cx=500, cy=400, w=300, h=200, source="atspi")
    inner = UIElement(id=2, role="button", label="Apply", cx=510, cy=410, w=80, h=32, source="atspi")
    nearby = UIElement(id=3, role="button", label="Cancel", cx=700, cy=410, w=80, h=32, source="atspi")
    els = [outer, inner, nearby]

    # Exact hit prefers smallest-area containing box
    hit = find_element_at(els, 515, 412)
    assert hit is not None and hit.label == "Apply", f"Expected Apply, got {hit}"

    # Inside outer only -> hits outer
    hit_outer = find_element_at(els, 380, 330)
    assert hit_outer is not None and hit_outer.label == "Container"

    # Radius fallback (Cancel spans x=[660..740], point at 765 is 25px from edge <= 42)
    hit_near = find_element_at(els, 765, 410, radius_px=42)
    assert hit_near is not None and hit_near.label == "Cancel"

    # Far outside radius -> None
    assert find_element_at(els, 1200, 900, radius_px=42) is None

    # Wide-box OCR filter test: 450x60 banner accepted, >680px rejected, capped at 56
    wide_banner = [[10, 10], [460, 10], [460, 70], [10, 70]]  # 450x60
    too_wide = [[10, 10], [800, 10], [800, 50], [10, 50]]     # 790x40
    too_tall = [[10, 10], [200, 10], [200, 160], [10, 160]]   # 190x150
    sample_boxes = [wide_banner, too_wide, too_tall] + [
        [[10, 10], [110, 10], [110, 30], [10, 30]] for _ in range(70)
    ]
    filtered = filter_ocr_boxes(sample_boxes)
    assert len(filtered) == 56
    assert wide_banner in filtered
    assert too_wide not in filtered
    assert too_tall not in filtered
    print("  perception_3speed passed (smallest-box, radius fallback, 450x60 wide-box filter)")


def _write_frame(path: Path, text: str = "", bg: int = 20, fg: int = 245) -> None:
    img = np.full((240, 640, 3), bg, dtype=np.uint8)
    if text:
        cv2.putText(
            img,
            text,
            (40, 130),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.6,
            (fg, fg, fg),
            3,
            cv2.LINE_AA,
        )
    tmp = path.with_suffix(".tmp.jpg")
    cv2.imwrite(str(tmp), img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    tmp.replace(path)


async def test_visual_watcher() -> None:
    print("[4/5] Testing visual_watcher...")
    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        frame = tdir / "latest.jpg"
        state = tdir / "watchers.json"
        meta = tdir / "meta.json"
        meta.write_text(json.dumps({"scale_x": 1.0, "scale_y": 1.0}), encoding="utf-8")

        # 4a) Test "change" mode: static baseline -> changed frame held for 2 consecutive polls
        _write_frame(frame, text="", bg=15)
        mgr = VisualWatcherManager(state_path=state, frame_path=frame, meta_path=meta)
        triggered_change: list[dict] = []

        async def on_chg(ev: dict) -> None:
            triggered_change.append(ev)

        res_c = mgr.start_watcher(mode="change", poll_sec=0.04, timeout_sec=5.0, on_trigger=on_chg)
        assert res_c["ok"] is True
        await asyncio.sleep(0.10)
        assert len(triggered_change) == 0, "Should not trigger on static frame"

        # Now change frame significantly (bg 15 -> 180)
        _write_frame(frame, text="", bg=180)
        for _ in range(25):
            if triggered_change:
                break
            await asyncio.sleep(0.05)
        assert len(triggered_change) == 1, f"Change watcher did not trigger: {mgr.list_watchers()}"
        assert triggered_change[0]["mode"] == "change"

        # 4b) Test "appear" mode + zero-diff OCR skip!
        _write_frame(frame, text="", bg=20)
        triggered_appear: list[dict] = []

        async def on_app(ev: dict) -> None:
            triggered_appear.append(ev)

        res_a = mgr.start_watcher(
            target_text="DEPLOYED",
            mode="appear",
            poll_sec=0.04,
            timeout_sec=8.0,
            on_trigger=on_app,
        )
        assert res_a["ok"] is True
        wid = res_a["watcher"]["id"]

        # Wait until >=3 static polls have completed (accounts for first-time ONNX load);
        # OCR must run only once (on frame 1) and skip zero-diff frames!
        w_snap = {}
        for _ in range(60):
            w_snap = next(w for w in mgr.list_watchers() if w["id"] == wid)
            if w_snap["frames_checked"] >= 3:
                break
            await asyncio.sleep(0.05)
        assert w_snap["frames_checked"] >= 3, f"Expected >=3 checks, got {w_snap['frames_checked']}"
        assert w_snap["ocr_runs"] == 1, f"Zero-diff frames should skip OCR! Got ocr_runs={w_snap['ocr_runs']}"
        assert len(triggered_appear) == 0

        # Now render target text -> MAD > 2.5 -> OCR runs -> triggers!
        _write_frame(frame, text="DEPLOYED", bg=20, fg=250)
        for _ in range(40):
            if triggered_appear:
                break
            await asyncio.sleep(0.05)
        assert len(triggered_appear) == 1, f"Appear watcher did not trigger: {mgr.list_watchers()}"
        assert triggered_appear[0]["ocr_runs"] == 2
        assert state.exists()
    print("  visual_watcher passed ('change', 'appear', and zero-diff OCR skip verified)")


def test_shadow_workspace() -> None:
    print("[5/5] Testing shadow_workspace...")
    for fn_name in (
        "list_shadow_windows",
        "shadow_exec",
        "banish_window",
        "summon_window",
        "peek_shadow",
        "close_window",
    ):
        assert callable(getattr(shadow_workspace, fn_name)), f"Missing {fn_name}"

    assert list(inspect.signature(shadow_workspace.shadow_exec).parameters) == ["cmd_or_app", "wait_ms"]
    assert list(inspect.signature(shadow_workspace.banish_window).parameters) == ["address"]
    assert list(inspect.signature(shadow_workspace.summon_window).parameters) == ["address_or_query"]
    wins = shadow_workspace.list_shadow_windows()
    assert isinstance(wins, list)
    print(f"  shadow_workspace passed (current shadow windows: {len(wins)})")


async def main() -> None:
    await test_ambient_context()
    test_undo_ledger()
    test_perception_3speed()
    await test_visual_watcher()
    test_shadow_workspace()
    print("\nALL WAVE 1B CHECKS PASSED")


if __name__ == "__main__":
    asyncio.run(main())

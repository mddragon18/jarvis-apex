"""Unit tests for Phase 1: 4-Speed Omniscient Eyes & Closed-Loop Self-Verifying Hands."""
from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import types
from pathlib import Path
from unittest.mock import AsyncMock, patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jarvis_skydive import action_verifier, ambient_context, cloud_vision, desktop_actions, mcp_server, native_readers
from jarvis_skydive.perception_3speed import PerceptionResult, UIElement, fuse_icons_with_ocr


def test_steam_acf_and_delta_eta() -> None:
    print("[1/9] Testing Steam .acf parsing + rolling byte delta ETA...")
    native_readers.reset_rate_caches()
    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        apps_dir = tdir / "steamapps"
        apps_dir.mkdir()
        log_file = tdir / "content_log.txt"

        total_b = 10 * 1024 * 1024 * 1024
        dl_1 = 4 * 1024 * 1024 * 1024
        dl_2 = dl_1 + 500 * 1024 * 1024  # +500 MiB in 10s = 50.0 MB/s

        acf_tmpl = """
        "AppState"
        {{
            "appid"       "1091500"
            "name"        "Cyberpunk 2077"
            "StateFlags"  "1026"
            "BytesToDownload" "{total}"
            "BytesDownloaded" "{dl}"
            "BytesToStage"    "{total}"
            "BytesStaged"     "{dl}"
        }}
        """
        mf = apps_dir / "appmanifest_1091500.acf"
        mf.write_text(acf_tmpl.format(total=total_b, dl=dl_1), encoding="utf-8")

        # Also add a fully installed game (should be skipped by default)
        (apps_dir / "appmanifest_620.acf").write_text(
            '"AppState" { "appid" "620" "name" "Portal 2" "StateFlags" "4" "BytesToDownload" "0" "BytesDownloaded" "0" }',
            encoding="utf-8",
        )

        # Fallback content log rate when only 1 sample exists
        log_file.write_text(
            "[2026-12-20 16:00:00] Current download rate: 400.0 Mbps\n",
            encoding="utf-8",
        )

        state: dict = {}
        r1 = native_readers.read_steam_downloads(
            steamapps_dir=apps_dir, download_log_path=log_file, state=state, now=1000.0
        )
        assert len(r1) == 1
        assert r1[0]["name"] == "Cyberpunk 2077"
        assert r1[0]["status"] == "downloading"
        assert r1[0]["progress_pct"] == 40.0
        assert r1[0]["speed_mbps"] == 50.0
        assert r1[0]["speed_source"] == "content_log"

        # Second sample 10s later with +500 MiB -> exact 50.0 MB/s from acf_delta
        mf.write_text(acf_tmpl.format(total=total_b, dl=dl_2), encoding="utf-8")
        r2 = native_readers.read_steam_downloads(
            steamapps_dir=apps_dir, download_log_path=log_file, state=state, now=1010.0
        )
        assert len(r2) == 1
        assert r2[0]["speed_source"] == "acf_delta"
        assert abs(r2[0]["speed_mbps"] - 50.0) < 0.01
        # Remaining = 5644 MiB / 50 MiB/s = 112.88 s -> ~1.9 min
        assert r2[0]["eta_s"] is not None and 110.0 < r2[0]["eta_s"] < 116.0
        assert r2[0]["eta_text"] == "1.9 min"

        # Graceful empty on nonexistent dir
        assert native_readers.read_steam_downloads(steamapps_dir=tdir / "missing") == []
    print("  passed")


def test_partial_browser_downloads() -> None:
    print("[2/9] Testing ~/Downloads partial file tracking + growth rate...")
    with tempfile.TemporaryDirectory() as tmp:
        dl_dir = Path(tmp)
        p1 = dl_dir / "ubuntu.iso.crdownload"
        p2 = dl_dir / "archive.tar.zst.part"
        done_file = dl_dir / "notes.txt"
        p1.write_bytes(b"a" * (10 * 1024 * 1024))
        p2.write_bytes(b"b" * (2 * 1024 * 1024))
        done_file.write_text("finished", encoding="utf-8")

        state: dict = {}
        r1 = native_readers.read_partial_downloads(downloads_dir=dl_dir, state=state, now=2000.0)
        assert len(r1) == 2
        names = {x["name"] for x in r1}
        assert names == {"ubuntu.iso", "archive.tar.zst"}

        # Grow p1 by 5 MiB over 2s -> 2.5 MB/s
        p1.write_bytes(b"a" * (15 * 1024 * 1024))
        r2 = native_readers.read_partial_downloads(downloads_dir=dl_dir, state=state, now=2002.0)
        u = next(x for x in r2 if x["name"] == "ubuntu.iso")
        assert abs(u["speed_mbps"] - 2.5) < 0.01
        assert u["status"] == "downloading"
        assert native_readers.read_partial_downloads(downloads_dir=dl_dir / "nope") == []
    print("  passed")


def test_privacy_shield() -> None:
    print("[3/9] Testing cloud_vision Privacy Shield...")
    # Password managers
    for cls in ("Bitwarden", "1password", "org.keepassxc.KeePassXC"):
        blocked, reason = cloud_vision.should_block_cloud_vision({"class": cls, "title": "Vault"})
        assert blocked, f"Expected {cls} to be blocked"
        assert "password_manager" in reason

    # Incognito / private window
    blocked, reason = cloud_vision.should_block_cloud_vision(
        {"class": "brave-origin", "title": "New Tab - Incognito"}
    )
    assert blocked and reason == "private_window"

    # Banking URL
    blocked, reason = cloud_vision.should_block_cloud_vision(
        {"class": "brave-origin", "title": "Dashboard"},
        url="https://www.chase.com/personal/banking",
    )
    assert blocked and "sensitive" in reason

    # User-flagged extra app
    blocked, reason = cloud_vision.should_block_cloud_vision(
        {"class": "my-secret-diary", "title": "Journal"},
        extra_blocked_apps=["my-secret-diary"],
    )
    assert blocked and "user_blocked" in reason

    # Normal safe window
    blocked, reason = cloud_vision.should_block_cloud_vision(
        {"class": "Antigravity", "title": "jarvis-apex — workspace"}
    )
    assert not blocked and reason == ""
    print("  passed")


async def test_cloud_vision_crop_and_coord_mapping() -> None:
    print("[4/9] Testing crop/resize JPEG + normalized coord mapping + locate_element...")
    # Create a 2560x1440 synthetic frame (stored at 1280x720 with scale_x=scale_y=2.0)
    frame = np.full((720, 1280, 3), 30, dtype=np.uint8)
    meta = {"scale_x": 2.0, "scale_y": 2.0, "logical_w": 2560, "logical_h": 1440}

    # Test active window crop: logical (400, 200, 1000, 600)
    active_win = {"class": "Antigravity", "title": "Jarvis", "at": [400, 200], "size": [1000, 600]}
    jpg, info = cloud_vision.prepare_crop_jpeg(frame, scope="active", active_win=active_win, meta=meta)
    assert len(jpg) > 500
    assert info["logical_x"] == 400.0 and info["logical_y"] == 200.0
    assert info["logical_w"] == 1000.0 and info["logical_h"] == 600.0
    assert max(info["img_w"], info["img_h"]) <= 1280

    # Test normalized box [ymin=250, xmin=500, ymax=350, xmax=600] -> center (550, 300) of crop
    mapped = cloud_vision.map_norm_box_to_monitor([250, 500, 350, 600], info)
    # x: 400 + 0.55*1000 = 950; y: 200 + 0.30*600 = 380
    assert mapped["cx"] == 950 and mapped["cy"] == 380
    assert mapped["w"] == 100 and mapped["h"] == 60

    # Test cursor 512x512 patch clamped cleanly at top-left corner
    _, cinfo = cloud_vision.prepare_crop_jpeg(frame, scope="cursor", cursor=[50, 40], meta=meta)
    assert cinfo["logical_x"] == 0.0 and cinfo["logical_y"] == 0.0
    assert abs(cinfo["logical_w"] - 512.0) <= 2.0 and abs(cinfo["logical_h"] - 512.0) <= 2.0

    # Test lasso ROI crop
    _, linfo = cloud_vision.prepare_crop_jpeg(frame, scope="lasso", roi=[100, 100, 600, 400], meta=meta)
    assert linfo["logical_x"] == 100.0 and linfo["logical_w"] == 600.0

    # Test resize cap on huge 3840x2160 input
    huge = np.zeros((2160, 3840, 3), dtype=np.uint8)
    _, hinfo = cloud_vision.prepare_crop_jpeg(huge, scope="screen", meta={"scale_x": 1.0, "scale_y": 1.0})
    assert max(hinfo["img_w"], hinfo["img_h"]) == 1280

    # Test locate_element parsing markdown-fenced JSON
    async def fake_gemini_loc(_jpg, _prompt, **_kw):
        return '```json\n{"box_2d": [100, 200, 200, 300], "label": "plus icon"}\n```'

    loc = await cloud_vision.locate_element(
        jpg, "plus icon", crop_info=info, _gemini_fn=fake_gemini_loc
    )
    assert loc is not None and loc["ok"] is True
    assert loc["cx"] == 400 + 250 and loc["cy"] == 200 + 90
    assert loc["method"] == "cloud_ground"

    # Test jarvis_see_screen privacy block vs allowed mocked response
    blocked_res = await cloud_vision.jarvis_see_screen(
        "what's here?",
        active_win={"class": "bitwarden", "title": "Vault"},
        _frame_loader=lambda: (frame, meta),
        _gemini_fn=AsyncMock(return_value="should not be called"),
    )
    assert blocked_res["ok"] is False and blocked_res["privacy_blocked"] is True

    ok_res = await cloud_vision.jarvis_see_screen(
        "what's here?",
        active_win=active_win,
        _frame_loader=lambda: (frame, meta),
        _gemini_fn=AsyncMock(return_value="You have Jarvis open."),
    )
    assert ok_res["ok"] is True and ok_res["answer"] == "You have Jarvis open."
    print("  passed")


def test_omniparser_ocr_fusion() -> None:
    print("[5/9] Testing OmniParser icon + RapidOCR label fusion...")
    ocr_els = [
        UIElement(id=1, role="text", label="Jarvis", cx=160, cy=100, w=80, h=24, source="ocr", confidence=0.95),
        UIElement(id=2, role="text", label="Settings", cx=500, cy=500, w=90, h=24, source="ocr", confidence=0.90),
        UIElement(id=3, role="text", label="FarText", cx=1800, cy=900, w=100, h=24, source="ocr", confidence=0.92),
    ]
    icon_els = [
        # Adjacent to 'Jarvis' (same row, edge dist = 120-16- (160-40) -> 16px)
        UIElement(id=1, role="icon", label="icon_1", cx=98, cy=100, w=24, h=24, source="icon", confidence=0.88),
        # Overlapping 'Settings'
        UIElement(id=2, role="icon", label="icon_2", cx=500, cy=500, w=96, h=28, source="icon", confidence=0.85),
        # Isolated icon with no nearby text
        UIElement(id=3, role="icon", label="icon_3", cx=900, cy=200, w=28, h=28, source="icon", confidence=0.80),
    ]

    fused = fuse_icons_with_ocr(ocr_els, icon_els)
    by_label = {el.label: el for el in fused}
    assert "Jarvis (icon)" in by_label
    assert by_label["Jarvis (icon)"].cx == 98 and by_label["Jarvis (icon)"].source == "icon_ocr"
    # Overlapping 'Settings' absorbed into icon_ocr with exact label
    settings_hits = [el for el in fused if el.label == "Settings"]
    assert len(settings_hits) == 1 and settings_hits[0].source == "icon_ocr"
    # Far OCR text and isolated icon preserved
    assert "FarText" in by_label
    assert "icon_3" in by_label
    # Sequential IDs
    assert [el.id for el in fused] == list(range(1, len(fused) + 1))
    print("  passed")


def test_action_verifier_diff() -> None:
    print("[6/9] Testing action_verifier before/after patch, title & DOM diffs...")
    img_a = np.full((720, 1280, 3), 25, dtype=np.uint8)
    img_b = img_a.copy()
    cv2.rectangle(img_b, (480, 340), (540, 400), (220, 220, 220), -1)

    win = {"address": "0x1", "title": "Jarvis", "class": "brave-origin"}
    meta = {"scale_x": 1.0, "scale_y": 1.0}

    s1 = action_verifier.capture_action_snapshot(500, 360, active_win=win, cdp_dom_count=100, frame_array=img_a, meta=meta)
    s_same = action_verifier.capture_action_snapshot(500, 360, active_win=win, cdp_dom_count=100, frame_array=img_a, meta=meta)
    s_patch = action_verifier.capture_action_snapshot(500, 360, active_win=win, cdp_dom_count=100, frame_array=img_b, meta=meta)
    s_dom = action_verifier.capture_action_snapshot(500, 360, active_win=win, cdp_dom_count=107, frame_array=img_a, meta=meta)
    s_title = action_verifier.capture_action_snapshot(
        500, 360, active_win={**win, "title": "New Chat"}, cdp_dom_count=100, frame_array=img_a, meta=meta
    )

    r_same = action_verifier.compare_snapshots(s1, s_same, method="omniparser")
    assert r_same["ok"] is True and r_same["verified_change"] is False and r_same["method"] == "omniparser"

    r_patch = action_verifier.compare_snapshots(s1, s_patch, method="omniparser")
    assert r_patch["verified_change"] is True and r_patch["signals"]["patch_changed"] is True

    r_dom = action_verifier.compare_snapshots(s1, s_dom, method="cdp")
    assert r_dom["verified_change"] is True and r_dom["signals"]["dom_delta"] == 7

    r_title = action_verifier.compare_snapshots(s1, s_title, method="atspi")
    assert r_title["verified_change"] is True and r_title["signals"]["window_changed"] is True
    print("  passed")


async def test_desktop_actions_self_heal_and_safety_gate() -> None:
    print("[7/9] Testing desktop_actions self-healing single cloud retry + safety gate hook...")
    fake_perc = PerceptionResult(
        speed_used="speed2_visual",
        elapsed_ms=42.0,
        active_window={"class": "Antigravity", "title": "Jarvis", "at": [0, 0], "size": [1280, 720]},
        elements=[UIElement(id=1, role="icon", label="plus icon", cx=120, cy=140, w=24, h=24, source="icon_ocr")],
    )
    click_calls: list[tuple[int, int]] = []

    async def fake_click(tx, ty, **_kw):
        click_calls.append((tx, ty))
        return {"ok": True, "x": tx, "y": ty}

    verify_seq = [
        {"ok": True, "verified_change": False, "method": "omniparser"},
        {"ok": True, "verified_change": True, "method": "cloud_ground"},
    ]
    verify_mock = AsyncMock(side_effect=verify_seq)
    snap_mock = AsyncMock(return_value=action_verifier.ActionSnapshot(tx=0, ty=0, patch_size=160))
    cloud_mock = AsyncMock(return_value={"ok": True, "cx": 260, "cy": 145, "label": "plus icon", "method": "cloud_ground"})

    with (
        patch.object(desktop_actions, "perceive", AsyncMock(return_value=fake_perc)),
        patch.object(desktop_actions, "_mouse_flick_safe_click", side_effect=fake_click),
        patch.object(desktop_actions, "capture_action_snapshot_async", snap_mock),
        patch.object(desktop_actions, "verify_action_change", verify_mock),
        patch.object(desktop_actions, "_cloud_ground_query", cloud_mock),
        patch.object(desktop_actions, "record_undo"),
    ):
        res = await desktop_actions.desktop_act("click", query="plus icon")

    assert click_calls == [(120, 140), (260, 145)], f"Expected local + 1 cloud retry, got {click_calls}"
    assert cloud_mock.await_count == 1
    assert res["ok"] is True and res["verified_change"] is True
    assert res["method"] == "cloud_ground" and res["retried_with_cloud"] is True

    # Test safety_gate hook using real jarvis_brain.safety_gate.request_confirmation signature
    fake_decision = types.SimpleNamespace(allowed=False, reason="cancelled")
    with patch("jarvis_brain.safety_gate.request_confirmation", AsyncMock(return_value=fake_decision)) as mock_gate:
        blocked = await desktop_actions.desktop_act("click", x=300, y=400, label="Place Order")
    assert blocked["ok"] is False and blocked.get("blocked_by_safety_gate") is True
    assert blocked.get("gate_reason") == "cancelled"
    assert mock_gate.await_count == 1
    print("  passed")


async def test_ambient_context_native_injection() -> None:
    print("[8/9] Testing ambient_context native download/media injection...")
    ctx = {
        "active_window": {"class": "Antigravity", "title": "jarvis-apex", "workspace": 2},
        "cursor": [500, 300],
        "native_status": 'dl="Cyberpunk 42% 50MB/s 18m"',
    }
    prefix = ambient_context.format_ambient_prefix(ctx)
    assert 'dl="Cyberpunk 42% 50MB/s 18m"' in prefix
    assert len(prefix) <= 380

    # Verify gather_ambient_context populates native_status cleanly
    with patch.object(ambient_context, "format_ambient_native_summary", return_value='dl="Test 50%"'):
        gathered = await ambient_context.gather_ambient_context("hello", include_cursor_element=False)
    assert gathered["native_status"] == 'dl="Test 50%"'
    print("  passed")


def test_mcp_server_tool_registration() -> None:
    print("[9/9] Testing mcp_server tool registration (jarvis_live_status + jarvis_see_screen)...")
    # Inspect registered tool names via MCPServer internals
    tool_names = set()
    if hasattr(mcp_server.mcp, "_tool_manager"):
        tool_names = set(mcp_server.mcp._tool_manager._tools.keys())
    elif hasattr(mcp_server.mcp, "list_tools"):
        tools = asyncio.run(mcp_server.mcp.list_tools())
        tool_names = {t.name for t in tools}
    assert "jarvis_live_status" in tool_names, f"Missing jarvis_live_status in {sorted(tool_names)}"
    assert "jarvis_see_screen" in tool_names, f"Missing jarvis_see_screen in {sorted(tool_names)}"

    # Call jarvis_live_status("system") and ("downloads") directly
    sys_out = json.loads(mcp_server.jarvis_live_status("system"))
    assert sys_out["ok"] is True and sys_out["kind"] == "system"
    dl_out = json.loads(mcp_server.jarvis_live_status("downloads"))
    assert dl_out["ok"] is True and dl_out["kind"] == "downloads"
    assert mcp_server._parse_roi_arg("10, 20, 300, 400") == [10, 20, 300, 400]
    assert mcp_server._parse_roi_arg("[1,2,3,4]") == [1, 2, 3, 4]
    print(f"  passed ({len(tool_names)} MCP tools registered)")


async def main() -> None:
    test_steam_acf_and_delta_eta()
    test_partial_browser_downloads()
    test_privacy_shield()
    await test_cloud_vision_crop_and_coord_mapping()
    test_omniparser_ocr_fusion()
    test_action_verifier_diff()
    await test_desktop_actions_self_heal_and_safety_gate()
    await test_ambient_context_native_injection()
    test_mcp_server_tool_registration()
    print("\nALL PHASE 1 EYES & HANDS TESTS PASSED")


if __name__ == "__main__":
    asyncio.run(main())

"""Strict tests for Visual Watcher upgrades:
1. _changed_pixel_ratio catches a ~2% bright text patch on a dark 1440p frame even when MAD < 6.0.
2. _ocr_contains_text matches pipe-separated OR keywords ("foo|passed|done" matching "Build Passed").
3. "settle" mode triggers cleanly after settle_sec of stillness following real frame activity.
"""
from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

import cv2
import numpy as np

from jarvis_skydive.visual_watcher import (
    CHANGE_RATIO_THRESHOLD,
    VisualWatcherManager,
    _changed_pixel_ratio,
    _ocr_contains_text,
)


def test_changed_pixel_ratio() -> None:
    a = np.zeros((1440, 2560), dtype=np.uint8)
    b = np.zeros((1440, 2560), dtype=np.uint8)
    # ~1.5% bright patch (e.g. a 4-line reply in a dark 1440p IDE window)
    b[600:710, 800:1300] = 220
    ratio = _changed_pixel_ratio(a, b, pixel_delta=18)
    mad = float(np.mean(cv2.absdiff(a, b)))
    assert ratio >= CHANGE_RATIO_THRESHOLD, f"Expected ratio >= {CHANGE_RATIO_THRESHOLD}, got {ratio}"
    assert mad < 6.0, f"Expected whole-image MAD < 6.0, got {mad}"
    print(f"  [PASS] _changed_pixel_ratio: ratio={ratio:.4f} (>= {CHANGE_RATIO_THRESHOLD}), MAD={mad:.2f} (< 6.0)")


def test_ocr_pipe_matching() -> None:
    img = np.ones((60, 320, 3), dtype=np.uint8) * 255
    cv2.putText(img, "Build Passed Successfully", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    found, ocr_text = _ocr_contains_text(img, "foo|passed|done")
    assert found, f"Expected pipe OR match, got ocr_text={ocr_text!r}"
    not_found, _ = _ocr_contains_text(img, "error|failed|crashed")
    assert not not_found, "Unexpected match on unrelated pipe keywords"
    print(f"  [PASS] _ocr_contains_text pipe OR match: ocr_text={ocr_text!r}")


async def test_settle_mode() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        frame_path = tmp / "frame.jpg"
        meta_path = tmp / "meta.json"
        state_path = tmp / "watchers.json"

        # Initial dark frame
        img = np.zeros((300, 400, 3), dtype=np.uint8)
        cv2.imwrite(str(frame_path), img)

        mgr = VisualWatcherManager(state_path=state_path, frame_path=frame_path, meta_path=meta_path)
        triggered: list[dict] = []

        async def on_trig(ev: dict) -> None:
            triggered.append(ev)

        res = mgr.start_watcher(
            target_text="",
            mode="settle",
            poll_sec=0.04,
            timeout_sec=3.0,
            settle_sec=0.18,
            on_trigger=on_trig,
        )
        assert res["ok"]

        # Wait for baseline frame, then simulate streaming activity, then stillness
        await asyncio.sleep(0.08)
        img[80:160, 60:240] = 220
        cv2.imwrite(str(frame_path), img)
        await asyncio.sleep(0.09)
        img[160:220, 60:240] = 180
        cv2.imwrite(str(frame_path), img)

        # Now leave frame still for > settle_sec
        for _ in range(25):
            if triggered:
                break
            await asyncio.sleep(0.05)

        mgr.cancel_watcher()
        assert len(triggered) == 1, f"Expected exactly 1 settle trigger, got {len(triggered)}"
        assert "settled" in triggered[0]["summary"].lower(), f"Unexpected summary: {triggered[0]}"
        print(f"  [PASS] settle mode triggered after activity -> stillness: {triggered[0]['summary']}")


if __name__ == "__main__":
    test_changed_pixel_ratio()
    test_ocr_pipe_matching()
    asyncio.run(test_settle_mode())
    print("\nALL WATCHER UPGRADE TESTS PASSED!")

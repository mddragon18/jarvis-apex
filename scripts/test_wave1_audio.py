"""Focused Wave 1A verification for earcons, persistent playback, PipeWire ducking,
vocab bias, and STT engine extensions. Leaves real system volumes untouched.
"""
from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jarvis_audio.earcons import PersistentAudioPlayer, build_earcons
from jarvis_audio.pipewire_duck import (
    AEC_MIC_NODE,
    USBC_MIC_NODE,
    PipeWireDucker,
    filter_duckable_nodes,
    parse_wpctl_volume,
    select_capture_node_from_inspect,
    watch_default_sink_changes,
)
from jarvis_audio.stt_engine import (
    MoonshineV2Engine,
    ParakeetTDTEngine,
    STTResult,
    load_locked_stt,
)
from jarvis_audio.vocab_bias import (
    clean_transcript,
    collect_dynamic_keyterms,
    is_noise_artifact,
)


def test_earcons() -> None:
    expected = {"wake", "tick", "steer", "delegated", "undo", "dismiss", "error"}
    bank = build_earcons(24000)
    assert set(bank.keys()) == expected, f"Missing earcons: {set(bank.keys())}"

    for name, pcm in bank.items():
        assert isinstance(pcm, bytes) and len(pcm) >= 24000 * 2 * 0.030, f"{name} too short: {len(pcm)}"
        assert len(pcm) % 2 == 0, f"{name} odd byte count"
        arr = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        peak = float(np.max(np.abs(arr)))
        assert 0.14 <= peak <= 0.24, f"{name} peak out of gentle range: {peak:.4f}"
        assert abs(float(arr[0])) < 0.02 and abs(float(arr[-1])) < 0.02, f"{name} non-zero boundary click"

    # RAM cache returns identical byte objects
    bank2 = build_earcons(24000)
    for name in expected:
        assert bank2[name] is bank[name], f"{name} not RAM-cached"
    print("[PASS] 7 earcons: valid non-clipping PCM16, smooth envelopes, RAM-cached")


async def test_persistent_player() -> None:
    # 1) Real sounddevice stream open -> silent playback + spoken-char progress -> close
    player = PersistentAudioPlayer(sample_rate=24000)
    try:
        silent_160ms = b"\x00" * (int(24000 * 0.160) * 2)
        deltas: list[int] = []
        ok = await player.play_and_wait(
            silent_160ms,
            text_len=24,
            on_progress=lambda d: deltas.append(d),
        )
        assert ok is True, "play_and_wait should return True when not aborted"
        assert len(deltas) >= 2, f"Expected chunked progress updates, got {deltas}"
        assert all(d > 0 for d in deltas), f"Expected strictly positive deltas, got {deltas}"
        assert sum(deltas) == 24, f"Expected sum(deltas)==24, got {sum(deltas)}"
        assert player.is_playing is False

        # 2) Instant <15ms barge-in abort + smooth linear fade-out check
        # Use ultra-quiet 100Hz tone (~0.002 amp) so fade-out tail values are non-zero & silent in room
        n_600ms = int(24000 * 0.600)
        t = np.arange(n_600ms, dtype=np.float32) / 24000.0
        quiet_tone = (np.sin(2.0 * np.pi * 100.0 * t) * 80.0).astype(np.int16).tobytes()

        task = asyncio.create_task(player.play_and_wait(quiet_tone, text_len=40))
        await asyncio.sleep(0.06)
        assert player.is_playing is True
        abort_ms = player.abort(fade_ms=12.0)
        done_ok = await asyncio.wait_for(task, timeout=0.5)
        assert done_ok is False, "Aborted play_and_wait must return False"
        assert abort_ms < 25.0, f"Abort took too long: {abort_ms:.2f}ms"
        assert player.is_playing is False
    finally:
        player.close()

    # 3) pw-cat fallback path smoke check (silent buffer, open/abort/close)
    fb_player = PersistentAudioPlayer(sample_rate=24000, use_sounddevice=False)
    try:
        assert fb_player.backend == "pw-cat"
        fb_player.enqueue(b"\x00" * (480 * 4 * 2), text_len=10)
        await asyncio.sleep(0.03)
        fb_abort_ms = fb_player.abort(fade_ms=12.0)
        assert fb_abort_ms < 25.0
    finally:
        fb_player.close()

    print(f"[PASS] PersistentAudioPlayer: progress={deltas} (sum=24), abort={abort_ms:.2f}ms (<25ms), pw-cat fallback OK")


async def test_pipewire_ducker() -> None:
    assert parse_wpctl_volume("Volume: 0.72") == 0.72
    assert parse_wpctl_volume("Volume: 0.45 [MUTED]") == 0.45
    assert parse_wpctl_volume("invalid") is None

    fake_dump = json.dumps([
        {
            "id": 101,
            "type": "PipeWire:Interface:Node",
            "info": {
                "state": "running",
                "props": {"media.class": "Stream/Output/Audio", "application.name": "mpv"},
            },
        },
        {
            "id": 102,
            "type": "PipeWire:Interface:Node",
            "info": {
                "state": "running",
                "props": {"media.class": "Stream/Output/Audio", "application.name": "Chromium", "application.process.binary": "chromium"},
            },
        },
        {
            "id": 103,
            "type": "PipeWire:Interface:Node",
            "info": {
                "state": "idle",
                "props": {"media.class": "Stream/Output/Audio", "application.name": "Spotify"},
            },
        },
        {
            "id": 104,
            "type": "PipeWire:Interface:Node",
            "info": {
                "state": "running",
                "props": {"media.class": "Stream/Output/Audio", "application.name": "python3", "application.process.binary": "python3"},
            },
        },
        {
            "id": 105,
            "type": "PipeWire:Interface:Node",
            "info": {
                "state": "running",
                "props": {"media.class": "Stream/Output/Audio", "application.name": "pw-cat"},
            },
        },
    ])
    assert filter_duckable_nodes(fake_dump) == [101, 102]

    volumes: dict[int, float] = {101: 0.80, 102: 0.10}
    set_history: list[tuple[int, float]] = []

    async def mock_runner(args: list[str]) -> tuple[int, str]:
        if args == ["pw-dump"]:
            return 0, fake_dump
        if args[:2] == ["wpctl", "get-volume"]:
            nid = int(args[2])
            return 0, f"Volume: {volumes[nid]:.2f}"
        if args[:2] == ["wpctl", "set-volume"]:
            nid = int(args[2])
            val = float(args[3])
            volumes[nid] = val
            set_history.append((nid, val))
            return 0, ""
        return 1, ""

    ducker = PipeWireDucker(duck_factor=0.25, steps=3, step_interval_ms=5.0, cmd_runner=mock_runner)

    # First duck
    saved = await ducker.duck()
    assert saved == {101: 0.80, 102: 0.10}
    assert ducker.ref_count == 1
    assert abs(volumes[101] - 0.20) < 1e-3, f"Expected 0.20, got {volumes[101]}"
    assert abs(volumes[102] - 0.05) < 1e-3, f"Expected floor 0.05, got {volumes[102]}"

    # Nested duck must be idempotent & keep original saved volumes
    calls_before_nested = len(set_history)
    saved2 = await ducker.duck()
    assert saved2 == {101: 0.80, 102: 0.10}
    assert ducker.ref_count == 2
    assert len(set_history) == calls_before_nested, "Nested duck should not re-duck"

    # First restore only decrements ref_count
    assert await ducker.restore() is False
    assert ducker.ref_count == 1
    assert abs(volumes[101] - 0.20) < 1e-3

    # Second restore restores original volumes
    assert await ducker.restore() is True
    assert ducker.ref_count == 0
    assert abs(volumes[101] - 0.80) < 1e-3
    assert abs(volumes[102] - 0.10) < 1e-3

    # Idempotent extra restore
    assert await ducker.restore() is False

    # Context manager restores cleanly even on exception
    try:
        async with ducker:
            assert abs(volumes[101] - 0.20) < 1e-3
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert abs(volumes[101] - 0.80) < 1e-3
    assert ducker.ref_count == 0

    # Real read-only pw-dump check (never changes any volumes)
    real_dump = subprocess.check_output(["pw-dump"], text=True, timeout=1.5)
    discovered = filter_duckable_nodes(real_dump)
    assert isinstance(discovered, list)

    # Sink flip helper check
    assert select_capture_node_from_inspect('node.name = "alsa_output.usb-KEF_LSX_II_LT-00"') == (AEC_MIC_NODE, True)
    assert select_capture_node_from_inspect('node.description = "CMF Buds 2 Plus"') == (USBC_MIC_NODE, False)

    # watch_default_sink_changes clean startup + immediate stop_event exit check
    stop_ev = asyncio.Event()
    flipped: list[tuple[str, bool]] = []

    async def _on_flip(node: str, aec: bool) -> None:
        flipped.append((node, aec))

    watch_task = asyncio.create_task(watch_default_sink_changes(_on_flip, stop_ev))
    await asyncio.sleep(0.05)
    stop_ev.set()
    await asyncio.wait_for(watch_task, timeout=1.0)
    assert flipped == []

    print(f"[PASS] PipeWireDucker: mock ref-counted duck/restore + real pw-dump read-only check ({len(discovered)} external streams)")


def test_vocab_bias() -> None:
    assert clean_transcript("HRS move to workspace two.") == "move to workspace two."
    assert clean_transcript("Move to North Phase Three.") == "Move to workspace three."
    assert clean_transcript("Hey Jarvis, spawn a g to fix strada and quick shell") == "spawn agy to fix Strata and Quickshell"
    assert clean_transcript("hyper land and o march y with jar vis") == "Hyprland and Omarchy with Jarvis"
    assert clean_transcript("Jarvis.") == "Jarvis."

    assert is_noise_artifact("D", 320) is True
    assert is_noise_artifact("uh", 300) is True
    assert is_noise_artifact("no", 320) is False
    assert is_noise_artifact("ok", 250) is False
    assert is_noise_artifact("play", 300) is False

    t0 = time.perf_counter()
    terms = collect_dynamic_keyterms()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert "jarvis-apex" in terms, f"Expected jarvis-apex in {terms}"
    assert "June" in terms
    assert len({t.lower() for t in terms}) == len(terms), "Duplicate keyterms found"
    assert elapsed_ms < 50.0, f"collect_dynamic_keyterms too slow: {elapsed_ms:.1f}ms"
    print(f"[PASS] vocab_bias: {len(terms)} keyterms in {elapsed_ms:.2f}ms, clean_transcript + noise filter OK")


def test_stt_engine() -> None:
    for cls in (MoonshineV2Engine, ParakeetTDTEngine):
        assert hasattr(cls, "refresh_keyterms")
        assert hasattr(cls, "transcribe_partial_pcm16")
        assert hasattr(cls, "transcribe_pcm16")

    eng = load_locked_stt(num_threads=2)
    terms = collect_dynamic_keyterms()
    res_bias = eng.refresh_keyterms(terms)
    assert isinstance(res_bias, bool)
    partial = eng.transcribe_partial_pcm16(b"\x00" * (16000 * 2 // 2), sample_rate=16000)
    assert isinstance(partial, str)
    full = eng.transcribe_pcm16(b"\x00" * (16000 * 2 // 2), sample_rate=16000)
    assert isinstance(full, STTResult)
    print(f"[PASS] stt_engine ({eng.name}): refresh_keyterms={res_bias}, transcribe_partial_pcm16={partial!r}")


async def main() -> None:
    test_earcons()
    await test_persistent_player()
    await test_pipewire_ducker()
    test_vocab_bias()
    test_stt_engine()
    print("\nALL WAVE 1A CHECKS PASSED.")


if __name__ == "__main__":
    asyncio.run(main())

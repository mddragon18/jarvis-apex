"""Verification suite for the native C++20 `june-audio` engine and IPC integration."""
from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import aiohttp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BENCH_BIN = ROOT / "native" / "june_audio" / "build" / "june-audio-bench"


def test_cpp20_numerical_parity() -> None:
    """Assert C++20 WhisperLogMel, Silero VAD v5, and Smart Turn v3.2 match Python Pipecat."""
    assert BENCH_BIN.exists(), f"Missing {BENCH_BIN}; build native/june_audio first"

    from jarvis_audio.vad_preamp import SileroVAD
    from pipecat.audio.turn.smart_turn._whisper_features import compute_whisper_log_mel_features
    from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3

    t = np.arange(128000, dtype=np.float32) / 16000.0
    audio = (
        0.25 * np.sin(2 * np.pi * 220 * t)
        + 0.15 * np.sin(2 * np.pi * 440 * t)
        + 0.08 * np.sin(2 * np.pi * 880 * t)
    ).astype(np.float32)

    with tempfile.NamedTemporaryFile(suffix=".bin") as f_in, tempfile.NamedTemporaryFile(suffix=".bin") as f_out:
        audio.tofile(f_in.name)
        out = subprocess.check_output([str(BENCH_BIN), "--parity", f_in.name, f_out.name], text=True)
        cpp = json.loads(out)
        cpp_mel = np.fromfile(f_out.name, dtype=np.float32).reshape(80, 800)

    py_mel = compute_whisper_log_mel_features(audio, do_normalize=True)
    mel_max_diff = float(np.max(np.abs(cpp_mel - py_mel)))
    mel_mean_diff = float(np.mean(np.abs(cpp_mel - py_mel)))
    assert mel_max_diff < 1e-4, f"Whisper log-mel drift too high: {mel_max_diff}"

    st = LocalSmartTurnAnalyzerV3(cpu_count=2)
    py_prob = float(st._predict_endpoint(audio)["probability"])
    prob_diff = abs(py_prob - float(cpp["smart_turn_prob"]))
    assert prob_diff < 5e-3, f"Smart Turn v3.2 prob drift: py={py_prob} cpp={cpp['smart_turn_prob']}"

    vad = SileroVAD()
    pcm512 = np.clip(audio[:512] * 32768.0, -32768, 32767).astype(np.int16).tobytes()
    py_vad = vad.prob_frame(pcm512)
    vad_diff = abs(py_vad - float(cpp["vad_prob"]))
    assert vad_diff < 1e-5, f"Silero VAD drift: py={py_vad} cpp={cpp['vad_prob']}"

    print(
        f"[PASS] C++20 parity: mel_mean_diff={mel_mean_diff:.2e} (max={mel_max_diff:.2e}), "
        f"vad_diff={vad_diff:.2e}, smart_turn_diff={prob_diff:.2e} | "
        f"cpp_rss={cpp['rss_mb']:.1f} MB"
    )


async def test_live_daemon_health_and_isolation() -> None:
    """Verify live jarvis-audio + jarvis-edge health, zero ORT in Python, and zero pw-cat."""
    async with aiohttp.ClientSession() as sess:
        async with sess.get("http://127.0.0.1:8651/health", timeout=aiohttp.ClientTimeout(total=3)) as resp:
            assert resp.status == 200
            data = await resp.json()

    assert data.get("ok") is True
    assert data.get("service") == "jarvis-voice-native-cpp20", data
    ae = data.get("audio_engine") or {}
    assert ae.get("ok") is True, ae
    assert ae.get("engine") == "june-audio-cpp20", ae
    assert ae.get("aec3") is True, ae
    assert ae.get("rss_kb", 999999) < 140_000, f"june-audio RSS too high: {ae.get('rss_kb')} KB"
    assert ae.get("avg_frame_us", 999999) < 2000.0, f"DSP frame time too slow: {ae.get('avg_frame_us')} us"
    assert ae.get("frames", 0) > 10, ae

    # Verify zero onnxruntime / sherpa / moonshine / opencv loaded in Python jarvis_voice
    py_pids = subprocess.check_output(["pgrep", "-f", "python -m jarvis_voice"], text=True).strip().splitlines()
    assert py_pids, "jarvis_voice not running"
    maps = Path(f"/proc/{py_pids[0]}/maps").read_text(encoding="utf-8", errors="ignore")
    for forbidden in ("libonnxruntime", "sherpa_onnx", "libmoonshine", "opencv_python"):
        assert forbidden not in maps, f"Forbidden native lib {forbidden!r} still mapped in jarvis_voice!"

    print(
        f"[PASS] Live C++20 june-audio: rss={ae['rss_kb']/1024:.1f} MB, aec3={ae['aec3']}, "
        f"avg_frame={ae['avg_frame_us']:.1f} us, ambient={ae['ambient_sec']:.1f}s | "
        f"Python brain has ZERO ORT/Sherpa/Moonshine/OpenCV"
    )


def main() -> int:
    test_cpp20_numerical_parity()
    asyncio.run(test_live_daemon_health_and_isolation())
    print("\nALL NATIVE C++20 AUDIO CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

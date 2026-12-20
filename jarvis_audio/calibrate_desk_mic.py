"""Interactive 10-Second Desk-Posture Mic Calibration (`jarvis_audio/calibrate_desk_mic.py`).

1. Ensures PipeWire software source volume on AB13X USB-C mic is a clean non-clipping 1.50 (+3.5 dB).
2. Captures raw 16 kHz mono s16le via `pw-cat --record --raw` while running Silero Neural VAD.
3. Measures ambient noise floor (`vad_prob < 0.20`) and voiced speech median (p50) RMS (`vad_prob >= 0.50`)
   (plus p90 for diagnostics).
4. Computes optimal `DeskMicPreAmp` gain from voiced p50 targeting `-18 dBFS` (clamped `[6.0, 18.0]`)
   and writes `~/.local/share/jarvis/mic_calibration.json`.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from jarvis_audio.vad_preamp import (
    MIC_CALIBRATION_PATH,
    VAD_FRAME_BYTES,
    SileroVAD,
    compute_rms_dbfs_bytes,
)

USBC_MIC_NODE = "alsa_input.usb-Generic_AB13X_USB_Audio_20210926172016-00.mono-fallback"
DESK_MIN_GAIN = 6.0
DESK_MAX_GAIN = 18.0


def compute_recommended_gain(
    ambient_db: list[float],
    voiced_db: list[float],
    *,
    target_dbfs: float = -18.0,
    min_gain: float = DESK_MIN_GAIN,
    max_gain: float = DESK_MAX_GAIN,
) -> dict:
    """Compute desk mic gain from voiced median (p50), enforcing the 6.0x floor."""
    amb_med = float(np.median(ambient_db)) if ambient_db else -70.0
    if len(voiced_db) >= 8:
        speech_med = float(np.median(voiced_db))
        speech_p90 = float(np.percentile(voiced_db, 90))
        has_speech = True
    else:
        speech_med = -52.0
        speech_p90 = -48.0
        has_speech = False

    desired_db = target_dbfs - speech_med
    max_ambient_safe_db = -42.0 - amb_med
    gain_db = min(desired_db, max(15.56, max_ambient_safe_db))
    rec_gain = float(np.clip(10.0 ** (gain_db / 20.0), min_gain, max_gain))
    return {
        "ambient_median_dbfs": round(amb_med, 2),
        "speech_median_dbfs": round(speech_med, 2),
        "speech_p90_dbfs": round(speech_p90, 2),
        "voiced_frames": len(voiced_db),
        "ambient_frames": len(ambient_db),
        "speech_detected": has_speech,
        "target_dbfs": target_dbfs,
        "min_gain_floor": min_gain,
        "gain_basis": "p50_median",
        "recommended_gain": round(rec_gain, 3),
        "recommended_gain_db": round(20.0 * float(np.log10(rec_gain)), 2),
    }


def ensure_pipewire_mic_baseline(volume: float = 1.50) -> bool:
    """Set PipeWire AB13X source volume to a clean non-clipping baseline (1.50 / +3.5 dB)."""
    try:
        out = subprocess.check_output(["wpctl", "status"], text=True, timeout=2.0)
        node_id = ""
        in_sources = False
        for line in out.splitlines():
            if "Sources:" in line:
                in_sources = True
                continue
            if in_sources and ("Filters:" in line or "Streams:" in line or "Sinks:" in line):
                break
            if in_sources and "AB13X" in line:
                cleaned = line.replace("│", " ").replace("*", " ").strip()
                node_id = cleaned.split(".")[0].strip()
                break
        if node_id.isdigit():
            subprocess.run(["wpctl", "set-volume", node_id, f"{volume:.2f}"], check=True, timeout=2.0)
            return True
    except Exception:
        pass
    return False


def calibrate_desk_mic(
    *,
    seconds: float = 10.0,
    node: str = USBC_MIC_NODE,
    target_dbfs: float = -18.0,
    interactive: bool = True,
) -> dict:
    vol_ok = ensure_pipewire_mic_baseline(1.50)
    vad = SileroVAD()

    if interactive:
        print(
            f"[calibrate_desk_mic] Recording {seconds:.0f}s from {node} (wpctl 1.50 ok={vol_ok}).\n"
            "  Stay silent for 2 seconds, then speak naturally from normal sitting posture:\n"
            '  e.g. "Hey Jarvis, switch to workspace one and play the video."',
            flush=True,
        )

    proc = subprocess.Popen(
        [
            "pw-cat",
            "--record",
            "--raw",
            "--target",
            node,
            "--rate",
            "16000",
            "--channels",
            "1",
            "--format",
            "s16",
            "-",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    assert proc.stdout is not None

    ambient_db: list[float] = []
    voiced_db: list[float] = []
    n_frames = int(round(seconds / 0.032))
    try:
        for idx in range(n_frames):
            chunk = proc.stdout.read(VAD_FRAME_BYTES)
            if len(chunk) < VAD_FRAME_BYTES:
                break
            rms = compute_rms_dbfs_bytes(chunk)
            # Run VAD on a temporary 8x pre-boosted copy so quiet desk speech (-55 dBFS) triggers Silero
            arr = np.frombuffer(chunk, dtype=np.int16).astype(np.float32) * 8.0
            boosted = np.clip(28000.0 * np.tanh(arr / 28000.0), -32768.0, 32767.0).astype(np.int16).tobytes()
            prob = vad.prob_frame(boosted)
            if prob < 0.20:
                ambient_db.append(rms)
            elif prob >= 0.50:
                voiced_db.append(rms)
            if interactive and (idx + 1) % 62 == 0:
                elapsed_s = (idx + 1) * 0.032
                print(
                    f"  ... {elapsed_s:.1f}s / {seconds:.1f}s (voiced={len(voiced_db)} ambient={len(ambient_db)})",
                    flush=True,
                )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=1.0)
        except Exception:
            proc.kill()

    gain_stats = compute_recommended_gain(
        ambient_db,
        voiced_db,
        target_dbfs=target_dbfs,
        min_gain=DESK_MIN_GAIN,
        max_gain=DESK_MAX_GAIN,
    )

    result = {
        "ts": time.time(),
        "node": node,
        "pipewire_volume": 1.50,
        "duration_sec": seconds,
        **gain_stats,
    }

    MIC_CALIBRATION_PATH.parent.mkdir(parents=True, exist_ok=True)
    MIC_CALIBRATION_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Calibrate desk-posture USB-C mic for Jarvis Apex")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--non-interactive", action="store_true")
    args = ap.parse_args()
    res = calibrate_desk_mic(seconds=args.seconds, interactive=not args.non_interactive)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

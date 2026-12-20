#!/usr/bin/env python3
"""Enroll md's biometric voiceprint -> ~/.local/share/jarvis/md_voiceprint.npy.

Uses the EXACT same live DSP pipeline as `jarvis-edge`:
  `pw-cat --record --raw` -> `DeskMicPreAmp` -> `SileroVAD` voiced-only extraction
  -> 95th-percentile normalization -> WeSpeaker ResNet34-LM embedding.

Supports `--desk-recalibrate` for a quick 15-second (3-utterance) sitting-distance recalibration.
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np

from jarvis_audio.biometric_gate import BiometricGate, DEFAULT_VOICEPRINT_PATH
from jarvis_audio.vad_preamp import VAD_FRAME_BYTES, DeskMicPreAmp, SileroVAD

USBC_MIC_NODE = "alsa_input.usb-Generic_AB13X_USB_Audio_20210926172016-00.mono-fallback"

PROMPTS = [
    "Hey Jarvis, switch to workspace one and play the video.",
    "Hey Jarvis, pause the music and clear the overlay.",
    "Hey Jarvis, run pytest on the auth middleware right now.",
    "Hey Jarvis, show me the active windows on serpent.",
    "Hey Jarvis, summarize the latest logs and revert if needed.",
]

DESK_RECALIBRATE_PROMPTS = [
    "Hey Jarvis, switch to workspace one and play the video.",
    "Hey Jarvis, pause the music and clear the overlay.",
    "Hey Jarvis, show me what is running on serpent.",
]


def record_utterance_live_dsp(
    seconds: float = 4.0,
    target_node: str = USBC_MIC_NODE,
    preamp: DeskMicPreAmp | None = None,
) -> bytes:
    """Capture 16 kHz mono s16le via `pw-cat --record --raw` through DeskMicPreAmp (1:1 live parity)."""
    pa = preamp or DeskMicPreAmp()
    proc = subprocess.Popen(
        [
            "pw-cat",
            "--record",
            "--raw",
            "--target",
            target_node,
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
    chunks: list[bytes] = []
    n_frames = int(round(seconds / 0.032))
    try:
        for _ in range(n_frames):
            raw = proc.stdout.read(VAD_FRAME_BYTES)
            if len(raw) < VAD_FRAME_BYTES:
                break
            pre, _, _ = pa.apply(raw)
            chunks.append(pre)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=1.5)
        except subprocess.TimeoutExpired:
            proc.kill()
    return b"".join(chunks)


def enroll_interactive(
    out_path: Path = DEFAULT_VOICEPRINT_PATH,
    target_node: str = USBC_MIC_NODE,
    desk_recalibrate: bool = False,
) -> None:
    vad = SileroVAD()
    preamp = DeskMicPreAmp()
    gate = BiometricGate(voiceprint_path=out_path, vad=vad)
    prompts = DESK_RECALIBRATE_PROMPTS if desk_recalibrate else PROMPTS
    embeddings: list[np.ndarray] = []

    mode_label = "15s Desk-Posture Recalibration (3 utterances)" if desk_recalibrate else "Biometric Enrollment (5 utterances)"
    print(f"=== Jarvis Apex {mode_label} | preamp={preamp.gain:.2f}x | node={target_node} ===")
    for i, phrase in enumerate(prompts, 1):
        input(f"\n[{i}/{len(prompts)}] Press Enter, then speak naturally from normal sitting posture:\n  \"{phrase}\"\n> ")
        print("  Recording (4.0s)...")
        pcm = record_utterance_live_dsp(seconds=4.0, target_node=target_node, preamp=preamp)
        emb, voiced_sec = gate.embed_pcm16(pcm, sample_rate=16000, voiced_only=True)
        embeddings.append(emb)
        print(f"  Captured ({len(pcm)//2} samples, voiced={voiced_sec:.2f}s).")

    centroid = np.mean(np.stack(embeddings, axis=0), axis=0)
    centroid = centroid / float(np.linalg.norm(centroid))

    sims = [float(np.dot(e, centroid)) for e in embeddings]
    print(f"\nIntra-speaker cosine similarities: {[round(s, 3) for s in sims]} (min={min(sims):.3f})")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, centroid.astype(np.float32))
    print(f"Saved voiceprint centroid -> {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_VOICEPRINT_PATH)
    parser.add_argument("--target", type=str, default=USBC_MIC_NODE, help="PipeWire source node name")
    parser.add_argument(
        "--desk-recalibrate",
        action="store_true",
        help="Quick 15-second 3-utterance desk-posture recalibration using live DeskMicPreAmp + Silero VAD",
    )
    args = parser.parse_args()
    enroll_interactive(out_path=args.out, target_node=args.target, desk_recalibrate=args.desk_recalibrate)

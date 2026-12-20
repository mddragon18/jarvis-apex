"""Silero Neural VAD v5 (ONNX CPU, ~0.10ms/frame), Slew-Limited DeskMicPreAmp,
and Semantic End-of-Utterance (EOU) Guard for Jarvis Apex.

Shared across `wake_arbiter.py`, `biometric_gate.py`, `local_voice_session.py`,
`calibrate_desk_mic.py`, and `enroll_voiceprint.py` so live inference and
enrollment use the exact same DSP pipeline (zero train/test mismatch).
"""
from __future__ import annotations

import collections
import json
import math
import re
from pathlib import Path
from typing import Optional

import numpy as np
import onnxruntime as ort

MIC_CALIBRATION_PATH = Path("/home/md/.local/share/jarvis/mic_calibration.json")
SAMPLE_RATE = 16000
VAD_FRAME_SAMPLES = 512  # 32 ms @ 16 kHz
VAD_FRAME_BYTES = VAD_FRAME_SAMPLES * 2

_INCOMPLETE_TRAILING_WORDS = frozenset(
    {
        "and",
        "or",
        "but",
        "then",
        "to",
        "in",
        "on",
        "for",
        "with",
        "from",
        "at",
        "of",
        "into",
        "onto",
        "that",
        "the",
        "a",
        "an",
        "my",
        "your",
        "this",
        "please",
        "also",
        "plus",
        "so",
        "because",
        "while",
        "when",
        "if",
        "said",
    }
)
_WAKE_ONLY_PHRASES = frozenset(
    {"", "hey jarvis", "jarvis", "ok jarvis", "okay jarvis", "hey june", "june", "hey"}
)
_PUNCT_RE = re.compile(r"[^\w\s]")


def compute_rms_dbfs_arr(arr: np.ndarray) -> float:
    if arr.size == 0:
        return -90.0
    f = arr.astype(np.float32) / 32768.0
    rms = float(np.sqrt(np.mean(f * f)))
    if rms < 1e-6:
        return -90.0
    return max(-90.0, 20.0 * math.log10(rms))


def compute_rms_dbfs_bytes(pcm16: bytes) -> float:
    if not pcm16:
        return -90.0
    return compute_rms_dbfs_arr(np.frombuffer(pcm16, dtype=np.int16))


def _find_silero_onnx() -> Path:
    import livekit.plugins.silero as lk_silero

    p = Path(lk_silero.__file__).resolve().parent / "resources" / "silero_vad.onnx"
    if p.exists():
        return p
    raise FileNotFoundError(f"silero_vad.onnx not found at {p}")


class SileroVAD:
    """Stateful Silero VAD v5 ONNX wrapper (<0.15 ms per 32ms 512-sample frame on CPU)."""

    def __init__(self, model_path: Optional[Path] = None) -> None:
        self.model_path = model_path or _find_silero_onnx()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        self._sess = ort.InferenceSession(
            str(self.model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._sr = np.array(SAMPLE_RATE, dtype=np.int64)
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._ctx = np.zeros((1, 64), dtype=np.float32)

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._ctx = np.zeros((1, 64), dtype=np.float32)

    def prob_frame(self, pcm16_512: bytes) -> float:
        """Return speech probability [0.0..1.0] for one 32 ms (512 int16 sample) frame."""
        arr = np.frombuffer(pcm16_512, dtype=np.int16).astype(np.float32) / 32768.0
        if arr.size < VAD_FRAME_SAMPLES:
            arr = np.pad(arr, (0, VAD_FRAME_SAMPLES - arr.size))
        elif arr.size > VAD_FRAME_SAMPLES:
            arr = arr[:VAD_FRAME_SAMPLES]
        x = arr.reshape(1, VAD_FRAME_SAMPLES)
        inp = np.concatenate([self._ctx, x], axis=1)
        out, self._state = self._sess.run(None, {"input": inp, "state": self._state, "sr": self._sr})
        self._ctx = x[:, -64:]
        return float(out[0][0])

    def extract_voiced_frames(
        self,
        pcm16: bytes,
        *,
        threshold: float = 0.45,
    ) -> tuple[bytes, float, list[float]]:
        """Run an isolated Silero pass over `pcm16` and return `(voiced_pcm16, voiced_sec, probs)`."""
        state = np.zeros((2, 1, 128), dtype=np.float32)
        ctx = np.zeros((1, 64), dtype=np.float32)
        probs: list[float] = []
        voiced_chunks: list[bytes] = []

        n_frames = len(pcm16) // VAD_FRAME_BYTES
        for i in range(n_frames):
            chunk = pcm16[i * VAD_FRAME_BYTES : (i + 1) * VAD_FRAME_BYTES]
            arr = np.frombuffer(chunk, dtype=np.int16).astype(np.float32) / 32768.0
            x = arr.reshape(1, VAD_FRAME_SAMPLES)
            inp = np.concatenate([ctx, x], axis=1)
            out, state = self._sess.run(None, {"input": inp, "state": state, "sr": self._sr})
            ctx = x[:, -64:]
            p = float(out[0][0])
            probs.append(p)
            if p >= threshold:
                voiced_chunks.append(chunk)

        voiced_bytes = b"".join(voiced_chunks)
        voiced_sec = len(voiced_bytes) / float(SAMPLE_RATE * 2)
        return voiced_bytes, voiced_sec, probs


class DeskMicPreAmp:
    """Slew-limited stateful pre-amp for desk-distance MEMS mics (e.g. AB13X at -50..-69 dBFS).

    - Seeded from `~/.local/share/jarvis/mic_calibration.json` (default `-48 dBFS` -> `~10.0x` / `+20 dB`).
    - Tracks ambient floor (`vad_prob < 0.20`) and voiced speech median (p50) RMS (`vad_prob >= 0.50`)
      so loud shout spikes never crush relaxed desk speech down below usable levels.
    - Gain `G` is clamped to `[6.0, 18.0]`, slews at most `±2.5 dB/sec`, and FREEZES completely
      whenever `vad_prob >= 0.35` or `frozen=True` (preserving 100% of speech onset dynamics).
    - Applies a soft-knee `28000 * tanh(x / 28000)` limiter above `-1.5 dBFS` to prevent hard clipping.
    """

    def __init__(
        self,
        *,
        target_dbfs: float = -18.0,
        min_gain: float = 6.0,
        max_gain: float = 18.0,
        max_slew_db_per_sec: float = 2.5,
        calibration_path: Path = MIC_CALIBRATION_PATH,
    ) -> None:
        self.target_dbfs = target_dbfs
        self.min_gain = min_gain
        self.max_gain = max_gain
        self.max_slew_db_per_sec = max_slew_db_per_sec
        self.calibration_path = calibration_path

        self.frozen: bool = False
        self._ambient_rms_hist: collections.deque[float] = collections.deque(maxlen=150)
        self._voiced_rms_hist: collections.deque[float] = collections.deque(maxlen=120)

        # Seed gain from calibration file (prefer voiced median p50 over p90 shout spikes)
        seed_speech_dbfs = -48.0
        seed_gain = 10.0
        if calibration_path.exists():
            try:
                cfg = json.loads(calibration_path.read_text(encoding="utf-8"))
                seed_speech_dbfs = float(
                    cfg.get("speech_median_dbfs", cfg.get("speech_p90_dbfs", seed_speech_dbfs))
                )
                seed_gain = float(cfg.get("recommended_gain", seed_gain))
            except Exception:
                pass
        else:
            seed_gain = 10.0 ** ((self.target_dbfs - seed_speech_dbfs) / 20.0)

        self.gain: float = float(np.clip(seed_gain, self.min_gain, self.max_gain))
        self.ambient_dbfs: float = -70.0
        self.speech_p50_dbfs: float = seed_speech_dbfs
        self.speech_p90_dbfs: float = seed_speech_dbfs  # Back-compat diagnostic alias

    def apply(self, pcm16: bytes) -> tuple[bytes, float, float]:
        """Apply current gain + soft-knee limiter without updating gain state."""
        raw_arr = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32)
        raw_db = compute_rms_dbfs_arr(raw_arr)
        boosted = raw_arr * self.gain
        # Soft-knee tanh limiter above ~24000 (-2.7 dBFS), asymptotic ceiling 28000 (-1.4 dBFS)
        limited = 28000.0 * np.tanh(boosted / 28000.0)
        out_i16 = np.clip(limited, -32768.0, 32767.0).astype(np.int16)
        out_db = compute_rms_dbfs_arr(out_i16)
        return out_i16.tobytes(), raw_db, out_db

    def update(self, raw_dbfs: float, vad_prob: float, frame_sec: float = 0.032) -> None:
        """Update ambient/speech statistics and slew gain ONLY during non-speech idle frames."""
        if vad_prob < 0.20 and raw_dbfs > -89.0:
            self._ambient_rms_hist.append(raw_dbfs)
            if len(self._ambient_rms_hist) >= 10:
                self.ambient_dbfs = float(np.median(self._ambient_rms_hist))
        elif vad_prob >= 0.50 and raw_dbfs > -85.0:
            self._voiced_rms_hist.append(raw_dbfs)
            if len(self._voiced_rms_hist) >= 10:
                # Target gain from voiced median (p50) instead of shout spikes (p90)
                self.speech_p50_dbfs = float(np.median(self._voiced_rms_hist))
                self.speech_p90_dbfs = float(np.percentile(self._voiced_rms_hist, 90))

        # Freeze gain completely during speech or active wake/utterance capture
        if self.frozen or vad_prob >= 0.35 or len(self._voiced_rms_hist) < 10:
            return

        # Compute desired gain targeting target_dbfs from voiced p50 median, ambient floor <= -42 dBFS
        desired_db = self.target_dbfs - self.speech_p50_dbfs
        max_ambient_safe_db = -42.0 - self.ambient_dbfs
        desired_db = min(desired_db, max(8.0, max_ambient_safe_db))
        desired_gain = float(np.clip(10.0 ** (desired_db / 20.0), self.min_gain, self.max_gain))

        cur_db = 20.0 * math.log10(max(self.gain, 1e-3))
        tgt_db = 20.0 * math.log10(max(desired_gain, 1e-3))
        max_step = self.max_slew_db_per_sec * frame_sec
        delta = max(-max_step, min(max_step, tgt_db - cur_db))
        self.gain = float(np.clip(10.0 ** ((cur_db + delta) / 20.0), self.min_gain, self.max_gain))


def is_wake_only_transcript(text: str) -> bool:
    norm = _PUNCT_RE.sub(" ", (text or "").lower())
    norm = " ".join(norm.split()).strip()
    return norm in _WAKE_ONLY_PHRASES


def is_incomplete_utterance(text: str) -> bool:
    """Semantic EOU guard: detect mid-sentence pauses (e.g. 'switch to workspace 1 and...')."""
    norm = _PUNCT_RE.sub(" ", (text or "").lower())
    words = norm.split()
    if not words:
        return True
    if words[-1] in _INCOMPLETE_TRAILING_WORDS:
        return True
    # Single-word trailing verb right after wake ("hey jarvis switch...")
    if len(words) <= 3 and words[-1] in ("switch", "open", "play", "click", "move", "go", "find", "search", "run"):
        return True
    return False

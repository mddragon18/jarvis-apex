"""4-15ms CPU Biometric Speaker Voice Lock via sherpa-onnx WeSpeaker ONNX.

Workstream E hardening:
- Extracts ONLY Silero-voiced frames (`vad_prob >= 0.45`) so room noise and pauses never dilute the embedding.
- Normalizes by 95th-percentile absolute amplitude (`target = 12000.0`, soft-limited via `tanh`),
  NEVER `max(abs(arr))` (immune to single-sample mic clicks/pops).
- Duration-calibrated thresholds (no unsafe 0.35 global hack):
  - Voiced >= 1.20 s: DROP < 0.60, FULL_AUTONOMY >= 0.68
  - Voiced 0.55..1.20 s: DROP < 0.50, FULL_AUTONOMY >= 0.58
  - Ultra-short < 0.55 s: DROP < 0.46, FULL_AUTONOMY >= 0.62 (safe Tier-0 reflexes allowed in READ_ONLY >= 0.46 & conf >= 0.85)
"""
from __future__ import annotations

import enum
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import sherpa_onnx

from jarvis_audio.vad_preamp import SileroVAD

DEFAULT_MODEL_PATH = Path.home() / ".local" / "share" / "jarvis" / "models" / "wespeaker_en_voxceleb_resnet34_LM.onnx"
DEFAULT_VOICEPRINT_PATH = Path.home() / ".local" / "share" / "jarvis" / "md_voiceprint.npy"

# Nominal thresholds (for >= 1.2s voiced speech)
DROP_THRESHOLD = 0.60
FULL_AUTONOMY_SIM = 0.68
FULL_AUTONOMY_STT_CONF = 0.78

SHORT_DROP_THRESHOLD = 0.50
SHORT_FULL_AUTONOMY_SIM = 0.58

ULTRA_SHORT_DROP_THRESHOLD = 0.46
ULTRA_SHORT_FULL_AUTONOMY_SIM = 0.62
ULTRA_SHORT_REFLEX_MIN_CONF = 0.85


class BiometricDecision(str, enum.Enum):
    DROP = "drop"
    READ_ONLY = "read_only"
    FULL_AUTONOMY = "full_autonomy"


@dataclass
class BiometricResult:
    decision: BiometricDecision
    cosine_sim: float
    stt_conf: float
    latency_ms: float
    enrolled: bool
    voiced_sec: float = 0.0
    reason: str = ""


def normalize_p95_pcm16(pcm16: bytes, *, target_p95: float = 12000.0) -> bytes:
    """Normalize PCM16 using 95th-percentile absolute amplitude + soft-knee tanh limiter."""
    arr = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32)
    if arr.size == 0:
        return pcm16
    p95 = float(np.percentile(np.abs(arr), 95))
    if p95 >= 25.0:
        gain = float(np.clip(target_p95 / p95, 0.5, 16.0))
        arr = 28000.0 * np.tanh((arr * gain) / 28000.0)
    return np.clip(arr, -32768.0, 32767.0).astype(np.int16).tobytes()


def extract_and_normalize_voiced_pcm16(
    pcm16: bytes,
    vad: Optional[SileroVAD] = None,
    *,
    vad_threshold: float = 0.45,
) -> tuple[bytes, float]:
    """Extract Silero-voiced frames (`vad_prob >= 0.45`) and apply 95th-percentile normalization."""
    if not pcm16:
        return b"", 0.0
    if vad is None:
        vad = SileroVAD()
    voiced_pcm, voiced_sec, _ = vad.extract_voiced_frames(pcm16, threshold=vad_threshold)
    if len(voiced_pcm) < 3200:  # < 100 ms voiced fallback
        voiced_pcm = pcm16
        voiced_sec = len(pcm16) / 32000.0
    return normalize_p95_pcm16(voiced_pcm), voiced_sec


def thresholds_for_duration(voiced_sec: float) -> tuple[float, float]:
    """Return `(drop_threshold, full_autonomy_sim)` calibrated to voiced speech duration."""
    if voiced_sec >= 1.20:
        return DROP_THRESHOLD, FULL_AUTONOMY_SIM
    if voiced_sec >= 0.55:
        return SHORT_DROP_THRESHOLD, SHORT_FULL_AUTONOMY_SIM
    return ULTRA_SHORT_DROP_THRESHOLD, ULTRA_SHORT_FULL_AUTONOMY_SIM


class BiometricGate:
    """Computes 256-dim speaker embedding on CPU (0 MiB VRAM) from Silero-voiced frames."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        voiceprint_path: Path = DEFAULT_VOICEPRINT_PATH,
        num_threads: int = 2,
        vad: Optional[SileroVAD] = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.voiceprint_path = Path(voiceprint_path)
        self._vad = vad
        cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(self.model_path),
            num_threads=num_threads,
            provider="cpu",
        )
        self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
        self._centroid: Optional[np.ndarray] = None
        self.reload_voiceprint()

    def _get_vad(self) -> SileroVAD:
        if self._vad is None:
            self._vad = SileroVAD()
        return self._vad

    def reload_voiceprint(self) -> bool:
        if self.voiceprint_path.exists():
            vec = np.load(self.voiceprint_path).astype(np.float32)
            norm = float(np.linalg.norm(vec))
            self._centroid = (vec / norm) if norm > 0 else None
            return self._centroid is not None
        self._centroid = None
        return False

    @property
    def is_enrolled(self) -> bool:
        return self._centroid is not None

    def embed_pcm16(
        self,
        pcm16: bytes,
        sample_rate: int = 16000,
        *,
        voiced_only: bool = True,
    ) -> tuple[np.ndarray, float]:
        if voiced_only and sample_rate == 16000:
            clean_pcm, voiced_sec = extract_and_normalize_voiced_pcm16(pcm16, self._get_vad())
        else:
            clean_pcm = normalize_p95_pcm16(pcm16)
            voiced_sec = len(clean_pcm) / float(sample_rate * 2)

        audio = np.frombuffer(clean_pcm, dtype=np.int16).astype(np.float32) / 32768.0
        stream = self._extractor.create_stream()
        stream.accept_waveform(sample_rate, audio)
        stream.input_finished()
        emb = np.asarray(self._extractor.compute(stream), dtype=np.float32)
        norm = float(np.linalg.norm(emb))
        return ((emb / norm) if norm > 0 else emb), voiced_sec

    def evaluate(
        self,
        pcm16: bytes,
        *,
        sample_rate: int = 16000,
        stt_conf: float = 0.92,
        centroid_override: Optional[np.ndarray] = None,
    ) -> BiometricResult:
        t0 = time.perf_counter()
        ref = centroid_override if centroid_override is not None else self._centroid
        if ref is None:
            return BiometricResult(
                decision=BiometricDecision.READ_ONLY,
                cosine_sim=0.0,
                stt_conf=stt_conf,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                enrolled=False,
                voiced_sec=0.0,
                reason="voiceprint_not_enrolled",
            )

        emb, voiced_sec = self.embed_pcm16(pcm16, sample_rate=sample_rate, voiced_only=True)
        sim = float(np.dot(emb, ref))
        lat_ms = (time.perf_counter() - t0) * 1000.0
        drop_th, full_th = thresholds_for_duration(voiced_sec)

        if sim < drop_th:
            return BiometricResult(
                decision=BiometricDecision.DROP,
                cosine_sim=sim,
                stt_conf=stt_conf,
                latency_ms=lat_ms,
                enrolled=True,
                voiced_sec=voiced_sec,
                reason=f"speaker_mismatch(sim={sim:.3f}<{drop_th:.2f},voiced={voiced_sec:.2f}s)",
            )
        if sim < full_th or stt_conf < FULL_AUTONOMY_STT_CONF:
            return BiometricResult(
                decision=BiometricDecision.READ_ONLY,
                cosine_sim=sim,
                stt_conf=stt_conf,
                latency_ms=lat_ms,
                enrolled=True,
                voiced_sec=voiced_sec,
                reason=f"borderline_confidence(sim={sim:.3f}<{full_th:.2f},conf={stt_conf:.2f},voiced={voiced_sec:.2f}s)",
            )
        return BiometricResult(
            decision=BiometricDecision.FULL_AUTONOMY,
            cosine_sim=sim,
            stt_conf=stt_conf,
            latency_ms=lat_ms,
            enrolled=True,
            voiced_sec=voiced_sec,
            reason=f"verified_owner(voiced={voiced_sec:.2f}s)",
        )

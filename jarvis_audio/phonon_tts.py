"""In-process Phonon 31M (ptts) streaming TTS engine with 3-word prosodic first-chunk flush."""
from __future__ import annotations

import math
import os
import re
import time
from typing import AsyncIterator, Iterator

import numpy as np
import ptts

_CODE_FENCE_RE = re.compile(r"```[\s\S]*?```", re.MULTILINE)
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_SILENT_TAG_RE = re.compile(r"\[silent\]", re.IGNORECASE)
_URL_RE = re.compile(r"https?://\S+")
_PATH_RE = re.compile(r"(?:/[\w.\-]+){3,}")
_MD_SYMBOLS_RE = re.compile(r"[*_~#>|]+")
_WHITESPACE_RE = re.compile(r"\s+")
_SPEAKABLE_RE = re.compile(r"[A-Za-z0-9]")

_CLAUSE_BREAK_RE = re.compile(r"([.!?;:—](?:\s+|$)|,\s+)")

_RATE_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(GB|MB|KB)\s*/\s*s(?:ec(?:ond)?)?\b", re.IGNORECASE)
_SIZE_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(GB|MB|KB)\b(?!\s*/)", re.IGNORECASE)
_MIN_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:mins?|minutes?)\b", re.IGNORECASE)
_SEC_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:secs?|seconds?)\b", re.IGNORECASE)
_HR_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:hrs?|hours?)\b", re.IGNORECASE)
_ELLIPSIS_RE = re.compile(r"(?:\.{3,}|…)")
_DASH_PAUSE_RE = re.compile(r"\s*[—–]\s*")
_REPEAT_PUNCT_RE = re.compile(r"([!?])\1+")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.!?;:])")

_UNIT_WORDS = {
    "GB": ("gig", "gigs"),
    "MB": ("meg", "megs"),
    "KB": ("kilobyte", "kilobytes"),
}


def _fmt_spoken_num(val: float, *, max_decimals: int = 1) -> str:
    if abs(val - round(val)) < 0.05 or max_decimals == 0:
        return str(int(round(val)))
    return f"{val:.{max_decimals}f}".rstrip("0").rstrip(".")


def humanize_for_speech(text: str) -> str:
    """Convert dense telemetry units/durations into natural spoken phrasing and clean pauses."""
    s = text

    def _rate_sub(m: re.Match[str]) -> str:
        val = float(m.group(1))
        unit = m.group(2).upper()
        sing, plur = _UNIT_WORDS[unit]
        # Round MB/s and KB/s to whole numbers for natural speech; keep 1 decimal for GB/s
        num_str = _fmt_spoken_num(val, max_decimals=1 if unit == "GB" else 0)
        word = sing if num_str == "1" else plur
        return f"{num_str} {word} a second"

    def _size_sub(m: re.Match[str]) -> str:
        val = float(m.group(1))
        unit = m.group(2).upper()
        sing, plur = _UNIT_WORDS[unit]
        num_str = _fmt_spoken_num(val, max_decimals=1 if unit == "GB" else 0)
        word = sing if num_str == "1" else plur
        return f"{num_str} {word}"

    def _dur_sub(m: re.Match[str], sing: str, plur: str) -> str:
        raw = m.group(1)
        val = float(raw)
        is_decimal = "." in raw and abs(val - round(val)) >= 0.05
        rounded = int(round(val))
        word = sing if rounded == 1 else plur
        if is_decimal:
            return f"about {rounded} {word}"
        return f"{rounded} {word}"

    s = _RATE_RE.sub(_rate_sub, s)
    s = _SIZE_RE.sub(_size_sub, s)
    s = _MIN_RE.sub(lambda m: _dur_sub(m, "minute", "minutes"), s)
    s = _SEC_RE.sub(lambda m: _dur_sub(m, "second", "seconds"), s)
    s = _HR_RE.sub(lambda m: _dur_sub(m, "hour", "hours"), s)
    s = _ELLIPSIS_RE.sub(", ", s)
    s = _DASH_PAUSE_RE.sub(", ", s)
    s = _REPEAT_PUNCT_RE.sub(r"\1", s)
    s = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", s)
    return s


def sanitize_for_speech(text: str) -> str:
    """Strip code fences, [SILENT] tags, markdown symbols, URLs, long paths, and humanize units."""
    s = _CODE_FENCE_RE.sub(" ", text)
    s = _INLINE_CODE_RE.sub(r"\1", s)
    s = _SILENT_TAG_RE.sub(" ", s)
    s = _URL_RE.sub("link", s)

    def _shorten_path(m: re.Match[str]) -> str:
        base = os.path.basename(m.group(0).rstrip("/"))
        return base or "file"

    s = _PATH_RE.sub(_shorten_path, s)
    s = _MD_SYMBOLS_RE.sub(" ", s)
    s = humanize_for_speech(s)
    s = _WHITESPACE_RE.sub(" ", s).strip()
    return s


class ProsodicChunker:
    """Flushes the first chunk at 3-4 words + phrase break (or 5 words max) for <20ms TTFA,
    then flushes subsequent chunks on clause boundaries.
    """

    def __init__(self) -> None:
        self._buf: str = ""
        self._first_flushed: bool = False

    def push(self, delta: str) -> list[str]:
        self._buf += delta
        chunks: list[str] = []

        if not self._first_flushed:
            cleaned = sanitize_for_speech(self._buf)
            words = cleaned.split()
            m = _CLAUSE_BREAK_RE.search(cleaned)
            if m and len(cleaned[: m.end()].split()) >= 1:
                head = cleaned[: m.end()].strip()
                tail = cleaned[m.end() :]
                chunks.append(head)
                self._buf = tail
                self._first_flushed = True
            elif len(words) >= 4:
                head = " ".join(words[:3])
                tail = " ".join(words[3:])
                chunks.append(head)
                self._buf = (" " + tail) if tail else ""
                self._first_flushed = True

        if self._first_flushed:
            while True:
                m = _CLAUSE_BREAK_RE.search(self._buf)
                if not m:
                    break
                piece = sanitize_for_speech(self._buf[: m.end()])
                self._buf = self._buf[m.end() :]
                if piece:
                    chunks.append(piece)

        return chunks

    def flush(self) -> str | None:
        rem = sanitize_for_speech(self._buf)
        self._buf = ""
        return rem or None


def make_harmonic_tick(sample_rate: int = 24000, duration_ms: int = 35) -> bytes:
    """Generate a subtle 35ms two-harmonic confirmation tick (PCM16 mono)."""
    n = int(sample_rate * duration_ms / 1000.0)
    t = np.arange(n, dtype=np.float32) / sample_rate
    env = np.sin(np.pi * t / (duration_ms / 1000.0)) ** 1.5
    sig = 0.18 * env * (0.7 * np.sin(2 * math.pi * 880.0 * t) + 0.3 * np.sin(2 * math.pi * 1320.0 * t))
    pcm = np.clip(sig * 32767.0, -32768, 32767).astype(np.int16)
    return pcm.tobytes()


DEFAULT_VOICE = os.environ.get("JARVIS_TTS_VOICE", "Juniper")


class PhononTTS:
    """In-process Phonon 31M (ptts q8_0 CPU) wrapper with RAM-cached micro-acks."""

    def __init__(self, num_threads: int = 2, quant: str = "q8_0", voice: str | None = None, lang: str = "en") -> None:
        ptts.set_num_threads(num_threads)
        target_voice = voice if voice is not None else os.environ.get("JARVIS_TTS_VOICE", DEFAULT_VOICE)
        try:
            self._tts = ptts.TTS(quant=quant, device="cpu", lang=lang, voice=target_voice)
        except Exception as exc:
            print(f"[phonon-tts] Voice {target_voice!r} unavailable ({exc}); falling back to default.")
            self._tts = ptts.TTS(quant=quant, device="cpu", lang=lang)
        self.sample_rate: int = int(self._tts.sample_rate)
        voices = self._tts.voices
        if target_voice and voices and target_voice in voices:
            self.voice: str | None = target_voice
        else:
            self.voice = voices[0] if voices else None
        self.micro_acks: dict[str, bytes] = {}

    def prebake_micro_acks(self) -> dict[str, bytes]:
        """Pre-synthesize Tier-0 micro-acks into RAM for <1ms playback latency."""
        phrases = {
            "done": "Done.",
            "paused": "Paused.",
            "resumed": "Resumed.",
            "muted": "Muted.",
            "unmuted": "Unmuted.",
            "stopped": "Stopped.",
            "cleared": "Cleared.",
            "retry": "Say that once more?",
        }
        self.micro_acks["tick"] = make_harmonic_tick(self.sample_rate, 35)
        for key, text in phrases.items():
            pcm = self.synth_pcm16(text)
            self.micro_acks[key] = pcm
        return self.micro_acks

    def synth_pcm16(self, text: str) -> bytes:
        clean = sanitize_for_speech(text)
        if not clean or not _SPEAKABLE_RE.search(clean):
            return b""
        kwargs = {"voice": self.voice} if self.voice else {}
        try:
            audio = self._tts.synth(clean, **kwargs)
        except ValueError:
            return b""
        arr = np.asarray(audio, dtype=np.float32)
        return np.clip(arr * 32767.0, -32768, 32767).astype(np.int16).tobytes()

    def stream_pcm16(self, text: str) -> Iterator[bytes]:
        clean = sanitize_for_speech(text)
        if not clean or not _SPEAKABLE_RE.search(clean):
            return
        kwargs = {"voice": self.voice} if self.voice else {}
        try:
            stream = self._tts.stream(clean, **kwargs)
        except ValueError:
            return
        try:
            for chunk in stream:
                arr = np.asarray(chunk, dtype=np.float32)
                if arr.size == 0:
                    continue
                yield np.clip(arr * 32767.0, -32768, 32767).astype(np.int16).tobytes()
        except ValueError:
            return
        finally:
            if hasattr(stream, "close"):
                stream.close()

    async def stream_from_text_deltas(self, deltas: AsyncIterator[str]) -> AsyncIterator[bytes]:
        chunker = ProsodicChunker()
        async for delta in deltas:
            for phrase in chunker.push(delta):
                for pcm in self.stream_pcm16(phrase):
                    yield pcm
        rem = chunker.flush()
        if rem:
            for pcm in self.stream_pcm16(rem):
                yield pcm


if __name__ == "__main__":
    t0 = time.perf_counter()
    tts = PhononTTS(num_threads=2, quant="q8_0")
    t_load = (time.perf_counter() - t0) * 1000.0
    print(f"Phonon 31M loaded in {t_load:.1f} ms | sr={tts.sample_rate} | voice={tts.voice}")

    # Warmup + TTFA measurement
    _ = tts.synth_pcm16("Warmup.")
    t1 = time.perf_counter()
    first_ms = None
    total_bytes = 0
    for frame in tts.stream_pcm16("Switching to workspace two right now."):
        if first_ms is None:
            first_ms = (time.perf_counter() - t1) * 1000.0
        total_bytes += len(frame)
    total_ms = (time.perf_counter() - t1) * 1000.0
    audio_ms = (total_bytes / 2) / tts.sample_rate * 1000.0
    print(f"TTFA={first_ms:.1f} ms | total_gen={total_ms:.1f} ms | audio_len={audio_ms:.0f} ms | RTF={total_ms/max(audio_ms,1):.3f}")

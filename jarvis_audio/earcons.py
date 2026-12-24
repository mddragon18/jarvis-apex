"""Procedural warm micro-earcons and persistent gapless 24kHz PCM16 playback."""
from __future__ import annotations

import asyncio
import collections
import math
import queue
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

try:
    import sounddevice as sd
except Exception:  # pragma: no cover - fallback handled at runtime
    sd = None  # type: ignore[assignment]


_EARCON_CACHE: dict[int, dict[str, bytes]] = {}
_CACHE_LOCK = threading.Lock()


def _hann(n: int) -> np.ndarray:
    """Smooth raised-cosine Hann envelope starting and ending at 0."""
    if n <= 1:
        return np.zeros(n, dtype=np.float32)
    t = np.linspace(0.0, 1.0, n, endpoint=True, dtype=np.float32)
    return 0.5 * (1.0 - np.cos(2.0 * math.pi * t))


def _soft_tone(
    sample_rate: int,
    duration_ms: float,
    f0: float,
    f1: float | None = None,
    harmonic2: float = 0.22,
    attack_pow: float = 0.85,
) -> np.ndarray:
    """Generate a smooth float32 sine/glide tone with a warm 2nd harmonic and zero-click envelope."""
    n = max(2, int(round(sample_rate * duration_ms / 1000.0)))
    t = np.arange(n, dtype=np.float32) / float(sample_rate)
    if f1 is None or abs(f1 - f0) < 1e-3:
        phase = 2.0 * math.pi * f0 * t
    else:
        # Smooth frequency glide via instantaneous phase integral
        freqs = np.linspace(f0, f1, n, dtype=np.float32)
        phase = 2.0 * math.pi * np.cumsum(freqs) / float(sample_rate)
    sig = np.sin(phase) + harmonic2 * np.sin(2.0 * phase)
    env = _hann(n) ** attack_pow
    return (sig * env).astype(np.float32)


def _finalize_earcon(samples: np.ndarray, target_peak: float = 0.19) -> bytes:
    """Normalize peak smoothly into low-gain range [0.16, 0.22] and encode mono PCM16."""
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    if peak > 1e-6:
        samples = samples * (target_peak / peak)
    pcm = np.clip(samples * 32767.0, -32768.0, 32767.0).astype(np.int16)
    return pcm.tobytes()


def build_earcons(sample_rate: int = 24000) -> dict[str, bytes]:
    """Build and RAM-cache all 7 warm micro-earcons as 24kHz mono PCM16 bytes."""
    with _CACHE_LOCK:
        cached = _EARCON_CACHE.get(sample_rate)
        if cached is not None:
            return dict(cached)

        gap_5ms = np.zeros(max(1, int(round(sample_rate * 0.005))), dtype=np.float32)
        gap_8ms = np.zeros(max(1, int(round(sample_rate * 0.008))), dtype=np.float32)

        # 1) "wake": soft rising two-note warm glass/wood pluck (~55ms: 523Hz -> 784Hz)
        wake_a = _soft_tone(sample_rate, 24.0, 523.25, harmonic2=0.25, attack_pow=0.75)
        wake_b = _soft_tone(sample_rate, 27.0, 783.99, harmonic2=0.20, attack_pow=0.75)
        wake = _finalize_earcon(np.concatenate([wake_a, gap_5ms[: max(1, int(sample_rate * 0.004))], wake_b]), 0.19)

        # 2) "tick": subtle 35ms confirmation tick (880Hz + 1320Hz, matching/upgrading phonon_tts)
        n_tick = max(2, int(round(sample_rate * 0.035)))
        t_tick = np.arange(n_tick, dtype=np.float32) / float(sample_rate)
        env_tick = np.sin(math.pi * t_tick / 0.035) ** 1.5
        sig_tick = env_tick * (0.7 * np.sin(2.0 * math.pi * 880.0 * t_tick) + 0.3 * np.sin(2.0 * math.pi * 1320.0 * t_tick))
        tick = _finalize_earcon(sig_tick.astype(np.float32), 0.18)

        # 3) "steer": crisp double-tap pulse (~65ms, two 20ms soft pulses at 660Hz & 880Hz)
        steer_a = _soft_tone(sample_rate, 20.0, 660.0, harmonic2=0.14, attack_pow=0.8)
        steer_b = _soft_tone(sample_rate, 20.0, 880.0, harmonic2=0.14, attack_pow=0.8)
        gap_25ms = np.zeros(max(1, int(round(sample_rate * 0.025))), dtype=np.float32)
        steer = _finalize_earcon(np.concatenate([steer_a, gap_25ms, steer_b]), 0.19)

        # 4) "delegated": gentle ascending triad shimmer (~90ms, 523/659/784Hz)
        d1 = _soft_tone(sample_rate, 28.0, 523.25, harmonic2=0.18)
        d2 = _soft_tone(sample_rate, 28.0, 659.25, harmonic2=0.18)
        d3 = _soft_tone(sample_rate, 34.0, 783.99, harmonic2=0.22)
        n_del = max(len(d1) + len(d2) + len(d3) - int(round(sample_rate * 0.012)), int(round(sample_rate * 0.090)))
        del_buf = np.zeros(n_del, dtype=np.float32)
        o1 = 0
        o2 = min(n_del - len(d2), int(round(sample_rate * 0.026)))
        o3 = min(n_del - len(d3), int(round(sample_rate * 0.052)))
        del_buf[o1 : o1 + len(d1)] += d1
        del_buf[o2 : o2 + len(d2)] += d2
        del_buf[o3 : o3 + len(d3)] += d3
        delegated = _finalize_earcon(del_buf, 0.20)

        # 5) "undo": soft descending two-note sweep (~70ms, 740Hz -> 494Hz)
        undo_a = _soft_tone(sample_rate, 32.0, 739.99, 620.0, harmonic2=0.14)
        undo_b = _soft_tone(sample_rate, 33.0, 587.33, 493.88, harmonic2=0.14)
        undo = _finalize_earcon(np.concatenate([undo_a, gap_5ms, undo_b]), 0.18)

        # 6) "dismiss": very soft muted low tap (~35ms, 330Hz)
        dismiss_sig = _soft_tone(sample_rate, 35.0, 330.0, harmonic2=0.08, attack_pow=1.1)
        dismiss = _finalize_earcon(dismiss_sig, 0.16)

        # 7) "error": gentle muted descending double-thud (~90ms, 280Hz -> 210Hz)
        err_a = _soft_tone(sample_rate, 38.0, 280.0, 250.0, harmonic2=0.10, attack_pow=1.0)
        err_b = _soft_tone(sample_rate, 44.0, 235.0, 210.0, harmonic2=0.10, attack_pow=1.0)
        error = _finalize_earcon(np.concatenate([err_a, gap_8ms, err_b]), 0.19)

        result = {
            "wake": wake,
            "tick": tick,
            "steer": steer,
            "delegated": delegated,
            "undo": undo,
            "dismiss": dismiss,
            "error": error,
        }
        _EARCON_CACHE[sample_rate] = result
        return dict(result)


def make_thinking_pulse(sample_rate: int = 24000) -> bytes:
    """Subtle, low-volume 70ms warm pulse emitted once during long silent tool runs (>2.5s)."""
    a = _soft_tone(sample_rate, 34.0, 440.0, 493.88, harmonic2=0.12, attack_pow=1.2)
    b = _soft_tone(sample_rate, 36.0, 523.25, 523.25, harmonic2=0.10, attack_pow=1.2)
    gap = np.zeros(max(1, int(round(sample_rate * 0.008))), dtype=np.float32)
    return _finalize_earcon(np.concatenate([a, gap, b]), target_peak=0.11)


@dataclass
class _AudioItem:
    pcm: np.ndarray
    text_len: int
    on_progress: Callable[[int], None] | None
    pos: int = 0
    chars_emitted: int = 0
    aborted: bool = False
    done_event: threading.Event = field(default_factory=threading.Event)


class PersistentAudioPlayer:
    """Warm persistent 24kHz mono PCM16 audio player with gapless queue,
    proportional spoken-char progress tracking, and <15ms click-free barge-in abort.
    """

    def __init__(self, sample_rate: int = 24000, *, use_sounddevice: bool = True) -> None:
        self.sample_rate = int(sample_rate)
        self._blocksize = max(1, int(round(self.sample_rate * 0.020)))  # 20ms (480 @ 24kHz)
        self._lock = threading.Lock()
        self._queue: collections.deque[_AudioItem] = collections.deque()
        self._current: _AudioItem | None = None
        self._fade_buf: np.ndarray | None = None
        self._fade_pos: int = 0
        self._closed: bool = False
        self._backend: str = "none"
        self._sd_stream = None
        self._pw_proc: subprocess.Popen[bytes] | None = None
        self._pw_thread: threading.Thread | None = None
        self._pw_stop = threading.Event()

        self._progress_q: queue.SimpleQueue[tuple[str, object, object]] = queue.SimpleQueue()
        self._progress_thread = threading.Thread(
            target=self._progress_worker, name="jarvis-audio-progress", daemon=True
        )
        self._progress_thread.start()

        if use_sounddevice and sd is not None:
            try:
                stream = sd.OutputStream(
                    samplerate=self.sample_rate,
                    channels=1,
                    dtype="int16",
                    blocksize=self._blocksize,
                    callback=self._sd_callback,
                )
                stream.start()
                self._sd_stream = stream
                self._backend = "sounddevice"
            except Exception:
                self._sd_stream = None

        if self._sd_stream is None:
            self._start_pwcat_fallback()

    def _start_pwcat_fallback(self) -> None:
        self._backend = "pw-cat"
        self._pw_proc = self._spawn_pwcat()
        self._pw_thread = threading.Thread(
            target=self._pwcat_writer_loop, name="jarvis-pwcat-writer", daemon=True
        )
        self._pw_thread.start()

    def _spawn_pwcat(self) -> subprocess.Popen[bytes] | None:
        try:
            return subprocess.Popen(
                [
                    "pw-cat",
                    "--playback",
                    "--raw",
                    "--rate",
                    str(self.sample_rate),
                    "--channels",
                    "1",
                    "--format",
                    "s16",
                    "-",
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            return None

    def _progress_worker(self) -> None:
        while True:
            kind, target, payload = self._progress_q.get()
            if kind == "stop":
                break
            if kind == "progress":
                cb = target
                delta = int(payload)  # type: ignore[arg-type]
                if callable(cb) and delta > 0:
                    try:
                        cb(delta)
                    except Exception:
                        pass
            elif kind == "done":
                ev = target
                if isinstance(ev, threading.Event):
                    ev.set()

    def _pull_frame(self, frames: int) -> np.ndarray:
        """Pull `frames` int16 samples from active fade buffer or playback queue."""
        out = np.zeros(frames, dtype=np.int16)
        progress_events: list[tuple[Callable[[int], None], int]] = []
        done_events: list[threading.Event] = []

        with self._lock:
            if self._closed:
                return out

            written = 0

            # Drain any active barge-in fade-out tail first for click-free silence.
            if self._fade_buf is not None:
                rem_fade = len(self._fade_buf) - self._fade_pos
                take = min(frames, rem_fade)
                if take > 0:
                    out[:take] = self._fade_buf[self._fade_pos : self._fade_pos + take]
                    self._fade_pos += take
                    written += take
                if self._fade_pos >= len(self._fade_buf):
                    self._fade_buf = None
                    self._fade_pos = 0

            while written < frames:
                if self._current is None:
                    if not self._queue:
                        break
                    self._current = self._queue.popleft()

                item = self._current
                total = len(item.pcm)
                if total == 0 or item.pos >= total:
                    done_events.append(item.done_event)
                    self._current = None
                    continue

                take = min(frames - written, total - item.pos)
                out[written : written + take] = item.pcm[item.pos : item.pos + take]
                item.pos += take
                written += take

                if item.text_len > 0 and item.on_progress is not None:
                    if item.pos >= total:
                        target_chars = item.text_len
                    else:
                        target_chars = min(item.text_len, int(round(item.text_len * (item.pos / total))))
                    delta = target_chars - item.chars_emitted
                    if delta > 0:
                        item.chars_emitted = target_chars
                        progress_events.append((item.on_progress, delta))

                if item.pos >= total:
                    done_events.append(item.done_event)
                    self._current = None

        for cb, delta in progress_events:
            self._progress_q.put(("progress", cb, delta))
        for ev in done_events:
            self._progress_q.put(("done", ev, None))

        return out

    def _sd_callback(self, outdata, frames: int, time_info, status) -> None:
        buf = self._pull_frame(frames)
        outdata[:, 0] = buf

    def _pwcat_writer_loop(self) -> None:
        frame_sec = self._blocksize / float(self.sample_rate)
        next_tick = time.monotonic()
        while not self._pw_stop.is_set():
            has_audio = self.is_playing or self._fade_buf is not None
            if not has_audio:
                time.sleep(0.005)
                next_tick = time.monotonic()
                continue

            buf = self._pull_frame(self._blocksize)
            proc = self._pw_proc
            if proc is None or proc.poll() is not None:
                proc = self._spawn_pwcat()
                self._pw_proc = proc

            if proc is not None and proc.stdin is not None:
                try:
                    proc.stdin.write(buf.tobytes())
                    proc.stdin.flush()
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                    self._pw_proc = None

            next_tick += frame_sec
            sleep_for = next_tick - time.monotonic()
            if sleep_for > 0:
                time.sleep(sleep_for)
            else:
                next_tick = time.monotonic()

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def is_playing(self) -> bool:
        with self._lock:
            return self._current is not None or len(self._queue) > 0

    def _enqueue_item(
        self,
        pcm24: bytes,
        text_len: int = 0,
        on_progress: Callable[[int], None] | None = None,
    ) -> _AudioItem:
        n_samples = len(pcm24) // 2
        if n_samples <= 0:
            item = _AudioItem(
                pcm=np.empty(0, dtype=np.int16),
                text_len=max(0, int(text_len)),
                on_progress=on_progress,
            )
            if item.text_len > 0 and item.on_progress is not None:
                self._progress_q.put(("progress", item.on_progress, item.text_len))
            self._progress_q.put(("done", item.done_event, None))
            return item

        arr = np.frombuffer(pcm24[: n_samples * 2], dtype=np.int16).copy()
        item = _AudioItem(
            pcm=arr,
            text_len=max(0, int(text_len)),
            on_progress=on_progress,
        )
        with self._lock:
            if self._closed:
                item.aborted = True
                item.done_event.set()
                return item
            self._queue.append(item)
        return item

    def enqueue(
        self,
        pcm24: bytes,
        text_len: int = 0,
        on_progress: Callable[[int], None] | None = None,
    ) -> None:
        """Queue mono PCM16 audio for gapless playback with proportional char progress."""
        self._enqueue_item(pcm24, text_len=text_len, on_progress=on_progress)

    async def play_and_wait(
        self,
        pcm24: bytes,
        text_len: int = 0,
        on_progress: Callable[[int], None] | None = None,
        abort_check: Callable[[], bool] | None = None,
    ) -> bool:
        """Queue audio and await completion without blocking the event loop. Returns False if aborted."""
        item = self._enqueue_item(pcm24, text_len=text_len, on_progress=on_progress)
        while not item.done_event.is_set():
            if abort_check is not None:
                try:
                    if abort_check():
                        self.abort()
                        return False
                except Exception:
                    pass
            await asyncio.sleep(0.008)
        return not item.aborted

    async def wait_idle(self, *, abort_check: Callable[[], bool] | None = None) -> bool:
        """Await until all queued audio finishes playing. Returns False if aborted."""
        while self.is_playing:
            if abort_check is not None:
                try:
                    if abort_check():
                        self.abort()
                        return False
                except Exception:
                    pass
            await asyncio.sleep(0.010)
        return True

    def abort(self, fade_ms: float = 12.0) -> float:
        """Instant <15ms barge-in flush with smooth linear fade-out on active frame."""
        t0 = time.perf_counter()
        to_release: list[_AudioItem] = []

        with self._lock:
            while self._queue:
                pending = self._queue.popleft()
                pending.aborted = True
                to_release.append(pending)

            cur = self._current
            self._current = None
            if cur is not None:
                cur.aborted = True
                to_release.append(cur)
                if fade_ms > 0.0 and cur.pos < len(cur.pcm):
                    fade_n = max(1, int(round(self.sample_rate * fade_ms / 1000.0)))
                    tail = cur.pcm[cur.pos : cur.pos + fade_n]
                    if tail.size > 0:
                        ramp = np.linspace(1.0, 0.0, len(tail), endpoint=False, dtype=np.float32)
                        self._fade_buf = np.round(tail.astype(np.float32) * ramp).astype(np.int16)
                        self._fade_pos = 0
                else:
                    self._fade_buf = None
                    self._fade_pos = 0

        for item in to_release:
            item.done_event.set()

        return (time.perf_counter() - t0) * 1000.0

    def close(self) -> None:
        """Release audio stream and worker threads cleanly."""
        with self._lock:
            if self._closed:
                return
            self._closed = True

        self.abort(fade_ms=0.0)
        self._pw_stop.set()

        if self._sd_stream is not None:
            try:
                self._sd_stream.stop()
                self._sd_stream.close()
            except Exception:
                pass
            self._sd_stream = None

        if self._pw_proc is not None:
            try:
                if self._pw_proc.stdin is not None:
                    self._pw_proc.stdin.close()
                self._pw_proc.terminate()
                self._pw_proc.wait(timeout=0.5)
            except Exception:
                try:
                    self._pw_proc.kill()
                except Exception:
                    pass
            self._pw_proc = None

        if self._pw_thread is not None and self._pw_thread.is_alive():
            self._pw_thread.join(timeout=0.5)

        self._progress_q.put(("stop", None, None))
        if self._progress_thread.is_alive():
            self._progress_thread.join(timeout=0.5)

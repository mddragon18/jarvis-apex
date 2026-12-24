"""Async binary-framed UNIX socket client for the native C++20 `june-audio` engine.

Speaks the exact 8-byte little-endian header protocol defined in
`native/june_audio/src/protocol.hpp`:
    struct FrameHeader { uint8_t type; uint8_t flags; uint16_t channel_id; uint32_t payload_len; };
"""
from __future__ import annotations

import asyncio
import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

HDR_FMT = "<BBHI"
HDR_SIZE = struct.calcsize(HDR_FMT)  # 8 bytes

# Commands: Python -> C++20 june-audio
CMD_SET_STATE = 0x01
CMD_FORCE_CAPTURE = 0x02
CMD_DISMISS = 0x03
CMD_PLAY_PCM24 = 0x04
CMD_ABORT_PLAYBACK = 0x05
CMD_SET_CAPTURE_NODE = 0x06
CMD_PHONE_START = 0x07
CMD_PHONE_PCM16 = 0x08
CMD_PHONE_END = 0x09
CMD_PHONE_CANCEL = 0x0A
CMD_SNAPSHOT_AMBIENT = 0x0B
CMD_PING = 0x0C

# Events: C++20 june-audio -> Python
EVT_WAKE = 0x81
EVT_AUDIO_FRAME = 0x82
EVT_TURN_COMPLETE = 0x83
EVT_BARGE_IN = 0x84
EVT_WAVEFORM = 0x85
EVT_PLAYBACK_IDLE = 0x86
EVT_AMBIENT_DUMP = 0x87
EVT_PONG = 0x88
EVT_CAPTURE_ABORTED = 0x89

STATE_MAP = {
    "idle": 0,
    "listening": 1,
    "processing": 2,
    "speaking": 3,
    "followup": 4,
    "remote_busy": 5,
}

DEFAULT_AUDIO_SOCK = Path("/run/user/1000/jarvis/audio.sock")


@dataclass
class WakeEvent:
    score: float
    raw_db: float
    forced: bool
    followup: bool


@dataclass
class TurnCompleteEvent:
    channel_id: int
    voiced_ms: float
    smart_turn_prob: float
    smart_turn_ms: float
    forced: bool
    followup: bool
    reason: str


@dataclass
class BargeInEvent:
    raw_db: float
    vad_conf: float


class NativeAudioClient:
    """Persistent async IPC bridge to `june-audio` with automatic reconnection."""

    def __init__(
        self,
        sock_path: Path | str = DEFAULT_AUDIO_SOCK,
        *,
        on_wake: Optional[Callable[[WakeEvent], Awaitable[None]]] = None,
        on_audio_frame: Optional[Callable[[int, bytes], Awaitable[None]]] = None,
        on_turn_complete: Optional[Callable[[TurnCompleteEvent], Awaitable[None]]] = None,
        on_barge_in: Optional[Callable[[BargeInEvent], Awaitable[None]]] = None,
        on_waveform: Optional[Callable[[float], None]] = None,
        on_capture_aborted: Optional[Callable[[int, str], Awaitable[None]]] = None,
        on_connected: Optional[Callable[[], Awaitable[None]]] = None,
    ) -> None:
        self.sock_path = Path(sock_path)
        self._on_wake = on_wake
        self._on_audio_frame = on_audio_frame
        self._on_turn_complete = on_turn_complete
        self._on_barge_in = on_barge_in
        self._on_waveform = on_waveform
        self._on_capture_aborted = on_capture_aborted
        self._on_connected = on_connected

        self._reader: Optional[asyncio.StreamReader] = None
        self._writer: Optional[asyncio.StreamWriter] = None
        self._write_lock = asyncio.Lock()
        self._connected_ev = asyncio.Event()
        self._playback_idle_ev = asyncio.Event()
        self._playback_idle_ev.set()
        self._pong_fut: Optional[asyncio.Future[dict[str, Any]]] = None
        self._ambient_fut: Optional[asyncio.Future[bytes]] = None
        self._task: Optional[asyncio.Task] = None
        self._stop = False

    @property
    def connected(self) -> bool:
        return self._connected_ev.is_set() and self._writer is not None

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._stop = False
            self._task = asyncio.create_task(self._run_loop(), name="june-audio-ipc")

    async def wait_connected(self, timeout: float = 5.0) -> bool:
        try:
            await asyncio.wait_for(self._connected_ev.wait(), timeout=timeout)
            return True
        except asyncio.TimeoutError:
            return False

    async def close(self) -> None:
        self._stop = True
        self._connected_ev.clear()
        if self._writer is not None:
            try:
                self._writer.close()
                await self._writer.wait_closed()
            except Exception:
                pass
            self._writer = None
        if self._task is not None and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self._task = None

    async def _send(self, msg_type: int, channel_id: int = 0, payload: bytes = b"") -> bool:
        async with self._write_lock:
            w = self._writer
            if w is None or w.is_closing():
                return False
            try:
                hdr = struct.pack(HDR_FMT, msg_type, 0, channel_id, len(payload))
                w.write(hdr)
                if payload:
                    w.write(payload)
                await w.drain()
                return True
            except Exception:
                self._connected_ev.clear()
                return False

    # ---- Downstream Commands ----
    async def set_state(self, state: str, followup_ms: int = 0) -> None:
        st_code = STATE_MAP.get(state, 0)
        await self._send(CMD_SET_STATE, 0, struct.pack("<BI", st_code, max(0, int(followup_ms))))

    async def force_capture(self) -> None:
        await self._send(CMD_FORCE_CAPTURE)

    async def dismiss(self) -> None:
        await self._send(CMD_DISMISS)

    async def play_pcm24(self, pcm24: bytes) -> None:
        if not pcm24:
            return
        self._playback_idle_ev.clear()
        await self._send(CMD_PLAY_PCM24, 0, pcm24)

    async def abort_playback(self, fade_ms: int = 12) -> None:
        await self._send(CMD_ABORT_PLAYBACK, 0, struct.pack("<H", max(0, int(fade_ms))))
        self._playback_idle_ev.set()

    async def wait_playback_idle(self, timeout: float = 30.0) -> None:
        try:
            await asyncio.wait_for(self._playback_idle_ev.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            self._playback_idle_ev.set()

    async def set_capture_node(self, node_name: str, sink_mode: int | bool) -> None:
        # sink_mode: 0=headphones/earbuds, 1=external PipeWire AEC (KEF), 2=open/BT speaker
        mode_byte = int(sink_mode) if not isinstance(sink_mode, bool) else (1 if sink_mode else 0)
        payload = struct.pack("<B", max(0, min(2, mode_byte))) + node_name.encode("utf-8")
        await self._send(CMD_SET_CAPTURE_NODE, 0, payload)

    async def phone_start(self, channel_id: int, *, in_followup: bool = False) -> None:
        await self._send(CMD_PHONE_START, channel_id, struct.pack("<B", 1 if in_followup else 0))

    async def phone_feed_pcm16(self, channel_id: int, pcm16: bytes) -> None:
        if pcm16:
            await self._send(CMD_PHONE_PCM16, channel_id, pcm16)

    async def phone_end(self, channel_id: int) -> None:
        await self._send(CMD_PHONE_END, channel_id)

    async def phone_cancel(self, channel_id: int) -> None:
        await self._send(CMD_PHONE_CANCEL, channel_id)

    async def snapshot_ambient(self, seconds: int = 30, timeout: float = 2.0) -> bytes:
        loop = asyncio.get_running_loop()
        self._ambient_fut = loop.create_future()
        ok = await self._send(CMD_SNAPSHOT_AMBIENT, 0, struct.pack("<I", max(1, min(180, int(seconds)))))
        if not ok:
            return b""
        try:
            return await asyncio.wait_for(self._ambient_fut, timeout=timeout)
        except asyncio.TimeoutError:
            return b""
        finally:
            self._ambient_fut = None

    async def ping(self, timeout: float = 1.5) -> dict[str, Any]:
        loop = asyncio.get_running_loop()
        self._pong_fut = loop.create_future()
        ok = await self._send(CMD_PING)
        if not ok:
            return {"ok": False, "error": "not_connected"}
        try:
            return await asyncio.wait_for(self._pong_fut, timeout=timeout)
        except asyncio.TimeoutError:
            return {"ok": False, "error": "timeout"}
        finally:
            self._pong_fut = None

    # ---- Upstream Event Loop ----
    async def _run_loop(self) -> None:
        backoff = 0.25
        while not self._stop:
            try:
                reader, writer = await asyncio.open_unix_connection(str(self.sock_path), limit=8 * 1024 * 1024)
                self._reader = reader
                self._writer = writer
                self._connected_ev.set()
                backoff = 0.25
                print(f"[jarvis-voice:native] Connected to june-audio at {self.sock_path}", flush=True)
                if self._on_connected is not None:
                    await self._on_connected()

                while not self._stop:
                    raw_hdr = await reader.readexactly(HDR_SIZE)
                    msg_type, _flags, ch_id, plen = struct.unpack(HDR_FMT, raw_hdr)
                    payload = await reader.readexactly(plen) if plen > 0 else b""
                    await self._dispatch(msg_type, ch_id, payload)
            except asyncio.CancelledError:
                break
            except (EOFError, asyncio.IncompleteReadError, ConnectionError, FileNotFoundError, OSError):
                self._connected_ev.clear()
                self._playback_idle_ev.set()
                if self._writer is not None:
                    try:
                        self._writer.close()
                    except Exception:
                        pass
                    self._writer = None
                if not self._stop:
                    await asyncio.sleep(backoff)
                    backoff = min(2.0, backoff * 1.5)

    async def _dispatch(self, msg_type: int, ch_id: int, payload: bytes) -> None:
        if msg_type == EVT_WAVEFORM and len(payload) >= 4:
            if self._on_waveform is not None:
                (lvl,) = struct.unpack("<f", payload[:4])
                self._on_waveform(lvl)
            return

        if msg_type == EVT_AUDIO_FRAME:
            if self._on_audio_frame is not None:
                await self._on_audio_frame(ch_id, payload)
            return

        if msg_type == EVT_WAKE and len(payload) >= 10:
            score, raw_db, forced, followup = struct.unpack("<ffBB", payload[:10])
            if self._on_wake is not None:
                await self._on_wake(WakeEvent(score=score, raw_db=raw_db, forced=bool(forced), followup=bool(followup)))
            return

        if msg_type == EVT_TURN_COMPLETE and len(payload) >= 14:
            voiced_ms, st_prob, st_ms, forced, followup = struct.unpack("<fffBB", payload[:14])
            reason = payload[14:].decode("utf-8", errors="replace")
            if self._on_turn_complete is not None:
                await self._on_turn_complete(
                    TurnCompleteEvent(
                        channel_id=ch_id,
                        voiced_ms=voiced_ms,
                        smart_turn_prob=st_prob,
                        smart_turn_ms=st_ms,
                        forced=bool(forced),
                        followup=bool(followup),
                        reason=reason,
                    )
                )
            return

        if msg_type == EVT_BARGE_IN and len(payload) >= 8:
            raw_db, vad_conf = struct.unpack("<ff", payload[:8])
            if self._on_barge_in is not None:
                await self._on_barge_in(BargeInEvent(raw_db=raw_db, vad_conf=vad_conf))
            return

        if msg_type == EVT_PLAYBACK_IDLE:
            self._playback_idle_ev.set()
            return

        if msg_type == EVT_CAPTURE_ABORTED:
            reason = payload.decode("utf-8", errors="replace")
            if self._on_capture_aborted is not None:
                await self._on_capture_aborted(ch_id, reason)
            return

        if msg_type == EVT_PONG:
            if self._pong_fut is not None and not self._pong_fut.done():
                try:
                    self._pong_fut.set_result(json.loads(payload.decode("utf-8", errors="replace")))
                except Exception:
                    self._pong_fut.set_result({"ok": False})
            return

        if msg_type == EVT_AMBIENT_DUMP:
            if self._ambient_fut is not None and not self._ambient_fut.done():
                self._ambient_fut.set_result(payload)
            return


class NativeAudioPlayer:
    """Drop-in replacement for `PersistentAudioPlayer` backed by C++20 `june-audio` PipeWire + AEC3."""

    def __init__(self, client: NativeAudioClient, sample_rate: int = 24000) -> None:
        self._client = client
        self.sample_rate = int(sample_rate)

    def enqueue(self, pcm24: bytes, *args: Any, **kwargs: Any) -> None:
        if pcm24:
            asyncio.create_task(self._client.play_pcm24(pcm24))

    def abort(self, fade_ms: float = 12.0) -> float:
        asyncio.create_task(self._client.abort_playback(int(fade_ms)))
        return 0.0

    async def wait_idle(self, timeout: float = 30.0) -> bool:
        await self._client.wait_playback_idle(timeout=timeout)
        return True

    def close(self) -> None:
        pass

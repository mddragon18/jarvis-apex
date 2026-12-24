"""Unified lean `jarvis-voice` brain backed by native C++20 `june-audio`.

Architecture:
  - Native C++20 `june-audio` (`jarvis-audio.service`, ~50-80 MB RSS, <1.5% idle CPU):
      libpipewire-0.3 duplex I/O + WebRTC AEC3 + DeskMicPreAmp + single shared ORT runtime
      (Silero VAD v5 + OpenWakeWord `hey_june` + C++20 Whisper Log-Mel + Smart Turn v3.2 + 180s PCM ring)
  - Lean Python `jarvis-voice` (`jarvis-edge.service`, ~140 MB RSS, ~0% idle CPU):
      Pipecat async orchestration bus (Streaming Gemini STT -> Hermes `high` -> Phonon 31M TTS -> NativeAudioPlayer),
      Android phone WebSocket (`ws://0.0.0.0:8651/ws/voice`, `/health`),
      embedded `:8650` wake arbiter, `/run/user/1000/jarvis/wake.sock`,
      embedded Sentinel (`events.sock`/Kanban/D-Bus/Reminders), and Hardware Panic override.
  - ZERO `onnxruntime`, `openwakeword`, `sherpa_onnx`, `moonshine_voice`, `livekit`, `cv2`, or `pw-cat`
    subprocesses loaded in this Python process.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
from pathlib import Path
from typing import Any, Optional

from aiohttp import WSMsgType, web
from pipecat.frames.frames import (
    EndFrame,
    InputAudioRawFrame,
    InterruptionFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask

from jarvis_audio.pipewire_duck import PipeWireDucker, watch_default_sink_changes
from jarvis_audio.vocab_bias import collect_dynamic_keyterms
from jarvis_skydive.human_override import send_hud
from jarvis_voice.helpers import is_headphone_sink_active, select_pipewire_capture_node
from jarvis_voice.native_audio_client import (
    DEFAULT_AUDIO_SOCK,
    BargeInEvent,
    NativeAudioClient,
    NativeAudioPlayer,
    TurnCompleteEvent,
    WakeEvent,
)
from jarvis_voice.pipeline import (
    AudioSinkProcessor,
    HermesLLMProcessor,
    PhononTTSProcessor,
    TextTurnFrame,
)
from jarvis_voice.session_lock import DeviceSessionLock, RemoteDeviceChannel
from jarvis_voice.stt_streaming import StreamingSTTProcessor, TurnContextFrame

WAKE_SOCK = Path("/run/user/1000/jarvis/wake.sock")
WS_HOST = os.environ.get("JARVIS_WS_HOST", "0.0.0.0")
WS_PORT = int(os.environ.get("JARVIS_WS_PORT", "8651"))
ARBITER_HOST = os.environ.get("JARVIS_ARBITER_HOST", "0.0.0.0")
ARBITER_PORT = int(os.environ.get("JARVIS_ARBITER_PORT", "8650"))


class JarvisVoiceDaemon:
    """Unified lean voice brain coordinating native C++20 `june-audio`, Hermes, and Android phone WS."""

    def __init__(
        self,
        *,
        device_id: str = "serpent",
        ws_host: str = WS_HOST,
        ws_port: int = WS_PORT,
        arbiter_host: str = ARBITER_HOST,
        arbiter_port: int = ARBITER_PORT,
        audio_sock: Path | str = DEFAULT_AUDIO_SOCK,
        embed_sentinel: bool = True,
        embed_panic: bool = True,
    ) -> None:
        self.device_id = device_id
        self.ws_host = ws_host
        self.ws_port = ws_port
        self.arbiter_host = arbiter_host
        self.arbiter_port = arbiter_port
        self.audio_sock = Path(audio_sock)
        self.embed_sentinel = embed_sentinel
        self.embed_panic = embed_panic

        self._stop_event = asyncio.Event()
        self._followup_expiry_task: Optional[asyncio.Task] = None
        self.ducker = PipeWireDucker()

        # Remote Android phone channel registry (channel_id >= 1)
        self._next_ch_id = 1
        self._phone_ch_to_dev: dict[int, str] = {}
        self._phone_ch_active: dict[int, bool] = {}

        self.lock = DeviceSessionLock(local_device_id=device_id, on_change=self._on_lock_change)

        node_name, has_ext_aec = select_pipewire_capture_node()
        self._node_name = node_name
        self._has_ext_aec = has_ext_aec
        self._earbuds_only_speech = os.environ.get("JARVIS_EARBUDS_ONLY_SPEECH", "0").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        self._manual_quiet_mode = False
        self._headphones_connected = is_headphone_sink_active()

        # Native C++20 june-audio IPC client + PipeWire/AEC3-backed player
        self.audio = NativeAudioClient(
            self.audio_sock,
            on_wake=self._on_native_wake,
            on_audio_frame=self._on_native_audio_frame,
            on_turn_complete=self._on_native_turn_complete,
            on_barge_in=self._on_native_barge_in,
            on_waveform=self._on_native_waveform,
            on_capture_aborted=self._on_native_capture_aborted,
            on_connected=self._on_native_connected,
        )
        self.native_player = NativeAudioPlayer(self.audio, sample_rate=24000)

        # Build lean Pipecat orchestration pipeline (zero local ONNX in Python)
        self.sink = AudioSinkProcessor(
            device_id=device_id,
            session_lock=self.lock,
            player=self.native_player,
            on_hud_event=send_hud,
        )
        self.tts = PhononTTSProcessor()
        self.llm = HermesLLMProcessor(
            device_id=device_id,
            session_lock=self.lock,
            on_hud_event=send_hud,
            on_play_earcon=self.sink.play_earcon,
        )
        self._sync_quiet_mode(notify_hud=False)

        def _on_interim(dev: str, text: str) -> None:
            send_hud({"type": "island", "active": True, "mode": "listening", "text": text, "user_text": text})
            ch = self.lock.get_channel(dev)
            if ch is not None:
                asyncio.create_task(ch.send_json({"phase": "listening", "transcript": text}))

        self.stt = StreamingSTTProcessor(on_interim_caption=_on_interim)

        self.pipeline = Pipeline([self.stt, self.llm, self.tts, self.sink])
        self.task = PipelineTask(
            self.pipeline,
            params=PipelineParams(audio_in_sample_rate=16000, audio_out_sample_rate=24000, enable_metrics=False),
            idle_timeout_secs=None,
            cancel_on_idle_timeout=False,
            enable_rtvi=False,
        )
        self.runner: Optional[PipelineRunner] = None

    # ------------------------------------------------------------------
    # Lock <-> Native C++20 june-audio State Mirroring
    # ------------------------------------------------------------------
    def _on_lock_change(self, owner: Optional[str], state: str, followup_ms: int) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        if self._followup_expiry_task is not None and not self._followup_expiry_task.done():
            self._followup_expiry_task.cancel()
            self._followup_expiry_task = None

        if owner and self.lock.is_remote(owner) and state != "idle":
            native_state = "remote_busy"
            native_fu_ms = 0
        else:
            native_state = state
            native_fu_ms = followup_ms

        loop.create_task(self.audio.set_state(native_state, native_fu_ms))

        if state == "followup" and followup_ms > 0:
            async def _expire() -> None:
                try:
                    await asyncio.sleep(followup_ms / 1000.0 + 0.08)
                    prev_owner = self.lock.owner
                    self.lock._expire_if_needed()
                    if self.lock.state == "idle":
                        if prev_owner == self.device_id or prev_owner == "hud":
                            send_hud({"type": "island", "active": False, "mode": "idle", "text": "", "followup_ms": 0})
                except asyncio.CancelledError:
                    return

            self._followup_expiry_task = loop.create_task(_expire(), name="followup-expiry")

    def _current_sink_mode(self) -> int:
        # 0 = earbuds/headphones (no speaker echo), 1 = external AEC (KEF), 2 = open / BT speaker
        if self._has_ext_aec:
            return 1
        return 0 if self._headphones_connected else 2

    async def _on_native_connected(self) -> None:
        await self.audio.set_capture_node(self._node_name, self._current_sink_mode())
        snap = self.lock.snapshot()
        self._on_lock_change(snap["owner"], snap["state"], snap["followup_remaining_ms"])

    # ------------------------------------------------------------------
    # Native C++20 june-audio Upstream Event Handlers
    # ------------------------------------------------------------------
    def _sync_quiet_mode(self, *, notify_hud: bool = True) -> None:
        effective_quiet = self._manual_quiet_mode or (self._earbuds_only_speech and not self._headphones_connected)
        changed = self.llm.quiet_mode != effective_quiet
        self.llm.quiet_mode = effective_quiet
        if changed:
            print(
                f"[jarvis-voice:audio] desktop_quiet={effective_quiet} "
                f"(headphones={self._headphones_connected}, manual={self._manual_quiet_mode})",
                flush=True,
            )
            if notify_hud:
                send_hud({"type": "status_meta", "quiet_mode": effective_quiet})

    async def _on_native_wake(self, ev: WakeEvent) -> None:
        if not self.lock.acquire(self.device_id, state="listening", force=ev.forced or ev.followup):
            return
        if not ev.followup and not self.llm.quiet_mode:
            self.sink.play_earcon("wake")
        asyncio.create_task(self.ducker.duck())
        send_hud({"type": "island", "active": True, "mode": "listening", "text": "Listening", "followup_ms": 0})
        await self.task.queue_frame(
            TurnContextFrame(device_id=self.device_id, forced=ev.forced, in_followup=ev.followup)
        )
        await self.task.queue_frame(UserStartedSpeakingFrame())

    async def _on_native_audio_frame(self, channel_id: int, pcm16: bytes) -> None:
        if pcm16:
            await self.task.queue_frame(InputAudioRawFrame(audio=pcm16, sample_rate=16000, num_channels=1))

    async def _on_native_turn_complete(self, ev: TurnCompleteEvent) -> None:
        if ev.channel_id == 0:
            dev = self.device_id
            asyncio.create_task(self.ducker.restore())
        else:
            dev = self._phone_ch_to_dev.get(ev.channel_id, "android")
            self._phone_ch_active[ev.channel_id] = False
            ch = self.lock.get_channel(dev)
            if ch is not None:
                try:
                    await ch.send_json({"phase": "thinking"})
                except Exception:
                    pass

        print(
            f"[jarvis-voice:{dev}] native_turn_done reason={ev.reason} "
            f"voiced={ev.voiced_ms:.0f}ms prob={ev.smart_turn_prob:.2f} st={ev.smart_turn_ms:.1f}ms",
            flush=True,
        )
        self.lock.set_state(dev, "processing")
        await self.task.queue_frame(
            TurnContextFrame(
                device_id=dev,
                forced=ev.forced,
                in_followup=ev.followup,
                voiced_ms=ev.voiced_ms,
            )
        )
        await self.task.queue_frame(UserStoppedSpeakingFrame())

    async def _on_native_barge_in(self, ev: BargeInEvent) -> None:
        print(f"[jarvis-voice:{self.device_id}] BARGE-IN raw={ev.raw_db:.1f}dB vad={ev.vad_conf:.2f}", flush=True)
        await self.audio.abort_playback(12)
        await self.task.queue_frame(InterruptionFrame())

    def _on_native_waveform(self, level: float) -> None:
        send_hud({"type": "waveform", "level": round(level, 3)})

    async def _on_native_capture_aborted(self, channel_id: int, reason: str) -> None:
        if channel_id == 0:
            asyncio.create_task(self.ducker.restore())
            self.lock.release(self.device_id)
            send_hud({"type": "island", "active": False, "mode": "idle", "text": "", "followup_ms": 0})
            await self.task.queue_frame(InterruptionFrame())

    # ------------------------------------------------------------------
    # HTTP / WebSocket Servers (:8651 phone voice + :8650 arbiter compat)
    # ------------------------------------------------------------------
    def create_ws_app(self) -> web.Application:
        app = web.Application()

        async def _health(_req: web.Request) -> web.Response:
            native_stats = await self.audio.ping(timeout=0.5) if self.audio.connected else {"ok": False}
            return web.json_response(
                {
                    "ok": True,
                    "service": "jarvis-voice-native-cpp20",
                    "device_id": self.device_id,
                    "sample_rate_in": 16000,
                    "sample_rate_out": 24000,
                    "session_lock": self.lock.snapshot(),
                    "audio_engine": native_stats,
                }
            )

        async def _ws_voice(request: web.Request) -> web.WebSocketResponse:
            ws = web.WebSocketResponse(heartbeat=20.0, max_msg_size=4 * 1024 * 1024)
            await ws.prepare(request)
            dev_id = (request.query.get("device_id") or "android").strip() or "android"
            ch_id = self._next_ch_id
            self._next_ch_id += 1
            self._phone_ch_to_dev[ch_id] = dev_id
            self._phone_ch_active[ch_id] = False
            print(f"[jarvis-voice:ws] Connected client={dev_id} ch={ch_id} remote={request.remote}", flush=True)

            async def _send_json(payload: dict[str, Any]) -> None:
                if not ws.closed:
                    await ws.send_json(payload)

            async def _send_pcm24(pcm24: bytes) -> None:
                if not ws.closed and pcm24:
                    await ws.send_bytes(pcm24)

            self.lock.register_channel(RemoteDeviceChannel(dev_id, _send_json, _send_pcm24))
            await _send_json({"type": "ready", "phase": "ready", "device_id": dev_id, "sample_rate_out": 24000})

            async def _start_phone_turn(*, in_followup: bool) -> None:
                if self.lock.state in ("processing", "speaking") or self._phone_ch_active.get(ch_id):
                    await self.task.queue_frame(InterruptionFrame())
                self.lock.acquire(dev_id, state="listening", force=True)
                self._phone_ch_active[ch_id] = True
                send_hud({"type": "island", "active": True, "mode": "listening", "text": "Listening", "followup_ms": 0})
                await self.audio.phone_start(ch_id, in_followup=in_followup)
                await self.task.queue_frame(TurnContextFrame(device_id=dev_id, forced=False, in_followup=in_followup))
                await self.task.queue_frame(UserStartedSpeakingFrame())

            try:
                async for msg in ws:
                    if msg.type == WSMsgType.TEXT:
                        try:
                            data = json.loads(msg.data)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(data, dict):
                            continue
                        mtype = str(data.get("type") or "").strip().lower()
                        if data.get("device_id"):
                            new_id = str(data["device_id"]).strip()
                            if new_id and new_id != dev_id:
                                self.lock.unregister_channel(dev_id)
                                dev_id = new_id
                                self._phone_ch_to_dev[ch_id] = dev_id
                                self.lock.register_channel(RemoteDeviceChannel(dev_id, _send_json, _send_pcm24))
                        if mtype == "ping" or data.get("ping"):
                            await _send_json({"type": "pong", "pong": True})
                            continue
                        if mtype in ("stop", "cancel") or data.get("cancel") or data.get("stop"):
                            self._phone_ch_active[ch_id] = False
                            await self.audio.phone_cancel(ch_id)
                            await self.task.queue_frame(InterruptionFrame())
                            self.lock.release(dev_id)
                            await _send_json({"phase": "idle"})
                            continue
                        if mtype == "text" or data.get("text"):
                            await self.task.queue_frame(TextTurnFrame(text=str(data["text"]), device_id=dev_id))
                            continue
                        if mtype in ("turn_start", "start", "wake") or data.get("wake") or data.get("start"):
                            in_fu = bool(data.get("followup", False)) or str(data.get("source") or "") == "followup"
                            await _start_phone_turn(in_followup=in_fu)
                            await _send_json({"phase": "listening"})
                            continue
                        if mtype in ("turn_end", "eou", "end_audio") or data.get("eou") or data.get("end_audio"):
                            if self._phone_ch_active.get(ch_id):
                                self._phone_ch_active[ch_id] = False
                                await self.audio.phone_end(ch_id)
                            continue
                    elif msg.type == WSMsgType.BINARY:
                        if not msg.data:
                            continue
                        if not self._phone_ch_active.get(ch_id):
                            # Drop trailing PCM packets arriving after Smart Turn closed while processing/speaking
                            if self.lock.owner == dev_id and self.lock.state in ("processing", "speaking"):
                                continue
                            if self.lock.owner == dev_id and self.lock.state == "followup":
                                await _start_phone_turn(in_followup=True)
                            else:
                                continue
                        await self.audio.phone_feed_pcm16(ch_id, msg.data)
                    elif msg.type in (WSMsgType.ERROR, WSMsgType.CLOSE):
                        break
            finally:
                self._phone_ch_active.pop(ch_id, None)
                self._phone_ch_to_dev.pop(ch_id, None)
                await self.audio.phone_cancel(ch_id)
                self.lock.unregister_channel(dev_id)
                print(f"[jarvis-voice:ws] Disconnected client={dev_id} ch={ch_id}", flush=True)
            return ws

        app.router.add_get("/health", _health)
        app.router.add_get("/ws/voice", _ws_voice)
        return app

    def create_arbiter_app(self) -> web.Application:
        """Lightweight in-process `:8650` wake arbiter backed directly by `DeviceSessionLock`."""
        app = web.Application()

        async def _health(_req: web.Request) -> web.Response:
            return web.json_response({"ok": True, "service": "jarvis-voice-arbiter", "lock": self.lock.snapshot()})

        async def _wake_claim(req: web.Request) -> web.Response:
            try:
                body = await req.json()
            except Exception:
                body = {}
            dev = str(body.get("device_id") or "unknown").strip() or "unknown"
            force = bool(body.get("force", False))
            granted = self.lock.can_acquire(dev, force=force)
            if granted:
                self.lock.acquire(dev, state="listening", force=force)
            return web.json_response(
                {
                    "grant": granted,
                    "device_id": dev,
                    "winner": dev if granted else (self.lock.owner or dev),
                    "ws_url": os.environ.get(
                        "JARVIS_PUBLIC_WS_URL",
                        f"ws://127.0.0.1:{self.ws_port}/ws/voice",
                    ),
                }
            )

        app.router.add_get("/health", _health)
        app.router.add_post("/wake/claim", _wake_claim)
        return app

    # ------------------------------------------------------------------
    # UNIX Control Socket (`/run/user/1000/jarvis/wake.sock`)
    # ------------------------------------------------------------------
    async def _handle_wake_sock(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        async def _reply(obj: dict[str, Any]) -> None:
            writer.write((json.dumps(obj) + "\n").encode("utf-8"))
            await writer.drain()

        try:
            raw = await asyncio.wait_for(reader.readline(), timeout=2.0)
            msg = json.loads(raw.decode("utf-8", errors="replace").strip() or "{}")
            if not isinstance(msg, dict):
                msg = {}

            if msg.get("dismiss") or msg.get("stop"):
                await self.audio.dismiss()
                await self.task.queue_frame(InterruptionFrame())
                asyncio.create_task(self.ducker.restore())
                self.lock.release(self.device_id)
                send_hud({"type": "island", "active": False, "mode": "idle", "text": "", "followup_ms": 0})
                await _reply({"ok": True, "dismissed": True})
                return

            if "toggle_quiet" in msg:
                val = msg.get("toggle_quiet")
                self._manual_quiet_mode = (not self._manual_quiet_mode) if val is None else bool(val)
                self._sync_quiet_mode(notify_hud=True)
                await _reply({"ok": True, "quiet_mode": self.llm.quiet_mode})
                return

            if msg.get("request_status"):
                native_stats = await self.audio.ping(timeout=0.5) if self.audio.connected else {"ok": False}
                meta = {
                    "type": "status_meta",
                    "quiet_mode": self.llm.quiet_mode,
                    "lock": self.lock.snapshot(),
                    "audio_engine": native_stats,
                }
                send_hud(meta)
                await _reply({"ok": True, "status_meta": meta})
                return

            if msg.get("text_query") or msg.get("text"):
                q = str(msg.get("text_query") or msg.get("text") or "").strip()
                if q:
                    await self.task.queue_frame(TextTurnFrame(text=q, device_id="hud"))
                await _reply({"ok": True, "dispatched": bool(q)})
                return

            if msg.get("announce"):
                txt = str(msg.get("announce") or "").strip()
                if txt and not self.llm.quiet_mode:
                    pcm = await asyncio.to_thread(self.tts._tts.synth_pcm16, txt)
                    if pcm:
                        await self.audio.play_pcm24(pcm)
                await _reply({"ok": True})
                return

            if msg.get("force"):
                if self.lock.state in ("processing", "speaking"):
                    await self.task.queue_frame(InterruptionFrame())
                await self.audio.force_capture()
                await _reply({"ok": True, "grant": True})
                return

            await _reply({"ok": True})
        except Exception as exc:
            try:
                await _reply({"ok": False, "error": str(exc)})
            except Exception:
                pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Background Loops
    # ------------------------------------------------------------------
    async def _vocab_refresh_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                terms = await asyncio.to_thread(collect_dynamic_keyterms)
                if terms:
                    self.stt.refresh_vocabulary(terms)
            except Exception:
                pass
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=15.0)
            except asyncio.TimeoutError:
                continue

    async def _on_sink_change(self, new_node: str, new_ext_aec: bool) -> None:
        self._node_name = new_node
        self._has_ext_aec = new_ext_aec
        if self.audio.connected:
            await self.audio.set_capture_node(new_node, self._current_sink_mode())

    async def _on_headphone_change(self, connected: bool) -> None:
        self._headphones_connected = connected
        self._sync_quiet_mode(notify_hud=True)
        if self.audio.connected:
            await self.audio.set_capture_node(self._node_name, self._current_sink_mode())
        if not connected and self._earbuds_only_speech:
            await self.audio.abort_playback(12)

    async def run(self) -> None:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, self._stop_event.set)
            except NotImplementedError:
                pass

        WAKE_SOCK.parent.mkdir(parents=True, exist_ok=True)
        WAKE_SOCK.unlink(missing_ok=True)
        unix_server = await asyncio.start_unix_server(self._handle_wake_sock, path=str(WAKE_SOCK))
        os.chmod(WAKE_SOCK, 0o600)

        self.audio.start()
        connected = await self.audio.wait_connected(timeout=4.0)
        native_stats = await self.audio.ping(timeout=1.0) if connected else {"ok": False}

        ws_runner = web.AppRunner(self.create_ws_app(), access_log=None)
        await ws_runner.setup()
        ws_site = web.TCPSite(ws_runner, self.ws_host, self.ws_port)
        await ws_site.start()

        arb_runner = web.AppRunner(self.create_arbiter_app(), access_log=None)
        await arb_runner.setup()
        arb_site = web.TCPSite(arb_runner, self.arbiter_host, self.arbiter_port)
        await arb_site.start()

        print(
            f"[jarvis-voice] Native C++20 june-audio + Lean Brain ready | device={self.device_id} "
            f"native_connected={connected} aec3={native_stats.get('aec3')} "
            f"ws=ws://{self.ws_host}:{self.ws_port}/ws/voice | arbiter=:{self.arbiter_port}",
            flush=True,
        )

        self.runner = PipelineRunner(handle_sigint=False)
        tasks: list[asyncio.Task] = [
            asyncio.create_task(self.runner.run(self.task), name="pipecat-pipeline"),
            asyncio.create_task(self._vocab_refresh_loop(), name="vocab-refresh"),
            asyncio.create_task(
                watch_default_sink_changes(
                    self._on_sink_change,
                    stop_event=self._stop_event,
                    on_headphone_change=self._on_headphone_change,
                ),
                name="sink-hotswap",
            ),
        ]

        if self.embed_sentinel:
            async def _run_sentinel() -> None:
                try:
                    from jarvis_brain.sentinel import SentinelDaemon

                    daemon = SentinelDaemon(enable_dbus_notifications=True, enable_timeline=False)
                    daemon.flow_gate.typing_monitor.start()
                    await daemon.serve(stop_event=self._stop_event)
                except asyncio.CancelledError:
                    return
                except Exception as exc:
                    print(f"[jarvis-voice:sentinel] embedded sentinel stopped: {exc}", flush=True)

            tasks.append(asyncio.create_task(_run_sentinel(), name="embedded-sentinel"))

        if self.embed_panic:
            async def _run_panic() -> None:
                try:
                    from jarvis_skydive.human_override import run_daemon as run_panic_daemon

                    await run_panic_daemon()
                except asyncio.CancelledError:
                    return
                except Exception as exc:
                    print(f"[jarvis-voice:panic] embedded panic override unavailable: {exc}", flush=True)

            tasks.append(asyncio.create_task(_run_panic(), name="embedded-panic"))

        await self._stop_event.wait()

        await self.task.queue_frame(EndFrame())
        for t in tasks:
            if not t.done():
                t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await self.audio.close()
        unix_server.close()
        await unix_server.wait_closed()
        WAKE_SOCK.unlink(missing_ok=True)
        await ws_runner.cleanup()
        await arb_runner.cleanup()
        await self.llm.hermes.aclose()


def main() -> None:
    parser = argparse.ArgumentParser(description="Jarvis Apex Lean Voice Brain (C++20 june-audio backed)")
    parser.add_argument("--device-id", default=os.environ.get("JARVIS_DEVICE_ID", "serpent"))
    parser.add_argument("--ws-host", default=WS_HOST)
    parser.add_argument("--ws-port", type=int, default=WS_PORT)
    parser.add_argument("--arbiter-host", default=ARBITER_HOST)
    parser.add_argument("--arbiter-port", type=int, default=ARBITER_PORT)
    parser.add_argument("--audio-sock", default=str(DEFAULT_AUDIO_SOCK))
    parser.add_argument("--no-sentinel", action="store_true")
    parser.add_argument("--no-panic", action="store_true")
    args = parser.parse_args()

    daemon = JarvisVoiceDaemon(
        device_id=args.device_id,
        ws_host=args.ws_host,
        ws_port=args.ws_port,
        arbiter_host=args.arbiter_host,
        arbiter_port=args.arbiter_port,
        audio_sock=args.audio_sock,
        embed_sentinel=not args.no_sentinel,
        embed_panic=not args.no_panic,
    )
    asyncio.run(daemon.run())


if __name__ == "__main__":
    main()

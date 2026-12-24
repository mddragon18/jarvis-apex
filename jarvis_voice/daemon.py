"""Unified `jarvis-voice` daemon built on Pipecat 1.19 + Smart Turn v3.

Consolidates what used to be 5 separate Python daemons into ONE clean asyncio service:
  1. Pipecat voice pipeline (OpenWakeWord -> Silero + Smart Turn v3 -> Streaming STT -> Hermes `high` -> Phonon TTS -> AudioSink)
  2. Local PipeWire mic feeder + sink hot-swap + auto-ducker
  3. Android phone WebSocket server (`ws://0.0.0.0:8651/ws/voice`, `/health`)
  4. Embedded multi-device wake arbiter (`http://0.0.0.0:8650/wake/claim`, `/health`) sharing `DeviceSessionLock`
  5. `/run/user/1000/jarvis/wake.sock` UNIX control socket (Hyprland SUPER+ALT+V + Quickshell HUD)
  6. Optional in-process Sentinel (`events.sock` + Kanban + D-Bus + Reminders) & Hardware Panic override
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import time
from pathlib import Path
from typing import Any, Optional

from aiohttp import WSMsgType, web
from pipecat.frames.frames import EndFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask

from jarvis_audio.pipewire_duck import PipeWireDucker, watch_default_sink_changes
from jarvis_audio.vocab_bias import collect_dynamic_keyterms
from jarvis_audio.wake_arbiter import select_pipewire_capture_node
from jarvis_skydive.human_override import send_hud
from jarvis_voice.pipeline import (
    AudioSinkProcessor,
    HermesLLMProcessor,
    PhononTTSProcessor,
    TextTurnFrame,
)
from jarvis_voice.session_lock import DeviceSessionLock, RemoteDeviceChannel
from jarvis_voice.stt_streaming import StreamingSTTProcessor
from jarvis_voice.turn_gate import FRAME_BYTES, PhoneSmartTurnSession, SmartTurnGateProcessor

WAKE_SOCK = Path("/run/user/1000/jarvis/wake.sock")
WS_HOST = os.environ.get("JARVIS_WS_HOST", "0.0.0.0")
WS_PORT = int(os.environ.get("JARVIS_WS_PORT", "8651"))
ARBITER_HOST = os.environ.get("JARVIS_ARBITER_HOST", "0.0.0.0")
ARBITER_PORT = int(os.environ.get("JARVIS_ARBITER_PORT", "8650"))


class JarvisVoiceDaemon:
    """Single unified Pipecat voice harness for desktop + Android phone."""

    def __init__(
        self,
        *,
        device_id: str = "serpent",
        ws_host: str = WS_HOST,
        ws_port: int = WS_PORT,
        arbiter_host: str = ARBITER_HOST,
        arbiter_port: int = ARBITER_PORT,
        embed_sentinel: bool = True,
        embed_panic: bool = True,
    ) -> None:
        self.device_id = device_id
        self.ws_host = ws_host
        self.ws_port = ws_port
        self.arbiter_host = arbiter_host
        self.arbiter_port = arbiter_port
        self.embed_sentinel = embed_sentinel
        self.embed_panic = embed_panic

        self.lock = DeviceSessionLock(local_device_id=device_id)
        self.ducker = PipeWireDucker()
        self._stop_event = asyncio.Event()

        node_name, has_aec = select_pipewire_capture_node()
        self._node_name = node_name
        self._has_aec = has_aec
        self._active_pw_proc: Optional[asyncio.subprocess.Process] = None
        self._sink_switched = False

        # Build Pipecat pipeline processors
        self.sink = AudioSinkProcessor(
            device_id=device_id,
            session_lock=self.lock,
            on_hud_event=send_hud,
        )
        self.tts = PhononTTSProcessor()
        self.llm = HermesLLMProcessor(
            device_id=device_id,
            session_lock=self.lock,
            on_hud_event=send_hud,
            on_play_earcon=self.sink.play_earcon,
        )

        def _on_interim(dev: str, text: str) -> None:
            send_hud({"type": "island", "active": True, "mode": "listening", "text": text, "user_text": text})
            ch = self.lock.get_channel(dev)
            if ch is not None:
                asyncio.create_task(ch.send_json({"phase": "listening", "transcript": text}))

        self.stt = StreamingSTTProcessor(on_interim_caption=_on_interim)
        self.turn_gate = SmartTurnGateProcessor(
            device_id=device_id,
            session_lock=self.lock,
            speaker_echo_guard=not has_aec,
            on_hud_event=send_hud,
            on_play_earcon=self.sink.play_earcon,
            on_duck=lambda active: asyncio.create_task(self.ducker.duck() if active else self.ducker.restore()),
        )

        self.pipeline = Pipeline([self.turn_gate, self.stt, self.llm, self.tts, self.sink])
        self.task = PipelineTask(
            self.pipeline,
            params=PipelineParams(audio_in_sample_rate=16000, audio_out_sample_rate=24000, enable_metrics=False),
            idle_timeout_secs=None,
            cancel_on_idle_timeout=False,
            enable_rtvi=False,
        )
        self.runner: Optional[PipelineRunner] = None

    # ------------------------------------------------------------------
    # HTTP / WebSocket Servers (:8651 phone voice + :8650 arbiter compat)
    # ------------------------------------------------------------------
    def create_ws_app(self) -> web.Application:
        app = web.Application()

        async def _health(_req: web.Request) -> web.Response:
            return web.json_response(
                {
                    "ok": True,
                    "service": "jarvis-voice-pipecat",
                    "device_id": self.device_id,
                    "sample_rate_in": 16000,
                    "sample_rate_out": 24000,
                    "session_lock": self.lock.snapshot(),
                }
            )

        async def _ws_voice(request: web.Request) -> web.WebSocketResponse:
            ws = web.WebSocketResponse(heartbeat=20.0, max_msg_size=4 * 1024 * 1024)
            await ws.prepare(request)
            dev_id = (request.query.get("device_id") or "android").strip() or "android"
            print(f"[jarvis-voice:ws] Connected client={dev_id} remote={request.remote}", flush=True)

            async def _send_json(payload: dict[str, Any]) -> None:
                if not ws.closed:
                    await ws.send_json(payload)

            async def _send_pcm24(pcm24: bytes) -> None:
                if not ws.closed and pcm24:
                    await ws.send_bytes(pcm24)

            self.lock.register_channel(RemoteDeviceChannel(dev_id, _send_json, _send_pcm24))
            phone_turn = PhoneSmartTurnSession(
                device_id=dev_id,
                session_lock=self.lock,
                push_frame_fn=self.task.queue_frame,
                on_hud_event=send_hud,
            )

            await _send_json({"type": "ready", "phase": "ready", "device_id": dev_id, "sample_rate_out": 24000})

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
                                phone_turn.device_id = dev_id
                                self.lock.register_channel(RemoteDeviceChannel(dev_id, _send_json, _send_pcm24))
                        if mtype == "ping" or data.get("ping"):
                            await _send_json({"type": "pong", "pong": True})
                            continue
                        if mtype in ("stop", "cancel") or data.get("cancel") or data.get("stop"):
                            await phone_turn.cancel()
                            await _send_json({"phase": "idle"})
                            continue
                        if mtype == "text" or data.get("text"):
                            await self.task.queue_frame(TextTurnFrame(text=str(data["text"]), device_id=dev_id))
                            continue
                        if mtype in ("turn_start", "start", "wake") or data.get("wake") or data.get("start"):
                            in_fu = bool(data.get("followup", False)) or str(data.get("source") or "") == "followup"
                            await phone_turn.start_turn(in_followup=in_fu, force=True)
                            await _send_json({"phase": "listening"})
                            continue
                        if mtype in ("turn_end", "eou", "end_audio") or data.get("eou") or data.get("end_audio"):
                            await phone_turn.finish_turn("client_eou")
                            continue
                    elif msg.type == WSMsgType.BINARY:
                        if msg.data:
                            await phone_turn.feed_pcm16(msg.data)
                    elif msg.type in (WSMsgType.ERROR, WSMsgType.CLOSE):
                        break
            finally:
                self.lock.unregister_channel(dev_id)
                print(f"[jarvis-voice:ws] Disconnected client={dev_id}", flush=True)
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
                await self.turn_gate.dismiss()
                await _reply({"ok": True, "dismissed": True})
                return

            if "toggle_quiet" in msg:
                val = msg.get("toggle_quiet")
                self.llm.quiet_mode = (not self.llm.quiet_mode) if val is None else bool(val)
                send_hud({"type": "status_meta", "quiet_mode": self.llm.quiet_mode})
                await _reply({"ok": True, "quiet_mode": self.llm.quiet_mode})
                return

            if msg.get("request_status"):
                meta = {
                    "type": "status_meta",
                    "quiet_mode": self.llm.quiet_mode,
                    "lock": self.lock.snapshot(),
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
                        self.sink.player.enqueue(pcm)
                await _reply({"ok": True})
                return

            if msg.get("force"):
                await self.turn_gate.trigger_forced_capture()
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
    # Local PipeWire Desktop Mic Capture Loop
    # ------------------------------------------------------------------
    async def _mic_loop(self) -> None:
        while not self._stop_event.is_set():
            pw_cmd = [
                "pw-cat",
                "--record",
                "--raw",
                "--target",
                self._node_name,
                "--rate",
                "16000",
                "--channels",
                "1",
                "--format",
                "s16",
                "-",
            ]
            self._sink_switched = False
            proc = await asyncio.create_subprocess_exec(
                *pw_cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
            self._active_pw_proc = proc
            assert proc.stdout is not None
            try:
                while not self._stop_event.is_set():
                    raw_32ms = await proc.stdout.readexactly(FRAME_BYTES)
                    await self.turn_gate.process_local_pcm_frame(raw_32ms)
            except (asyncio.IncompleteReadError, OSError):
                if not self._sink_switched and not self._stop_event.is_set():
                    await asyncio.sleep(0.5)
            except asyncio.CancelledError:
                break
            finally:
                self._active_pw_proc = None
                try:
                    proc.terminate()
                    await asyncio.wait_for(proc.wait(), timeout=1.0)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass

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

    async def _on_sink_change(self, new_node: str, new_aec: bool) -> None:
        self._node_name = new_node
        self._has_aec = new_aec
        self.turn_gate._speaker_echo_guard = not new_aec
        self._sink_switched = True
        proc = self._active_pw_proc
        if proc is not None and proc.returncode is None:
            try:
                proc.terminate()
            except Exception:
                pass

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

        ws_runner = web.AppRunner(self.create_ws_app(), access_log=None)
        await ws_runner.setup()
        ws_site = web.TCPSite(ws_runner, self.ws_host, self.ws_port)
        await ws_site.start()

        arb_runner = web.AppRunner(self.create_arbiter_app(), access_log=None)
        await arb_runner.setup()
        arb_site = web.TCPSite(arb_runner, self.arbiter_host, self.arbiter_port)
        await arb_site.start()

        print(
            f"[jarvis-voice] Pipecat 1.19 + SmartTurnV3 ready | device={self.device_id} "
            f"wake={self.turn_gate.wake_loaded} capture={self._node_name} (aec={self._has_aec}) | "
            f"ws=ws://{self.ws_host}:{self.ws_port}/ws/voice | arbiter=:{self.arbiter_port}",
            flush=True,
        )

        self.runner = PipelineRunner(handle_sigint=False)
        tasks: list[asyncio.Task] = [
            asyncio.create_task(self.runner.run(self.task), name="pipecat-pipeline"),
            asyncio.create_task(self._mic_loop(), name="desktop-mic"),
            asyncio.create_task(self._vocab_refresh_loop(), name="vocab-refresh"),
        ]

        tasks.append(
            asyncio.create_task(
                watch_default_sink_changes(self._on_sink_change, stop_event=self._stop_event),
                name="sink-hotswap",
            )
        )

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
        unix_server.close()
        await unix_server.wait_closed()
        WAKE_SOCK.unlink(missing_ok=True)
        await ws_runner.cleanup()
        await arb_runner.cleanup()
        await self.llm.hermes.aclose()
        self.sink.player.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Jarvis Apex Unified Pipecat Voice Daemon")
    parser.add_argument("--device-id", default=os.environ.get("JARVIS_DEVICE_ID", "serpent"))
    parser.add_argument("--ws-host", default=WS_HOST)
    parser.add_argument("--ws-port", type=int, default=WS_PORT)
    parser.add_argument("--arbiter-host", default=ARBITER_HOST)
    parser.add_argument("--arbiter-port", type=int, default=ARBITER_PORT)
    parser.add_argument("--no-sentinel", action="store_true")
    parser.add_argument("--no-panic", action="store_true")
    args = parser.parse_args()

    daemon = JarvisVoiceDaemon(
        device_id=args.device_id,
        ws_host=args.ws_host,
        ws_port=args.ws_port,
        arbiter_host=args.arbiter_host,
        arbiter_port=args.arbiter_port,
        embed_sentinel=not args.no_sentinel,
        embed_panic=not args.no_panic,
    )
    asyncio.run(daemon.run())


if __name__ == "__main__":
    main()

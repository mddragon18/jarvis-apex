"""End-to-end verification tests for the Pipecat voice harness & desktop overhaul."""
from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_device_session_lock_prevents_collision() -> None:
    from jarvis_voice.session_lock import DeviceSessionLock

    lock = DeviceSessionLock(local_device_id="serpent")
    assert lock.can_acquire("serpent")
    assert lock.acquire("nothing-phone-4a-pro", state="listening")
    # Desktop ambient wake MUST yield while phone is listening, processing, speaking, or in follow-up
    assert not lock.can_acquire("serpent", force=False)
    assert lock.is_remote_busy()

    lock.set_state("nothing-phone-4a-pro", "followup", followup_sec=10.0)
    assert not lock.can_acquire("serpent", force=False)
    assert lock.can_acquire("nothing-phone-4a-pro", force=False)
    # Explicit push-to-wake (SUPER+ALT+V) still overrides
    assert lock.can_acquire("serpent", force=True)

    # Expired follow-up releases floor back to idle
    lock.followup_until = time.monotonic() - 0.1
    assert lock.can_acquire("serpent", force=False)
    assert not lock.is_remote_busy()
    print("[PASS] DeviceSessionLock: phone turns & follow-ups block desktop hijack; force overrides")


async def test_pipecat_smart_turn_and_pipeline() -> None:
    from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
    from pipecat.audio.vad.silero import SileroVADAnalyzer
    from pipecat.audio.vad.vad_analyzer import VADParams
    from pipecat.frames.frames import EndFrame, InterruptionFrame, TranscriptionFrame
    from pipecat.pipeline.pipeline import Pipeline
    from pipecat.pipeline.runner import PipelineRunner
    from pipecat.pipeline.task import PipelineParams, PipelineTask

    from jarvis_brain.hermes_runs_adapter import RunEvent
    from jarvis_voice.pipeline import AudioSinkProcessor, HermesLLMProcessor, PhononTTSProcessor
    from jarvis_voice.session_lock import DeviceSessionLock, RemoteDeviceChannel

    # 1) Verify real Smart Turn v3 + Silero ONNX latency
    vad = SileroVADAnalyzer(sample_rate=16000, params=VADParams())
    vad.set_sample_rate(16000)
    st = LocalSmartTurnAnalyzerV3(sample_rate=16000)
    st.set_sample_rate(16000)
    silence = b"\x00" * 1024
    st.append_audio(silence, is_speech=True)
    st.append_audio(silence, is_speech=False)
    t0 = time.perf_counter()
    _state, _metrics = await st.analyze_end_of_turn()
    st_ms = (time.perf_counter() - t0) * 1000.0
    assert st_ms < 250.0, f"SmartTurnV3 unexpectedly slow: {st_ms:.1f}ms"

    # 2) Verify Pipecat Pipeline end-to-end: TranscriptionFrame -> HermesLLMProcessor -> PhononTTSProcessor -> AudioSinkProcessor
    lock = DeviceSessionLock(local_device_id="serpent")
    phone_events: list[dict] = []
    phone_audio = bytearray()
    done_ev = asyncio.Event()

    async def _send_json(payload: dict) -> None:
        phone_events.append(payload)
        if payload.get("phase") == "followup":
            done_ev.set()

    async def _send_pcm24(pcm24: bytes) -> None:
        phone_audio.extend(pcm24)

    lock.register_channel(RemoteDeviceChannel("nothing-phone-4a-pro", _send_json, _send_pcm24))

    class _FakeHermes:
        def __init__(self) -> None:
            self.stopped = 0
            self.last_effort = None

        async def start_run(self, utterance: str, **kw) -> str:
            self.last_effort = kw.get("reasoning_effort")
            return "run_pipecat_1"

        async def stream_events(self, run_id: str):
            yield RunEvent("tool.started", raw={"tool_name": "mcp__jarvis_apex__jarvis_live_status"})
            await asyncio.sleep(0.02)
            yield RunEvent("tool.completed", raw={"tool_name": "mcp__jarvis_apex__jarvis_live_status"})
            yield RunEvent("message.delta", text="Workspace two has Antigravity ")
            yield RunEvent("message.delta", text="and OpenCode open.")
            yield RunEvent("run.completed")

        async def stop_active_run(self) -> tuple[int, dict]:
            self.stopped += 1
            return 200, {}

        def record_exchange(self, u: str, a: str) -> None:
            pass

        async def aclose(self) -> None:
            pass

    class _FakeTTS:
        sample_rate = 24000

        def prebake_micro_acks(self) -> dict:
            return {}

        def stream_pcm16(self, text: str):
            yield b"\x01\x00" * 480

    class _FakePlayer:
        def enqueue(self, pcm: bytes) -> None:
            pass

        def abort(self) -> None:
            pass

        async def wait_idle(self) -> bool:
            return True

        def close(self) -> None:
            pass

    fake_hermes = _FakeHermes()
    llm = HermesLLMProcessor(
        device_id="serpent",
        session_lock=lock,
        hermes_adapter=fake_hermes,  # type: ignore[arg-type]
        on_hud_event=lambda _: None,
    )
    tts = PhononTTSProcessor(tts_engine=_FakeTTS())  # type: ignore[arg-type]
    sink = AudioSinkProcessor(
        device_id="serpent",
        session_lock=lock,
        player=_FakePlayer(),  # type: ignore[arg-type]
        on_hud_event=lambda _: None,
        followup_sec=10.0,
    )

    pipeline = Pipeline([llm, tts, sink])
    task = PipelineTask(
        pipeline,
        params=PipelineParams(audio_in_sample_rate=16000, audio_out_sample_rate=24000, enable_metrics=False),
        idle_timeout_secs=None,
        cancel_on_idle_timeout=False,
        enable_rtvi=False,
    )
    runner = PipelineRunner(handle_sigint=False)
    run_coro = asyncio.create_task(runner.run(task))

    await asyncio.sleep(0.05)
    lock.acquire("nothing-phone-4a-pro", state="processing", force=True)
    await task.queue_frame(
        TranscriptionFrame(
            text="What apps are on workspace two?",
            user_id="nothing-phone-4a-pro",
            timestamp="0",
            finalized=True,
            result={"device_id": "nothing-phone-4a-pro", "forced": False, "confidence": 0.96},
        )
    )
    await asyncio.wait_for(done_ev.wait(), timeout=3.0)

    assert fake_hermes.last_effort == "high", f"Expected high reasoning, got {fake_hermes.last_effort}"
    assert len(phone_audio) >= 960, f"Expected remote PCM24 audio, got {len(phone_audio)} bytes"
    phases = [e.get("phase") for e in phone_events]
    assert "tool" in phases and "speaking" in phases and "followup" in phases, f"Unexpected phases: {phases}"
    assert lock.state == "followup" and lock.owner == "nothing-phone-4a-pro"

    # Verify InterruptionFrame cleanly stops Hermes
    await task.queue_frame(InterruptionFrame())
    await asyncio.sleep(0.05)
    assert fake_hermes.stopped >= 1

    await task.queue_frame(EndFrame())
    await asyncio.wait_for(run_coro, timeout=3.0)
    print(f"[PASS] Pipecat Pipeline + SmartTurnV3 ({st_ms:.1f}ms) + high reasoning + remote PCM24 + barge-in stop")


def test_wayland_clipboard_typing_and_workspaces_and_mcp() -> None:
    from jarvis_skydive import desktop_actions, mcp_server
    from jarvis_skydive.native_readers import get_live_status

    # 1) Verify native Wayland Electron/Chromium typing uses wl-copy + universal_paste (NOT raw wtype)
    calls: list[list[str]] = []

    class _FakeProc:
        def __init__(self, rc: int = 0, out: bytes = b"old-clip") -> None:
            self.returncode = rc
            self.stdout = out

    def _fake_run(cmd, **kw):
        calls.append(list(cmd))
        return _FakeProc()

    with patch.object(desktop_actions, "_active_window_info", return_value={"class": "antigravity", "xwayland": False}), \
         patch.object(desktop_actions.shutil, "which", side_effect=lambda x: f"/usr/bin/{x}"), \
         patch.object(desktop_actions.subprocess, "run", side_effect=_fake_run), \
         patch.object(desktop_actions, "_hypr_dispatch", return_value="ok"), \
         patch.object(desktop_actions.time, "sleep", return_value=None):
        ok, method = desktop_actions.type_text_safe("Hi, I am June.")

    assert ok and method == "clipboard_wayland", f"Expected clipboard_wayland, got {(ok, method)}"
    assert any(c[:2] == ["wl-copy", "--"] and c[2] == "Hi, I am June." for c in calls), f"Missing wl-copy: {calls}"
    assert any(c == ["wl-copy"] for c in calls), f"Missing clipboard restore: {calls}"

    # 2) Verify live deterministic Hyprland workspaces reader (<50ms)
    t0 = time.perf_counter()
    ws_status = get_live_status("workspaces")
    ws_ms = (time.perf_counter() - t0) * 1000.0
    assert ws_status.get("ok") is True, f"read_workspaces failed: {ws_status}"
    assert isinstance(ws_status.get("workspaces"), list)
    assert ws_ms < 250.0, f"read_workspaces too slow: {ws_ms:.1f}ms"

    # 3) Verify trimmed lean MCP surface (11 tools, down from 23)
    tools = list(mcp_server.mcp._tool_manager._tools.keys())
    assert len(tools) == 11, f"Expected 11 lean MCP tools, got {len(tools)}: {tools}"
    for req in ("jarvis_live_status", "jarvis_launch_app", "jarvis_desktop_act", "jarvis_see_screen", "jarvis_escalate_task"):
        assert req in tools, f"Missing required MCP tool: {req}"
    print(f"[PASS] Wayland clipboard typing + deterministic workspaces ({ws_ms:.1f}ms) + lean {len(tools)}-tool MCP")


def main() -> None:
    test_device_session_lock_prevents_collision()
    asyncio.run(test_pipecat_smart_turn_and_pipeline())
    test_wayland_clipboard_typing_and_workspaces_and_mcp()
    print("\nALL PIPECAT VOICE & DESKTOP OVERHAUL CHECKS PASSED")


if __name__ == "__main__":
    main()

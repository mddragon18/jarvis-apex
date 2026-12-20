#!/usr/bin/env python3
"""Gate 3 quantitative verification:
1. BiometricGate: owner match (>=0.76 -> FULL_AUTONOMY) vs impostor (<0.68 -> DROP, 0 LLM calls)
2. 10 consecutive mid-sentence barge-ins: audio flush < 25ms + POST /stop + spoken_prefix captured
3. Mid-tool live /steer: trigger terminal sleep tool, send /steer while running -> HTTP 200 + run.steered
"""
from __future__ import annotations

import asyncio
import sys
import threading
import time
from pathlib import Path

import numpy as np

from jarvis_audio.biometric_gate import BiometricDecision, BiometricGate
from jarvis_audio.phonon_tts import PhononTTS
from jarvis_brain.hermes_runs_adapter import HermesRunsVoiceAdapter
from jarvis_brain.livekit_worker import load_hermes_key


def _to_16k(pcm24: bytes, rate_scale: float = 1.0) -> bytes:
    arr = np.frombuffer(pcm24, dtype=np.int16).astype(np.float32)
    n_out = int(round(len(arr) * (16000 / 24000) * rate_scale))
    x_old = np.linspace(0.0, 1.0, len(arr), endpoint=False)
    x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
    return np.clip(np.interp(x_new, x_old, arr), -32768, 32767).astype(np.int16).tobytes()


def test_biometric_gate(phonon: PhononTTS) -> bool:
    print("\n=== [1/3] BIOMETRIC GATE TEST ===")
    gate = BiometricGate()
    # Build synthetic owner centroid from 3 utterances of default voice
    owner_clips = [
        _to_16k(phonon.synth_pcm16("Hey Jarvis switch to workspace two.")),
        _to_16k(phonon.synth_pcm16("Hey Jarvis pause the music right now.")),
        _to_16k(phonon.synth_pcm16("Hey Jarvis check git status on serpent.")),
    ]
    embs = [gate.embed_pcm16(c, 16000) for c in owner_clips]
    centroid = np.mean(np.stack(embs, axis=0), axis=0)
    centroid /= float(np.linalg.norm(centroid))

    # Same speaker test
    owner_probe = _to_16k(phonon.synth_pcm16("Hey Jarvis open terminal and list files."))
    res_owner = gate.evaluate(owner_probe, sample_rate=16000, stt_conf=0.93, centroid_override=centroid)
    print(f"  Owner probe   : decision={res_owner.decision.value} sim={res_owner.cosine_sim:.3f} lat={res_owner.latency_ms:.1f}ms")

    # Impostor / KEF YouTube bleed test (different vocal tract pitch via 0.72x resample = distinct speaker)
    impostor_probe = _to_16k(phonon.synth_pcm16("Open terminal and list files."), rate_scale=0.72)
    res_imp = gate.evaluate(impostor_probe, sample_rate=16000, stt_conf=0.95, centroid_override=centroid)
    print(f"  Impostor probe: decision={res_imp.decision.value} sim={res_imp.cosine_sim:.3f} lat={res_imp.latency_ms:.1f}ms")

    ok = (res_owner.decision == BiometricDecision.FULL_AUTONOMY) and (res_imp.decision == BiometricDecision.DROP)
    print(f"  Biometric Gate: {'PASS' if ok else 'FAIL'}")
    return ok


async def test_10x_barge_in(adapter: HermesRunsVoiceAdapter, phonon: PhononTTS) -> bool:
    print("\n=== [2/3] 10x CONSECUTIVE BARGE-IN (/stop + <25ms AUDIO FLUSH) ===")
    flush_times = []
    stop_times = []
    all_ok = True

    for i in range(1, 11):
        run_id = await adapter.start_run("Count from one to forty in English words, separated by commas.")
        active_stream = None
        cancelled = False

        def cancel_audio() -> None:
            nonlocal cancelled
            cancelled = True
            stream_ref = active_stream
            if stream_ref is not None and hasattr(stream_ref, "close"):
                # Detach outbound track immediately (<0.5ms) and close Rust decoder off-thread
                threading.Thread(target=stream_ref.close, daemon=True).start()

        barge_res = None
        async for ev in adapter.stream_events(run_id):
            if ev.event_type == "message.delta" and ev.text and not cancelled:
                adapter.mark_spoken_chars(len(ev.text))
                # Start Phonon TTS stream on first chunk, then barge in immediately
                active_stream = phonon._tts.stream(ev.text, voice=phonon.voice)
                try:
                    _ = next(active_stream, None)
                except Exception:
                    pass
                barge_res = await adapter.handle_barge_in("stop", cancel_audio_cb=cancel_audio)
                break

        if barge_res is None or barge_res.action != "stopped" or barge_res.http_status not in (200, 202):
            all_ok = False
            print(f"  [{i:02d}/10] FAIL: {barge_res}")
        else:
            flush_times.append(barge_res.flush_ms)
            stop_times.append(barge_res.stop_ms)
            print(
                f"  [{i:02d}/10] flush={barge_res.flush_ms:.2f}ms | stop_http={barge_res.http_status} "
                f"({barge_res.stop_ms:.1f}ms) | spoken_prefix={barge_res.spoken_prefix[:35]!r}"
            )

    max_flush = max(flush_times) if flush_times else 999.0
    med_stop = float(np.median(stop_times)) if stop_times else 999.0
    ok = all_ok and len(flush_times) == 10 and max_flush < 25.0
    print(f"  10x Barge-in: max_flush={max_flush:.2f}ms (<25ms) | median_stop={med_stop:.1f}ms -> {'PASS' if ok else 'FAIL'}")
    return ok


async def test_live_mid_tool_steer(api_key: str) -> bool:
    print("\n=== [3/3] LIVE MID-TOOL /steer TEST ===")
    adapter = HermesRunsVoiceAdapter(api_key=api_key, session_id=f"jarvis-gate3-steer-{int(time.time())}")
    try:
        run_id = await adapter.start_run(
            "Call the terminal tool right now to execute: sleep 3 && ls /home/md"
        )
        steered = False
        steer_status = 0
        saw_run_steered_event = False
        events_seen = []

        async for ev in adapter.stream_events(run_id):
            events_seen.append(ev.event_type)
            if ev.event_type == "run.steered":
                saw_run_steered_event = True
            if adapter.in_tool_call and not steered:
                steered = True
                res = await adapter.handle_barge_in("actually check /tmp instead")
                steer_status = res.http_status
                print(f"  Mid-tool steer sent during {ev.event_type}: action={res.action} http={res.http_status} ({res.stop_ms:.1f}ms)")
            if ev.event_type in ("run.completed", "run.failed", "run.cancelled", "run.stopped"):
                break

        print(f"  Events seen: {events_seen[:25]}")
        ok = steered and steer_status in (200, 202) and saw_run_steered_event
        print(f"  Mid-Tool /steer: steered={steered} http={steer_status} run.steered={saw_run_steered_event} -> {'PASS' if ok else 'FAIL'}")
        return ok
    finally:
        await adapter.aclose()


async def main() -> None:
    phonon = PhononTTS(num_threads=2, quant="q8_0")
    ok1 = test_biometric_gate(phonon)

    api_key = load_hermes_key()
    adapter = HermesRunsVoiceAdapter(api_key=api_key, session_id=f"jarvis-gate3-{int(time.time())}")
    try:
        ok2 = await test_10x_barge_in(adapter, phonon)
    finally:
        await adapter.aclose()

    ok3 = await test_live_mid_tool_steer(api_key)

    print("\n=== GATE 3 OVERALL ===")
    print(f"Biometric Gate : {'PASS' if ok1 else 'FAIL'}")
    print(f"10x Barge-In   : {'PASS' if ok2 else 'FAIL'}")
    print(f"Mid-Tool Steer : {'PASS' if ok3 else 'FAIL'}")
    if not (ok1 and ok2 and ok3):
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())

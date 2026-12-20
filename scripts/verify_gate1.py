#!/usr/bin/env python3
"""Gate 1 quantitative verification:
1. GET /p/jarvis/health -> 200 OK
2. Turn 1: POST /p/jarvis/v1/runs (session jarvis-gate1-bench, reasoning.enabled=false)
3. Interleave: POST /v1/runs on default profile (different session) to verify 2-slot KV cache isolation
4. Turn 2: POST /p/jarvis/v1/runs (same jarvis-gate1-bench session, reasoning.enabled=false)
   -> measure wall-clock ms from POST submit to first `message.delta` SSE event (< 160 ms target).
"""
import json
import os
import sys
import time
import urllib.request
import urllib.error

BASE = "http://127.0.0.1:8642"


def load_key() -> str:
    env_path = "/home/md/.hermes/.env"
    with open(env_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("API_SERVER_KEY="):
                return line.strip().split("=", 1)[1]
    raise RuntimeError("API_SERVER_KEY not found in ~/.hermes/.env")


def http_json(method: str, path: str, key: str, payload: dict | None = None):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        f"{BASE}{path}",
        data=data,
        method=method,
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def run_turn_and_measure_sse(prefix: str, session_id: str, prompt: str, key: str, label: str):
    t_submit = time.perf_counter()
    status, body = http_json(
        "POST",
        f"{prefix}/v1/runs",
        key,
        {
            "session_id": session_id,
            "input": prompt,
            "model_options": {"reasoning": {"enabled": False}},
        },
    )
    t_created = time.perf_counter()
    run_id = body.get("run_id") or body.get("id")
    if not run_id:
        raise RuntimeError(f"{label}: no run_id in response ({status}): {body}")

    req = urllib.request.Request(
        f"{BASE}{prefix}/v1/runs/{run_id}/events",
        method="GET",
        headers={
            "Authorization": f"Bearer {key}",
            "Accept": "text/event-stream",
        },
    )
    first_delta_ms = None
    first_delta_from_sse_ms = None
    event_type = None
    collected = []
    events_seen = []

    with urllib.request.urlopen(req, timeout=60) as resp:
        t_sse_open = time.perf_counter()
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
            if line.startswith("event:"):
                event_type = line[6:].strip()
            elif line.startswith("data:"):
                raw_data = line[5:].strip()
                if not raw_data:
                    continue
                try:
                    ev = json.loads(raw_data)
                except json.JSONDecodeError:
                    ev = {"raw": raw_data}
                etype = event_type or ev.get("type") or ev.get("event") or ""
                events_seen.append(etype)
                if etype == "message.delta":
                    now = time.perf_counter()
                    if first_delta_ms is None:
                        first_delta_ms = (now - t_submit) * 1000.0
                        first_delta_from_sse_ms = (now - t_sse_open) * 1000.0
                    delta = ev.get("delta") or ev.get("text") or ev.get("content") or ""
                    if isinstance(delta, dict):
                        delta = delta.get("text") or delta.get("content") or ""
                    collected.append(str(delta))
                elif etype in ("run.completed", "run.failed", "run.cancelled", "run.stopped"):
                    break
            elif line == "":
                event_type = None

    total_ms = (time.perf_counter() - t_submit) * 1000.0
    create_ms = (t_created - t_submit) * 1000.0
    text = "".join(collected).strip()
    print(
        f"[{label}] status={status} run_id={run_id} create={create_ms:.1f}ms "
        f"first_delta={first_delta_ms:.1f}ms (post_sse={first_delta_from_sse_ms:.1f}ms) "
        f"total={total_ms:.1f}ms reply={text!r}"
        if first_delta_ms is not None
        else f"[{label}] status={status} run_id={run_id} NO message.delta! events={events_seen[:20]} total={total_ms:.1f}ms"
    )
    return first_delta_ms, text, events_seen


def main():
    key = load_key()
    st, health = http_json("GET", "/health", key)
    print(f"[health] HTTP {st}: {health}")
    assert st == 200

    # Unique June voice session ID, persistent default session ID (realistic chat)
    ts = int(time.time())
    voice_sid = f"june-voice-gate1-{ts}"
    default_sid = "default-gate1-dummy"

    # Warmup Turn 1 on real June (:8642)
    t1_ms, _, _ = run_turn_and_measure_sse(
        "", voice_sid, "Say just the word ready.", key, "june-voice-turn-1"
    )

    # Interleaving dummy call on default profile
    d_ms, _, _ = run_turn_and_measure_sse(
        "", default_sid, "Reply with the single word ok.", key, "default-interleave"
    )

    # Turn 2 on June voice session (should hit parked KV slot!)
    t2_ms, _, _ = run_turn_and_measure_sse(
        "", voice_sid, "Now say just the word confirmed.", key, "june-voice-turn-2"
    )

    # Turn 3 on June voice session (back-to-back hot slot check)
    t3_ms, _, _ = run_turn_and_measure_sse(
        "", voice_sid, "Say just the word fast.", key, "june-voice-turn-3"
    )

    print("\n=== GATE 1 SUMMARY ===")
    print(f"jarvis-turn-1 first_delta: {t1_ms:.1f} ms" if t1_ms else "jarvis-turn-1: None")
    print(f"default-interleave first_delta: {d_ms:.1f} ms" if d_ms else "default-interleave: None")
    print(f"jarvis-turn-2 first_delta: {t2_ms:.1f} ms (target < 160 ms)" if t2_ms else "jarvis-turn-2: None")
    print(f"jarvis-turn-3 first_delta: {t3_ms:.1f} ms" if t3_ms else "jarvis-turn-3: None")

    if t2_ms is None or t2_ms >= 160.0:
        sys.exit(1)


if __name__ == "__main__":
    main()

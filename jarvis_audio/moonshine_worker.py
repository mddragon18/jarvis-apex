"""Isolated on-demand Moonshine v2 fallback worker.

Spawned as a short-lived subprocess ONLY when cloud Gemini streaming STT fails
or times out, so `moonshine_voice` and its bundled ~390 MB `libonnxruntime.so`
never stay pinned in `jarvis_voice` RAM during normal operation.
"""
from __future__ import annotations

import json
import sys


def main() -> int:
    pcm = sys.stdin.buffer.read()
    if len(pcm) < 3200:
        print(json.dumps({"text": "", "confidence": 0.0, "engine": "moonshine-small_streaming"}))
        return 0
    from jarvis_audio.stt_engine import MoonshineV2Engine

    eng = MoonshineV2Engine(arch_name="small_streaming")
    res = eng.transcribe_pcm16(pcm, 16000)
    print(
        json.dumps(
            {
                "text": res.text or "",
                "confidence": float(res.confidence),
                "engine": res.engine,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

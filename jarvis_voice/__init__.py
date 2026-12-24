"""Unified voice harness for Jarvis Apex (`jarvis-voice`), backed by native C++20 `june-audio`."""
from __future__ import annotations

from typing import Any

from jarvis_voice.native_audio_client import NativeAudioClient, NativeAudioPlayer
from jarvis_voice.pipeline import AudioSinkProcessor, HermesLLMProcessor, PhononTTSProcessor
from jarvis_voice.session_lock import DeviceSessionLock, RemoteDeviceChannel
from jarvis_voice.stt_streaming import StreamingSTTProcessor


def __getattr__(name: str) -> Any:
    # Keep legacy Python SmartTurnGateProcessor lazily importable for unit tests
    # without pulling onnxruntime/openwakeword/livekit into the lean production brain.
    if name == "SmartTurnGateProcessor":
        from jarvis_voice.turn_gate import SmartTurnGateProcessor

        return SmartTurnGateProcessor
    raise AttributeError(f"module 'jarvis_voice' has no attribute {name!r}")


__all__ = [
    "AudioSinkProcessor",
    "DeviceSessionLock",
    "HermesLLMProcessor",
    "NativeAudioClient",
    "NativeAudioPlayer",
    "PhononTTSProcessor",
    "RemoteDeviceChannel",
    "SmartTurnGateProcessor",
    "StreamingSTTProcessor",
]

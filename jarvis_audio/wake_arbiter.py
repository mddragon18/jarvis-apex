"""Jarvis Apex 100 ms Multi-Device Wake Arbiter (:8650), Offline `hey_jarvis` ONNX Engine,
2-Second PCM Pre-Roll Ring Buffer, and Edge Wake Client (`serpent` & Omarchy laptop).

- Idle Tailscale traffic: 0 kbps (wake word runs 100% locally on CPU ONNX, 0 MiB VRAM).
- On wake: devices buffer 16 kHz PCM into a 2-second pre-roll ring buffer while racing
  `POST http://100.114.72.57:8650/wake-claim`.
- Arbiter waits 100 ms from first claim, elects EXACTLY 1 winner using:
    score = (15 if screen_active else 0) + rms_db + (confidence * 10)
  mints a signed LiveKit JWT for `jarvis-main`, and returns `{grant: true, token, ...}`.
- Winner burst-flushes its 2s pre-roll buffer so one-breath commands clip zero syllables.
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import ctypes
import datetime
import gc
import json
import math
import os
import socket
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from aiohttp import web
import httpx
import numpy as np
from livekit.api import AccessToken, VideoGrants

RUNTIME_DIR = Path("/run/user/1000/jarvis")
WAKE_SOCK = RUNTIME_DIR / "wake.sock"
LAST_DEVICE_FILE = RUNTIME_DIR / "last_device.json"
LIVEKIT_ENV_PATH = Path("/home/md/.local/share/jarvis/livekit.env")
WAKE_MODEL_DIR = Path("/home/md/.local/share/jarvis/models/wakeword")

ARBITER_PORT = 8650
WS_VOICE_PORT = int(os.environ.get("JARVIS_WS_PORT", "8651"))
ARBITER_WINDOW_MS = 100.0
DEFAULT_ROOM = "jarvis-main"
DEFAULT_LIVEKIT_WSS = "wss://serpent.peacock-skink.ts.net:7443"
DEFAULT_WS_VOICE_URL = f"ws://100.114.72.57:{WS_VOICE_PORT}/ws/voice"

USBC_MIC_NODE = "alsa_input.usb-Generic_AB13X_USB_Audio_20210926172016-00.mono-fallback"
AEC_MIC_NODE = "jarvis_aec_source"

PTT_HOLD_THRESHOLD_MS = 300.0
FOLLOWUP_SILENT_ACTION_SEC = 5.0
FOLLOWUP_CONVERSATIONAL_SEC = 10.0
KEYTERMS_REFRESH_SEC = 20.0

FOLLOWUP_CLOSE_PHRASES = frozenset({
    "cool",
    "got it",
    "thanks",
    "thank you",
    "all good",
    "that's all",
    "thats all",
    "awesome",
    "perfect",
    "done",
    "cancel",
    "stop",
    "bye",
    "goodbye",
    "never mind",
    "nevermind",
    "no thanks",
})


def should_dispatch_captured_audio(
    *,
    voiced_ms: float,
    forced_flag: bool,
    full_pcm_len: int,
    finalize_reason: str,
    was_followup: bool,
) -> bool:
    """Strict speech gate killing phantom follow-up triggers on quiet timeouts."""
    if finalize_reason == "no_post_wake_speech_2.4s":
        return False
    if was_followup and voiced_ms < 180.0:
        return False
    if finalize_reason == "ptt_release":
        return voiced_ms >= 60.0 and full_pcm_len > 0
    return (voiced_ms >= 180.0) or (not forced_flag and not was_followup and full_pcm_len > 16000)


def is_followup_close_phrase(text: str) -> bool:
    """Return True for standalone phrases that should immediately close the follow-up window."""
    if not text:
        return False
    import re as _re

    norm = _re.sub(r"[^\w\s']", " ", text.lower())
    norm = " ".join(norm.split()).strip()
    return norm in FOLLOWUP_CLOSE_PHRASES


def compute_followup_window_sec(
    *,
    silent_action: bool = False,
    has_question: bool = False,
    has_visual_answer: bool = False,
    is_confirmation: bool = False,
    reply_text: str = "",
) -> float:
    """Adaptive follow-up duration: 5s after silent OS action, 10s after question/visual/confirm."""
    if has_question or has_visual_answer or is_confirmation:
        return FOLLOWUP_CONVERSATIONAL_SEC
    txt = (reply_text or "").strip()
    if "?" in txt:
        return FOLLOWUP_CONVERSATIONAL_SEC
    if silent_action or txt.lower() == "[silent]":
        return FOLLOWUP_SILENT_ACTION_SEC
    return FOLLOWUP_CONVERSATIONAL_SEC


class PTTStateMachine:
    """SUPER+ALT+V Hold-to-Talk state machine.

    - Tap (<300 ms): returns mode='tap' so normal hands-free VAD turn endpointing runs.
    - Hold (>=300 ms): captures continuously while held and returns mode='hold' with
      finalize_now=True on release (0 ms trailing silence wait).
    """

    def __init__(self, hold_threshold_ms: float = PTT_HOLD_THRESHOLD_MS) -> None:
        self.hold_threshold_ms = hold_threshold_ms
        self.active: bool = False
        self.down_mono: float = 0.0

    def press(self, now_mono: Optional[float] = None) -> dict:
        t = time.monotonic() if now_mono is None else now_mono
        self.active = True
        self.down_mono = t
        return {"ptt": "down", "started_mono": t}

    def release(
        self,
        now_mono: Optional[float] = None,
        *,
        held_ms: Optional[float] = None,
    ) -> dict:
        t = time.monotonic() if now_mono is None else now_mono
        if held_ms is not None:
            dur_ms = max(0.0, float(held_ms))
        elif self.active:
            dur_ms = max(0.0, (t - self.down_mono) * 1000.0)
        else:
            dur_ms = 0.0
        was_active = self.active
        self.active = False
        self.down_mono = 0.0
        mode = "hold" if dur_ms >= self.hold_threshold_ms else "tap"
        return {
            "ptt": "up",
            "was_active": was_active,
            "held_ms": round(dur_ms, 2),
            "mode": mode,
            "finalize_now": mode == "hold",
        }


def _load_env(path: Path) -> dict[str, str]:
    vals: dict[str, str] = {}
    if not path.exists():
        return vals
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        vals[k.strip()] = v.strip().strip('"').strip("'")
    return vals


def compute_claim_score(*, screen_active: bool, rms_db: float, confidence: float) -> float:
    return (15.0 if screen_active else 0.0) + float(rms_db) + (float(confidence) * 10.0)


def compute_rms_dbfs(pcm16: bytes) -> float:
    if not pcm16:
        return -90.0
    arr = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768.0
    rms = float(np.sqrt(np.mean(arr * arr)))
    if rms < 1e-6:
        return -90.0
    return max(-90.0, 20.0 * math.log10(rms))


def mint_livekit_jwt(device_id: str, room: str = DEFAULT_ROOM) -> tuple[str, str]:
    """Mint a short-lived LiveKit JWT for the winning edge device."""
    env = _load_env(LIVEKIT_ENV_PATH)
    api_key = env.get("LIVEKIT_API_KEY", os.environ.get("LIVEKIT_API_KEY", ""))
    api_secret = env.get("LIVEKIT_API_SECRET", os.environ.get("LIVEKIT_API_SECRET", ""))
    wss_url = env.get("LIVEKIT_WSS_URL", DEFAULT_LIVEKIT_WSS)
    if not api_key or not api_secret:
        return "", wss_url
    token = (
        AccessToken(api_key, api_secret)
        .with_identity(f"edge-{device_id}")
        .with_name(device_id)
        .with_ttl(datetime.timedelta(hours=1))
        .with_grants(VideoGrants(room_join=True, room=room, can_publish=True, can_subscribe=True))
        .to_jwt()
    )
    return token, wss_url


# ---- 100 ms Multi-Device Wake Arbiter Server ----

@dataclass
class WakeClaim:
    device_id: str
    confidence: float
    rms_db: float
    screen_active: bool
    ts_ms: float
    room: str = DEFAULT_ROOM
    force: bool = False
    score: float = 0.0


@dataclass
class WakeRace:
    started_mono: float = field(default_factory=time.monotonic)
    claims: list[WakeClaim] = field(default_factory=list)
    done: asyncio.Event = field(default_factory=asyncio.Event)
    winner: Optional[WakeClaim] = None
    token: str = ""
    livekit_url: str = DEFAULT_LIVEKIT_WSS
    arbitration_ms: float = 0.0


class WakeArbiter:
    """Elects exactly 1 winning device per 100 ms wake-claim window."""

    def __init__(self, window_ms: float = ARBITER_WINDOW_MS) -> None:
        self.window_ms = window_ms
        self._active_race: Optional[WakeRace] = None
        self._lock = asyncio.Lock()
        self.last_winner: Optional[dict] = None

    async def _finalize_race(self, race: WakeRace) -> None:
        await asyncio.sleep(self.window_ms / 1000.0)
        async with self._lock:
            if self._active_race is race:
                self._active_race = None
            # Deterministic winner election: highest score, then earliest ts_ms, then device_id
            ordered = sorted(
                race.claims,
                key=lambda c: (-c.score, c.ts_ms, c.device_id),
            )
            race.winner = ordered[0]
            race.arbitration_ms = (time.monotonic() - race.started_mono) * 1000.0
            race.token, race.livekit_url = mint_livekit_jwt(race.winner.device_id, race.winner.room)
            self.last_winner = {
                "device_id": race.winner.device_id,
                "score": round(race.winner.score, 2),
                "ts": time.time(),
                "participants": [c.device_id for c in ordered],
                "arbitration_ms": round(race.arbitration_ms, 2),
            }
            try:
                RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
                LAST_DEVICE_FILE.write_text(json.dumps(self.last_winner), encoding="utf-8")
            except OSError:
                pass
            race.done.set()

    async def submit_claim(self, claim: WakeClaim) -> dict:
        claim.score = compute_claim_score(
            screen_active=claim.screen_active,
            rms_db=claim.rms_db,
            confidence=claim.confidence,
        )
        # Explicit user push-to-wake skips the 100ms multi-device race immediately (<1ms)
        if claim.force:
            t0 = time.monotonic()
            token, livekit_url = mint_livekit_jwt(claim.device_id, claim.room)
            arb_ms = round((time.monotonic() - t0) * 1000.0, 2)
            self.last_winner = {
                "device_id": claim.device_id,
                "score": round(claim.score, 2),
                "ts": time.time(),
                "participants": [claim.device_id],
                "arbitration_ms": arb_ms,
            }
            try:
                RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
                LAST_DEVICE_FILE.write_text(json.dumps(self.last_winner), encoding="utf-8")
            except OSError:
                pass
            return {
                "grant": True,
                "device_id": claim.device_id,
                "winner": claim.device_id,
                "score": round(claim.score, 2),
                "winner_score": round(claim.score, 2),
                "participants": [claim.device_id],
                "arbitration_ms": arb_ms,
                "room": claim.room,
                "token": token,
                "livekit_url": livekit_url,
                "ws_url": DEFAULT_WS_VOICE_URL,
            }

        async with self._lock:
            if self._active_race is None or self._active_race.done.is_set():
                race = WakeRace()
                self._active_race = race
                asyncio.create_task(self._finalize_race(race))
            else:
                race = self._active_race
            race.claims.append(claim)

        await race.done.wait()
        assert race.winner is not None
        granted = race.winner.device_id == claim.device_id
        resp = {
            "grant": granted,
            "device_id": claim.device_id,
            "winner": race.winner.device_id,
            "score": round(claim.score, 2),
            "winner_score": round(race.winner.score, 2),
            "participants": [c.device_id for c in race.claims],
            "arbitration_ms": round(race.arbitration_ms, 2),
            "room": race.winner.room,
        }
        if granted:
            resp["token"] = race.token
            resp["livekit_url"] = race.livekit_url
            resp["ws_url"] = DEFAULT_WS_VOICE_URL
        return resp


def create_arbiter_app(window_ms: float = ARBITER_WINDOW_MS) -> web.Application:
    arbiter = WakeArbiter(window_ms=window_ms)
    app = web.Application()
    app["arbiter"] = arbiter

    async def health(_req: web.Request) -> web.Response:
        return web.json_response(
            {
                "ok": True,
                "service": "jarvis-arbiter",
                "window_ms": arbiter.window_ms,
                "last_winner": arbiter.last_winner,
            }
        )

    async def wake_claim(req: web.Request) -> web.Response:
        try:
            body = await req.json()
        except Exception:
            return web.json_response({"ok": False, "error": "Invalid JSON"}, status=400)
        claim = WakeClaim(
            device_id=str(body.get("device_id", "unknown")),
            confidence=float(body.get("confidence", 0.5)),
            rms_db=float(body.get("rms_db", -30.0)),
            screen_active=bool(body.get("screen_active", False)),
            ts_ms=float(body.get("ts_ms", time.time() * 1000.0)),
            room=str(body.get("room", DEFAULT_ROOM)),
            force=bool(body.get("force", False)),
        )
        result = await arbiter.submit_claim(claim)
        return web.json_response(result)

    app.router.add_get("/health", health)
    app.router.add_post("/wake-claim", wake_claim)
    return app


# ---- 2-Second PCM Pre-Roll Ring Buffer ----

class PreRollRingBuffer:
    """Circular 16 kHz mono int16 PCM buffer preserving 2.0 s of audio across wake/arbitration."""

    def __init__(self, *, seconds: float = 2.0, sample_rate: int = 16000) -> None:
        self.sample_rate = sample_rate
        self.max_bytes = int(round(seconds * sample_rate * 2))
        self._chunks: collections.deque[bytes] = collections.deque()
        self._total_bytes = 0

    def push(self, pcm16: bytes) -> None:
        if not pcm16:
            return
        self._chunks.append(pcm16)
        self._total_bytes += len(pcm16)
        while self._total_bytes > self.max_bytes and self._chunks:
            dropped = self._chunks.popleft()
            self._total_bytes -= len(dropped)

    def snapshot(self) -> bytes:
        data = b"".join(self._chunks)
        if len(data) > self.max_bytes:
            return data[-self.max_bytes :]
        return data

    def clear(self) -> None:
        self._chunks.clear()
        self._total_bytes = 0


# ---- Offline `hey_jarvis` ONNX Wake Word Engine (CPU, 0 MiB VRAM) ----

class WakeWordEngine:
    """Runs openWakeWord `hey_june.onnx` (fallback `hey_jarvis_v0.1.onnx`) locally on CPU (0 MiB VRAM)."""

    def __init__(self, model_dir: Path = WAKE_MODEL_DIR, threshold: float = 0.5) -> None:
        self.model_dir = model_dir
        self.threshold = threshold
        self._model = None
        self.model_name = "none"

        june_path = model_dir / "hey_june.onnx"
        jarvis_path = model_dir / "hey_jarvis_v0.1.onnx"
        wake_path = june_path if june_path.exists() else jarvis_path
        mel_path = model_dir / "melspectrogram.onnx"
        emb_path = model_dir / "embedding_model.onnx"
        if wake_path.exists():
            self.model_name = wake_path.name
            import onnxruntime as ort
            from openwakeword.model import Model

            kwargs = {
                "wakeword_models": [str(wake_path)],
                "inference_framework": "onnx",
            }
            if mel_path.exists():
                kwargs["melspec_model_path"] = str(mel_path)
            if emb_path.exists():
                kwargs["embedding_model_path"] = str(emb_path)
            # Disable ORT CPU memory arena on openWakeWord's 3 models to prevent RSS creep
            _orig_sess_opts = ort.SessionOptions

            def _lean_sess_opts(*args, **kw):
                opts = _orig_sess_opts(*args, **kw)
                opts.enable_cpu_mem_arena = False
                return opts

            ort.SessionOptions = _lean_sess_opts  # type: ignore[assignment]
            try:
                self._model = Model(**kwargs)
            finally:
                ort.SessionOptions = _orig_sess_opts  # type: ignore[assignment]

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def reset(self) -> None:
        if self._model is not None:
            self._model.reset()

    def predict_frame(self, pcm16_frame: bytes) -> float:
        """Feed an 80 ms (1280 int16 samples) pre-amped 16 kHz frame and return `hey_jarvis` score [0..1]."""
        if self._model is None or not pcm16_frame:
            return 0.0
        # Audio is already leveled cleanly to ~-26 dBFS by DeskMicPreAmp (100% intact onset envelope).
        arr = np.frombuffer(pcm16_frame, dtype=np.int16)
        scores = self._model.predict(arr)
        if not scores:
            return 0.0
        return float(max(scores.values()))


def select_pipewire_capture_node() -> tuple[str, bool]:
    """Choose KEF WebRTC AEC3 source when KEF speakers are active, or raw USB-C mic on BT A2DP."""
    try:
        out = subprocess.check_output(
            ["wpctl", "inspect", "@DEFAULT_AUDIO_SINK@"], timeout=1.0, text=True
        )
        if "KEF_LSX_II_LT" in out:
            return AEC_MIC_NODE, True
    except Exception:
        pass
    return USBC_MIC_NODE, False


def _is_screen_active() -> bool:
    try:
        out = subprocess.check_output(["hyprctl", "activewindow", "-j"], timeout=0.5, text=True)
        return bool(json.loads(out).get("address"))
    except Exception:
        return True


async def run_edge_daemon(
    *,
    device_id: str = "serpent",
    arbiter_url: str = f"http://127.0.0.1:{ARBITER_PORT}",
    threshold: float = 0.32,
) -> None:
    """Local offline wake listener + Silero Neural VAD + Semantic EOU + /run/user/1000/jarvis/wake.sock."""
    from jarvis_audio.pipewire_duck import probe_speaker_bleed, watch_default_sink_changes
    from jarvis_audio.vad_preamp import (
        VAD_FRAME_BYTES,
        DeskMicPreAmp,
        SileroVAD,
        is_incomplete_utterance,
        is_wake_only_transcript,
    )
    from jarvis_audio.vocab_bias import clean_transcript, collect_dynamic_keyterms
    from jarvis_skydive.human_override import send_hud

    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    if WAKE_SOCK.exists():
        WAKE_SOCK.unlink()

    engine = WakeWordEngine(threshold=threshold)
    vad = SileroVAD()
    preamp = DeskMicPreAmp()
    # 1.6 s pre-roll ring buffer storing (preamped_32ms_pcm16, vad_prob)
    preroll_frames: collections.deque[tuple[bytes, float]] = collections.deque(maxlen=50)
    node_name, using_aec = select_pipewire_capture_node()
    speaker_echo_guard = await probe_speaker_bleed()
    stop_event = asyncio.Event()
    active_pw_proc: Optional[asyncio.subprocess.Process] = None
    sink_switched = False

    # Load unified local voice turn engine (Parakeet/Moonshine + Phonon 31M + PersistentAudioPlayer + Reflex + Hermes)
    voice_engine = None
    try:
        from jarvis_brain.local_voice_session import LocalVoiceTurnEngine

        voice_engine = LocalVoiceTurnEngine(device_id=device_id, vad=vad)
        voice_engine.audio_mode = "kef_aec" if using_aec else "bt_direct"
    except Exception as exc:
        print(f"[jarvis-edge:{device_id}] Voice engine init warning: {exc}", flush=True)

    # Unified remote transport: direct persistent Tailscale WebSocket (:8651).
    # Legacy LiveKit FFI bridge is opt-in (JARVIS_ENABLE_LIVEKIT=1) to save RAM and avoid reconnect noise.
    livekit_task: Optional[asyncio.Task] = None
    ws_voice_task: Optional[asyncio.Task] = None
    if voice_engine is not None and hasattr(voice_engine, "run_ws_voice_server"):
        ws_voice_task = asyncio.create_task(voice_engine.run_ws_voice_server())
    if (
        os.environ.get("JARVIS_ENABLE_LIVEKIT", "").strip() == "1"
        and voice_engine is not None
        and hasattr(voice_engine, "run_livekit_bridge")
    ):
        livekit_task = asyncio.create_task(voice_engine.run_livekit_bridge())

    if voice_engine is not None:
        try:
            voice_engine.stt.refresh_keyterms(collect_dynamic_keyterms())
        except Exception:
            pass
        voice_engine.emit_status_meta()

    print(
        f"[jarvis-edge:{device_id}] Wake model loaded={engine.loaded} "
        f"| silero_vad=True | preamp_gain={preamp.gain:.2f}x "
        f"| audio_mode={voice_engine.audio_mode if voice_engine else 'none'} "
        f"| capture={node_name} (aec={using_aec}) | echo_guard={speaker_echo_guard}",
        flush=True,
    )

    # Post-wake two-stage turn endpointing + adaptive follow-up listening state
    FOLLOWUP_WINDOW_SEC = FOLLOWUP_CONVERSATIONAL_SEC
    ptt_sm = PTTStateMachine(hold_threshold_ms=PTT_HOLD_THRESHOLD_MS)
    capturing_utterance = False
    capture_forced = False
    capture_followup = False
    capture_barge_in = False
    capture_ptt = False
    capture_ducked = False
    capture_chunks: list[bytes] = []
    capture_vad_probs: list[float] = []
    capture_started = 0.0
    post_wake_voiced_frames = 0
    trailing_silence_frames = 0
    eou_extended_silence_frames = 14  # 448 ms default (14 * 32 ms); extended to 33 (1056 ms) on incomplete EOU
    eou_checked_at_silence = False
    last_eou_transcript = ""
    last_eou_voiced_frames = -1
    caption_frame_counter = 0
    partial_caption_inflight = False
    max_vad_in_turn = 0.0
    wake_score_in_turn = 0.0
    raw_rms_in_turn: list[float] = []
    pre_rms_in_turn: list[float] = []
    followup_until = 0.0
    followup_voiced_consec = 0
    barge_in_consec = 0
    dismiss_generation = 0
    waveform_tick = 0

    async def _on_sink_change(new_node: str, new_aec: bool) -> None:
        nonlocal node_name, using_aec, speaker_echo_guard, sink_switched
        new_guard = await probe_speaker_bleed()
        if new_node == node_name and new_aec == using_aec and new_guard == speaker_echo_guard:
            return
        node_name = new_node
        using_aec = new_aec
        speaker_echo_guard = new_guard
        sink_switched = True
        if voice_engine is not None:
            voice_engine.audio_mode = "kef_aec" if using_aec else "bt_direct"
            voice_engine.emit_status_meta()
        print(
            f"[jarvis-edge:{device_id}] Sink hot-switch -> capture={node_name} "
            f"(aec={using_aec}, echo_guard={speaker_echo_guard})",
            flush=True,
        )
        if active_pw_proc is not None and active_pw_proc.returncode is None:
            try:
                active_pw_proc.terminate()
            except ProcessLookupError:
                pass

    def _trim_edge_memory() -> None:
        gc.collect()
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass

    async def _periodic_keyterms_refresh() -> None:
        while not stop_event.is_set():
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=KEYTERMS_REFRESH_SEC)
                break
            except asyncio.TimeoutError:
                if voice_engine is not None and getattr(voice_engine, "stt", None) is not None:
                    try:
                        terms = await asyncio.to_thread(collect_dynamic_keyterms)
                        await asyncio.to_thread(voice_engine.stt.refresh_keyterms, terms)
                    except Exception:
                        pass
                if not capturing_utterance and (voice_engine is None or not voice_engine.is_turn_active):
                    try:
                        await asyncio.to_thread(_trim_edge_memory)
                    except Exception:
                        pass

    sink_watch_task = asyncio.create_task(watch_default_sink_changes(_on_sink_change, stop_event))
    keyterms_task = asyncio.create_task(_periodic_keyterms_refresh())

    async def _emit_partial_caption(pcm_snapshot: bytes) -> None:
        nonlocal partial_caption_inflight
        if voice_engine is None or getattr(voice_engine, "stt", None) is None:
            partial_caption_inflight = False
            return
        try:
            raw_p = await asyncio.to_thread(voice_engine.stt.transcribe_partial_pcm16, pcm_snapshot, 16000)
            partial = clean_transcript(raw_p)
            if partial and capturing_utterance:
                send_hud({"type": "caption", "text": partial, "final": False})
        except Exception:
            pass
        finally:
            partial_caption_inflight = False

    def _release_capture_duck() -> None:
        nonlocal capture_ducked
        if capture_ducked and voice_engine is not None:
            capture_ducked = False
            asyncio.create_task(voice_engine.ducker.restore())

    def _dismiss_conversation() -> None:
        nonlocal capturing_utterance, capture_barge_in, capture_followup, capture_ptt
        nonlocal followup_until, followup_voiced_consec, barge_in_consec, dismiss_generation
        dismiss_generation += 1
        followup_until = 0.0
        followup_voiced_consec = 0
        barge_in_consec = 0
        capturing_utterance = False
        capture_barge_in = False
        capture_followup = False
        capture_ptt = False
        ptt_sm.active = False
        preamp.frozen = False
        _release_capture_duck()
        send_hud({"type": "island", "active": False, "mode": "idle", "text": "", "followup_ms": 0})

    def _begin_capture(
        forced: bool,
        wake_score: float = 0.0,
        *,
        followup: bool = False,
        barge_in: bool = False,
        ptt: bool = False,
    ) -> None:
        nonlocal capturing_utterance, capture_forced, capture_followup, capture_barge_in, capture_ptt, capture_ducked
        nonlocal capture_chunks, capture_vad_probs, capture_started, post_wake_voiced_frames
        nonlocal trailing_silence_frames, eou_extended_silence_frames, eou_checked_at_silence
        nonlocal last_eou_transcript, last_eou_voiced_frames, caption_frame_counter
        nonlocal max_vad_in_turn, wake_score_in_turn, raw_rms_in_turn, pre_rms_in_turn
        nonlocal followup_until, followup_voiced_consec, barge_in_consec

        followup_until = 0.0
        followup_voiced_consec = 0
        barge_in_consec = 0
        capturing_utterance = True
        capture_forced = forced
        capture_followup = followup
        capture_barge_in = barge_in
        capture_ptt = ptt
        preamp.frozen = True
        if forced:
            capture_chunks = []
            capture_vad_probs = []
        elif barge_in:
            # Keep ~400 ms pre-roll (13 frames) so barge-in onset syllables stay intact
            recent = list(preroll_frames)[-13:]
            capture_chunks = [pcm for pcm, _ in recent]
            capture_vad_probs = [p for _, p in recent]
        elif followup:
            # Keep ~640 ms pre-roll so soft opening consonants on follow-ups never clip
            recent = list(preroll_frames)[-20:]
            capture_chunks = [pcm for pcm, _ in recent]
            capture_vad_probs = [p for _, p in recent]
        else:
            capture_chunks = [pcm for pcm, _ in preroll_frames]
            capture_vad_probs = [p for _, p in preroll_frames]
        capture_started = time.monotonic()
        post_wake_voiced_frames = 4 if barge_in else (2 if followup else 0)
        trailing_silence_frames = 0
        eou_extended_silence_frames = 14  # 448 ms normal EOU
        eou_checked_at_silence = False
        last_eou_transcript = ""
        last_eou_voiced_frames = -1
        caption_frame_counter = 0
        max_vad_in_turn = 0.0
        wake_score_in_turn = wake_score
        raw_rms_in_turn = []
        pre_rms_in_turn = []

        if voice_engine is not None:
            if not followup and not barge_in:
                voice_engine.play_earcon("wake")
            if not capture_ducked:
                capture_ducked = True
                asyncio.create_task(voice_engine.ducker.duck())

        send_hud(
            {
                "type": "island",
                "active": True,
                "mode": "listening",
                "text": "Listening",
                "followup_ms": 0,
            }
        )

    def _finalize_capture_now(finalize_reason: str) -> bool:
        nonlocal capturing_utterance, capture_barge_in, capture_followup, capture_ptt, capture_ducked
        if not capturing_utterance:
            return False
        was_barge_in = capture_barge_in
        was_followup = capture_followup
        forced_flag = capture_forced
        voiced_ms = post_wake_voiced_frames * 32.0
        capturing_utterance = False
        capture_barge_in = False
        capture_followup = False
        capture_ptt = False
        preamp.frozen = False

        full_pcm = b"".join(capture_chunks)
        has_audio = should_dispatch_captured_audio(
            voiced_ms=voiced_ms,
            forced_flag=forced_flag,
            full_pcm_len=len(full_pcm),
            finalize_reason=finalize_reason,
            was_followup=was_followup,
        )
        cached_txt = (
            last_eou_transcript
            if (last_eou_transcript and last_eou_voiced_frames == post_wake_voiced_frames)
            else None
        )
        avg_raw = float(np.percentile(raw_rms_in_turn, 90)) if raw_rms_in_turn else -90.0
        avg_pre = float(np.percentile(pre_rms_in_turn, 90)) if pre_rms_in_turn else -90.0
        print(
            f"[jarvis-edge:{device_id}] Turn capture done: reason={finalize_reason} "
            f"gain={preamp.gain:.2f}x raw_p90={avg_raw:.1f}dB pre_p90={avg_pre:.1f}dB "
            f"max_vad={max_vad_in_turn:.2f} wake={wake_score_in_turn:.2f} "
            f"post_voiced={voiced_ms:.0f}ms barge_in={was_barge_in} followup={was_followup} "
            f"forced={forced_flag} has_audio={has_audio}",
            flush=True,
        )
        if voice_engine is not None and has_audio:
            owns_duck = capture_ducked
            capture_ducked = False
            if was_barge_in:
                asyncio.create_task(
                    _run_barge_in_with_followup(
                        full_pcm,
                        voiced_ms=voiced_ms,
                        owns_duck=owns_duck,
                    )
                )
            else:
                asyncio.create_task(
                    _run_turn_with_followup(
                        full_pcm,
                        forced_flag,
                        pre_transcript=cached_txt,
                        voiced_ms=voiced_ms,
                        was_followup=was_followup,
                        owns_duck=owns_duck,
                    )
                )
        else:
            _release_capture_duck()
            send_hud({"type": "island", "active": False, "mode": "idle", "text": ""})
        return has_audio

    def _open_followup_window(gen_before: int, window_sec: float = FOLLOWUP_WINDOW_SEC) -> None:
        nonlocal followup_until, followup_voiced_consec
        if dismiss_generation != gen_before or capturing_utterance:
            return
        if voice_engine is not None and voice_engine.is_turn_active:
            return
        if window_sec <= 0.0:
            followup_until = 0.0
            send_hud({"type": "island", "active": False, "mode": "idle", "text": "", "followup_ms": 0})
            return
        followup_voiced_consec = 0
        followup_until = time.monotonic() + window_sec
        send_hud(
            {
                "type": "island",
                "active": True,
                "mode": "followup",
                "text": "Ready",
                "followup_ms": int(window_sec * 1000),
            }
        )

    async def _run_turn_with_followup(
        full_pcm: bytes,
        forced_flag: bool,
        *,
        pre_transcript: Optional[str] = None,
        voiced_ms: float = 0.0,
        was_followup: bool = False,
        owns_duck: bool = False,
    ) -> None:
        assert voice_engine is not None
        gen_before = dismiss_generation
        recent_before = len(getattr(voice_engine, "_recent_exchanges", ()))
        last_before = (
            voice_engine._recent_exchanges[-1]
            if getattr(voice_engine, "_recent_exchanges", None)
            else None
        )
        try:
            keep_open = await voice_engine.handle_utterance(
                full_pcm,
                forced_push_to_wake=forced_flag,
                pre_transcript=pre_transcript,
                voiced_ms=voiced_ms,
                in_followup=was_followup,
            )
        finally:
            if owns_duck:
                await voice_engine.ducker.restore()

        if not keep_open or dismiss_generation != gen_before or capturing_utterance:
            return
        recent_after = getattr(voice_engine, "_recent_exchanges", ())
        last_after = recent_after[-1] if recent_after else None
        if last_after is not None and last_after != last_before:
            user_txt, reply_txt = last_after
            if is_followup_close_phrase(user_txt):
                _dismiss_conversation()
                return
            window_sec = compute_followup_window_sec(reply_text=reply_txt)
        else:
            # No new verbal exchange appended -> likely silent OS action / reflex
            window_sec = compute_followup_window_sec(silent_action=(len(recent_after) <= recent_before))
        # Short echo-tail guard so speaker playback never self-triggers follow-up VAD
        await asyncio.sleep(0.35)
        _open_followup_window(gen_before, window_sec=window_sec)

    async def _run_barge_in_with_followup(
        full_pcm: bytes,
        *,
        voiced_ms: float = 0.0,
        owns_duck: bool = False,
    ) -> None:
        assert voice_engine is not None
        gen_before = dismiss_generation
        try:
            outcome = await voice_engine.handle_barge_in_utterance(full_pcm, voiced_ms=voiced_ms)
        finally:
            if owns_duck:
                await voice_engine.ducker.restore()

        if outcome == "restarted" and dismiss_generation == gen_before and not capturing_utterance:
            await asyncio.sleep(0.35)
            _open_followup_window(gen_before)

    async def _run_text_with_followup(text: str) -> None:
        if voice_engine is None:
            return
        gen_before = dismiss_generation
        keep_open = await voice_engine.handle_text_turn(text, source_device="hud")
        if keep_open and dismiss_generation == gen_before and not capturing_utterance:
            _open_followup_window(gen_before)

    async def _claim_wake(confidence: float, rms_db: float) -> dict:
        payload = {
            "device_id": device_id,
            "confidence": confidence,
            "rms_db": rms_db,
            "screen_active": _is_screen_active(),
            "ts_ms": time.time() * 1000.0,
        }
        async with httpx.AsyncClient(timeout=2.0) as client:
            r = await client.post(f"{arbiter_url.rstrip('/')}/wake-claim", json=payload)
            return r.json()

    async def _handle_wake_sock(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        async def _reply(obj: dict) -> None:
            writer.write((json.dumps(obj) + "\n").encode("utf-8"))
            await writer.drain()

        try:
            line = await asyncio.wait_for(reader.readline(), timeout=1.0)
            msg = json.loads(line.decode("utf-8").strip()) if line else {}

            if msg.get("dismiss"):
                _dismiss_conversation()
                await _reply({"ok": True, "dismissed": True})
                return

            if msg.get("announce") and voice_engine is not None:
                asyncio.create_task(
                    voice_engine.announce(
                        str(msg["announce"]),
                        title=str(msg.get("title") or "June"),
                    )
                )
                await _reply({"ok": True, "announced": True})
                return

            if "text_input" in msg and voice_engine is not None:
                text_val = str(msg.get("text_input") or "").strip()
                if text_val:
                    asyncio.create_task(_run_text_with_followup(text_val))
                await _reply({"ok": bool(text_val), "text_input": text_val})
                return

            if msg.get("undo") and voice_engine is not None:
                asyncio.create_task(voice_engine.execute_undo())
                await _reply({"ok": True, "undo": "started"})
                return

            if (msg.get("toggle_quiet") or "quiet" in msg) and voice_engine is not None:
                target_val = None if msg.get("toggle_quiet") else bool(msg.get("quiet"))
                q_state = voice_engine.toggle_quiet_mode(target_val)
                await _reply({"ok": True, "quiet_mode": q_state})
                return

            if msg.get("revert_agy"):
                jid = str(msg["revert_agy"]).strip()

                async def _do_revert() -> None:
                    from jarvis_agy.supervisor import revert_agy_job

                    res = await asyncio.to_thread(revert_agy_job, jid)
                    if voice_engine is not None:
                        voice_engine.play_earcon("undo" if res.get("ok") else "error")
                        voice_engine.emit_status_meta()
                    if res.get("ok"):
                        send_hud(
                            {
                                "type": "card",
                                "title": f"Reverted {jid}",
                                "body": f"Restored HEAD {str(res.get('restored_head') or '')[:10]} in {res.get('elapsed_ms', 0)}ms",
                                "auto_hide_ms": 6000,
                            }
                        )

                asyncio.create_task(_do_revert())
                await _reply({"ok": True, "revert_agy": jid})
                return

            if "summon_shadow" in msg:
                from jarvis_skydive.shadow_workspace import summon_window

                q = str(msg.get("summon_shadow") or "")
                res_s = await asyncio.to_thread(summon_window, q)
                if voice_engine is not None:
                    voice_engine.emit_status_meta()
                await _reply(res_s)
                return

            if msg.get("peek_shadow"):
                from jarvis_skydive.shadow_workspace import peek_shadow

                res_p = await asyncio.to_thread(peek_shadow)
                if voice_engine is not None:
                    voice_engine.emit_status_meta()
                await _reply(res_p)
                return

            if "cancel_watcher" in msg:
                from jarvis_skydive.visual_watcher import VisualWatcherManager

                wid = str(msg.get("cancel_watcher") or "")
                mgr = VisualWatcherManager()
                res_w = mgr.cancel_watcher(wid)
                for c_id in res_w.get("cancelled", []):
                    send_hud(
                        {
                            "type": "job_update",
                            "kind": "watcher",
                            "job_id": c_id,
                            "title": f"Watch {c_id}",
                            "detail": "cancelled",
                            "status": "cancelled",
                        }
                    )
                await _reply(res_w)
                return

            if msg.get("ptt") == "down":
                ptt_sm.press()
                if voice_engine is not None and voice_engine.is_speaking:
                    voice_engine.player.abort(12.0)
                if not capturing_utterance:
                    _begin_capture(forced=True, wake_score=1.0, ptt=True)
                await _reply({"ok": True, "ptt": "down"})
                return

            if msg.get("ptt") == "up":
                nonlocal capture_ptt
                rel = ptt_sm.release(
                    held_ms=float(msg["held_ms"]) if "held_ms" in msg and msg["held_ms"] is not None else None
                )
                dispatched = False
                if rel["finalize_now"] and capturing_utterance:
                    # Hold (>=300ms): finalize immediately on key-up (0 ms trailing silence wait)
                    dispatched = _finalize_capture_now("ptt_release")
                else:
                    # Tap (<300ms): switch seamlessly to normal hands-free VAD turn
                    capture_ptt = False
                await _reply({"ok": True, **rel, "dispatched": dispatched})
                return

            if msg.get("type") == "lasso_roi" or "lasso_roi" in msg:
                raw_roi = msg.get("roi") if isinstance(msg.get("roi"), dict) else (
                    msg.get("lasso_roi") if isinstance(msg.get("lasso_roi"), dict) else msg
                )
                roi = {
                    "x": int(raw_roi.get("x", 0)),
                    "y": int(raw_roi.get("y", 0)),
                    "w": int(raw_roi.get("w", 0)),
                    "h": int(raw_roi.get("h", 0)),
                    "mode": str(raw_roi.get("mode") or "region"),
                }
                if voice_engine is not None and hasattr(voice_engine, "set_pending_lasso_roi"):
                    voice_engine.set_pending_lasso_roi(roi)
                if voice_engine is not None and not capturing_utterance and not msg.get("dry_run"):
                    _begin_capture(forced=True, wake_score=1.0)
                await _reply({"ok": True, "lasso_roi": roi})
                return

            if msg.get("request_status"):
                meta = voice_engine.emit_status_meta() if voice_engine is not None else {"type": "status_meta"}
                await _reply({"ok": True, "status_meta": meta})
                return

            if msg.get("force") and capturing_utterance and (capture_ptt or ptt_sm.active):
                await _reply({"ok": True, "grant": True, "dedup_ptt": True})
                return

            res = await _claim_wake(confidence=0.99 if msg.get("force") else 0.85, rms_db=-12.0)
            if res.get("grant") and voice_engine is not None and not msg.get("dry_run"):
                _begin_capture(forced=True, wake_score=0.99)
            await _reply(res)
        except (ConnectionResetError, BrokenPipeError):
            pass
        except Exception as exc:
            try:
                writer.write((json.dumps({"ok": False, "error": str(exc)}) + "\n").encode("utf-8"))
                await writer.drain()
            except (ConnectionResetError, BrokenPipeError):
                pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    server = await asyncio.start_unix_server(_handle_wake_sock, path=str(WAKE_SOCK))
    os.chmod(WAKE_SOCK, 0o600)

    oww_frame_bytes = 1280 * 2  # 80 ms @ 16 kHz int16
    cooldown_until = 0.0

    async def _audio_loop() -> None:
        nonlocal cooldown_until, capturing_utterance, capture_barge_in, capture_followup, capture_ducked
        nonlocal post_wake_voiced_frames, trailing_silence_frames, eou_extended_silence_frames
        nonlocal eou_checked_at_silence, last_eou_transcript, last_eou_voiced_frames
        nonlocal caption_frame_counter, partial_caption_inflight, max_vad_in_turn
        nonlocal followup_until, followup_voiced_consec, barge_in_consec, waveform_tick
        nonlocal active_pw_proc, sink_switched

        from jarvis_brain.local_voice_session import _panic_ts

        oww_accum = bytearray()
        consec_mid_wake = 0
        seen_panic_ts = _panic_ts()
        tts_echo_guard_until = 0.0

        while not stop_event.is_set():
            pw_cmd = [
                "pw-cat",
                "--record",
                "--raw",
                "--target",
                node_name,
                "--rate",
                "16000",
                "--channels",
                "1",
                "--format",
                "s16",
                "-",
            ]
            sink_switched = False
            proc = await asyncio.create_subprocess_exec(
                *pw_cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
            active_pw_proc = proc
            assert proc.stdout is not None
            try:
                while not stop_event.is_set():
                    raw_32ms = await proc.stdout.readexactly(VAD_FRAME_BYTES)
                    pre_32ms, raw_db, pre_db = preamp.apply(raw_32ms)
                    vad_prob = vad.prob_frame(pre_32ms)
                    preamp.update(raw_db, vad_prob, frame_sec=0.032)
                    preroll_frames.append((pre_32ms, vad_prob))

                    # Esc x 2 hardware panic immediately cancels active follow-up or capture
                    cur_panic = _panic_ts()
                    if cur_panic > seen_panic_ts:
                        seen_panic_ts = cur_panic
                        if capturing_utterance or followup_until > 0.0:
                            _dismiss_conversation()
                            continue

                    now_mono = time.monotonic()

                    # Non-AEC speaker self-echo guard: never barge in or wake on our own speaker bleed.
                    if speaker_echo_guard and not capturing_utterance:
                        if voice_engine is not None and voice_engine.is_speaking:
                            preamp.frozen = True
                            tts_echo_guard_until = now_mono + 0.75
                            oww_accum.clear()
                            barge_in_consec = 0
                            followup_voiced_consec = 0
                            consec_mid_wake = 0
                            continue
                        elif now_mono < tts_echo_guard_until:
                            preamp.frozen = True
                            oww_accum.clear()
                            preroll_frames.clear()
                            barge_in_consec = 0
                            followup_voiced_consec = 0
                            consec_mid_wake = 0
                            continue
                        elif preamp.frozen:
                            preamp.frozen = False

                    # Stream throttled mic waveform level (~10 Hz) only while actively listening
                    if capturing_utterance or (followup_until > now_mono):
                        waveform_tick += 1
                        if waveform_tick % 3 == 0:
                            lvl = max(0.0, min(1.0, (pre_db + 48.0) / 32.0))
                            send_hud({"type": "waveform", "level": round(lvl, 3)})

                    if capturing_utterance:
                        capture_chunks.append(pre_32ms)
                        capture_vad_probs.append(vad_prob)
                        raw_rms_in_turn.append(raw_db)
                        pre_rms_in_turn.append(pre_db)
                        if vad_prob > max_vad_in_turn:
                            max_vad_in_turn = vad_prob

                        if vad_prob >= 0.35:
                            post_wake_voiced_frames += 1
                            trailing_silence_frames = 0
                            eou_checked_at_silence = False
                            last_eou_transcript = ""
                            last_eou_voiced_frames = -1
                        elif vad_prob < 0.20:
                            trailing_silence_frames += 1
                        else:
                            trailing_silence_frames += 1

                        caption_frame_counter += 1
                        if (
                            caption_frame_counter >= 14  # ~450 ms
                            and post_wake_voiced_frames >= 6
                            and not partial_caption_inflight
                            and voice_engine is not None
                        ):
                            caption_frame_counter = 0
                            partial_caption_inflight = True
                            asyncio.create_task(_emit_partial_caption(b"".join(capture_chunks)))

                        elapsed = time.monotonic() - capture_started
                        voiced_ms = post_wake_voiced_frames * 32.0
                        silence_ms = trailing_silence_frames * 32.0

                        # At 360ms trailing silence (11 frames), run Semantic EOU guard once & cache transcript
                        if (
                            not eou_checked_at_silence
                            and trailing_silence_frames >= 11
                            and voiced_ms >= 180.0
                        ):
                            eou_checked_at_silence = True
                            if voice_engine is not None and getattr(voice_engine, "stt", None) is not None:
                                try:
                                    partial_pcm = b"".join(capture_chunks)
                                    stt_partial = await asyncio.to_thread(
                                        voice_engine.stt.transcribe_pcm16, partial_pcm, 16000
                                    )
                                    ptxt = (stt_partial.text or "").strip()
                                    if is_wake_only_transcript(ptxt) and elapsed < 2.4 and not capture_barge_in:
                                        post_wake_voiced_frames = 0
                                        trailing_silence_frames = 0
                                        eou_checked_at_silence = False
                                        last_eou_transcript = ""
                                        last_eou_voiced_frames = -1
                                        continue
                                    last_eou_transcript = ptxt
                                    last_eou_voiced_frames = post_wake_voiced_frames
                                    ptxt_words = ptxt.lower().strip(".,!? ").split()
                                    barge_incomplete = (
                                        capture_barge_in
                                        and voiced_ms < 550.0
                                        and bool(ptxt_words)
                                        and ptxt_words[-1] in ("wait", "said", "the", "and")
                                    )
                                    if is_incomplete_utterance(ptxt) or barge_incomplete:
                                        eou_extended_silence_frames = 33
                                    else:
                                        eou_extended_silence_frames = 14  # 448 ms
                                except Exception:
                                    eou_extended_silence_frames = 14

                        finalize_reason = ""
                        if ptt_sm.active and capture_ptt:
                            if elapsed >= 60.0:
                                finalize_reason = "ptt_max_60s"
                        elif voiced_ms >= 180.0 and trailing_silence_frames >= eou_extended_silence_frames:
                            finalize_reason = f"silero_eou({silence_ms:.0f}ms)"
                        elif voiced_ms < 180.0 and elapsed >= 2.4:
                            finalize_reason = "no_post_wake_speech_2.4s"
                        elif elapsed >= 10.0:
                            finalize_reason = "max_turn_10s"

                        if finalize_reason:
                            _finalize_capture_now(finalize_reason)
                        continue

                    # TRUE FULL-DUPLEX BARGE-IN: monitor user speech even while Jarvis speaks or runs tools!
                    if voice_engine is not None and voice_engine.is_turn_active:
                        oww_accum.clear()
                        consec_mid_wake = 0
                        if voice_engine.is_speaking:
                            strong_voice = vad_prob >= 0.62 and pre_db >= -24.0
                            req_frames = 4  # ~128 ms responsive barge-in while speaking
                        else:
                            strong_voice = vad_prob >= 0.60 and pre_db >= -24.0
                            req_frames = 7  # ~224 ms guard so stray ambient sounds/breaths don't abort thinking/tool runs

                        if strong_voice:
                            barge_in_consec += 1
                            if barge_in_consec >= req_frames:
                                if voice_engine.is_speaking:
                                    voice_engine.player.abort(12.0)
                                _begin_capture(forced=False, wake_score=1.0, barge_in=True)
                                continue
                        else:
                            barge_in_consec = 0
                        continue
                    else:
                        barge_in_consec = 0

                    # Continuous 15s follow-up listening window (no wake word needed!)
                    if followup_until > 0.0:
                        if now_mono >= followup_until:
                            followup_until = 0.0
                            followup_voiced_consec = 0
                            send_hud({"type": "island", "active": False, "mode": "idle", "text": "", "followup_ms": 0})
                        elif voice_engine is not None and not voice_engine.is_turn_active:
                            if vad_prob >= 0.38:
                                followup_voiced_consec += 1
                                if followup_voiced_consec >= 2:
                                    oww_accum.clear()
                                    consec_mid_wake = 0
                                    _begin_capture(forced=False, wake_score=1.0, followup=True)
                                    continue
                            else:
                                followup_voiced_consec = 0

                    if not engine.loaded or now_mono < cooldown_until or (voice_engine is not None and voice_engine.is_turn_active):
                        oww_accum.clear()
                        consec_mid_wake = 0
                        continue

                    # Accumulate 32 ms pre-amped frames into 80 ms (1280-sample) openWakeWord frames
                    oww_accum.extend(pre_32ms)
                    while len(oww_accum) >= oww_frame_bytes:
                        oww_chunk = bytes(oww_accum[:oww_frame_bytes])
                        del oww_accum[:oww_frame_bytes]

                        score = engine.predict_frame(oww_chunk)
                        # Silero VAD gate: require speech prob >= 0.35 within last 400 ms (13 frames)
                        recent_vad = max((p for _, p in list(preroll_frames)[-13:]), default=0.0)

                        if score >= 0.24 and recent_vad >= 0.35:
                            consec_mid_wake += 1
                        else:
                            consec_mid_wake = 0

                        if 0.10 <= score < threshold and recent_vad >= 0.25:
                            print(
                                f"[jarvis-edge:{device_id}] near-wake score={score:.2f} "
                                f"vad={recent_vad:.2f} gain={preamp.gain:.2f}x raw={raw_db:.1f}dB pre={pre_db:.1f}dB",
                                flush=True,
                            )

                        triggered = (score >= threshold and recent_vad >= 0.35) or (consec_mid_wake >= 2)
                        if triggered:
                            cooldown_until = time.monotonic() + 2.5
                            consec_mid_wake = 0
                            oww_accum.clear()
                            rms_db = compute_rms_dbfs(oww_chunk)
                            engine.reset()
                            res = await _claim_wake(confidence=score, rms_db=rms_db)
                            print(
                                f"[jarvis-edge:{device_id}] WAKE score={score:.2f} vad={recent_vad:.2f} "
                                f"gain={preamp.gain:.2f}x raw={raw_db:.1f}dB pre={pre_db:.1f}dB -> {res}",
                                flush=True,
                            )
                            if res.get("grant") and voice_engine is not None:
                                _begin_capture(forced=False, wake_score=score)
                            break
            except asyncio.IncompleteReadError:
                await asyncio.sleep(0.05 if sink_switched else 1.0)
            finally:
                preamp.frozen = False
                if active_pw_proc is proc:
                    active_pw_proc = None
                try:
                    proc.terminate()
                except ProcessLookupError:
                    pass

    audio_task = asyncio.create_task(_audio_loop())
    try:
        async with server:
            await audio_task
    finally:
        stop_event.set()
        audio_task.cancel()
        sink_watch_task.cancel()
        keyterms_task.cancel()
        if ws_voice_task is not None:
            ws_voice_task.cancel()
        if livekit_task is not None:
            livekit_task.cancel()
        if voice_engine is not None:
            try:
                await voice_engine.aclose()
            except Exception:
                pass
        if WAKE_SOCK.exists():
            WAKE_SOCK.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description="Jarvis Apex Wake Arbiter & Edge Daemon")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=ARBITER_PORT)
    parser.add_argument("--edge", action="store_true", help="Run local edge wake daemon instead of arbiter server")
    parser.add_argument("--device-id", default=socket.gethostname())
    parser.add_argument("--arbiter-url", default=f"http://127.0.0.1:{ARBITER_PORT}")
    args = parser.parse_args()

    if args.edge:
        asyncio.run(run_edge_daemon(device_id=args.device_id, arbiter_url=args.arbiter_url))
    else:
        app = create_arbiter_app()
        web.run_app(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()

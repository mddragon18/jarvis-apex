"""Hermes v1.0.0 `/v1/runs` live-steering, barge-in `/stop`, and speculative KV warmup adapter for June."""
from __future__ import annotations

import asyncio
import collections
import json
import re
import socket
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Optional

import httpx

HERMES_BASE = "http://127.0.0.1:8642"
STRATA_BASE = "http://127.0.0.1:8080/v1"
STRATA_HEALTH_TIMEOUT_S = 0.35
SESSION_IDLE_RESET_SEC = 5 * 60  # Rotate cleanly after 5 min idle (keeps VRAM KV fresh without mid-chat amnesia)
SESSION_MAX_TURNS = 14
CAPSULE_MAX_TOKENS = 220
SYSTEM_PROMPT_STATIC = True  # Invariant: never mutate system prompt; continuity lives in user turn 1 only.
VOICE_CHANNEL_INSTRUCTIONS = (
    "Voice & HUD channel mode: this turn arrived over live desktop/phone audio and will be spoken aloud via TTS. "
    "Reply as yourself (June) in 1-2 crisp, natural spoken sentences unless asked for depth. "
    "Act decisively on step 1 with minimal internal reasoning for simple actions — execute directly, and only re-check if a tool returns `ok: false`. "
    "Never read raw pixel coordinates, URLs, or long lists aloud — put structured details, lists, links, or code into `mcp__jarvis_apex__jarvis_hud_card`. "
    "For Hyprland workspaces/windows, launching apps, desktop clicks/typing/closing, screen vision/OCR, media control, HUD cards, and exact-second timers, "
    "ALWAYS call `mcp__jarvis_apex__jarvis_*` via `tool_call` with exact parameter names: "
    "`jarvis_live_status(kind: 'workspaces'|'media'|'tabs'|'downloads'|'system')` (use `kind='workspaces'` to list all Hyprland workspaces & open apps in <10ms!), "
    "`jarvis_switch_workspace(workspace: int)`, `jarvis_move_window(workspace: int, window_query?: str, follow?: bool)`, "
    "`jarvis_launch_app(app: str, workspace?: int)` (call directly — it resolves `.desktop` files, `PATH`, and aliases internally; NEVER inspect `.desktop` files, skills, or run `terminal` first!), "
    "`jarvis_desktop_act(action: 'click'|'key'|'type'|'close_window'|'play_media', query?: str, keys?: str, text?: str)` (call `close_window` directly to close apps/windows; for typing/sending in visible chats/DMs/forms on screen, click via `jarvis_perceive`/`jarvis_desktop_act` and type directly instead of multi-step `browser_cdp` DOM hunting!), "
    "`jarvis_perceive(scope?, find?)` (pierces Shadow DOM automatically), `jarvis_see_screen(question?, scope?: 'active'|'screen')`, "
    "`jarvis_hud_card(title, body, code?)`, `jarvis_media_control(action?)`, "
    "`jarvis_remind(action, when?, text?)`, `jarvis_escalate_task(title, body, workspace?)` — NEVER run raw `hyprctl` commands in `terminal`. "
    "Background task policy: handle everyday questions, tool checks, desktop actions, web/calendar/mail lookups, and quick answers directly in this turn. "
    "ONLY when the user asks for long-running background work (multi-file coding/refactoring, deep repo debugging, or multi-minute research that shouldn't block live voice), "
    "call `mcp__jarvis_apex__jarvis_escalate_task` with a clear title and self-contained task body to queue it on the Hermes Kanban board, then confirm briefly in one spoken sentence. "
    "When calling any tool, emit ONLY the tool call with zero preamble text — never narrate steps like 'I'll check...' or 'Let me...'; stay quiet while tools run and speak only the final answer. "
    "Iron Law: NEVER reply `[SILENT]` unless an action actually succeeded and verified (`ok == True`)."
)
HUD_SOCK = Path("/run/user/1000/jarvis/hud.sock")
ACTIVE_RUN_FILE = Path("/run/user/1000/jarvis/active_run.json")

_HALT_WORDS = frozenset({"stop", "cancel", "wait", "halt", "shut up", "quiet", "never mind", "nevermind"})
_HALT_ALLOWED_TOKENS = frozenset(
    {
        "hey",
        "june",
        "jarvis",
        "stop",
        "cancel",
        "halt",
        "wait",
        "quiet",
        "no",
        "nope",
        "nah",
        "ok",
        "okay",
        "actually",
        "shut",
        "up",
        "never",
        "mind",
        "nevermind",
        "hold",
        "on",
        "please",
        "that",
        "it",
    }
)
_HALT_CORE_TOKENS = frozenset(
    {"stop", "cancel", "halt", "quiet", "shut", "nevermind", "no", "nope", "nah"}
)
_HALT_PUNCT_RE = re.compile(r"[^\w\s]")


def is_halt_utterance(text: str) -> bool:
    """Return True for pure halt/cancel utterances such as 'Stop, stop.' or 'Actually no.'."""
    cleaned = _HALT_PUNCT_RE.sub(" ", (text or "").lower())
    tokens = cleaned.split()
    if not tokens:
        return False
    if not all(tok in _HALT_ALLOWED_TOKENS for tok in tokens):
        return False
    if any(tok in _HALT_CORE_TOKENS for tok in tokens):
        return True
    joined = " ".join(tokens)
    return "hold on" in joined or "never mind" in joined


@dataclass
class RunEvent:
    event_type: str
    text: str = ""
    raw: dict = field(default_factory=dict)


@dataclass
class BargeInResult:
    action: str  # "steered" | "stopped" | "noop"
    http_status: int = 0
    flush_ms: float = 0.0
    stop_ms: float = 0.0
    spoken_prefix: str = ""


def _notify_hud(payload: dict) -> None:
    """Best-effort non-blocking NDJSON push to Quickshell Dynamic Island socket."""
    if not HUD_SOCK.exists():
        return
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.05)
            sock.connect(str(HUD_SOCK))
            sock.sendall((json.dumps(payload) + "\n").encode("utf-8"))
    except OSError:
        pass


def estimate_tokens(text: str) -> int:
    """Fast conservative token estimator (~4 chars/token, clamped >= word count)."""
    s = (text or "").strip()
    if not s:
        return 0
    return max(len(s.split()), (len(s) + 3) // 4)


def build_continuity_capsule(
    exchanges: list[tuple[str, str]],
    *,
    top_reminder: Optional[str] = None,
    cross_channel_highlight: Optional[str] = None,
    max_tokens: int = CAPSULE_MAX_TOKENS,
) -> str:
    """Build a compact <=120-token Turn-1 Continuity Capsule for session rotation.

    Injected into USER TURN 1 ONLY — system prompt stays 100% static/byte-identical.
    """
    parts: list[str] = []
    recent = list(exchanges or [])[-3:]
    for u_q, a_r in recent:
        u_clean = " ".join(str(u_q or "").split())[:220]
        a_clean = " ".join(str(a_r or "").split())[:160]
        if u_clean or a_clean:
            parts.append(f"U:{u_clean} -> J:{a_clean}" if a_clean else f"U:{u_clean}")

    rem = " ".join(str(top_reminder or "").split())[:72]
    if rem:
        parts.append(f"Reminder:{rem}")

    xc = " ".join(str(cross_channel_highlight or "").split())[:72]
    if xc:
        parts.append(f"Recent:{xc}")

    if not parts:
        return ""

    max_chars = max(40, int(max_tokens) * 4 - 24)
    chosen: list[str] = []
    for item in parts:
        cand = "[Continuity: " + " | ".join(chosen + [item]) + "]"
        if estimate_tokens(cand) <= max_tokens and len(cand) <= max_chars + 24:
            chosen.append(item)
        else:
            break
    if not chosen:
        snippet = parts[0][: max(16, max_chars - 16)].rstrip()
        return f"[Continuity: {snippet}]"
    capsule = "[Continuity: " + " | ".join(chosen) + "]"
    while estimate_tokens(capsule) > max_tokens and len(capsule) > 20:
        inner = capsule[13:-1].rsplit(" ", 1)[0].rstrip(" |,;")
        capsule = f"[Continuity: {inner}]"
    return capsule


def _default_top_reminder_text() -> str:
    try:
        from jarvis_life.reminders import get_top_active_reminder

        rem = get_top_active_reminder()
        if not rem:
            return ""
        return f"{rem.get('text', '')} ({rem.get('due_iso', '')})".strip()
    except Exception:
        return ""


def _default_cross_channel_text() -> str:
    try:
        from jarvis_brain.memory_bridge import get_top_cross_channel_highlight

        return get_top_cross_channel_highlight(days=2)
    except Exception:
        return ""


class HermesRunsVoiceAdapter:
    """Manages active `/v1/runs` lifecycle with live `/steer`, <25ms `/stop` barge-in,
    350ms Strata health probe + Tier-2 Cloud failover, Turn-1 Continuity Capsule,
    spoken_prefix reconciliation, and safe speculative KV warmup.
    """

    def __init__(
        self,
        api_key: str,
        *,
        session_id: str = "june-voice-main",
        hermes_base: str = HERMES_BASE,
        strata_base: str = STRATA_BASE,
        strata_api_key: str = "strata-local",
        strata_health_timeout_s: float = STRATA_HEALTH_TIMEOUT_S,
        voice_instructions: str = VOICE_CHANNEL_INSTRUCTIONS,
        health_probe_fn: Optional[Callable[[], Any]] = None,
        cloud_failover_fn: Optional[Callable[..., Any]] = None,
        reminder_provider: Optional[Callable[[], str]] = None,
        highlight_provider: Optional[Callable[[], str]] = None,
    ) -> None:
        self.api_key = api_key
        self.session_id = session_id
        self.hermes_base = hermes_base.rstrip("/")
        self.strata_base = strata_base.rstrip("/")
        self.strata_api_key = strata_api_key
        self.strata_health_timeout_s = float(strata_health_timeout_s)
        self.voice_instructions = voice_instructions
        self._health_probe_fn = health_probe_fn
        self._cloud_failover_fn = cloud_failover_fn
        self._reminder_provider = reminder_provider or _default_top_reminder_text
        self._highlight_provider = highlight_provider or _default_cross_channel_text

        self.active_run_id: Optional[str] = None
        self.in_tool_call: bool = False
        self.last_failover_used: bool = False
        self._accumulated_text: str = ""
        self._spoken_char_cursor: int = 0
        self._pending_interrupt_prefix: Optional[str] = None
        self._last_warmup_mono: float = 0.0
        self._turn_count: int = 0
        self._last_turn_mono: float = time.monotonic()
        self._recent_exchanges: collections.deque[tuple[str, str]] = collections.deque(maxlen=6)
        self._pending_capsule: str = ""
        self._failover_replies: dict[str, str] = {}
        self._last_utterance: str = ""
        self._client = httpx.AsyncClient(timeout=60.0)

    async def aclose(self) -> None:
        await self._client.aclose()

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

    def mark_spoken_chars(self, count: int) -> None:
        self._spoken_char_cursor = min(len(self._accumulated_text), self._spoken_char_cursor + max(0, int(count)))

    @property
    def spoken_prefix(self) -> str:
        if self._spoken_char_cursor <= 0:
            return ""
        return self._accumulated_text[: self._spoken_char_cursor].strip()

    def reset_active_run_state(self) -> None:
        """Clear active run/tool state safely when a run is cancelled or aborted."""
        self.active_run_id = None
        self.in_tool_call = False
        try:
            if ACTIVE_RUN_FILE.exists():
                ACTIVE_RUN_FILE.unlink()
        except OSError:
            pass

    async def speculative_kv_warmup(self, interim_text: str, *, model: str = "qwen4-35b-a3b-gsq-rco-iq3_s") -> bool:
        """Fire a non-mutating 1-token prefill against Strata ONLY when idle and >=4 interim words (1s debounce)."""
        if self.active_run_id is not None:
            return False
        if len((interim_text or "").split()) < 4:
            return False
        now = time.monotonic()
        if (now - self._last_warmup_mono) < 1.0:
            return False
        self._last_warmup_mono = now
        try:
            r = await self._client.post(
                f"{self.strata_base}/completions",
                headers={"Authorization": f"Bearer {self.strata_api_key}", "Content-Type": "application/json"},
                json={"model": model, "prompt": interim_text, "max_tokens": 1, "temperature": 0.0},
                timeout=1.5,
            )
            return r.status_code == 200
        except Exception:
            return False

    async def probe_strata_health(self) -> bool:
        """Fast 350ms local Strata :8080 liveness check before dispatching to `/v1/runs`."""
        if self._health_probe_fn is not None:
            try:
                res = self._health_probe_fn()
                if asyncio.iscoroutine(res):
                    return bool(await asyncio.wait_for(res, timeout=self.strata_health_timeout_s))
                return bool(res)
            except Exception:
                return False
        get_fn = getattr(self._client, "get", None)
        if not callable(get_fn):
            # Legacy mock clients without .get skip network probing.
            return True
        try:
            r = await asyncio.wait_for(
                get_fn(
                    f"{self.strata_base}/models",
                    headers={"Authorization": f"Bearer {self.strata_api_key}"},
                    timeout=self.strata_health_timeout_s,
                ),
                timeout=self.strata_health_timeout_s,
            )
            return 200 <= int(getattr(r, "status_code", 0)) < 500
        except Exception:
            return False

    def record_exchange(self, user_text: str, assistant_text: str) -> None:
        """Record a completed turn for the Turn-1 Continuity Capsule on rotation."""
        u = (user_text or "").strip()
        a = (assistant_text or "").strip()
        if u or a:
            self._recent_exchanges.append((u, a))

    def rotate_session_if_needed(self, *, now_mono: Optional[float] = None) -> bool:
        """Rotate after 20 min idle or 16 turns, staging a <=120-token Turn-1 Continuity Capsule."""
        now = float(now_mono) if now_mono is not None else time.monotonic()
        should_rotate = (now - self._last_turn_mono) >= SESSION_IDLE_RESET_SEC or self._turn_count >= SESSION_MAX_TURNS
        if not should_rotate:
            return False
        self._pending_capsule = build_continuity_capsule(
            list(self._recent_exchanges),
            top_reminder=self._reminder_provider(),
            cross_channel_highlight=self._highlight_provider(),
            max_tokens=CAPSULE_MAX_TOKENS,
        )
        self.session_id = f"june-voice-{int(time.time())}-{uuid.uuid4().hex[:6]}"
        self._turn_count = 0
        self._last_turn_mono = now
        return True

    async def start_run(
        self,
        utterance: str,
        *,
        device_id: str = "serpent",
        active_window: str = "unknown",
        sim: float = 0.90,
        conf: float = 0.92,
        reasoning_enabled: bool = True,
        reasoning_effort: Optional[str] = "high",
        ambient_prefix: str = "",
        handoff_note: str = "",
    ) -> str:
        self.rotate_session_if_needed()
        self._last_turn_mono = time.monotonic()
        self._turn_count += 1
        self._last_utterance = utterance.strip()
        self.last_failover_used = False

        base_prefix = (
            ambient_prefix.strip()
            if ambient_prefix and ambient_prefix.strip()
            else f"[dev={device_id}|win={active_window}|sim={sim:.2f}|conf={conf:.2f}]"
        )
        prefix_parts = [base_prefix]
        # Turn-1 Continuity Capsule goes in USER TURN 1 ONLY — then cleared immediately.
        capsule = self._pending_capsule
        if capsule:
            prefix_parts.append(capsule)
            self._pending_capsule = ""
        if handoff_note and handoff_note.strip():
            prefix_parts.append(handoff_note.strip())
        if self._pending_interrupt_prefix:
            prefix_parts.append(f'[Interrupted; user only heard: "{self._pending_interrupt_prefix}"]')
            self._pending_interrupt_prefix = None
        full_input = " ".join(prefix_parts) + " " + utterance.strip()

        self._accumulated_text = ""
        self._spoken_char_cursor = 0
        self.in_tool_call = False

        # 350ms local Strata health probe -> immediate Tier-2 Cloud failover if down/restarting
        strata_ok = await self.probe_strata_health()
        if not strata_ok:
            self.last_failover_used = True
            failover_id = f"cloud-failover-{uuid.uuid4().hex[:10]}"
            if self._cloud_failover_fn is not None:
                res = self._cloud_failover_fn(utterance.strip(), ambient_prefix=base_prefix, capsule=capsule)
                if asyncio.iscoroutine(res):
                    res = await res
                reply_text = str(res.get("text") if isinstance(res, dict) else res or "").strip()
            else:
                from jarvis_brain.escalation_router import failover_cloud_reply

                res = await failover_cloud_reply(
                    utterance.strip(),
                    ambient_prefix=base_prefix,
                    capsule=capsule,
                )
                reply_text = str(res.get("text") or "").strip() if res.get("ok") else ""
            if not reply_text:
                reply_text = "Local brain's restarting right now and cloud backup didn't answer — try again in a sec."
            self._failover_replies[failover_id] = reply_text
            self.active_run_id = failover_id
            return failover_id

        reasoning_cfg: dict[str, Any] = {"enabled": reasoning_enabled}
        if reasoning_enabled and reasoning_effort:
            reasoning_cfg["effort"] = str(reasoning_effort)
        payload: dict[str, Any] = {
            "session_id": self.session_id,
            "input": full_input,
            "model_options": {"reasoning": reasoning_cfg},
        }
        if self.voice_instructions:
            payload["instructions"] = self.voice_instructions
        r = await self._client.post(
            f"{self.hermes_base}/v1/runs",
            headers=self._headers(),
            json=payload,
            timeout=30.0,
        )
        r.raise_for_status()
        body = r.json()
        run_id = body.get("run_id") or body.get("id")
        if not run_id:
            raise RuntimeError(f"Missing run_id from /v1/runs: {body}")
        self.active_run_id = run_id
        try:
            ACTIVE_RUN_FILE.parent.mkdir(parents=True, exist_ok=True)
            ACTIVE_RUN_FILE.write_text(json.dumps({"run_id": run_id, "ts": time.time()}), encoding="utf-8")
        except OSError:
            pass
        return run_id

    async def stream_events(self, run_id: str) -> AsyncIterator[RunEvent]:
        if run_id in self._failover_replies:
            reply_text = self._failover_replies.pop(run_id)
            try:
                self._accumulated_text += reply_text
                self.record_exchange(self._last_utterance, reply_text)
                yield RunEvent("message.delta", text=reply_text, raw={"delta": reply_text, "failover": True})
                yield RunEvent("run.completed", raw={"failover": True})
            finally:
                if self.active_run_id == run_id:
                    self.active_run_id = None
                    self.in_tool_call = False
            return

        event_type: Optional[str] = None
        try:
            async with self._client.stream(
                "GET",
                f"{self.hermes_base}/v1/runs/{run_id}/events",
                headers={"Authorization": f"Bearer {self.api_key}", "Accept": "text/event-stream"},
                timeout=120.0,
            ) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if line.startswith("event:"):
                        event_type = line[6:].strip()
                    elif line.startswith("data:"):
                        raw_str = line[5:].strip()
                        if not raw_str:
                            continue
                        try:
                            ev = json.loads(raw_str)
                        except json.JSONDecodeError:
                            ev = {"raw": raw_str}
                        etype = event_type or ev.get("type") or ev.get("event") or ""

                        if etype.startswith("tool."):
                            if etype in ("tool.started", "tool.start", "tool.call", "tool.calling"):
                                self.in_tool_call = True
                            elif etype in ("tool.completed", "tool.complete", "tool.result", "tool.error", "tool.failed"):
                                self.in_tool_call = False
                            _notify_hud({"type": "tool", "event": etype, "data": ev})
                            yield RunEvent(etype, raw=ev)
                        elif etype in ("message.delta", "message.interim"):
                            delta = ev.get("delta") or ev.get("text") or ev.get("content") or ""
                            if isinstance(delta, dict):
                                delta = delta.get("text") or delta.get("content") or ""
                            delta_s = str(delta)
                            if etype == "message.delta" and delta_s:
                                self._accumulated_text += delta_s
                            yield RunEvent(etype, text=delta_s, raw=ev)
                        else:
                            yield RunEvent(etype, raw=ev)
                            if etype in ("run.completed", "run.failed", "run.cancelled", "run.stopped"):
                                break
                    elif line == "":
                        event_type = None
        finally:
            if self.active_run_id == run_id:
                self.active_run_id = None
                self.in_tool_call = False
                try:
                    if ACTIVE_RUN_FILE.exists():
                        ACTIVE_RUN_FILE.unlink()
                except OSError:
                    pass

    async def steer_active_run(self, utterance: str, run_id: Optional[str] = None) -> tuple[int, dict]:
        rid = run_id or self.active_run_id
        if not rid:
            return 0, {}
        r = await self._client.post(
            f"{self.hermes_base}/v1/runs/{rid}/steer",
            headers=self._headers(),
            json={"input": utterance},
            timeout=10.0,
        )
        try:
            body = r.json()
        except Exception:
            body = {"text": r.text}
        return r.status_code, body

    async def stop_active_run(self, run_id: Optional[str] = None) -> tuple[int, dict]:
        rid = run_id or self.active_run_id
        if not rid:
            return 0, {}
        r = await self._client.post(
            f"{self.hermes_base}/v1/runs/{rid}/stop",
            headers=self._headers(),
            json={},
            timeout=10.0,
        )
        try:
            body = r.json()
        except Exception:
            body = {"text": r.text}
        return r.status_code, body

    async def handle_barge_in(
        self,
        utterance: str,
        *,
        cancel_audio_cb: Optional[Callable[[], None]] = None,
    ) -> BargeInResult:
        rid = self.active_run_id
        if not rid:
            return BargeInResult(action="noop")

        norm = utterance.strip().lower().rstrip(".!?")
        is_halt = is_halt_utterance(utterance)

        # Smart Barge-In: mid-tool adjustment -> /steer without restarting!
        if self.in_tool_call and not is_halt and norm:
            t0 = time.perf_counter()
            status, _ = await self.steer_active_run(utterance, run_id=rid)
            return BargeInResult(
                action="steered",
                http_status=status,
                stop_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # Speech barge-in or explicit halt -> flush audio in <5ms + hard /stop
        t0 = time.perf_counter()
        if cancel_audio_cb is not None:
            cancel_audio_cb()
        flush_ms = (time.perf_counter() - t0) * 1000.0

        spoken = self.spoken_prefix
        if spoken:
            self._pending_interrupt_prefix = spoken

        status, _ = await self.stop_active_run(run_id=rid)
        self.reset_active_run_state()
        stop_ms = (time.perf_counter() - t0) * 1000.0
        return BargeInResult(
            action="stopped",
            http_status=status,
            flush_ms=flush_ms,
            stop_ms=stop_ms,
            spoken_prefix=spoken,
        )

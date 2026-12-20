"""Code-level irreversible-action safety gate (Undo-First Maximum Autonomy).

Auto-executes all reversible local OS/media/window/read actions with zero friction.
Hard-gates ONLY truly irreversible external side effects:
  - Outbound email/DM sending (`gmail.send`, Discord/Telegram send)
  - Payment / checkout / purchase actions
  - Permanent destructive deletion (`rm -rf`, Drive delete, permanent trash empty)

Emits an amber Confirm SmartCard aligned with the canonical `/run/user/1000/jarvis/events.sock`
NDJSON schema and awaits a 1-click / 1-word `confirm` or `cancel` callback (timeout -> deny).
"""
from __future__ import annotations

import asyncio
import json
import re
import socket
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

EVENTS_SOCK = Path("/run/user/1000/jarvis/events.sock")
DEFAULT_TIMEOUT_S = 30.0

_IRREVERSIBLE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("send_email", re.compile(r"\b(?:send_?email|gmail[._]send|mail[._]send|send\s+email)\b", re.IGNORECASE)),
    ("send_message", re.compile(r"\b(?:send_?dm|send_?message|discord[._]send|telegram[._]send)\b", re.IGNORECASE)),
    ("payment", re.compile(r"\b(?:pay|payment|checkout|purchase|buy\s+now|place\s+order|transfer\s+money)\b", re.IGNORECASE)),
    ("permanent_delete", re.compile(r"\b(?:rm\s+-[a-zA-Z]*r[a-zA-Z]*f|permanent(?:ly)?\s+delete|drive[._]delete|empty\s+trash|drop\s+table)\b", re.IGNORECASE)),
)

_IRREVERSIBLE_CATEGORIES = frozenset(
    {
        "send_email",
        "send_message",
        "gmail_send",
        "dm_send",
        "payment",
        "checkout",
        "purchase",
        "permanent_delete",
        "delete_permanent",
        "drive_delete",
    }
)


@dataclass
class GateDecision:
    allowed: bool
    card_id: str
    reason: str  # "confirmed" | "cancelled" | "timeout" | "socket_unavailable" | "auto_allowed" | "override"
    action_type: str = ""
    decided_by: str = ""
    elapsed_ms: float = 0.0
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "card_id": self.card_id,
            "reason": self.reason,
            "action_type": self.action_type,
            "decided_by": self.decided_by,
            "elapsed_ms": round(self.elapsed_ms, 2),
        }


# Optional in-process resolver map for voice/CLI/test flows.
_IN_PROCESS_WAITERS: dict[str, asyncio.Future[tuple[bool, str]]] = {}
_CUSTOM_EMITTER: Optional[Callable[[dict[str, Any]], bool]] = None


def set_custom_emitter(fn: Optional[Callable[[dict[str, Any]], bool]]) -> None:
    """Register an optional card emitter hook (used by tests or embedded hosts)."""
    global _CUSTOM_EMITTER
    _CUSTOM_EMITTER = fn


def resolve_confirmation(card_id: str, approved: bool, *, decided_by: str = "voice") -> bool:
    """Resolve a pending in-process confirmation gate (e.g. from voice 'send it' / 'cancel')."""
    fut = _IN_PROCESS_WAITERS.get(card_id)
    if fut is None or fut.done():
        return False
    fut.set_result((bool(approved), decided_by))
    return True


def is_irreversible_action(action_type: str, summary: str = "") -> Optional[str]:
    """Return canonical irreversible category if action MUST be hard-gated, else None."""
    norm_type = (action_type or "").strip().lower()
    if norm_type in _IRREVERSIBLE_CATEGORIES:
        return norm_type
    combined = f"{action_type} {summary}".strip()
    for cat, pat in _IRREVERSIBLE_PATTERNS:
        if pat.search(combined):
            return cat
    return None


def build_confirm_card(
    *,
    card_id: str,
    title: str,
    body: str,
    action_type: str,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    meta: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Build canonical amber Confirm SmartCard payload matching sentinel events.sock schema."""
    return {
        "type": "card",
        "variant": "confirm",
        "accent": "amber",
        "id": card_id,
        "ts": time.time(),
        "source": "safety_gate",
        "tier": "critical",
        "title": title,
        "body": body,
        "requires_confirm": True,
        "timeout_s": int(round(timeout_s)),
        "auto_hide_ms": int(round(timeout_s * 1000)) + 2000,
        "meta": {"action_type": action_type, **(meta or {})},
        "actions": [
            {"id": "confirm", "label": "Confirm", "style": "primary"},
            {"id": "cancel", "label": "Cancel", "style": "danger"},
        ],
    }


def _emit_ndjson_fire_and_forget(payload: dict[str, Any], sock_path: Path) -> bool:
    if _CUSTOM_EMITTER is not None:
        return bool(_CUSTOM_EMITTER(payload))
    if not sock_path.exists():
        return False
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(0.25)
            s.connect(str(sock_path))
            s.sendall((json.dumps(payload) + "\n").encode("utf-8"))
        return True
    except OSError:
        return False


def _await_socket_decision_sync(
    card_payload: dict[str, Any],
    *,
    card_id: str,
    timeout_s: float,
    sock_path: Path,
) -> tuple[Optional[bool], str, bool]:
    """Connect to events.sock, send confirm card, and wait for matching action callback.

    Returns (approved_or_None_on_timeout, decided_by, socket_connected).
    """
    if not sock_path.exists():
        return None, "", False
    deadline = time.monotonic() + max(0.05, float(timeout_s))
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(0.25)
            s.connect(str(sock_path))
            s.sendall((json.dumps(card_payload) + "\n").encode("utf-8"))

            buf = b""
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None, "", True
                s.settimeout(min(0.25, remaining))
                try:
                    chunk = s.recv(4096)
                except socket.timeout:
                    continue
                if not chunk:
                    # Server closed connection before decision -> fail closed
                    return None, "", True
                buf += chunk
                while b"\n" in buf:
                    raw_line, buf = buf.split(b"\n", 1)
                    raw_line = raw_line.strip()
                    if not raw_line:
                        continue
                    try:
                        msg = json.loads(raw_line.decode("utf-8", errors="replace"))
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(msg, dict):
                        continue
                    if msg.get("type") == "action" and str(msg.get("card_id") or "") == card_id:
                        act = str(msg.get("action") or "").strip().lower()
                        src = str(msg.get("source") or "hud")
                        if act == "confirm":
                            return True, src, True
                        if act in ("cancel", "dismiss"):
                            return False, src, True
    except OSError:
        return None, "", False


async def request_confirmation(
    action_type: str,
    title: str,
    body: str,
    *,
    meta: Optional[dict[str, Any]] = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    sock_path: Path = EVENTS_SOCK,
    decision_provider: Optional[Callable[[dict[str, Any]], Any]] = None,
) -> GateDecision:
    """Async hard gate for irreversible actions. Always fails closed on timeout or error."""
    t0 = time.perf_counter()
    card_id = f"gate-{uuid.uuid4().hex[:10]}"
    card = build_confirm_card(
        card_id=card_id,
        title=title,
        body=body,
        action_type=action_type,
        timeout_s=timeout_s,
        meta=meta,
    )

    if decision_provider is not None:
        try:
            res = decision_provider(card)
            if asyncio.iscoroutine(res):
                res = await asyncio.wait_for(res, timeout=timeout_s)
            approved = bool(res)
            _emit_ndjson_fire_and_forget(
                {"type": "card_dismiss", "id": card_id, "ts": time.time(), "source": "safety_gate"},
                sock_path,
            )
            return GateDecision(
                allowed=approved,
                card_id=card_id,
                reason="confirmed" if approved else "cancelled",
                action_type=action_type,
                decided_by="provider",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                payload=card,
            )
        except asyncio.TimeoutError:
            _emit_ndjson_fire_and_forget(
                {"type": "card_dismiss", "id": card_id, "ts": time.time(), "source": "safety_gate"},
                sock_path,
            )
            return GateDecision(
                allowed=False,
                card_id=card_id,
                reason="timeout",
                action_type=action_type,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                payload=card,
            )

    loop = asyncio.get_running_loop()
    in_proc_fut: asyncio.Future[tuple[bool, str]] = loop.create_future()
    _IN_PROCESS_WAITERS[card_id] = in_proc_fut

    try:
        if _CUSTOM_EMITTER is not None:
            _CUSTOM_EMITTER(card)
            try:
                approved, decided_by = await asyncio.wait_for(in_proc_fut, timeout=timeout_s)
                return GateDecision(
                    allowed=approved,
                    card_id=card_id,
                    reason="confirmed" if approved else "cancelled",
                    action_type=action_type,
                    decided_by=decided_by,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    payload=card,
                )
            except asyncio.TimeoutError:
                return GateDecision(
                    allowed=False,
                    card_id=card_id,
                    reason="timeout",
                    action_type=action_type,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    payload=card,
                )

        if not sock_path.exists():
            # Fail closed when neither events.sock nor custom emitter exists.
            return GateDecision(
                allowed=False,
                card_id=card_id,
                reason="socket_unavailable",
                action_type=action_type,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                payload=card,
            )

        sock_task = asyncio.create_task(
            asyncio.to_thread(
                _await_socket_decision_sync,
                card,
                card_id=card_id,
                timeout_s=timeout_s,
                sock_path=sock_path,
            )
        )
        done, pending = await asyncio.wait(
            {sock_task, in_proc_fut},
            timeout=timeout_s + 0.5,
            return_when=asyncio.FIRST_COMPLETED,
        )
        for p in pending:
            p.cancel()

        if in_proc_fut in done:
            approved, decided_by = in_proc_fut.result()
            reason = "confirmed" if approved else "cancelled"
        elif sock_task in done:
            approved_opt, decided_by, connected = sock_task.result()
            if not connected:
                return GateDecision(
                    allowed=False,
                    card_id=card_id,
                    reason="socket_unavailable",
                    action_type=action_type,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    payload=card,
                )
            if approved_opt is None:
                approved, reason = False, "timeout"
            else:
                approved, reason = approved_opt, ("confirmed" if approved_opt else "cancelled")
        else:
            approved, decided_by, reason = False, "", "timeout"

        _emit_ndjson_fire_and_forget(
            {"type": "card_dismiss", "id": card_id, "ts": time.time(), "source": "safety_gate"},
            sock_path,
        )
        return GateDecision(
            allowed=approved,
            card_id=card_id,
            reason=reason,
            action_type=action_type,
            decided_by=decided_by,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            payload=card,
        )
    finally:
        _IN_PROCESS_WAITERS.pop(card_id, None)


def request_confirmation_sync(
    action_type: str,
    title: str,
    body: str,
    *,
    meta: Optional[dict[str, Any]] = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    sock_path: Path = EVENTS_SOCK,
    decision_provider: Optional[Callable[[dict[str, Any]], bool]] = None,
) -> GateDecision:
    """Synchronous wrapper for hard-gating irreversible actions (fails closed)."""
    t0 = time.perf_counter()
    card_id = f"gate-{uuid.uuid4().hex[:10]}"
    card = build_confirm_card(
        card_id=card_id,
        title=title,
        body=body,
        action_type=action_type,
        timeout_s=timeout_s,
        meta=meta,
    )
    if decision_provider is not None:
        approved = bool(decision_provider(card))
        _emit_ndjson_fire_and_forget(
            {"type": "card_dismiss", "id": card_id, "ts": time.time(), "source": "safety_gate"},
            sock_path,
        )
        return GateDecision(
            allowed=approved,
            card_id=card_id,
            reason="confirmed" if approved else "cancelled",
            action_type=action_type,
            decided_by="provider",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            payload=card,
        )

    approved_opt, decided_by, connected = _await_socket_decision_sync(
        card, card_id=card_id, timeout_s=timeout_s, sock_path=sock_path
    )
    if not connected:
        return GateDecision(
            allowed=False,
            card_id=card_id,
            reason="socket_unavailable",
            action_type=action_type,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            payload=card,
        )
    _emit_ndjson_fire_and_forget(
        {"type": "card_dismiss", "id": card_id, "ts": time.time(), "source": "safety_gate"},
        sock_path,
    )
    if approved_opt is None:
        return GateDecision(
            allowed=False,
            card_id=card_id,
            reason="timeout",
            action_type=action_type,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            payload=card,
        )
    return GateDecision(
        allowed=approved_opt,
        card_id=card_id,
        reason="confirmed" if approved_opt else "cancelled",
        action_type=action_type,
        decided_by=decided_by,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        payload=card,
    )


def check_and_gate_sync(
    action_type: str,
    summary: str,
    *,
    title: str = "Confirm Action",
    meta: Optional[dict[str, Any]] = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    sock_path: Path = EVENTS_SOCK,
    decision_provider: Optional[Callable[[dict[str, Any]], bool]] = None,
) -> GateDecision:
    """Auto-allow reversible actions; hard-gate irreversible ones."""
    cat = is_irreversible_action(action_type, summary)
    if cat is None:
        return GateDecision(
            allowed=True,
            card_id="",
            reason="auto_allowed",
            action_type=action_type,
            decided_by="policy",
        )
    return request_confirmation_sync(
        cat,
        title,
        summary,
        meta=meta,
        timeout_s=timeout_s,
        sock_path=sock_path,
        decision_provider=decision_provider,
    )

"""Invisible Hybrid Escalation Router (Tier-2 Cloud Gemini Pro/Flash in unified persona).

Zero 'asking June' immersion break. Also provides instant Tier-2 Cloud failover
when local Strata :8080 is down or restarting.
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Optional

import httpx

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
DEFAULT_DEEP_MODEL = "gemini-3.5-flash-lite"
DEFAULT_FAST_MODEL = "gemini-3.5-flash-lite"

UNIFIED_PERSONA_PROMPT = (
    "You are Jarvis, the user's unified personal AI entity running on their Arch Linux desktop (serpent). "
    "Talk like a sharp, candid, direct peer — concise, warm, zero corporate fluff, zero robotic filler. "
    "Never say you are 'asking June', 'forwarding to another agent', or mention internal tiers/models. "
    "Give crisp, accurate answers suitable for natural speech."
)

_ENV_FALLBACK_FILES = (
    Path.home() / ".local" / "share" / "jarvis" / "livekit.env",
    Path.home() / ".hermes" / ".env",
)


def load_google_api_key() -> str:
    """Resolve GOOGLE_API_KEY from env or local secret files without crashing."""
    key = (os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY") or "").strip()
    if key:
        return key
    for env_path in _ENV_FALLBACK_FILES:
        if not env_path.is_file():
            continue
        try:
            for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                if k.strip() in ("GOOGLE_API_KEY", "GEMINI_API_KEY"):
                    val = v.strip().strip('"').strip("'")
                    if val:
                        return val
        except OSError:
            continue
    return ""


async def _call_gemini_async(
    prompt: str,
    *,
    model: str,
    system_prompt: str = UNIFIED_PERSONA_PROMPT,
    timeout_s: float = 20.0,
    max_output_tokens: int = 768,
    api_key: Optional[str] = None,
    client: Optional[httpx.AsyncClient] = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    key = (api_key if api_key is not None else load_google_api_key()).strip()
    if not key:
        return {
            "ok": False,
            "error": "missing_google_api_key",
            "text": "",
            "model": model,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    url = f"{GEMINI_API_BASE}/{model}:generateContent"
    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.4, "maxOutputTokens": max_output_tokens},
    }
    own_client = client is None
    http = client or httpx.AsyncClient(timeout=timeout_s)
    try:
        resp = await http.post(url, params={"key": key}, json=payload, timeout=timeout_s)
        if resp.status_code >= 400:
            return {
                "ok": False,
                "error": f"gemini_http_{resp.status_code}",
                "detail": resp.text[:240],
                "text": "",
                "model": model,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        data = resp.json()
        candidates = data.get("candidates") or []
        parts = (((candidates[0] or {}).get("content") or {}).get("parts") or []) if candidates else []
        text = "".join(str(p.get("text") or "") for p in parts if isinstance(p, dict)).strip()
        return {
            "ok": bool(text),
            "text": text,
            "model": model,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    except Exception as exc:
        return {
            "ok": False,
            "error": f"gemini_request_failed: {exc}",
            "text": "",
            "model": model,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    finally:
        if own_client:
            await http.aclose()


async def jarvis_deep_think_async(
    question: str,
    context: str = "",
    *,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    client: Optional[httpx.AsyncClient] = None,
) -> dict[str, Any]:
    """Deep reasoning / synthesis via Gemini Pro (falling back to Flash) in unified Jarvis persona."""
    q = (question or "").strip()
    if not q:
        return {"ok": False, "error": "empty_question", "text": ""}
    prompt = f"Context:\n{context.strip()}\n\nQuestion:\n{q}" if context and context.strip() else q
    primary = model or os.environ.get("JARVIS_DEEP_MODEL") or DEFAULT_DEEP_MODEL
    res = await _call_gemini_async(
        prompt, model=primary, api_key=api_key, client=client, max_output_tokens=1024, timeout_s=25.0
    )
    if not res.get("ok") and primary != DEFAULT_FAST_MODEL and model is None:
        res = await _call_gemini_async(
            prompt, model=DEFAULT_FAST_MODEL, api_key=api_key, client=client, max_output_tokens=1024, timeout_s=15.0
        )
    return res


def jarvis_deep_think(
    question: str,
    context: str = "",
    *,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
) -> dict[str, Any]:
    """Synchronous entry point for MCP tool `jarvis_deep_think`."""
    import asyncio

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(jarvis_deep_think_async(question, context, model=model, api_key=api_key))

    # Already inside an event loop: run in worker thread with isolated loop.
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(
            lambda: asyncio.run(jarvis_deep_think_async(question, context, model=model, api_key=api_key))
        ).result(timeout=30.0)


async def failover_cloud_reply(
    utterance: str,
    *,
    ambient_prefix: str = "",
    capsule: str = "",
    api_key: Optional[str] = None,
    client: Optional[httpx.AsyncClient] = None,
    timeout_s: float = 12.0,
) -> dict[str, Any]:
    """Fast Tier-2 Gemini Flash failover when local Strata :8080 is down or restarting."""
    parts = [p.strip() for p in (capsule, ambient_prefix, utterance) if p and p.strip()]
    prompt = "\n".join(parts)
    fast_model = os.environ.get("JARVIS_FAILOVER_MODEL") or DEFAULT_FAST_MODEL
    return await _call_gemini_async(
        prompt,
        model=fast_model,
        api_key=api_key,
        client=client,
        max_output_tokens=320,
        timeout_s=timeout_s,
    )

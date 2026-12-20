"""Verification suite for Priority 0 Polish & Hardening (UX_HANDOFF Section 1.5)."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jarvis_audio.earcons import PersistentAudioPlayer, build_earcons
from jarvis_audio.vocab_bias import clean_transcript
from jarvis_brain.local_voice_session import (
    build_smart_card_payload,
    extract_spoken_lead_in,
    is_structured_reply,
)
from jarvis_brain.reflex_router import ReflexRouter
from jarvis_skydive.ambient_context import (
    filter_fresh_primary_selection,
    reset_selection_cache,
)


def test_stale_primary_selection() -> None:
    print("[1/5] Testing stale primary-selection freshness gate...")
    reset_selection_cache()
    t0 = 1000.0
    # First seen -> fresh
    assert filter_fresh_primary_selection("Hello Helium", "check git status", now_mono=t0) == "Hello Helium"
    # 30s later -> still fresh
    assert filter_fresh_primary_selection("Hello Helium", "check git status", now_mono=t0 + 30.0) == "Hello Helium"
    # 120s later, unrelated utterance -> suppressed!
    assert filter_fresh_primary_selection("Hello Helium", "Tell it to write a handoff", now_mono=t0 + 120.0) == ""
    # 120s later, explicit reference -> allowed!
    assert filter_fresh_primary_selection("Hello Helium", "explain what I highlighted", now_mono=t0 + 120.0) == "Hello Helium"
    assert filter_fresh_primary_selection("Hello Helium", "copy the selected text", now_mono=t0 + 120.0) == "Hello Helium"
    assert filter_fresh_primary_selection("Hello Helium", "summarize this", now_mono=t0 + 120.0) == "Hello Helium"
    # New selection -> immediately fresh again
    assert filter_fresh_primary_selection("New error trace", "unrelated question", now_mono=t0 + 125.0) == "New error trace"
    reset_selection_cache()
    print("  stale primary-selection gate passed")


def test_tier0_type_hardening_and_vocab() -> None:
    print("[2/5] Testing Tier-0 type hardening & phonetic fixes...")
    router = ReflexRouter()
    # Observed dangling fragments / "tell <name> to" slips MUST NOT match Tier-0 type
    for bad in [
        "Type neon to",
        "Type neon to write a handoff",
        "Type june to check email",
        "Type hello and",
        "Type something for",
        "Type the",
        "Type a",
        "Type into the chat hello",
    ]:
        res = router.try_match_and_execute(bad, dry_run=True)
        assert not res.matched, f"Expected Tier-0 type to reject {bad!r}, got {res}"

    # Valid literal dictation still matches cleanly
    for good, expected_action in [
        ("Type hello world", "desktop:type"),
        ("Type git status and send", "desktop:type_send"),
        ("Dictate fix the auth bug press enter", "desktop:type_send"),
    ]:
        res = router.try_match_and_execute(good, dry_run=True)
        assert res.matched and res.action == expected_action, f"Expected {expected_action} for {good!r}, got {res}"

    # Phonetic fix: "write a handle" -> "write a handoff"
    assert clean_transcript("Tell it to write a handle.") == "Tell it to write a handoff."
    assert clean_transcript("Please draft the handle for me") == "Please draft the handoff for me"
    print("  Tier-0 type hardening & vocab fixes passed")


def test_structured_reply_card_offload() -> None:
    print("[3/5] Testing structured reply lead-in & SmartCard offload...")
    bullets = (
        "When you say write a handoff, do you mean:\n"
        "- Update UX_HANDOFF.md?\n"
        "- Create a new handoff doc?\n"
        "- Summarize the session?"
    )
    assert is_structured_reply(bullets) is True
    lead = extract_spoken_lead_in(bullets)
    assert "UX_HANDOFF" not in lead and "When you say write a handoff" in lead
    card = build_smart_card_payload(bullets, force=True)
    assert card is not None and card["body"] == bullets and card["auto_hide_ms"] == 14000

    code_only = "```bash\nsystemctl --user restart jarvis-edge.service\n```"
    assert is_structured_reply(code_only) is True
    assert extract_spoken_lead_in(code_only) == "I put the details on your screen."

    plain_short = "Done, switched to workspace two."
    assert is_structured_reply(plain_short) is False
    print("  structured reply offload passed")


async def test_player_wait_idle() -> None:
    print("[4/5] Testing PersistentAudioPlayer.wait_idle...")
    player = PersistentAudioPlayer(sample_rate=24000, use_sounddevice=False)
    try:
        earcons = build_earcons(24000)
        player.enqueue(earcons["tick"])
        ok = await asyncio.wait_for(player.wait_idle(), timeout=2.0)
        assert ok is True
        assert player.is_playing is False
    finally:
        player.close()
    print("  PersistentAudioPlayer.wait_idle passed")


def test_hermes_config_cleanup() -> None:
    print("[5/5] Testing Hermes jarvis config cleanup...")
    cfg_path = ROOT / "config" / "hermes-profile-jarvis" / "config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert "context_length" not in (cfg.get("model") or {}), "model.context_length pin should be removed"
    assert "session_reset" not in cfg, "obsolete session_reset block should be removed"
    api_plat = ((cfg.get("display") or {}).get("platforms") or {}).get("api_server") or {}
    assert api_plat.get("streaming") is False, "api_server chat GatewayStreamConsumer should be disabled"
    print("  Hermes jarvis config cleanup passed")


def main() -> None:
    test_stale_primary_selection()
    test_tier0_type_hardening_and_vocab()
    test_structured_reply_card_offload()
    asyncio.run(test_player_wait_idle())
    test_hermes_config_cleanup()
    print("\nALL PRIORITY 0 HARDENING TESTS PASSED!")


if __name__ == "__main__":
    main()

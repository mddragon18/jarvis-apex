"""Tier-0 Deterministic Reflex Router (<15ms local OS execution, <90ms audio ack)."""
from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import socket
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import httpx

from jarvis_audio.vocab_bias import clean_transcript

_WORD_TO_NUM = {
    "one": 1, "won": 1, "two": 2, "to": 2, "too": 2, "three": 3, "tree": 3,
    "four": 4, "for": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "ate": 8, "nine": 9,
    "1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8, "9": 9,
}

_PUNCT_RE = re.compile(r"[^\w\s]")
_WS_RE = re.compile(r"\s+")
_COMPOUND_MARKERS = (" and ", " then ", " click ", " open ", " type ", " search ", " scroll ", " find ")
_WAKE_PREFIX_PRESERVE_RE = re.compile(
    r"^(?:(?:hey|ok(?:ay)?|h|a|ay|hi)\s+)?(?:jarvis|june)\b[\s,.:;-]+|^(?:vis|this)[\s,.:;-]+",
    re.IGNORECASE,
)
_TERM_CLASS_SET = frozenset({"ghostty", "kitty", "alacritty", "foot", "wezterm", "konsole", "xterm", "urxvt"})


def _is_active_window_terminal() -> bool:
    if not shutil.which("hyprctl"):
        return False
    try:
        out = subprocess.check_output(["hyprctl", "activewindow", "-j"], timeout=0.25, text=True)
        win = json.loads(out)
        cls = str(win.get("class") or "").lower()
        return cls in _TERM_CLASS_SET or "ghostty" in cls or "terminal" in cls
    except Exception:
        return False
_DICTATE_RE = re.compile(r"^(?:type|dictate)\s+(.+)$", re.IGNORECASE)
_DICTATE_INTO_GUARD_RE = re.compile(r"^(?:into|in)(?:\s|$)", re.IGNORECASE)
_DICTATE_TELL_GUARD_RE = re.compile(
    r"^(?:neon|june|jarvis|claude|gemini|codex|opencode|agy|him|her|them|it)\s+to(?:\s|$)",
    re.IGNORECASE,
)
_INCOMPLETE_DICTATE_ENDINGS = frozenset(
    {"to", "for", "the", "and", "a", "an", "that", "of", "with"}
)
_DICTATE_SEND_SUFFIX_RE = re.compile(
    r"[\s,.]+(?:and\s+)?(?:press\s+enter|hit\s+enter|and\s+send|send\s+it)[\s.!?]*$",
    re.IGNORECASE,
)
_DANGEROUS_TYPE_PATTERNS = (
    re.compile(r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f\b", re.IGNORECASE),
    re.compile(r"\bmkfs\b", re.IGNORECASE),
    re.compile(r"\bdd\s+if=", re.IGNORECASE),
    re.compile(r"\bcurl\b.*\|\s*(?:ba)?sh\b", re.IGNORECASE),
    re.compile(r"\bwget\b.*\|\s*(?:ba)?sh\b", re.IGNORECASE),
    re.compile(r":\(\)\s*\{"),
)


def _is_compound_command(norm: str) -> bool:
    padded = f" {norm} "
    return any(marker in padded for marker in _COMPOUND_MARKERS)


@dataclass
class ReflexResult:
    matched: bool
    action: str = ""
    ack_key: str = "done"
    elapsed_ms: float = 0.0
    blocked_reason: str = ""
    note: str = ""


def normalize_utterance(text: str) -> str:
    cleaned = clean_transcript(text or "")
    s = _PUNCT_RE.sub(" ", cleaned.lower())
    s = _WS_RE.sub(" ", s).strip()
    # Strip optional wake prefix (including STT-garbled short prefixes like "h jarvis ", "a jarvis ")
    s = re.sub(r"^(?:(?:hey|ok|okay|h|a|ay|hi)\s+)?(?:jarvis|june)\b\s*", "", s)
    for prefix in ("vis ", "this "):
        if s.startswith(prefix):
            s = s[len(prefix) :].strip()
    return s


def _active_workspace_id_fast() -> Optional[int]:
    """Fast (<15ms) active Hyprland workspace lookup with graceful fallback."""
    sig = os.environ.get("HYPRLAND_INSTANCE_SIGNATURE")
    xdg = os.environ.get("XDG_RUNTIME_DIR", "/run/user/1000")
    if sig:
        sock_path = Path(xdg) / "hypr" / sig / ".socket.sock"
        if sock_path.exists():
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                    s.settimeout(0.02)
                    s.connect(str(sock_path))
                    s.sendall(b"j/activeworkspace")
                    chunks: list[bytes] = []
                    while True:
                        data = s.recv(8192)
                        if not data:
                            break
                        chunks.append(data)
                parsed = json.loads(b"".join(chunks).decode("utf-8", errors="replace"))
                if isinstance(parsed, dict) and parsed.get("id") is not None:
                    return int(parsed["id"])
            except Exception:
                pass
    if shutil.which("hyprctl"):
        try:
            out = subprocess.check_output(["hyprctl", "activeworkspace", "-j"], timeout=0.15, text=True)
            parsed = json.loads(out)
            if isinstance(parsed, dict) and parsed.get("id") is not None:
                return int(parsed["id"])
        except Exception:
            pass
    return None


def _run_bg(cmd: list[str]) -> bool:
    try:
        subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except FileNotFoundError:
        return False


def _run_wtype(args: list[str]) -> bool:
    if not shutil.which("wtype"):
        return False
    try:
        subprocess.run(
            ["wtype", *args],
            timeout=1.5,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return True
    except Exception:
        return False


def _mpris_call(method: str) -> bool:
    """Invoke org.mpris.MediaPlayer2.Player.<method> on the first active D-Bus MPRIS player."""
    if not shutil.which("busctl"):
        return False
    try:
        out = subprocess.check_output(["busctl", "--user", "list", "--no-legend"], timeout=1.0, text=True)
        players = [
            line.split()[0]
            for line in out.splitlines()
            if line.startswith("org.mpris.MediaPlayer2.")
        ]
        if not players:
            return False
        for player in players:
            subprocess.Popen(
                [
                    "busctl",
                    "--user",
                    "call",
                    player,
                    "/org/mpris/MediaPlayer2",
                    "org.mpris.MediaPlayer2.Player",
                    method,
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        return True
    except Exception:
        return False


def _media_cmd(verb: str) -> bool:
    if shutil.which("playerctl"):
        return _run_bg(["playerctl", verb])
    mpris_map = {
        "pause": "Pause",
        "play": "Play",
        "play-pause": "PlayPause",
        "next": "Next",
        "previous": "Previous",
    }
    method = mpris_map.get(verb)
    return _mpris_call(method) if method else False


class ReflexRouter:
    """Matches high-precision OS commands in <15ms before touching Hermes/Strata."""

    def __init__(
        self,
        hermes_base: str = "http://127.0.0.1:8642",
        api_key: str = "",
        *,
        routines_path: Optional[Path] = None,
    ) -> None:
        self.hermes_base = hermes_base.rstrip("/")
        self.api_key = api_key
        self.routines_path = routines_path
        from jarvis_brain.routines import FlowRecorder

        self.flow_recorder = FlowRecorder()

    def try_match_and_execute(
        self,
        transcript: str,
        *,
        biometric_sim: float = 1.0,
        stt_conf: float = 1.0,
        dry_run: bool = False,
    ) -> ReflexResult:
        t0 = time.perf_counter()
        norm = normalize_utterance(transcript)
        if not norm:
            return ReflexResult(matched=False)

        # Tier-0 instant dictation & Enter/Backspace reflexes BEFORE compound guard
        cleaned = clean_transcript(transcript or "")
        cleaned_no_wake = _WAKE_PREFIX_PRESERVE_RE.sub("", cleaned, count=1).strip()
        m_dict = _DICTATE_RE.match(cleaned_no_wake)
        if m_dict:
            body = m_dict.group(1).strip()
            if (
                not body
                or _DICTATE_INTO_GUARD_RE.match(body)
                or _DICTATE_TELL_GUARD_RE.match(body)
                or any(pat.search(body) for pat in _DANGEROUS_TYPE_PATTERNS)
            ):
                return ReflexResult(matched=False)
            body_no_send = _DICTATE_SEND_SUFFIX_RE.sub("", body).strip()
            press_enter = len(body_no_send) < len(body) and bool(body_no_send)
            if press_enter:
                body = body_no_send
            if (
                body.endswith(".")
                and not body.endswith("..")
                and ". " not in body[:-1]
                and len(body.split()) <= 6
            ):
                body = body[:-1].strip()
            if not body:
                return ReflexResult(matched=False)
            last_tok = _PUNCT_RE.sub("", body.split()[-1].lower())
            if last_tok in _INCOMPLETE_DICTATE_ENDINGS:
                return ReflexResult(matched=False)
            if not dry_run:
                from jarvis_skydive.desktop_actions import type_text_safe

                type_text_safe(body)
                if press_enter:
                    _run_wtype(["-k", "Return"])
                try:
                    from jarvis_skydive.undo_ledger import record_undo

                    record_undo("desktop_type", f"Typed: {body[:36]}", {"window_address": ""})
                except Exception:
                    pass
            return ReflexResult(
                True,
                "desktop:type_send" if press_enter else "desktop:type",
                "tick",
                (time.perf_counter() - t0) * 1000.0,
            )

        if norm in ("press enter", "hit enter", "enter", "send it", "submit"):
            if not dry_run:
                _run_wtype(["-k", "Return"])
            return ReflexResult(True, "desktop:enter", "tick", (time.perf_counter() - t0) * 1000.0)

        if norm in ("backspace", "delete that"):
            if not dry_run:
                _run_wtype(["-k", "BackSpace"])
            return ReflexResult(True, "desktop:key", "tick", (time.perf_counter() - t0) * 1000.0)

        if norm == "clear line":
            if not dry_run:
                if _is_active_window_terminal():
                    _run_wtype(["-M", "ctrl", "-k", "e", "-m", "ctrl"])
                    _run_wtype(["-M", "ctrl", "-k", "u", "-m", "ctrl"])
                else:
                    _run_wtype(["-M", "ctrl", "-k", "a", "-m", "ctrl"])
                    _run_wtype(["-k", "BackSpace"])
            return ReflexResult(True, "desktop:key", "tick", (time.perf_counter() - t0) * 1000.0)

        # Tier-0 instant single-app launch ("open vs code", "launch opencode desktop gui") — ONLY when resolved to a real app
        m_open_app = re.match(r"^(?:open|launch)\s+(?:my\s+|the\s+)?([a-z0-9][a-z0-9\s._-]{1,32})$", norm)
        if m_open_app and not any(
            k in f" {norm} "
            for k in (
                " and ", " then ", " in ", " on ", " to ", " tab", " file", " folder",
                " url", " site", " link", " new ", " youtube", " http", " com", " org", " net", " io",
            )
        ):
            app_q = m_open_app.group(1).strip()
            if app_q and len(app_q.split()) <= 4:
                try:
                    from jarvis_skydive.desktop_actions import launch_app, resolve_app_launch

                    resolved = resolve_app_launch(app_q)
                except Exception:
                    resolved = None
                if resolved and resolved.get("resolved_cmd"):
                    if not dry_run:
                        launch_app(app_q)
                    return ReflexResult(
                        True,
                        f"app:launch:{app_q}",
                        "done",
                        (time.perf_counter() - t0) * 1000.0,
                        note=f"[Tier-0 launched app: {resolved.get('resolved_cmd')}]",
                    )

        # Compound Command Guardrail: never intercept multi-step utterances
        # (e.g. "switch to workspace 1 and play the video") — always route to Hermes /p/jarvis.
        if _is_compound_command(norm):
            return ReflexResult(matched=False)

        # Control commands (always allowed)
        if norm in ("stop", "cancel", "halt", "shut up", "quiet"):
            return ReflexResult(True, "control:stop", "stopped", (time.perf_counter() - t0) * 1000.0)
        if norm in ("clear overlay", "clear screen", "hide overlay"):
            if not dry_run:
                from jarvis_skydive.human_override import send_hud

                send_hud({"type": "clear"})
            return ReflexResult(True, "hud:clear", "cleared", (time.perf_counter() - t0) * 1000.0)
        if norm in ("yield", "pause cursor"):
            return ReflexResult(True, "cua:yield", "done", (time.perf_counter() - t0) * 1000.0)
        if norm in ("undo", "undo that", "revert that"):
            note = ""
            if not dry_run:
                from jarvis_skydive.undo_ledger import undo_last

                undo_res = undo_last()
                if undo_res.get("ok"):
                    note = f"[Tier-0 undo executed: {undo_res.get('description') or undo_res.get('undone_kind')}]"
            return ReflexResult(True, "system:undo", "undo", (time.perf_counter() - t0) * 1000.0, note=note)
        if norm in ("silent mode", "quiet mode", "visual mode"):
            return ReflexResult(True, "mode:quiet_on", "tick", (time.perf_counter() - t0) * 1000.0)
        if norm in ("voice mode", "speak mode", "unmute jarvis"):
            return ReflexResult(True, "mode:quiet_off", "wake", (time.perf_counter() - t0) * 1000.0)

        # Media & volume commands
        if norm in ("pause", "pause music", "pause media", "pause video", "pause the video"):
            if not dry_run:
                _media_cmd("pause")
            return ReflexResult(True, "media:pause", "paused", (time.perf_counter() - t0) * 1000.0)
        if norm in ("resume", "play", "resume music", "play music", "play video", "play the video", "resume video", "resume the video"):
            if not dry_run:
                _media_cmd("play")
            return ReflexResult(True, "media:play", "resumed", (time.perf_counter() - t0) * 1000.0)
        if norm in ("next track", "next song", "skip track"):
            if not dry_run:
                _media_cmd("next")
            return ReflexResult(True, "media:next", "tick", (time.perf_counter() - t0) * 1000.0)
        if norm in ("previous track", "previous song", "last track"):
            if not dry_run:
                _media_cmd("previous")
            return ReflexResult(True, "media:previous", "tick", (time.perf_counter() - t0) * 1000.0)
        if norm in ("volume up", "louder", "turn it up"):
            if not dry_run:
                _run_bg(["wpctl", "set-volume", "-l", "1.0", "@DEFAULT_AUDIO_SINK@", "5%+"])
            return ReflexResult(True, "audio:vol_up", "tick", (time.perf_counter() - t0) * 1000.0)
        if norm in ("volume down", "quieter", "turn it down"):
            if not dry_run:
                _run_bg(["wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@", "5%-"])
            return ReflexResult(True, "audio:vol_down", "tick", (time.perf_counter() - t0) * 1000.0)
        if norm in ("mute", "mute audio"):
            if not dry_run:
                _run_bg(["wpctl", "set-mute", "@DEFAULT_AUDIO_SINK@", "1"])
            return ReflexResult(True, "audio:mute", "muted", (time.perf_counter() - t0) * 1000.0)
        if norm in ("unmute", "unmute audio"):
            if not dry_run:
                _run_bg(["wpctl", "set-mute", "@DEFAULT_AUDIO_SINK@", "0"])
            return ReflexResult(True, "audio:unmute", "unmuted", (time.perf_counter() - t0) * 1000.0)

        # Hyprland workspace & window commands (Hyprland Lua hl.dsp.* syntax)
        # Tolerate common STT slips on short workspace commands (e.g. "go back to workspace 3", "what to workspace two")
        # Guard against window-move requests like "move antigravity to workspace 2"
        is_window_move_req = bool(re.match(r"^(?:move|send|put|drag|bring)\s+(?!to\b)\S+", norm))
        m = (
            re.search(r"\b(?:workspace|vorkspace|work space)\s+(\w+)\b", norm)
            if (len(norm.split()) <= 5 and not is_window_move_req)
            else None
        )
        if m and m.group(1) in _WORD_TO_NUM:
            ws = _WORD_TO_NUM[m.group(1)]
            if not dry_run:
                prev_ws = _active_workspace_id_fast()
                _run_bg(["hyprctl", "dispatch", f'hl.dsp.focus({{ workspace = "{ws}" }})'])
                if prev_ws is not None and prev_ws != ws:
                    try:
                        from jarvis_skydive.undo_ledger import record_undo

                        record_undo(
                            "workspace_switch",
                            f"Workspace {prev_ws} -> {ws}",
                            {"prev_workspace": prev_ws},
                        )
                    except Exception:
                        pass
            return ReflexResult(
                True,
                f"hypr:workspace:{ws}",
                "tick",
                (time.perf_counter() - t0) * 1000.0,
                note=f"[Tier-0 reflex executed: switched to workspace {ws}]",
            )

        if norm in ("fullscreen", "toggle fullscreen", "full screen"):
            if not dry_run:
                _run_bg(["hyprctl", "dispatch", 'hl.dsp.window.fullscreen({ mode = "fullscreen" })'])
            return ReflexResult(True, "hypr:fullscreen", "tick", (time.perf_counter() - t0) * 1000.0)

        if norm in ("peek jarvis", "show jarvis", "toggle jarvis", "peek shadow", "toggle shadow"):
            if not dry_run:
                _run_bg(["hyprctl", "dispatch", 'hl.dsp.workspace.toggle_special("jarvis")'])
            return ReflexResult(True, "hypr:peek_jarvis", "tick", (time.perf_counter() - t0) * 1000.0)

        if norm in (
            "send to shadow",
            "send it back to shadow",
            "it back to shadow",
            "back to shadow",
            "move to shadow",
            "hide in shadow",
            "put it back in shadow",
        ):
            if not dry_run:
                from jarvis_skydive.shadow_workspace import _active_window_address, banish_window

                addr = _active_window_address()
                if addr:
                    banish_window(addr)
            return ReflexResult(True, "hypr:banish_shadow", "tick", (time.perf_counter() - t0) * 1000.0)

        if norm in ("close window", "close this window"):
            if biometric_sim < 0.80 or stt_conf < 0.88:
                return ReflexResult(
                    True,
                    "hypr:close_window",
                    "retry",
                    (time.perf_counter() - t0) * 1000.0,
                    blocked_reason=f"close_window requires sim>=0.80 & conf>=0.88 (got sim={biometric_sim:.2f}, conf={stt_conf:.2f})",
                )
            if not dry_run:
                _run_bg(["hyprctl", "dispatch", "hl.dsp.window.close()"])
            return ReflexResult(True, "hypr:close_window", "done", (time.perf_counter() - t0) * 1000.0)

        # Tier-0 instant single-app close ("close vs code", "close brave") — ONLY when a real window matches
        m_close_app = re.match(r"^close\s+(?:the\s+)?([a-z0-9][a-z0-9\s._-]{1,28}?)(?:\s+window|\s+app)?$", norm)
        if m_close_app and not _is_compound_command(norm):
            target = m_close_app.group(1).strip()
            if not any(w in target.split() for w in ("tab", "tabs", "it", "that", "this", "all", "everything", "panel", "card")):
                try:
                    from jarvis_skydive.desktop_actions import find_matching_window

                    win = find_matching_window(target)
                except Exception:
                    win = None
                if win and win.get("address"):
                    addr = str(win["address"])
                    if not dry_run:
                        subprocess.run(
                            ["hyprctl", "dispatch", f'hl.dsp.focus({{ window = "address:{addr}" }})'],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            timeout=1.0,
                        )
                        time.sleep(0.04)
                        subprocess.run(
                            ["hyprctl", "dispatch", "hl.dsp.window.close()"],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            timeout=1.0,
                        )
                    return ReflexResult(
                        True,
                        f"app:close:{target}",
                        "done",
                        (time.perf_counter() - t0) * 1000.0,
                        note=f"[Tier-0 closed window: {win.get('class') or target}]",
                    )

        # Tier-0 Personal Voice Routines & Demonstrational Semantic Flow Recorder
        m_save_rt = re.match(r"^save\s+(?:this\s+)?(?:setup|layout|mode)\s+as\s+(.+)$", norm)
        if m_save_rt:
            rname = m_save_rt.group(1).strip()
            from jarvis_brain.routines import save_state_routine

            if not dry_run:
                save_state_routine(rname, path=self.routines_path)
            return ReflexResult(
                True,
                f"routine:save:{rname}",
                "done",
                (time.perf_counter() - t0) * 1000.0,
                note=f"[Tier-0 routine saved: {rname}]",
            )

        m_rec_start = re.match(r"^(?:watch how i do this|record routine\s+(.+)|start recording\s+(.+))$", norm)
        if m_rec_start:
            rname = (m_rec_start.group(1) or m_rec_start.group(2) or "custom flow").strip()
            if not dry_run:
                self.flow_recorder.start(rname)
            return ReflexResult(
                True,
                f"routine:record_start:{rname}",
                "wake",
                (time.perf_counter() - t0) * 1000.0,
                note=f"[Flow recorder started: {rname}]",
            )

        if norm in ("stop recording", "finish recording", "save flow", "done recording"):
            if not dry_run and self.flow_recorder.active:
                self.flow_recorder.stop_and_save(path=self.routines_path)
            return ReflexResult(True, "routine:record_stop", "done", (time.perf_counter() - t0) * 1000.0)

        from jarvis_brain.routines import load_routines, normalize_routine_name, replay_routine

        routines = load_routines(self.routines_path)
        m_run_rt = re.match(r"^(?:switch to|run routine|activate|enable)\s+(.+)$", norm)
        cand = normalize_routine_name(m_run_rt.group(1)) if m_run_rt else normalize_routine_name(norm)
        if cand and cand in routines:
            if not dry_run:
                replay_routine(cand, path=self.routines_path)
            return ReflexResult(
                True,
                f"routine:run:{cand}",
                "done",
                (time.perf_counter() - t0) * 1000.0,
                note=f"[Tier-0 routine replayed: {cand}]",
            )

        return ReflexResult(matched=False)

    async def log_reflex_to_hermes(self, session_id: str, note: str) -> None:
        if not self.api_key or not note:
            return
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                await client.post(
                    f"{self.hermes_base}/api/sessions/{session_id}/messages",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json={"role": "system", "content": note},
                )
        except Exception:
            pass

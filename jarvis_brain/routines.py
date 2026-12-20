"""Personal Voice Routines & Demonstrational Semantic Flow Recorder.

- State routines (`~/.local/share/jarvis/routines.yaml`): snapshots workspaces/apps,
  volume/mute, and media state; replays deterministically at Tier-0 (<300 ms).
- Demonstrational Flow Recorder (`FlowRecorder`): records semantic actions anchored by
  CDP selector / AT-SPI2 role+name / URL / key (never brittle raw pixels).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import yaml

ROUTINES_FILE = Path.home() / ".local" / "share" / "jarvis" / "routines.yaml"

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def normalize_routine_name(name: str) -> str:
    s = _SLUG_RE.sub(" ", (name or "").lower()).strip()
    return s


def load_routines(path: Optional[Path] = None) -> dict[str, dict[str, Any]]:
    target = Path(path) if path is not None else ROUTINES_FILE
    if not target.is_file():
        return {}
    try:
        data = yaml.safe_load(target.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("routines"), dict):
            return {normalize_routine_name(k): v for k, v in data["routines"].items() if isinstance(v, dict)}
        if isinstance(data, dict):
            return {
                normalize_routine_name(k): v
                for k, v in data.items()
                if isinstance(v, dict) and k != "version"
            }
    except Exception:
        pass
    return {}


def save_routines(routines: dict[str, dict[str, Any]], path: Optional[Path] = None) -> None:
    target = Path(path) if path is not None else ROUTINES_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {"version": 1, "routines": routines}
    fd, tmp_name = tempfile.mkstemp(prefix=".rout_", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            yaml.safe_dump(payload, f, sort_keys=True, allow_unicode=True)
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def capture_desktop_state() -> dict[str, Any]:
    """Snapshot active workspace, open app classes, volume/mute, and media status."""
    state: dict[str, Any] = {
        "workspace": None,
        "apps": [],
        "volume": None,
        "muted": None,
        "media_playing": None,
    }
    if shutil.which("hyprctl"):
        try:
            ws = json.loads(subprocess.check_output(["hyprctl", "activeworkspace", "-j"], timeout=0.4, text=True))
            if isinstance(ws, dict) and ws.get("id") is not None:
                state["workspace"] = int(ws["id"])
        except Exception:
            pass
        try:
            clients = json.loads(subprocess.check_output(["hyprctl", "clients", "-j"], timeout=0.5, text=True))
            if isinstance(clients, list):
                apps = []
                for c in clients[:16]:
                    if not isinstance(c, dict):
                        continue
                    cls = str(c.get("class") or "").strip()
                    ws_id = (c.get("workspace") or {}).get("id")
                    if cls:
                        apps.append({"class": cls, "workspace": ws_id})
                state["apps"] = apps
        except Exception:
            pass
    if shutil.which("wpctl"):
        try:
            out = subprocess.check_output(["wpctl", "get-volume", "@DEFAULT_AUDIO_SINK@"], timeout=0.3, text=True)
            m = re.search(r"([0-9]+(?:\.[0-9]+)?)", out)
            if m:
                state["volume"] = round(float(m.group(1)), 2)
            state["muted"] = "[MUTED]" in out
        except Exception:
            pass
    if shutil.which("playerctl"):
        try:
            st = subprocess.check_output(["playerctl", "status"], timeout=0.3, text=True, stderr=subprocess.DEVNULL).strip()
            state["media_playing"] = st.lower() == "playing"
        except Exception:
            pass
    return state


def save_state_routine(
    name: str,
    state: Optional[dict[str, Any]] = None,
    *,
    path: Optional[Path] = None,
) -> dict[str, Any]:
    key = normalize_routine_name(name)
    if not key:
        return {"ok": False, "error": "empty_routine_name"}
    snap = state if state is not None else capture_desktop_state()
    routines = load_routines(path)
    entry = {
        "name": key,
        "kind": "state",
        "saved_ts": round(time.time(), 3),
        "state": snap,
    }
    routines[key] = entry
    save_routines(routines, path)
    return {"ok": True, "routine": entry}


def _default_cmd_runner(cmd: list[str]) -> bool:
    try:
        subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except OSError:
        return False


def replay_routine(
    name: str,
    *,
    path: Optional[Path] = None,
    dry_run: bool = False,
    cmd_runner: Optional[Callable[[list[str]], bool]] = None,
    semantic_executor: Optional[Callable[[dict[str, Any]], bool]] = None,
) -> dict[str, Any]:
    """Replay a saved state routine or semantic flow deterministically at Tier-0."""
    t0 = time.perf_counter()
    key = normalize_routine_name(name)
    routines = load_routines(path)
    entry = routines.get(key)
    if entry is None:
        return {
            "ok": False,
            "error": f"routine_not_found:{key}",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    runner = cmd_runner or _default_cmd_runner
    executed: list[str] = []

    if entry.get("kind") == "flow":
        steps = entry.get("steps") or []
        for step in steps:
            if not isinstance(step, dict):
                continue
            desc = f"{step.get('action')}:{step.get('anchor_type')}:{step.get('anchor')}"
            if not dry_run:
                if semantic_executor is not None:
                    semantic_executor(step)
            executed.append(desc)
        return {
            "ok": True,
            "name": key,
            "kind": "flow",
            "steps_executed": executed,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    st = entry.get("state") or {}
    ws = st.get("workspace")
    if ws is not None:
        cmd = ["hyprctl", "dispatch", f'hl.dsp.focus({{ workspace = "{ws}" }})']
        if not dry_run:
            runner(cmd)
        executed.append(f"workspace:{ws}")

    vol = st.get("volume")
    if vol is not None:
        pct = max(0, min(int(round(float(vol) * 100)), 100))
        cmd = ["wpctl", "set-volume", "-l", "1.0", "@DEFAULT_AUDIO_SINK@", f"{pct}%"]
        if not dry_run:
            runner(cmd)
        executed.append(f"volume:{pct}%")

    muted = st.get("muted")
    if muted is not None:
        cmd = ["wpctl", "set-mute", "@DEFAULT_AUDIO_SINK@", "1" if muted else "0"]
        if not dry_run:
            runner(cmd)
        executed.append(f"mute:{'on' if muted else 'off'}")

    media_playing = st.get("media_playing")
    if media_playing is not None:
        verb = "play" if media_playing else "pause"
        if not dry_run:
            runner(["playerctl", verb])
        executed.append(f"media:{verb}")

    return {
        "ok": True,
        "name": key,
        "kind": "state",
        "actions": executed,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


@dataclass
class SemanticStep:
    action: str  # "click" | "type" | "key" | "navigate"
    anchor_type: str  # "cdp_selector" | "atspi_role_name" | "url" | "key"
    anchor: str
    value: str = ""
    app: str = ""

    def to_dict(self) -> dict[str, str]:
        return {
            "action": self.action,
            "anchor_type": self.anchor_type,
            "anchor": self.anchor,
            "value": self.value,
            "app": self.app,
        }


@dataclass
class FlowRecorder:
    """Records semantic actions anchored by CDP selector / AT-SPI2 / URL (never raw x/y pixels)."""

    active: bool = False
    name: str = ""
    steps: list[SemanticStep] = field(default_factory=list)

    def start(self, name: str) -> dict[str, Any]:
        key = normalize_routine_name(name) or "custom flow"
        self.active = True
        self.name = key
        self.steps = []
        return {"ok": True, "recording": True, "name": key}

    def record_step(
        self,
        action: str,
        *,
        anchor_type: str,
        anchor: str,
        value: str = "",
        app: str = "",
    ) -> dict[str, Any]:
        if not self.active:
            return {"ok": False, "error": "recorder_not_active"}
        allowed_anchors = {"cdp_selector", "atspi_role_name", "url", "key"}
        atype = (anchor_type or "").strip().lower()
        if atype not in allowed_anchors:
            return {"ok": False, "error": f"disallowed_anchor_type:{atype}"}
        if not (anchor or "").strip():
            return {"ok": False, "error": "empty_anchor"}
        step = SemanticStep(
            action=(action or "click").strip().lower(),
            anchor_type=atype,
            anchor=anchor.strip(),
            value=value,
            app=app.strip(),
        )
        self.steps.append(step)
        return {"ok": True, "step_count": len(self.steps), "step": step.to_dict()}

    def stop_and_save(self, *, path: Optional[Path] = None) -> dict[str, Any]:
        if not self.active:
            return {"ok": False, "error": "recorder_not_active"}
        self.active = False
        routines = load_routines(path)
        entry = {
            "name": self.name,
            "kind": "flow",
            "saved_ts": round(time.time(), 3),
            "steps": [s.to_dict() for s in self.steps],
        }
        routines[self.name] = entry
        save_routines(routines, path)
        return {"ok": True, "recording": False, "routine": entry}

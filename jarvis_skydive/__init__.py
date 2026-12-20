"""Jarvis Apex Skydive++ Perception, Shadow Workspace, Human Override & Desktop Actions."""
from __future__ import annotations

import os
from pathlib import Path


def ensure_wayland_hypr_env() -> None:
    """Populate HYPRLAND_INSTANCE_SIGNATURE and WAYLAND_DISPLAY if stripped by MCP stdio launcher."""
    runtime_dir = Path(os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}")
    if not os.environ.get("HYPRLAND_INSTANCE_SIGNATURE"):
        hypr_dir = runtime_dir / "hypr"
        if hypr_dir.is_dir():
            candidates = sorted(
                (p for p in hypr_dir.iterdir() if p.is_dir() and (p / ".socket.sock").exists()),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if candidates:
                os.environ["HYPRLAND_INSTANCE_SIGNATURE"] = candidates[0].name
    if not os.environ.get("WAYLAND_DISPLAY"):
        socks = sorted(
            (p for p in runtime_dir.glob("wayland-*") if not p.name.endswith(".lock") and p.is_socket()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if socks:
            os.environ["WAYLAND_DISPLAY"] = socks[0].name


ensure_wayland_hypr_env()

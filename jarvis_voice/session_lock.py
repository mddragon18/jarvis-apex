"""Single authoritative in-memory device session lock and output channel registry.

Replaces the standalone 54 MB `jarvis-arbiter` process and prevents multi-device
collisions (e.g. desktop mic hijacking an active Android phone turn or follow-up).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Optional


@dataclass
class RemoteDeviceChannel:
    """Active WebSocket output callbacks for a remote voice device (e.g. Android phone)."""

    device_id: str
    send_json: Callable[[dict[str, Any]], Awaitable[None]]
    send_pcm24: Callable[[bytes], Awaitable[None]]


class DeviceSessionLock:
    """Coordinates exclusive voice ownership across desktop (`serpent`) and remote WS clients."""

    def __init__(
        self,
        local_device_id: str = "serpent",
        on_change: Optional[Callable[[Optional[str], str, int], None]] = None,
    ) -> None:
        self.local_device_id = local_device_id
        self.owner: Optional[str] = None
        self.state: str = "idle"  # idle | listening | processing | speaking | followup
        self.followup_until: float = 0.0
        self.updated_at: float = 0.0
        self.turn_seq: int = 0
        self._channels: dict[str, RemoteDeviceChannel] = {}
        self._on_change = on_change

    def _notify(self) -> None:
        if self._on_change is None:
            return
        rem_ms = max(0, int((self.followup_until - time.monotonic()) * 1000)) if self.state == "followup" else 0
        try:
            self._on_change(self.owner, self.state, rem_ms)
        except Exception:
            pass

    def register_channel(self, channel: RemoteDeviceChannel) -> None:
        self._channels[channel.device_id] = channel

    def unregister_channel(self, device_id: str) -> None:
        self._channels.pop(device_id, None)
        if self.owner == device_id and self.state in ("listening", "followup"):
            self.release(device_id)

    def get_channel(self, device_id: str) -> Optional[RemoteDeviceChannel]:
        return self._channels.get(device_id)

    def is_remote(self, device_id: str) -> bool:
        return bool(device_id and device_id != self.local_device_id and device_id != "hud")

    def _expire_if_needed(self, now: Optional[float] = None) -> None:
        t = time.monotonic() if now is None else now
        if self.state == "followup" and self.followup_until > 0.0 and t >= self.followup_until:
            self.owner = None
            self.state = "idle"
            self.followup_until = 0.0
            self.updated_at = t
            self._notify()

    def can_acquire(self, device_id: str, *, force: bool = False, now: Optional[float] = None) -> bool:
        """Return True if `device_id` may take the voice floor right now."""
        self._expire_if_needed(now)
        if force:
            return True
        if self.owner is None or self.state == "idle":
            return True
        if self.owner == device_id:
            return True
        # Another device actively owns listening/processing/speaking/followup -> yield!
        return False

    def acquire(self, device_id: str, *, state: str = "listening", force: bool = False) -> bool:
        now = time.monotonic()
        if not self.can_acquire(device_id, force=force, now=now):
            return False
        self.owner = device_id
        self.state = state
        self.followup_until = 0.0
        self.updated_at = now
        self.turn_seq += 1
        self._notify()
        return True

    def set_state(self, device_id: str, state: str, *, followup_sec: float = 0.0) -> None:
        now = time.monotonic()
        if self.owner not in (None, device_id) and state != "idle":
            return
        if state == "idle":
            if self.owner == device_id or self.owner is None:
                self.owner = None
                self.state = "idle"
                self.followup_until = 0.0
                self.updated_at = now
                self._notify()
            return
        self.owner = device_id
        self.state = state
        self.followup_until = (now + followup_sec) if (state == "followup" and followup_sec > 0.0) else 0.0
        self.updated_at = now
        self._notify()

    def release(self, device_id: Optional[str] = None) -> None:
        if device_id is None or self.owner == device_id:
            self.owner = None
            self.state = "idle"
            self.followup_until = 0.0
            self.updated_at = time.monotonic()
            self._notify()

    def is_remote_busy(self, now: Optional[float] = None) -> bool:
        """True whenever a remote client owns any active phase (listening/processing/speaking/followup)."""
        self._expire_if_needed(now)
        return bool(self.owner and self.is_remote(self.owner) and self.state != "idle")

    def snapshot(self) -> dict[str, Any]:
        self._expire_if_needed()
        rem_ms = max(0, int((self.followup_until - time.monotonic()) * 1000)) if self.state == "followup" else 0
        return {
            "owner": self.owner,
            "state": self.state,
            "followup_remaining_ms": rem_ms,
            "connected_remote_devices": sorted(self._channels.keys()),
            "turn_seq": self.turn_seq,
        }

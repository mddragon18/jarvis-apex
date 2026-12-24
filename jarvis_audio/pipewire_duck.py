"""Async PipeWire external-stream auto-ducker and default-sink AEC hot-swap watcher."""
from __future__ import annotations

import asyncio
import json
import re
from typing import Awaitable, Callable

USBC_MIC_NODE = "alsa_input.usb-Generic_AB13X_USB_Audio_20210926172016-00.mono-fallback"
AEC_MIC_NODE = "jarvis_aec_source"
KEF_SINK_TOKEN = "KEF_LSX_II_LT"

_EXCLUDED_APP_TOKENS = (
    "jarvis",
    "python",
    "pw-cat",
    "phonon",
    "sounddevice",
    "portaudio",
    "ptts",
)

_VOLUME_RE = re.compile(r"Volume:\s*([0-9]+(?:\.[0-9]+)?)")

CmdRunner = Callable[[list[str]], Awaitable[tuple[int, str]]]


async def _default_cmd_runner(args: list[str]) -> tuple[int, str]:
    """Run a PipeWire CLI command without blocking the asyncio event loop."""
    try:
        proc = await asyncio.create_subprocess_exec(
            *args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        stdout_b, _ = await asyncio.wait_for(proc.communicate(), timeout=1.5)
        return int(proc.returncode or 0), stdout_b.decode("utf-8", errors="replace")
    except Exception:
        return 1, ""


def parse_wpctl_volume(output: str) -> float | None:
    """Parse scalar volume from `wpctl get-volume <id>` output."""
    m = _VOLUME_RE.search(output or "")
    if not m:
        return None
    try:
        return float(m.group(1))
    except ValueError:
        return None


def filter_duckable_nodes(pw_dump_raw: str) -> list[int]:
    """Return PipeWire node IDs of running external `Stream/Output/Audio` streams."""
    if not pw_dump_raw.strip():
        return []
    try:
        objects = json.loads(pw_dump_raw)
    except Exception:
        return []
    if not isinstance(objects, list):
        return []

    node_ids: list[int] = []
    for obj in objects:
        if not isinstance(obj, dict):
            continue
        if obj.get("type") != "PipeWire:Interface:Node":
            continue
        info = obj.get("info")
        if not isinstance(info, dict):
            continue
        if info.get("state") != "running":
            continue
        props = info.get("props")
        if not isinstance(props, dict):
            continue
        if props.get("media.class") != "Stream/Output/Audio":
            continue

        ident_blob = " ".join(
            str(props.get(k, "") or "")
            for k in ("application.name", "application.process.binary", "node.name")
        ).lower()
        if any(tok in ident_blob for tok in _EXCLUDED_APP_TOKENS):
            continue

        node_id = obj.get("id")
        if isinstance(node_id, int):
            node_ids.append(node_id)

    return node_ids


class PipeWireDucker:
    """Reference-counted, idempotent smooth ducker for external PipeWire audio streams."""

    def __init__(
        self,
        duck_factor: float = 0.25,
        *,
        floor_volume: float = 0.05,
        steps: int = 3,
        step_interval_ms: float = 30.0,
        cmd_runner: CmdRunner | None = None,
    ) -> None:
        self.duck_factor = max(0.0, float(duck_factor))
        self.floor_volume = max(0.0, float(floor_volume))
        self.steps = max(1, int(steps))
        self.step_interval_ms = max(0.0, float(step_interval_ms))
        self._run = cmd_runner or _default_cmd_runner

        self._lock = asyncio.Lock()
        self._ref_count: int = 0
        self._saved_volumes: dict[int, float] = {}
        self._ducked_volumes: dict[int, float] = {}

    @property
    def is_ducked(self) -> bool:
        return self._ref_count > 0

    @property
    def ref_count(self) -> int:
        return self._ref_count

    def _compute_target_volume(self, orig_vol: float) -> float:
        scaled = max(self.floor_volume, orig_vol * self.duck_factor)
        return round(min(orig_vol, scaled), 4)

    async def duck(self) -> dict[int, float]:
        """Smoothly duck all running external output streams. Nested calls are ref-counted."""
        async with self._lock:
            self._ref_count += 1
            if self._ref_count > 1:
                return dict(self._saved_volumes)

            rc, raw = await self._run(["pw-dump"])
            if rc != 0:
                return {}

            node_ids = filter_duckable_nodes(raw)
            if not node_ids:
                return {}

            targets: dict[int, float] = {}
            for nid in node_ids:
                v_rc, v_out = await self._run(["wpctl", "get-volume", str(nid)])
                if v_rc != 0:
                    continue
                orig = parse_wpctl_volume(v_out)
                if orig is None:
                    continue
                self._saved_volumes[nid] = orig
                targets[nid] = self._compute_target_volume(orig)

            if not targets:
                return {}

            self._ducked_volumes = dict(targets)
            step_sleep = (self.step_interval_ms / 1000.0) if self.steps > 1 else 0.0
            for step_idx in range(1, self.steps + 1):
                alpha = step_idx / float(self.steps)
                await asyncio.gather(
                    *(
                        self._run(
                            [
                                "wpctl",
                                "set-volume",
                                str(nid),
                                f"{self._saved_volumes[nid] + (target - self._saved_volumes[nid]) * alpha:.3f}",
                            ]
                        )
                        for nid, target in targets.items()
                    ),
                    return_exceptions=True,
                )
                if step_idx < self.steps and step_sleep > 0:
                    await asyncio.sleep(step_sleep)

            return dict(self._saved_volumes)

    async def restore(self, *, force: bool = False) -> bool:
        """Smoothly restore original per-node volumes when reference count reaches zero."""
        async with self._lock:
            if self._ref_count == 0 and not self._saved_volumes:
                return False

            if force:
                self._ref_count = 0
            else:
                self._ref_count = max(0, self._ref_count - 1)

            if self._ref_count > 0:
                return False

            saved = dict(self._saved_volumes)
            ducked = dict(self._ducked_volumes)
            self._saved_volumes.clear()
            self._ducked_volumes.clear()

            if not saved:
                return False

            try:
                step_sleep = (self.step_interval_ms / 1000.0) if self.steps > 1 else 0.0
                for step_idx in range(1, self.steps + 1):
                    alpha = step_idx / float(self.steps)
                    await asyncio.gather(
                        *(
                            self._run(
                                [
                                    "wpctl",
                                    "set-volume",
                                    str(nid),
                                    f"{ducked.get(nid, orig) + (orig - ducked.get(nid, orig)) * alpha:.3f}",
                                ]
                            )
                            for nid, orig in saved.items()
                        ),
                        return_exceptions=True,
                    )
                    if step_idx < self.steps and step_sleep > 0:
                        await asyncio.sleep(step_sleep)
            except BaseException:
                # Guarantee final exact volume restore even on cancellation or error.
                await asyncio.gather(
                    *(
                        self._run(["wpctl", "set-volume", str(nid), f"{orig:.3f}"])
                        for nid, orig in saved.items()
                    ),
                    return_exceptions=True,
                )
                raise

            return True

    async def __aenter__(self) -> PipeWireDucker:
        await self.duck()
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.restore()


_SPEAKER_TOKENS = ("speaker", "soundbar", "hdmi")
_HEADSET_TOKENS = ("buds", "airpods", "earphone", "headphone", "headset", "wh-1000", "wf-1000", "iem")


def sink_has_speaker_bleed(inspect_out: str) -> bool:
    """Return True if default sink lacks AEC and can bleed speaker audio into the desk mic."""
    text = inspect_out or ""
    if KEF_SINK_TOKEN in text:
        return False
    low = text.lower()
    if any(tok in low for tok in _SPEAKER_TOKENS):
        return True
    if any(tok in low for tok in _HEADSET_TOKENS):
        return False
    # Unknown non-AEC output: fail safe to guard against feedback loops.
    return True


async def probe_speaker_bleed(cmd_runner: CmdRunner = _default_cmd_runner) -> bool:
    """Inspect `@DEFAULT_AUDIO_SINK@` and return True when non-AEC speaker bleed guard is needed."""
    rc, out = await cmd_runner(["wpctl", "inspect", "@DEFAULT_AUDIO_SINK@"])
    if rc != 0:
        return True
    return sink_has_speaker_bleed(out)


def select_capture_node_from_inspect(inspect_out: str) -> tuple[str, bool]:
    """Map `wpctl inspect @DEFAULT_AUDIO_SINK@` output to `(capture_node, using_aec)`."""
    if KEF_SINK_TOKEN in (inspect_out or ""):
        return AEC_MIC_NODE, True
    return USBC_MIC_NODE, False


async def _probe_default_sink(cmd_runner: CmdRunner = _default_cmd_runner) -> tuple[str, bool]:
    rc, out = await cmd_runner(["wpctl", "inspect", "@DEFAULT_AUDIO_SINK@"])
    if rc != 0:
        return USBC_MIC_NODE, False
    return select_capture_node_from_inspect(out)


_SPEAKER_SINK_MARKERS = ("speaker", "soundbar", "boombox", "hdmi", "kef_")
_HEADPHONE_SINK_MARKERS = (
    "headphone",
    "headset",
    "earbud",
    "buds",
    "airpods",
    "wh-1000",
    "wf-1000",
    "tws",
)


def is_headphone_sink_from_inspect(inspect_out: str) -> bool:
    """Return True when the default PipeWire sink is earbuds/headphones (NOT a BT/wired speaker)."""
    low = (inspect_out or "").lower()
    if any(sp in low for sp in _SPEAKER_SINK_MARKERS):
        return False
    return ("bluez_output" in low) or any(m in low for m in _HEADPHONE_SINK_MARKERS)


async def _probe_default_sink_full() -> tuple[str, bool, bool]:
    rc, out = await _default_cmd_runner(["wpctl", "inspect", "@DEFAULT_AUDIO_SINK@"])
    if rc != 0:
        return USBC_MIC_NODE, False, False
    node, ext_aec = select_capture_node_from_inspect(out)
    return node, ext_aec, is_headphone_sink_from_inspect(out)


async def watch_default_sink_changes(
    callback: Callable[[str, bool], Awaitable[None]],
    stop_event: asyncio.Event,
    *,
    on_headphone_change: Callable[[bool], Awaitable[None]] | None = None,
    poll_interval_s: float = 2.0,
) -> None:
    """Watch `pactl subscribe` for sink/server changes (with 2s wpctl fallback poll)
    and notify on capture-node/AEC switches AND headphone/earbuds connect/disconnect.
    """
    last_node, last_aec, last_hp = await _probe_default_sink_full()

    async def _maybe_notify() -> None:
        nonlocal last_node, last_aec, last_hp
        new_node, new_aec, new_hp = await _probe_default_sink_full()
        if (new_node, new_aec) != (last_node, last_aec):
            last_node, last_aec = new_node, new_aec
            await callback(new_node, new_aec)
        if new_hp != last_hp:
            last_hp = new_hp
            if on_headphone_change is not None:
                await on_headphone_change(new_hp)

    while not stop_event.is_set():
        proc: asyncio.subprocess.Process | None = None
        try:
            proc = await asyncio.create_subprocess_exec(
                "pactl",
                "subscribe",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
            assert proc.stdout is not None
            while not stop_event.is_set():
                read_task = asyncio.create_task(proc.stdout.readline())
                stop_task = asyncio.create_task(stop_event.wait())
                done, pending = await asyncio.wait(
                    {read_task, stop_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for p in pending:
                    p.cancel()
                if stop_task in done and stop_event.is_set():
                    break
                line_b = read_task.result()
                if not line_b:
                    break
                line = line_b.decode("utf-8", errors="replace").lower()
                if " on sink" in line or " on server" in line:
                    await _maybe_notify()
        except Exception:
            pass
        finally:
            if proc is not None and proc.returncode is None:
                try:
                    proc.terminate()
                    await asyncio.wait_for(proc.wait(), timeout=0.5)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass

        if stop_event.is_set():
            break

        # Fallback 2s poll when `pactl subscribe` is unavailable or exits.
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=poll_interval_s)
        except asyncio.TimeoutError:
            await _maybe_notify()

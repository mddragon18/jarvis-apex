#!/usr/bin/env python3
"""Jarvis Apex 100x Diagnostics & Health CLI (`jarvis_doctor.py`)."""
from __future__ import annotations

import argparse
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

RUNTIME_DIR = Path("/run/user/1000/jarvis")
HUD_SOCK = RUNTIME_DIR / "hud.sock"
WAKE_SOCK = RUNTIME_DIR / "wake.sock"
EVENTS_SOCK = RUNTIME_DIR / "events.sock"
CLICK_EVENT_SOCK = RUNTIME_DIR / "click_events.sock"
WATCHERS_JSON = RUNTIME_DIR / "watchers.json"
UNDO_JSON = RUNTIME_DIR / "undo_stack.json"
TIMELINE_DB = RUNTIME_DIR / "timeline.sqlite"
SHM_LATEST = Path("/dev/shm/jarvis_latest.jpg")
HERMES_HEALTH_URL = "http://127.0.0.1:8642/health"
BRAVE_CDP_URL = "http://127.0.0.1:9223/json/list"
OMNIPARSER_MODEL = Path.home() / ".local" / "share" / "jarvis" / "models" / "omniparser_icon_detect.onnx"
REMINDERS_JSON = Path.home() / ".local" / "share" / "jarvis" / "reminders.json"
JUNE_CONFIG_YAML = Path.home() / ".hermes" / "config.yaml"
JUNE_SOUL_MD = Path.home() / ".hermes" / "SOUL.md"

SERVICES = [
    "jarvis-edge.service",
    "jarvis-hud.service",
    "jarvis-arbiter.service",
    "jarvis-panic.service",
    "jarvis-screencast.service",
    "jarvis-sentinel.service",
    "hermes-gateway.service",
    "livekit-server.service",
    "strata-qwen4-lean.service",
]


class Style:
    def __init__(self, use_color: bool) -> None:
        self.enabled = use_color

    def _wrap(self, code: str, text: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.enabled else text

    def bold(self, text: str) -> str:
        return self._wrap("1", text)

    def ok(self, text: str) -> str:
        return self._wrap("32;1", text)

    def warn(self, text: str) -> str:
        return self._wrap("33;1", text)

    def fail(self, text: str) -> str:
        return self._wrap("31;1", text)

    def dim(self, text: str) -> str:
        return self._wrap("2", text)

    def cyan(self, text: str) -> str:
        return self._wrap("36;1", text)


def _run(cmd: list[str], timeout: float = 3.0) -> tuple[int, str]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return proc.returncode, (proc.stdout or "").strip()
    except Exception as exc:
        return 1, str(exc)


def _proc_rss_mb(pid: int) -> float | None:
    if pid <= 0:
        return None
    status_path = Path(f"/proc/{pid}/status")
    try:
        for line in status_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2:
                    return int(parts[1]) / 1024.0
    except OSError:
        pass
    return None


def _proc_cpus_allowed(pid: int) -> str:
    if pid <= 0:
        return ""
    task_dir = Path(f"/proc/{pid}/task")
    allowed_sets: list[str] = []
    try:
        for tdir in task_dir.iterdir():
            st = tdir / "status"
            try:
                for line in st.read_text(encoding="utf-8").splitlines():
                    if line.startswith("Cpus_allowed_list:"):
                        val = line.split(":", 1)[1].strip()
                        if val and val not in allowed_sets:
                            allowed_sets.append(val)
                        break
            except OSError:
                continue
    except OSError:
        pass
    if not allowed_sets:
        return ""
    return ", ".join(allowed_sets[:4])


def _find_live_strata_pid() -> int | None:
    rc, out = _run(["pgrep", "-f", "engine/.*/strata "])
    if rc == 0 and out:
        for line in out.splitlines():
            if line.strip().isdigit():
                return int(line.strip())
    return None


def _systemd_props(unit: str) -> dict[str, str]:
    rc, out = _run(
        [
            "systemctl",
            "--user",
            "show",
            unit,
            "--property=ActiveState,SubState,MainPID,MemoryCurrent,MemorySwapCurrent,CPUAffinity",
            "--no-pager",
        ]
    )
    props: dict[str, str] = {}
    if rc != 0:
        return props
    for line in out.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            props[k.strip()] = v.strip()
    return props


def _check_unix_socket(path: Path) -> tuple[bool, str]:
    if not path.exists():
        return False, "missing"
    if not path.is_socket():
        return False, "not a socket"
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.5)
            sock.connect(str(path))
        return True, "listening"
    except OSError as exc:
        return False, f"connect failed ({exc})"


def _read_meminfo_mb() -> tuple[float, float]:
    mem_total_kb = 0.0
    mem_avail_kb = 0.0
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                mem_total_kb = float(line.split()[1])
            elif line.startswith("MemAvailable:"):
                mem_avail_kb = float(line.split()[1])
    except OSError:
        pass
    return mem_avail_kb / 1024.0, mem_total_kb / 1024.0


def _check_hermes_health() -> tuple[bool, str]:
    req = urllib.request.Request(HERMES_HEALTH_URL, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=2.5) as resp:
            code = getattr(resp, "status", 200)
            return code == 200, f"HTTP {code}"
    except urllib.error.HTTPError as exc:
        return False, f"HTTP {exc.code}"
    except Exception as exc:
        return False, str(exc)


def _check_brave_cdp() -> tuple[bool, str]:
    req = urllib.request.Request(BRAVE_CDP_URL, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=0.6) as resp:
            tabs = json.loads(resp.read().decode("utf-8", errors="replace"))
            return isinstance(tabs, list), f"{len(tabs)} tab(s)"
    except Exception as exc:
        return False, f"unreachable ({exc})"


def _check_soul_sync() -> tuple[str, str]:
    """Verify real June SOUL.md exists and jarvis_apex MCP is enabled in ~/.hermes/config.yaml."""
    if not JUNE_SOUL_MD.exists():
        return "WARN", f"{JUNE_SOUL_MD} missing"
    if not JUNE_CONFIG_YAML.exists():
        return "WARN", f"{JUNE_CONFIG_YAML} missing"
    try:
        import yaml

        cfg = yaml.safe_load(JUNE_CONFIG_YAML.read_text(encoding="utf-8", errors="replace")) or {}
        mcp = ((cfg.get("mcp_servers") or {}).get("jarvis_apex"))
        if not isinstance(mcp, dict):
            return "WARN", "mcp_servers.jarvis_apex missing from ~/.hermes/config.yaml"
        if mcp.get("enabled") is False:
            return "WARN", "mcp_servers.jarvis_apex is disabled in ~/.hermes/config.yaml"
        return "OK", "June SOUL.md present & jarvis_apex MCP enabled"
    except Exception as exc:
        return "WARN", f"failed checking June config ({exc})"


def _send_test_hud_card() -> tuple[bool, str]:
    payload = {
        "type": "card",
        "title": "Jarvis Apex 100x",
        "body": "Full-duplex cockpit, Ambient Deixis, Undo & Watchers are live.",
        "auto_hide_ms": 4500,
        "actions": [{"id": "copy", "label": "Copy", "value": "jarvis-apex online"}],
    }
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(1.0)
            sock.connect(str(HUD_SOCK))
            sock.sendall((json.dumps(payload) + "\n").encode("utf-8"))
        return True, "sent test Smart Card"
    except OSError as exc:
        return False, str(exc)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Jarvis Apex 100x system diagnostics")
    parser.add_argument("--test-hud", action="store_true", help="Send a live test Smart Card to hud.sock")
    parser.add_argument("--no-color", action="store_true", help="Disable ANSI color output")
    args = parser.parse_args(argv)

    use_color = (not args.no_color) and sys.stdout.isatty() and ("NO_COLOR" not in os.environ)
    st = Style(use_color)
    failures: list[str] = []

    print(st.bold("Jarvis Apex 100x Doctor"))
    print(st.dim("=" * 68))

    # 1. Systemd user services
    print(st.cyan("\n[1] Systemd User Services"))
    for unit in SERVICES:
        props = _systemd_props(unit)
        active = props.get("ActiveState", "unknown")
        sub = props.get("SubState", "?")
        pid = int(props.get("MainPID", "0") or "0")
        affinity = props.get("CPUAffinity", "")
        rss_mb = _proc_rss_mb(pid)
        mem_cur = props.get("MemoryCurrent", "")
        cgroup_mb = (int(mem_cur) / (1024.0 * 1024.0)) if mem_cur.isdigit() else None
        if rss_mb is None:
            rss_mb = cgroup_mb

        aff_label = affinity if affinity else "unrestricted"
        rss_label = f"{rss_mb:.1f} MB" if rss_mb is not None else "n/a"

        if unit == "strata-qwen4-lean.service":
            strata_pid = _find_live_strata_pid()
            strata_cpus = _proc_cpus_allowed(strata_pid) if strata_pid else ""
            if affinity:
                badge = st.fail("FAIL")
                failures.append(f"{unit} has CPUAffinity={affinity!r} (must be unrestricted)")
            elif active == "active":
                badge = st.ok("OK  ")
            elif strata_pid:
                rss_mb = _proc_rss_mb(strata_pid)
                rss_label = f"{rss_mb:.1f} MB" if rss_mb is not None else rss_label
                badge = st.ok("OK  ")
                active = f"manual(pid={strata_pid})"
                aff_label = f"unrestricted(unit) tasks=[{strata_cpus or '?'}]"
            else:
                badge = st.warn("WARN")
            print(f"  {badge} {unit:<28} state={active}/{sub:<8} rss={rss_label:<10} cpu={aff_label}")
            continue

        if active != "active":
            badge = st.fail("FAIL")
            failures.append(f"{unit} is {active}/{sub}")
        elif unit == "jarvis-edge.service":
            edge_mem = cgroup_mb if cgroup_mb is not None else rss_mb
            swap_raw = props.get("MemorySwapCurrent", "")
            swap_mb = (
                int(swap_raw) / (1024 * 1024)
                if swap_raw.isdigit() and int(swap_raw) < (1 << 60)
                else 0.0
            )
            if cgroup_mb is not None and rss_mb is not None:
                rss_label = f"{cgroup_mb:.1f}MB(cg)/{rss_mb:.1f}MB(vm)"
                if swap_mb >= 1.0:
                    rss_label += f"+{swap_mb:.0f}MB(swp)"
            if edge_mem is not None and edge_mem >= 1700.0:
                badge = st.fail("FAIL")
                failures.append(f"jarvis-edge memory {edge_mem:.1f} MB >= 1700 MB")
            elif swap_mb >= 64.0:
                badge = st.fail("FAIL")
                failures.append(f"jarvis-edge swap thrash {swap_mb:.1f} MB >= 64 MB")
            elif (rss_mb is not None and rss_mb >= 1650.0) or swap_mb >= 16.0:
                badge = st.warn("WARN")
            else:
                badge = st.ok("OK  ")
        else:
            badge = st.ok("OK  ")
        print(f"  {badge} {unit:<28} state={active}/{sub:<8} rss={rss_label:<22} cpu={aff_label}")

    # 2. Runtime IPC & State Files
    print(st.cyan("\n[2] Runtime Sockets & State"))
    for label, path, required_sock in [
        ("hud.sock", HUD_SOCK, True),
        ("wake.sock", WAKE_SOCK, True),
        ("events.sock", EVENTS_SOCK, False),
        ("click_events.sock", CLICK_EVENT_SOCK, False),
        ("watchers.json", WATCHERS_JSON, False),
        ("undo_stack.json", UNDO_JSON, False),
        ("timeline.sqlite", TIMELINE_DB, False),
        ("reminders.json", REMINDERS_JSON, False),
        ("jarvis_latest.jpg", SHM_LATEST, False),
    ]:
        if label.endswith(".sock"):
            ok, detail = _check_unix_socket(path)
            if required_sock:
                badge = st.ok("OK  ") if ok else st.fail("FAIL")
                if not ok:
                    failures.append(f"{path}: {detail}")
            else:
                badge = st.ok("OK  ") if ok else st.warn("INFO")
            print(f"  {badge} {label:<20} {path} ({detail})")
        else:
            if path.exists():
                stat = path.stat()
                age_s = max(0.0, time.time() - stat.st_mtime)
                extra = f"{stat.st_size} B, age={age_s:.1f}s"
                if label == "watchers.json":
                    try:
                        items = json.loads(path.read_text(encoding="utf-8"))
                        active_cnt = sum(1 for x in items if isinstance(x, dict) and x.get("status") == "active")
                        extra += f", active={active_cnt}/{len(items)}"
                    except Exception:
                        pass
                elif label == "undo_stack.json":
                    try:
                        items = json.loads(path.read_text(encoding="utf-8"))
                        extra += f", entries={len(items)}"
                    except Exception:
                        pass
                print(f"  {st.ok('OK  ')} {label:<20} {path} ({extra})")
            else:
                print(f"  {st.warn('INFO')} {label:<20} {path} (not yet created)")

    # 3. PipeWire Audio Routing
    print(st.cyan("\n[3] PipeWire Audio"))
    rc_sink, def_sink = _run(["pactl", "get-default-sink"])
    if rc_sink == 0 and def_sink:
        if "KEF_LSX_II_LT" in def_sink:
            sink_kind = "KEF_LSX_II_LT"
        elif def_sink.startswith("bluez_"):
            sink_kind = "Bluetooth (BT)"
        else:
            sink_kind = "other"
        print(f"  {st.ok('OK  ')} default_sink         {def_sink} [{sink_kind}]")
    else:
        print(f"  {st.warn('WARN')} default_sink         unavailable ({def_sink})")

    rc_src, sources_out = _run(["pactl", "list", "short", "sources"])
    if rc_src == 0:
        usb_mics = [ln for ln in sources_out.splitlines() if "alsa_input.usb-" in ln]
        aec_nodes = [ln for ln in sources_out.splitlines() if "jarvis_aec_source" in ln]
        if usb_mics:
            parts = re.split(r"\s+", usb_mics[0].strip())
            print(f"  {st.ok('OK  ')} usb_mic              {parts[1]} ({parts[-1]})")
        else:
            print(f"  {st.warn('WARN')} usb_mic              no alsa_input.usb-* source found")
        if aec_nodes:
            parts = re.split(r"\s+", aec_nodes[0].strip())
            print(f"  {st.ok('OK  ')} jarvis_aec_source    {parts[1]} ({parts[-1]})")
        else:
            print(f"  {st.warn('WARN')} jarvis_aec_source    not present")
    else:
        print(f"  {st.warn('WARN')} pactl sources        failed ({sources_out})")

    # 4. Hermes Brain & Memory
    print(st.cyan("\n[4] Hermes Brain & Memory"))
    hermes_ok, hermes_detail = _check_hermes_health()
    if hermes_ok:
        print(f"  {st.ok('OK  ')} hermes (June)        {HERMES_HEALTH_URL} ({hermes_detail})")
    else:
        failures.append(f"Hermes health failed: {hermes_detail}")
        print(f"  {st.fail('FAIL')} hermes (June)        {HERMES_HEALTH_URL} ({hermes_detail})")

    avail_mb, total_mb = _read_meminfo_mb()
    mem_ok = avail_mb >= 1024.0
    mem_badge = st.ok("OK  ") if avail_mb >= 2048.0 else (st.warn("WARN") if mem_ok else st.fail("FAIL"))
    if not mem_ok:
        failures.append(f"Low MemAvailable: {avail_mb:.0f} MB")
    print(f"  {mem_badge} MemAvailable         {avail_mb / 1024.0:.2f} GiB / {total_mb / 1024.0:.2f} GiB ({avail_mb:.0f} MB free)")

    # 4b. Entity v3 Checks (CDP :9223, OmniParser ONNX, SOUL.md Iron Law sync)
    print(st.cyan("\n[5] Entity v3 Eyes & Persona Sync"))
    cdp_ok, cdp_detail = _check_brave_cdp()
    print(
        f"  {st.ok('OK  ') if cdp_ok else st.warn('WARN')} brave_cdp :9223      {BRAVE_CDP_URL} ({cdp_detail})"
    )
    if OMNIPARSER_MODEL.exists():
        om_mb = OMNIPARSER_MODEL.stat().st_size / (1024.0 * 1024.0)
        print(f"  {st.ok('OK  ')} omniparser_onnx      {OMNIPARSER_MODEL} ({om_mb:.1f} MB)")
    else:
        print(f"  {st.warn('WARN')} omniparser_onnx      {OMNIPARSER_MODEL} (missing; Speed-2 falls back to OCR)")

    soul_state, soul_detail = _check_soul_sync()
    soul_badge = st.ok("OK  ") if soul_state == "OK" else st.warn(f"{soul_state:<4}")
    print(f"  {soul_badge} June + MCP link      {soul_detail}")

    # 6. Optional Live HUD Card Test
    if args.test_hud:
        print(st.cyan("\n[6] Live HUD Smart Card Test"))
        hud_ok, hud_detail = _send_test_hud_card()
        if hud_ok:
            print(f"  {st.ok('OK  ')} hud.sock test card   {hud_detail}")
        else:
            failures.append(f"HUD test card failed: {hud_detail}")
            print(f"  {st.fail('FAIL')} hud.sock test card   {hud_detail}")

    print(st.dim("\n" + "=" * 68))
    if failures:
        print(st.fail(f"Doctor finished with {len(failures)} failure(s):"))
        for item in failures:
            print(f"  - {item}")
        return 1

    print(st.ok("Doctor finished: ALL CHECKS PASSED"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

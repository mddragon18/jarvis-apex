<div align="center">

# Jarvis Apex

**Real-time voice body, Hyprland/Wayland computer-use MCP, Siri-style Quickshell HUD, and Android companion client for local-first AI agents.**

[![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Pipecat](https://img.shields.io/badge/voice-Pipecat%201.19%20%2B%20Smart%20Turn%20v3-7C3AED)](https://github.com/pipecat-ai/pipecat)
[![Wayland / Hyprland](https://img.shields.io/badge/desktop-Hyprland%20%2F%20Wayland-00E5FF)](https://hyprland.org/)
[![Android Kotlin](https://img.shields.io/badge/android-Kotlin%20WS%20Client-3DDC84?logo=android&logoColor=white)](android_client/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

</div>

---

**Jarvis Apex** gives an agent runtime like [Hermes](https://github.com/NousResearch/hermes-agent) (backed by local [Strata](https://github.com/strata-ai) / OpenAI-compatible LLMs) a fast, hands-free voice interface, native Wayland desktop perception & control, a minimal top-right frosted-glass HUD, and a persistent Tailscale Android client — all running cleanly in **3 lightweight user services (~795 MB total RAM, 0 MiB extra VRAM)**.

## Why This Exists

Most DIY voice + computer-use assistants fall apart in daily desktop use because of four classic traps:
1. **Fixed VAD silence timers** cut you off mid-thought when you pause to breathe.
2. **Batch STT** waits until you finish talking, opens a connection, and stalls for seconds.
3. **Raw `wtype` typing** silently drops opening characters in native Wayland Electron/Chromium apps (VS Code, Brave, Discord, etc.).
4. **Bloated 25+ tool MCP servers & 8 background daemons** waste RAM and burn thousands of reasoning tokens on tool-schema loops.

Jarvis Apex solves these with battle-tested open-source primitives:
- **Pipecat 1.19 + `LocalSmartTurnAnalyzerV3` (`smart-turn-v3.2-cpu.onnx`, ~12 ms CPU):** Acoustic/prosodic end-of-turn detection so natural mid-sentence pauses don't cut you off.
- **True Real-Time Streaming STT:** Streams 100 ms PCM16 frames to `gemini-transcribe-live-1` *while you speak* (~220–450 ms post-EOU) with live interim captions and automatic fallback to local `moonshine-small_streaming` (~130 ms offline).
- **Single Authoritative `DeviceSessionLock`:** Shared in-memory floor lock across desktop PipeWire mic and remote Android WebSocket clients — prevents your desk mic from hijacking an active phone turn or 10 s conversational follow-up.
- **Clause-Aware Streaming CPU TTS (Phonon 31M):** Decoupled async synthesis + persistent gapless 24 kHz playback (`ProsodicChunker` eliminates awkward 3-word blank gaps).
- **Reliable Wayland Computer Use:** `wl-copy` + universal paste (with clipboard save/restore) fixes Electron/Chromium character drops, paired with `<20 ms` deterministic `hyprctl` workspace/window inspection, OS-grounded vision with retry, and a lean **11-tool MCP server**.
- **Hardware-First Safety:** Physical mouse-flick auto-yield + `Esc × 2` kill switch (`evdev`), plus a cloud-vision privacy shield that blocks password managers, incognito windows, and banking tabs.

---

## Architecture

```mermaid
flowchart LR
    MIC["Desktop Mic\n(PipeWire 16 kHz)"] --> VOICE
    PHONE["Android Client\n(Tailscale WS :8651)"] <--> VOICE

    subgraph VOICE["jarvis-voice (Pipecat 1.19 Unified Daemon)"]
        direction TB
        GATE["SmartTurnGateProcessor\nOpenWakeWord + Silero VAD + Smart Turn v3.2\n+ DeviceSessionLock (:8650)"]
        STT["StreamingSTTProcessor\nGemini Live 1 (real-time) / Moonshine fallback"]
        LLM["HermesLLMProcessor\nTier-0 Reflexes (<15 ms) + Hermes /v1/runs SSE"]
        TTS["PhononTTSProcessor\nClause-aware 24 kHz CPU TTS + Earcons"]
        SINK["AudioSinkProcessor\nGapless PipeWire / Phone WS + 10s Follow-up"]
        BG["Embedded Background Loops\ndbus_fast Sentinel + Kanban Monitor + evdev Panic"]
        GATE --> STT --> LLM --> TTS --> SINK
    end

    LLM <--> HERMES["Hermes Gateway (:8642)\n+ Local Strata / LLM (:8080)"]
    HERMES <--> MCP["jarvis_skydive.mcp_server\n11-tool Hyprland / Wayland MCP"]
    VOICE <--> HUD["jarvis-hud (Quickshell)\nTop-right Frosted SiriPanel"]
```

---

## Measured Live Performance

Measured on Arch Linux (Hyprland), Ryzen 7 5700X, RTX 3060 12 GB (Strata `qwen4-35b-a3b` + DFlash2):

| Metric | Measured |
|---|---|
| **Smart Turn v3.2 EOU** | `~12–80 ms` CPU ONNX after `224 ms` pause (holds 5 s+ multi-clause sentences cleanly) |
| **Post-EOU STT finalization** | `227–511 ms` (real-time streaming Gemini Live 1) / `~130 ms` (local Moonshine) |
| **Deterministic workspace map** | `15–17 ms` (`hyprctl clients -j` across all workspaces) |
| **Tier-0 local reflexes** | `<15 ms` (volume, mute, workspace switch, media pause) |
| **Total harness footprint** | **`~795 MB` RAM across 4 processes (3 services)**, **`0 MiB` VRAM** |

---

## Repository Structure

```text
jarvis-apex/
├── jarvis_voice/          # Unified Pipecat 1.19 voice daemon (`python -m jarvis_voice`)
│   ├── daemon.py          #   PipeWire mic feeder, :8651 WS, :8650 arbiter, wake.sock, embedded Sentinel/Panic
│   ├── turn_gate.py       #   OpenWakeWord + Silero VAD + LocalSmartTurnAnalyzerV3 (desktop & phone)
│   ├── stt_streaming.py   #   Real-time streaming Gemini STT + local Moonshine fallback
│   ├── pipeline.py        #   HermesLLMProcessor, PhononTTSProcessor, AudioSinkProcessor
│   └── session_lock.py    #   In-memory exclusive multi-device floor lock
├── jarvis_skydive/        # Desktop perception, Wayland actions & lean 11-tool MCP server
│   ├── mcp_server.py      #   FastMCP server (`jarvis_apex`, 11 core tools)
│   ├── desktop_actions.py #   Clipboard-paste Wayland typing, app resolution, shadow summon, close_window
│   ├── native_readers.py  #   Deterministic <20 ms workspaces, media, downloads, tabs & system readers
│   ├── cloud_vision.py    #   OS-grounded Gemini Flash vision with retry & privacy shield
│   ├── perception_3speed.py # 3-speed zero-VLM cascade (CDP -> AT-SPI2 -> RapidOCR)
│   └── human_override.py  #   evdev Esc×2 panic & physical mouse-flick auto-yield
├── jarvis_audio/          # Phonon 31M TTS, ProsodicChunker, procedural earcons, PipeWire ducking & vocab bias
├── jarvis_brain/          # Hermes /v1/runs SSE adapter, Tier-0 reflex router, FlowGate & dbus_fast Sentinel
├── quickshell_hud/        # Top-right frosted SiriPanel.qml, click-through shell.qml & hud_bridge.py
├── android_client/        # Kotlin Android client (direct :8651 WS, pre-roll burst, 10 s follow-up, A2DP-safe)
├── config/systemd/        # User systemd service definitions
└── scripts/               # Verification suites (`test_pipecat_voice.py`, `test_apex_overhaul.py`, etc.)
```

---

## MCP Tool Reference (`jarvis_apex` — 11 Tools)

| Category | Tool | Purpose |
|---|---|---|
| **OS State** | `jarvis_live_status` | Deterministic `<20 ms` reader: `workspaces`, `downloads`, `media`, `tabs`, `system` |
| **Windows & Apps** | `jarvis_switch_workspace` | Switch Hyprland workspace `1–9` and return window + MPRIS snapshot |
| | `jarvis_move_window` | Move active or matched window to workspace `N` |
| | `jarvis_launch_app` | Resolve `.desktop` / `PATH`, summon shadow-trapped single-instance apps, verify spawn |
| | `jarvis_desktop_act` | `click`, `double_click`, `right_click`, `key`, `type` (`wl-copy` paste), `close_window`, `play_media` |
| | `jarvis_media_control` | Window-scoped MPRIS play/pause/next/previous with visual fallback |
| **Perception** | `jarvis_perceive` | Zero-VLM UI element inspection (CDP → AT-SPI2 → RapidOCR) |
| | `jarvis_see_screen` | OS-grounded Gemini Flash screenshot QA with privacy shield & auto-retry |
| **HUD & Async** | `jarvis_hud_card` | Show structured answer/code/link cards on the top-right Siri HUD |
| | `jarvis_remind` | Exact-second local chime timers (`add`, `list`, `cancel`) |
| | `jarvis_escalate_task` | Queue multi-minute coding/research jobs onto Hermes Kanban asynchronously |

---

## Quick Start (Arch Linux / Hyprland)

### 1. Prerequisites
- Linux + **Hyprland** (Wayland) + **PipeWire** (`pw-cat`, `wpctl`)
- Wayland utilities: `wl-clipboard` (`wl-copy`/`wl-paste`), `wtype`, `grim`, `socat`
- **Python 3.12**, [`uv`](https://docs.astral.sh/uv/), and **Quickshell** (for the HUD)
- Running **Hermes Gateway** (`http://127.0.0.1:8642`) with `jarvis_apex` configured as an MCP server

### 2. Install

```bash
git clone https://github.com/mddragon18/jarvis-apex.git
cd jarvis-apex

uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e .

# Copy and fill environment settings
mkdir -p ~/.local/share/jarvis
cp .env.example ~/.local/share/jarvis/livekit.env
```

### 3. Register MCP Server in Hermes (`~/.hermes/config.yaml`)

```yaml
mcp_servers:
  jarvis_apex:
    command: /path/to/jarvis-apex/.venv/bin/python
    args: ["-m", "jarvis_skydive.mcp_server"]
```

### 4. Start Services

```bash
# Link Quickshell HUD plugin & install systemd user units
ln -sfn "$PWD/quickshell_hud" ~/.config/omarchy/plugins/md.jarvis-hud
cp config/systemd/jarvis-edge.service config/systemd/jarvis-hud.service ~/.config/systemd/user/

systemctl --user daemon-reload
systemctl --user enable --now jarvis-edge jarvis-hud

# Verify health
curl -s http://127.0.0.1:8651/health
curl -s http://127.0.0.1:8650/health
```

### 5. Optional Hyprland Push-to-Wake Keybind

```lua
-- ~/.config/hypr/bindings.lua
o.bind("SUPER + ALT + V", "Jarvis Push-to-Wake",
  "bash -c 'printf \"{\\\"force\\\":true}\\n\" | socat - UNIX-CONNECT:/run/user/1000/jarvis/wake.sock'")
```

---

## Android Companion Client

The Kotlin client in [`android_client/`](android_client/) connects directly to `:8651/ws/voice` over your LAN or Tailscale mesh with:
- Local `openWakeWord` detection + 1.2 s pre-roll audio flush
- Instant push-to-wake (Power-hold Assist / Quick Settings tile / Bluetooth pinch)
- A2DP-safe 24 kHz `USAGE_MEDIA` streaming playback
- Automatic 10 s hands-free conversational follow-up window + exponential WS auto-reconnect

Update `WS_VOICE_URL` / `ARBITER_BASE` in [`JarvisWakeService.kt`](android_client/app/src/main/java/dev/jarvis/apex/JarvisWakeService.kt) to your desktop host, then build & install:

```bash
cd android_client
./gradlew assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

---

## Configuration

| Environment Variable | Default | Description |
|---|---|---|
| `JARVIS_VOICE_REASONING_EFFORT` | `high` | Reasoning effort forwarded to Hermes/Strata (`high`, `low`, `off`) |
| `JARVIS_STT_ENGINE` | `gemini` | `gemini` (real-time streaming w/ Moonshine fallback) or `moonshine` (100% offline) |
| `JARVIS_STT_DEADLINE_S` | `2.4` | Post-EOU cloud STT deadline before falling back to local Moonshine |
| `JARVIS_FOLLOWUP_SEC` | `10.0` | Hands-free conversational follow-up window after replies |
| `JARVIS_TTS_VOICE` | `Juniper` | Phonon 31M CPU TTS voice |
| `JARVIS_PUBLIC_WS_URL` | `ws://127.0.0.1:8651/ws/voice` | WebSocket URL advertised by `:8650/wake/claim` |
| `GOOGLE_API_KEY` | — | Gemini API key for streaming STT & privacy-shielded cloud vision |

---

## Privacy & Safety

- **Zero-VRAM Local Voice Primitives:** Wake word (`openWakeWord`), VAD (`Silero`), turn detection (`Smart Turn v3.2`), and TTS (`Phonon 31M`) all run locally on CPU.
- **Vision Privacy Shield:** `jarvis_see_screen` automatically blocks screenshots of password managers (Bitwarden, 1Password, KeePassXC, Proton Pass), incognito/private browser windows, banking domains, and user-listed apps (`~/.local/share/jarvis/privacy_apps.json`).
- **Hardware Kill Switch:** Pressing `Esc × 2` aborts active speech/tool actions immediately; flicking the physical mouse pauses automated cursor actions (`evdev` hardware override).

---

## Verification

```bash
.venv/bin/python scripts/test_pipecat_voice.py
.venv/bin/python scripts/test_apex_overhaul.py
.venv/bin/python scripts/test_phase3_sentinel.py
```

## License

[MIT](LICENSE)

<div align="center">

# Jarvis Apex

**Real-time voice body, Hyprland/Wayland computer-use MCP, Siri-style Quickshell HUD, and Android companion client for local-first AI agents.**

[![C++20](https://img.shields.io/badge/audio%20engine-C%2B%2B20%20%2B%20PipeWire%20%2B%20AEC3-00599C?logo=cplusplus&logoColor=white)](native/june_audio/)
[![Python 3.12](https://img.shields.io/badge/brain-Python%203.12%20%2B%20Pipecat-3776AB?logo=python&logoColor=white)](jarvis_voice/)
[![Wayland / Hyprland](https://img.shields.io/badge/desktop-Hyprland%20%2F%20Wayland-00E5FF)](https://hyprland.org/)
[![Android Kotlin](https://img.shields.io/badge/android-Kotlin%20WS%20Client-3DDC84?logo=android&logoColor=white)](android_client/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

</div>

---

**Jarvis Apex** gives an agent runtime like [Hermes](https://github.com/NousResearch/hermes-agent) (backed by local [Strata](https://github.com/strata-ai) / OpenAI-compatible LLMs) a low-latency **native C++20 audio & neural turn engine**, native Wayland desktop perception & control, a minimal top-right frosted-glass HUD, and a persistent Tailscale Android client — running in **~340 MB RAM across the voice stack (`76 MB` native C++20 audio + `265 MB` lean Python brain, `0 MiB` extra VRAM)**.

## Why This Exists

Most DIY voice + computer-use assistants fall apart in daily desktop use because of five classic traps:
1. **Python audio loops & duplicate ONNX runtimes** quietly burn ~1 GB RAM and ~7% idle CPU while pumping PCM through `pw-cat` subprocess pipes.
2. **Fixed VAD silence timers** cut you off mid-thought when you pause to breathe.
3. **Batch STT** waits until you finish talking, opens a connection, and stalls for seconds.
4. **Raw `wtype` typing** silently drops opening characters in native Wayland Electron/Chromium apps (VS Code, Brave, Discord, etc.).
5. **Bloated 25+ tool MCP servers & 8 background daemons** waste RAM and burn thousands of reasoning tokens on tool-schema loops.

Jarvis Apex solves these with systems-grade engineering:
- **Native C++20 `june-audio` Engine (`native/june_audio/`):** Direct `libpipewire-0.3` duplex I/O (zero `pw-cat` subprocesses), built-in **WebRTC AEC3** (feeding 24 kHz TTS playback back as the reverse reference stream for real full-duplex barge-in), slew-limited `DeskMicPreAmp`, a **single shared ONNX Runtime C API** running Silero VAD v5 + OpenWakeWord (`hey_june`) + Smart Turn v3.2, a pure C++20 mixed-radix 400-pt FFT + sparse Slaney Whisper Log-Mel extractor (`2.95e-7` mean diff vs NumPy/Pipecat), and a zero-copy 180 s ambient PCM ring buffer — all inside a **155 KB binary (~76 MB RSS)**.
- **True Real-Time Streaming STT:** Streams 100 ms PCM16 frames to `gemini-transcribe-live-1` *while you speak* (~220–450 ms post-EOU) with live interim captions and isolated on-demand subprocess fallback to local `moonshine-small_streaming` (0 MB pinned in RAM when cloud STT is healthy).
- **Single Authoritative `DeviceSessionLock`:** Shared in-memory floor lock across desktop PipeWire mic and remote Android WebSocket clients — prevents your desk mic from hijacking an active phone turn or 10 s conversational follow-up, while offloading phone Silero VAD + Smart Turn v3.2 inference to `june-audio`.
- **Clause-Aware Streaming CPU TTS (Phonon 31M):** Decoupled async synthesis + gapless 24 kHz native PipeWire playback with `<1 ms` click-free 12 ms fade-out barge-in abort.
- **Reliable Wayland Computer Use:** `wl-copy` + universal paste (with clipboard save/restore) fixes Electron/Chromium character drops, paired with `<20 ms` deterministic `hyprctl` workspace/window inspection, OS-grounded vision with retry, and a lean **11-tool MCP server**.
- **Hardware-First Safety:** Physical mouse-flick auto-yield + `Esc × 2` kill switch (`evdev`), plus a cloud-vision privacy shield that blocks password managers, incognito windows, and banking tabs.

---

## Architecture

```mermaid
flowchart LR
    MIC["Desktop Mic & Speakers\n(libpipewire-0.3 16k/24k)"] <--> NATIVE
    PHONE["Android Client\n(Tailscale WS :8651)"] <--> BRAIN

    subgraph NATIVE["june-audio (Native C++20, ~76 MB RSS)"]
        direction TB
        PW["PipeWire Duplex + WebRTC AEC3\n12ms Click-Free Barge-In + 180s PCM Ring"]
        ML["Single Shared ORT C API\nDeskMicPreAmp -> Silero VAD v5\nOpenWakeWord -> C++20 Whisper FFT + Smart Turn v3.2"]
        PW --> ML
    end

    NATIVE <-->|"Binary UNIX IPC\n(audio.sock)"| BRAIN

    subgraph BRAIN["jarvis-voice (Lean Python Brain, ~265 MB RSS)"]
        direction TB
        LOCK["DeviceSessionLock (:8650)\n+ Phone WS (:8651) + wake.sock"]
        STT["StreamingSTTProcessor\nGemini Live 1 / Lazy Moonshine Subprocess"]
        LLM["HermesLLMProcessor\nTier-0 Reflexes (<15 ms) + Hermes /v1/runs SSE"]
        TTS["PhononTTSProcessor\nClause-aware 24 kHz CPU TTS + Earcons"]
        BG["Embedded Background Loops\ndbus_fast Sentinel + Kanban Monitor + evdev Panic"]
        STT --> LLM --> TTS
    end

    LLM <--> HERMES["Hermes Gateway (:8642)\n+ Local Strata / LLM (:8080)"]
    HERMES <--> MCP["jarvis_skydive.mcp_server\n11-tool Hyprland / Wayland MCP"]
    BRAIN <--> HUD["jarvis-hud (Quickshell)\nTop-right Frosted SiriPanel"]
```

---

## Measured Live Performance (C++20 `june-audio` vs Previous Python Stack)

Measured live on Arch Linux (Hyprland), Ryzen 7 5700X, RTX 3060 12 GB (Strata `qwen4-35b-a3b` + DFlash2):

| Benchmark / Metric | Previous Python Stack | Native C++20 `june-audio` + Lean Brain | Delta |
|---|---|---|---|
| **Voice Stack RSS** | `945.7 MB` (3× `libonnxruntime.so`) | **`341 MB`** (`76 MB` C++20 + `265 MB` Python, 1× ORT) | **`-64%` (`-604 MB`)** |
| **DeskMicPreAmp (32 ms frame)** | `19.53 µs` (NumPy) | **`3.52 µs`** (C++20 `-O3 -march=native`) | **`5.55× faster`** |
| **WebRTC AEC3 (10 ms duplex)** | None (loudness-floor hack) | **`59.05 µs`** (native `webrtc-audio-processing-1`) | **True full-duplex** |
| **Silero VAD v5 (32 ms frame)** | `99.35 µs` | **`76.31 µs`** (`3.48e-7` diff vs Python) | **`1.30× faster`** |
| **OpenWakeWord (`hey_june`, 80 ms)** | `1.368 ms` | **`1.006 ms`** | **`1.36× faster`** |
| **Whisper Log-Mel (8 s / 80×800)** | `2.582 ms` (NumPy FFT) | **`1.844 ms`** (C++20 400-pt FFT + sparse mel, `2.95e-7` mean diff) | **`1.40× faster`** |
| **Smart Turn v3.2 EOU (full 8 s)** | `51.11 ms` | **`28.11 ms`** (async worker thread, 0 audio-thread stall) | **`1.82× faster`** |
| **Live 32 ms Audio Frame Cost** | `pw-cat` IPC + Python `asyncio` | **`~180–230 µs`** (`<0.7%` real-time, zero `pw-cat`) | **Zero subprocesses** |
| **Post-EOU STT finalization** | `227–511 ms` (Gemini Live 1) | `227–511 ms` (Gemini Live 1) / lazy Moonshine (`0 MB` idle) | **Zero pinned fallback RAM** |
| **Deterministic workspace map** | `15–17 ms` | `15–17 ms` (`hyprctl clients -j`) | **Instant** |

---

## Repository Structure

```text
jarvis-apex/
├── native/june_audio/     # Native C++20 audio & neural turn engine (`june-audio`, 155 KB binary)
│   ├── CMakeLists.txt     #   -O3 -march=native -flto, libpipewire-0.3 + webrtc-audio-processing-1
│   ├── third_party/       #   Official MIT onnxruntime_c_api.h (ABI v20)
│   └── src/               #   pipewire_io, aec_engine, whisper_mel, onnx_engines, preamp, turn_engine, server, bench
├── jarvis_voice/          # Lean Python brain (`python -m jarvis_voice`) — zero ORT/OpenWakeWord/Sherpa/CV2
│   ├── daemon.py          #   IPC to june-audio, :8651 WS, :8650 arbiter, wake.sock, embedded Sentinel/Panic
│   ├── native_audio_client.py # Binary UNIX socket client + PipeWire/AEC3 NativeAudioPlayer
│   ├── stt_streaming.py   #   Real-time streaming Gemini STT + isolated Moonshine subprocess fallback
│   ├── pipeline.py        #   HermesLLMProcessor, PhononTTSProcessor, AudioSinkProcessor
│   ├── helpers.py         #   Zero-dep pure-Python HUD/Hyprland/PipeWire helpers
│   └── session_lock.py    #   In-memory exclusive multi-device floor lock mirrored to june-audio
├── jarvis_skydive/        # Desktop perception, Wayland actions & lean 11-tool MCP server
│   ├── mcp_server.py      #   FastMCP server (`jarvis_apex`, 11 core tools)
│   ├── desktop_actions.py #   Clipboard-paste Wayland typing, app resolution, shadow summon, close_window
│   ├── native_readers.py  #   Deterministic <20 ms workspaces, media, downloads, tabs & system readers
│   ├── cloud_vision.py    #   OS-grounded Gemini Flash vision with retry & privacy shield
│   ├── perception_3speed.py # 3-speed zero-VLM cascade (CDP -> AT-SPI2 -> RapidOCR)
│   └── human_override.py  #   evdev Esc×2 panic & physical mouse-flick auto-yield
├── jarvis_audio/          # Phonon 31M TTS, ProsodicChunker, earcons, PipeWire ducking & lazy moonshine_worker
├── jarvis_brain/          # Hermes /v1/runs SSE adapter, Tier-0 reflex router, FlowGate & dbus_fast Sentinel
├── quickshell_hud/        # Top-right frosted SiriPanel.qml, click-through shell.qml & hud_bridge.py
├── android_client/        # Kotlin Android client (direct :8651 WS, pre-roll burst, 10 s follow-up, A2DP-safe)
├── config/systemd/        # User systemd service definitions (`jarvis-audio`, `jarvis-edge`, `jarvis-hud`)
└── scripts/               # Verification suites (`test_native_audio.py`, `test_pipecat_voice.py`, etc.)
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
- Linux + **Hyprland** (Wayland) + **PipeWire** (`libpipewire-0.3`, `wpctl`) + **`webrtc-audio-processing-1`**
- C++20 toolchain: `g++` / `clang++`, `cmake`, `ninja`, `pkg-config`
- Wayland utilities: `wl-clipboard` (`wl-copy`/`wl-paste`), `wtype`, `grim`, `socat`
- **Python 3.12**, [`uv`](https://docs.astral.sh/uv/), and **Quickshell** (for the HUD)
- Running **Hermes Gateway** (`http://127.0.0.1:8642`) with `jarvis_apex` configured as an MCP server

### 2. Install & Build Native C++20 `june-audio`

```bash
git clone https://github.com/mddragon18/jarvis-apex.git
cd jarvis-apex

uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e .

# Build native C++20 june-audio engine + benchmark binary
cmake -S native/june_audio -B native/june_audio/build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build native/june_audio/build -j"$(nproc)"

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
cp config/systemd/jarvis-audio.service config/systemd/jarvis-edge.service config/systemd/jarvis-hud.service ~/.config/systemd/user/

systemctl --user daemon-reload
systemctl --user enable --now jarvis-audio jarvis-edge jarvis-hud

# Verify live health + native C++20 telemetry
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
native/june_audio/build/june-audio-bench
.venv/bin/python scripts/test_native_audio.py
.venv/bin/python scripts/test_pipecat_voice.py
.venv/bin/python scripts/test_apex_overhaul.py
.venv/bin/python scripts/test_phase3_sentinel.py
```

## License

[MIT](LICENSE)

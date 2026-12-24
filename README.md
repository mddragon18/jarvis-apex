# Jarvis Apex (`June`)

Low-latency voice body, desktop computer-use MCP server, macOS-Siri-style Quickshell HUD, and Android companion client for **June** on Arch Linux / Hyprland (`serpent`), backed by **Hermes** (`:8642`) and local **Strata** (`:8080`, `qwen4-35b-a3b-gsq-rco-iq3_s` + DFlash2).

## Architecture

Everything runs across **3 services** (~795 MB total RSS across 4 processes):

```
Desktop Mic (PipeWire) ──┐
                         ├──▶ jarvis-voice (Pipecat 1.19 + Smart Turn v3.2)
Android Phone (WS :8651) ┘       │
                                 ├─ OpenWakeWord (hey_june.onnx) + DeviceSessionLock (:8650)
                                 ├─ Silero VAD + LocalSmartTurnAnalyzerV3 (~12 ms CPU ONNX)
                                 ├─ StreamingSTTProcessor (Gemini Live 1 -> Moonshine fallback)
                                 ├─ HermesLLMProcessor (/v1/runs, high reasoning, Tier-0 reflexes)
                                 ├─ PhononTTSProcessor (clause-aware 24 kHz CPU TTS + earcons)
                                 ├─ Embedded Sentinel (dbus_fast notifications, Kanban monitor, reminders)
                                 └─ Embedded Hardware Override (Esc×2 panic + mouse-flick auto-yield)
                                         │
              ┌──────────────────────────┴──────────────────────────┐
              ▼                                                     ▼
   jarvis-hud (Quickshell)                             jarvis_skydive.mcp_server
   Top-right frosted SiriPanel                         11-tool Hyprland / Wayland MCP
   (/run/user/1000/jarvis/{hud,events,wake}.sock)      (launched by Hermes)
```

### Key Components

| Path | Role |
|---|---|
| [`jarvis_voice/`](jarvis_voice/) | Unified Pipecat 1.19 voice daemon (`python -m jarvis_voice`): `DeviceSessionLock`, `SmartTurnGateProcessor`, `PhoneSmartTurnSession`, real-time `StreamingSTTProcessor`, `HermesLLMProcessor`, `PhononTTSProcessor`, `AudioSinkProcessor`, `:8651/ws/voice`, `:8650/wake/claim`, and `wake.sock`. |
| [`jarvis_skydive/`](jarvis_skydive/) | Lean 11-tool MCP server (`mcp_server.py`), Wayland clipboard-paste typing & app/window actions (`desktop_actions.py`), deterministic `<20 ms` Hyprland workspace/media/downloads/system readers (`native_readers.py`), OS-grounded Gemini cloud vision with retry (`cloud_vision.py`), and 3-speed CDP/AT-SPI2/RapidOCR perception (`perception_3speed.py`). |
| [`quickshell_hud/`](quickshell_hud/) | Compact top-right frosted-glass `SiriPanel.qml`, click-through overlay `shell.qml`, and `hud_bridge.py` (`md.jarvis-hud` Omarchy plugin). |
| [`android_client/`](android_client/) | Kotlin Android app (`nothing-phone-4a-pro`) with direct persistent Tailscale WebSocket (`ws://100.114.72.57:8651/ws/voice`), 1.2s pre-roll burst, instant push-to-wake, 24 kHz A2DP-safe `AudioTrack`, 10s conversational follow-up window, and exponential WS auto-reconnect. |
| [`jarvis_audio/`](jarvis_audio/) | Phonon 31M TTS + `ProsodicChunker`, warm 24 kHz procedural earcons + `PersistentAudioPlayer`, PipeWire ducker + sink hot-swap watcher, vocabulary biasing, and offline STT engines. |
| [`jarvis_brain/`](jarvis_brain/) | Hermes `/v1/runs` SSE adapter (`hermes_runs_adapter.py`), Tier-0 `<15 ms` reflex router (`reflex_router.py`), flow-state gate (`flow_gate.py`), and structured `dbus_fast` + Kanban Sentinel (`sentinel.py`). |

## MCP Tool Surface (`jarvis_apex` — 11 Tools)

- **OS State:** `jarvis_live_status(kind='workspaces'|'downloads'|'media'|'tabs'|'system')`
- **Hyprland / Wayland Hands:** `jarvis_switch_workspace`, `jarvis_move_window`, `jarvis_launch_app`, `jarvis_desktop_act` (`click`, `double_click`, `right_click`, `key`, `type`, `close_window`, `play_media`), `jarvis_media_control`
- **Eyes:** `jarvis_perceive` (CDP → AT-SPI2 → RapidOCR), `jarvis_see_screen` (OS-grounded Gemini Flash with retry & privacy shield)
- **HUD, Timers & Async Work:** `jarvis_hud_card`, `jarvis_remind`, `jarvis_escalate_task` (queues multi-minute coding/research onto Hermes Kanban without blocking voice)

## Running & Managing Services

```bash
# Install dependencies into .venv
uv pip install --python .venv/bin/python -e .

# Active user services (3 total: jarvis-edge, jarvis-hud, hermes-gateway)
systemctl --user restart jarvis-edge jarvis-hud hermes-gateway
systemctl --user status jarvis-edge jarvis-hud

# Health checks
curl -s http://127.0.0.1:8651/health   # Pipecat voice + phone WS + session lock
curl -s http://127.0.0.1:8650/health   # Embedded multi-device wake arbiter
curl -s http://127.0.0.1:8642/health   # Hermes gateway

# Live logs
journalctl --user -u jarvis-edge -f
```

### Hyprland Keybind (Push-to-Wake)

```lua
o.bind("SUPER + ALT + V", "Jarvis Push-to-Wake",
  "bash -c 'printf \"{\\\"force\\\":true}\\n\" | socat - UNIX-CONNECT:/run/user/1000/jarvis/wake.sock'")
```

### Environment Overrides

| Variable | Default | Purpose |
|---|---|---|
| `JARVIS_VOICE_REASONING_EFFORT` | `high` | Reasoning effort sent to Hermes/Strata (`high`, `low`, `off`) |
| `JARVIS_STT_ENGINE` | `gemini` | `gemini` (real-time `gemini-transcribe-live-1` with local Moonshine fallback) or `moonshine` (100% offline) |
| `JARVIS_STT_DEADLINE_S` | `2.4` | Post-EOU cloud STT deadline before falling back to local Moonshine |
| `JARVIS_FOLLOWUP_SEC` | `10.0` | Hands-free conversational follow-up window after replies |
| `JARVIS_TTS_VOICE` | `Juniper` | Phonon 31M CPU TTS voice |

## Android Client Build & Install

```bash
cd android_client
./gradlew assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

## Verification

```bash
.venv/bin/python scripts/test_pipecat_voice.py
.venv/bin/python scripts/test_apex_overhaul.py
.venv/bin/python scripts/test_phase3_sentinel.py
```

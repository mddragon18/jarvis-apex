# Jarvis Apex — Next Plan

`jarvis-apex` is **June's real-time desktop body & multi-device voice mesh** (voice I/O, Quickshell HUD, Hyprland eyes/hands, shadow workspace, Sentinel). **Real June** (`~/.hermes/` on `:8642`) stays 100% autonomous — full skills, `gws` multi-account auth, `june-browser`, native `mnemosyne`, `cronjob`, `web`, and `browse` MCP.

---

## Live Baseline (Done & Verified)

- **Single brain (`http://127.0.0.1:8642`):** Retired `/p/jarvis` to `~/.hermes/profiles/.deleted/jarvis`. All clients (`hermes_runs_adapter`, `reflex_router`, `alert_router`, `livekit_worker`, `human_override`, `jarvis_doctor`) talk directly to real June with static `VOICE_CHANNEL_INSTRUCTIONS` and per-request `model_options: {"reasoning": {"enabled": false}}` (~1.3–2.6s warm turns at 95–100% Strata KV cache hit; desktop/CLI/Discord stays `reasoning_effort: high`).
- **Slim 22-tool `jarvis_apex` MCP** registered in `~/.hermes/config.yaml`: eyes/overlay (`jarvis_perceive`, `jarvis_see_screen`, `jarvis_annotate`, `jarvis_locate_and_annotate`, `jarvis_clear_overlay`, `jarvis_watch_screen`, `jarvis_list_watchers`, `jarvis_cancel_watcher`), Hyprland hands (`jarvis_switch_workspace`, `jarvis_move_window`, `jarvis_launch_app`, `jarvis_desktop_act`, `jarvis_media_control`, `jarvis_undo`), shadow workbench (`jarvis_shadow_exec`, `jarvis_shadow_summon`, `jarvis_shadow_banish`, `jarvis_shadow_peek`), HUD/timeline/timers (`jarvis_hud_card`, `jarvis_live_status`, `jarvis_recent_context`, `jarvis_remind`). Removed duplicate `jarvis_life/` Google/web knockoffs, `delegate_to_june`, and `agy` MCP tools.
- **Sentinel (`jarvis-sentinel.service`):** Polls June's live `gws` CLI directly (0 LLM) for Calendar/Gmail (`_run_gws_json` strips keyring banner), ignores zombie watchers, and uses `MemorySwapMax=0` + `CPUAffinity=12-15` across all 6 `jarvis-*` daemons.
- **Voice I/O (`jarvis-edge.service`):**
  - **STT:** `gemini-transcribe-live-1` (`v1beta` WebSocket, Unlimited RPM/RPD, 50K TPM, `mode="SMART"`, 600ms trailing silence finalization fix, ~1.16s smoke test) with automatic local `parakeet-tdt-0.6b-v2-int8` offline fallback.
  - **TTS:** Female **`Juniper`** voice on Phonon 31M (`JARVIS_TTS_VOICE` env override; alternates: `Zoey`, `Harper`, `Everly`, `Maeve`, `Freya`).
  - **Memory:** `jarvis-edge` dropped from `1.70 GiB` → `~644 MiB` RAM, `0 MB` swap.
  - **Safety:** `Esc × 2` stops real June (`:8642`) and rotates to a fresh `june-voice-*` session via `_rotate_fresh_after_panic()`.
- **Tailnet hub live:** `serpent` (`100.114.72.57`), `nothing-phone-4a-pro` (`100.86.18.121`), `viper` (`100.121.175.59`), `jarvis-arbiter.service` (`:8650`), `livekit-server.service` (`wss://serpent.peacock-skink.ts.net:7443`), `herald-push`.

---

## Phase A — Nothing Phone 4a Pro Voice Client (~15 min)

Target device (connected over ADB): **`A069P` / `FroggerProIND`**, Android 17 (API 37), `arm64-v8a`, ADB serial `003277645000711`.

1. Install Android SDK platform-35 + build-tools using the installed **Android CLI** plugin (`antigravity-plugins-official/plugin/android-cli-plugin`).
2. Finish `android_client/app/src/main/java/dev/jarvis/apex/JarvisWakeService.kt`:
   - Wire local `openWakeWord` ONNX inference inside `captureLoop()` (keeping `AudioSource.MIC` + `AudioManager.MODE_NORMAL` so CMF Buds 2 Plus stay in AAC stereo; 0 kbps idle; screen-off operation with Nothing OS Battery = **Unrestricted**).
   - Add a **Default Digital Assistant** (`ASSIST` / `VoiceInteractionService`) hook so **Power-button long-press** and **CMF Buds 2 Plus pinch-and-hold** wake June with 0% idle battery drain.
   - Wire LiveKit audio publish/subscribe to `wss://serpent.peacock-skink.ts.net:7443` after winning `http://100.114.72.57:8650/wake-claim`.
   - Add a Quick Settings tile to toggle hands-free listening on/off.
3. Build debug APK and `adb install` onto `003277645000711`.
4. Verify live end-to-end: say a command on the phone → Tailscale → `:8650` wake election → LiveKit → `serpent` (`gemini-transcribe-live-1` → real June → `Juniper` TTS) → reply plays on phone/CMF Buds.

---

## Phase B — Custom `"Hey June"` Wake Word (`hey_june.onnx`, ~30–40 min)

1. Train a custom `hey_june.onnx` model via `openWakeWord` / `microWakeWord` synthetic training on `serpent`'s RTX 3060.
2. Drop the same `hey_june.onnx` onto `serpent`, `viper`, and `android_client/app/src/main/assets/` so all three devices wake identically on `"Hey June"`.

---

## Phase C — `viper` Laptop Edge Pairing (~5 min once online)

1. Start the thin edge client on `viper` (`100.121.175.59`) pointing at `http://100.114.72.57:8650` and `wss://serpent.peacock-skink.ts.net:7443`:
   `python -m jarvis_audio.wake_arbiter --edge --device-id viper --arbiter-url http://100.114.72.57:8650`
2. Verify 3-way 100ms wake election (`serpent` vs `viper` vs `nothing-phone-4a-pro`) picks exactly 1 winner.

---

## Phase D — Later / Polish Backlog

- **Desktop Mic (`serpent`):** The `AB13X` USB dongle mic is far-field muffled (`-35` to `-44 dB` raw, forcing `12–18x` gain — no clip-on mic). Upgrade to a real USB cardioid desk mic (Fifine / Maono / Seiren Mini) or a 4-mic far-field beamforming array (ReSpeaker USB 4-Mic / Jabra Speak).
- **STT Polish (`jarvis_audio/stt_engine.py`):**
  - Trim `GeminiTranscribeLiveEngine` `custom_vocabulary` from ~160 `.desktop` app names down to ~25 core terms (stops muffled audio snapping to `"Omacut"` / `"WhatsApp"`).
  - Optional persistent WebSocket session to cut per-turn STT latency from ~1.16s → ~350–500 ms.
- **Quickshell HUD Overhaul (`quickshell_hud/DynamicIsland.qml`):** Scale up pill dimensions, typography, SmartCards, and spacing so it's larger and actually readable from desk distance.
- **CDP Health Warning Cleanup:** Relabel/remove the misleading `brave_cdp :9223` warning in `scripts/jarvis_doctor.py` and `jarvis_brain/sentinel.py` (`:9223` belongs to June's on-demand `june-browser`; Brave Origin uses June's `browse` MCP extension).
- **Pre-existing test assertion:** Update `scripts/test_wave2_brain.py:333` (`"Session rotated"` → `[Continuity: ...]`).

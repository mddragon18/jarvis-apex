# Jarvis Apex — Project State

`jarvis-apex` is **June's real-time desktop body & multi-device voice mesh** (voice I/O, Quickshell HUD, Hyprland eyes/hands, shadow workspace, Sentinel, Android edge client). **Real June** (`~/.hermes/` on `:8642`) stays 100% autonomous — full skills, `gws` multi-account auth, `june-browser`, native `mnemosyne`, `cronjob`, `web`, and `browse` MCP.

*Updated: 2026-12-21*

---

## Live & Verified

### Brain, MCP & Sentinel (`serpent`)
- **Single brain (`http://127.0.0.1:8642`):** Retired `/p/jarvis` to `~/.hermes/profiles/.deleted/jarvis`. All clients (`hermes_runs_adapter`, `reflex_router`, `alert_router`, `livekit_worker`, `human_override`, `jarvis_doctor`) talk directly to real June with static `VOICE_CHANNEL_INSTRUCTIONS` and per-request `model_options: {"reasoning": {"enabled": false}}` (~1.3–2.6s warm turns at 95–100% Strata KV cache hit; desktop/CLI/Discord stays `reasoning_effort: high`).
- **Slim 22-tool `jarvis_apex` MCP** registered in `~/.hermes/config.yaml`: eyes/overlay (`jarvis_perceive`, `jarvis_see_screen`, `jarvis_annotate`, `jarvis_locate_and_annotate`, `jarvis_clear_overlay`, `jarvis_watch_screen`, `jarvis_list_watchers`, `jarvis_cancel_watcher`), Hyprland hands (`jarvis_switch_workspace`, `jarvis_move_window`, `jarvis_launch_app`, `jarvis_desktop_act`, `jarvis_media_control`, `jarvis_undo`), shadow workbench (`jarvis_shadow_exec`, `jarvis_shadow_summon`, `jarvis_shadow_banish`, `jarvis_shadow_peek`), HUD/timeline/timers (`jarvis_hud_card`, `jarvis_live_status`, `jarvis_recent_context`, `jarvis_remind`).
- **Sentinel (`jarvis-sentinel.service`):** Polls June's live `gws` CLI directly (0 LLM) for Calendar/Gmail (`_run_gws_json` strips keyring banner), ignores zombie watchers, and enforces `MemorySwapMax=0` + `CPUAffinity=12-15` across all 6 `jarvis-*` daemons.

### Desktop Voice I/O & Tailnet Mesh
- **Tailnet hub:** `serpent` (`100.114.72.57`), `nothing-phone-4a-pro` (`100.86.18.121`), `viper` (`100.121.175.59`), `jarvis-arbiter.service` (`:8650`), `livekit-server.service` (`wss://serpent.peacock-skink.ts.net:7443`), `herald-push`.
- **Desktop STT (`jarvis-edge.service`):** `gemini-transcribe-live-1` (`v1beta` WebSocket, `mode="SMART"`, 600ms trailing silence finalization) with automatic local `parakeet-tdt-0.6b-v2-int8` offline fallback.
- **TTS:** Female **`Juniper`** voice on Phonon 31M (`JARVIS_TTS_VOICE` env override; alternates: `Zoey`, `Harper`, `Everly`, `Maeve`, `Freya`).
- **Safety:** `Esc × 2` stops real June (`:8642`) and rotates to a fresh `june-voice-*` session via `_rotate_fresh_after_panic()`.
- **LiveKit remote bridge (`jarvis_brain/local_voice_session.py`):**
  - Serializes remote turns (`turn_lock` + `tts_lock`), tracks one audio consumer per participant (cancelling stale tracks), drops echo frames while June is active, and guards `audio_src.capture_frame()` against closed rooms.
  - Streams live local **Parakeet** partial transcripts (~320ms partials, ~80ms finalization) and real-time JSON state (`listening`, `thinking`, `speaking`, `done`, `transcript`, `tool`, `reply`) over the LiveKit data channel (`event_sink_cb`).

### Custom `"Hey June"` Wake Word (`hey_june.onnx`)
- Trained via [train_hey_june.py](scripts/train_hey_june.py) on CPU (0 MiB VRAM, isolated `/tmp/oww-train-venv`) using 795 multi-accent training clips (15 voices across IN/US/UK/AU/CA/IE, augmented with speed/pitch jitter, reverb, low-pass EQ, loudness, pink/white noise) → 2,820 positive / 9,259 negative windows.
- Validated on 4 unseen voices (`Brian`, `Ava`, `Libby`, `NeerjaExpressive`) at `thr=0.50`:
  - `pos_TPR`: `49/60` (`81.7%`; `91.7%` at `thr=0.35`)
  - `noise_FPR`: `0/20` (`0.0%`)
  - `hard_neg_FPR`: `5/72` (`6.9%` — only `"Hey Jude"`, `"Hey Jim"`, `"Hey Julie"` crossed `0.50`; 0 on `"Hey Jarvis"`, `"Hey Google"`, `"Hey Siri"`, `"In June"`, `"Last June"`, `"Next June"`, `"Hey dude"`, `"Stay tuned"`).
- Exported as a single self-contained `1.67 MiB` ONNX file (`x.1 [1, 16, 96]` → `score [1, 1]`).
- Deployed identically to:
  - `serpent`: `/home/md/.local/share/jarvis/models/wakeword/hey_june.onnx` (`WakeWordEngine` in `jarvis_audio/wake_arbiter.py` prefers `hey_june.onnx`, falls back to `hey_jarvis_v0.1.onnx`).
  - Android: `android_client/app/src/main/assets/hey_june.onnx` (gitignored `*.onnx`; `OpenWakeWordEngine.kt` prefers `hey_june.onnx`).

### Nothing Phone 4a Pro Client (`android_client/`)
Installed and verified on **`A069P` / `FroggerProIND`** (Android 17 / API 37, `arm64-v8a`, ADB `003277645000711`):
- **Core engine & service:**
  - `OpenWakeWordEngine.kt` — bit-exact openWakeWord ONNX pipeline (`int16→float32`, `x / 10 + 2` mel scaling, 76-frame mel + 16-frame embedding rolling buffers, prefers `hey_june.onnx`).
  - `JarvisWakeService.kt` — `AudioSource.MIC` + `AudioManager.MODE_NORMAL` (keeps CMF Buds 2 Plus in stereo A2DP), `AudioType.MediaAudioType()` for LiveKit playback (`STREAM_MUSIC`), releases local `AudioRecord` during LiveKit turns, auto-disconnects `1.5s` after `done` with a `45s` inactivity watchdog, clears stale transcript/reply on new wakes, and exposes ongoing notification `8650` (`Talk now` / `Pause`).
  - Whitelisted in battery optimization (`deviceidle whitelist +dev.jarvis.apex`).
- **Assistant overlay & hooks:**
  - `JuneVoiceInteractionService.kt` & `JuneVoiceInteractionSessionService.kt` — bound as the Default Digital Assistant. Renders a native floating `VoiceInteractionSession.onCreateContentView()` bottom sheet (never opens `MainActivity`) with thin `3dp` voice-level bar, `20sp` live Parakeet transcript, `17sp` reply, and borderless `Stop` / `Close` actions.
  - `JuneVoiceInteractionService.showOverlayForWakeWord()` automatically pops up the floating sheet on hands-free `"Hey June"` wakes (guarded with `EXTRA_FROM_WAKE_WORD` to avoid duplicate wake claims).
  - `JuneAssistActivity.kt` — truly translucent fallback (`@android:style/Theme.Translucent.NoTitleBar`, `showWhenLocked`, `turnScreenOn`) registered for `ASSIST`, `VOICE_COMMAND`, and `VOICE_SEARCH_HANDS_FREE` (CMF Buds pinch-and-hold).
  - `JuneTileService.kt` — Quick Settings tile synced to Armed/Paused (toggling OFF releases `AudioRecord` cleanly to clear Android's green mic dot and drop idle mic draw to 0%; Power-hold and CMF Buds pinch still work when paused).
- **App UI (`MainActivity.kt`):** Clean, pill-free, `text · text`-free OLED layout with `June` title + plain status line, open-canvas live transcript/reply, `Hands-free wake` switch, full-width `Talk` / `Stop` button, and plain `Details` diagnostics view.
- **Note on Android green mic dot:** Hands-free ONNX wake uses standard `AudioRecord` (0 kbps leaves phone while idle). Eliminating the indicator requires privileged `CAPTURE_AUDIO_HOTWORD` + Qualcomm DSP SoundModel signed with the OEM's private platform key — not possible on stock Android. Everyday option: keep `Hands-free wake` OFF and use Power-hold / CMF Buds pinch, or toggle the Quick Settings tile when hands-free is wanted.
- **Gradle build:** SDK `platforms/android-35`, `build-tools/35.0.0`, Gradle `8.9` wrapper, JitPack repo for LiveKit `audioswitch`, IPv4 flag in `gradle.properties`.

---

## Remaining Backlog
- **`viper` (`100.121.175.59`) laptop edge pairing:** Start `python -m jarvis_audio.wake_arbiter --edge --device-id viper --arbiter-url http://100.114.72.57:8650`, deploy `hey_june.onnx`, and verify 3-way 100ms wake election (`serpent` vs `viper` vs `nothing-phone-4a-pro`).
- **Desktop mic (`serpent`):** Replace the muffled far-field `AB13X` USB dongle (`-35` to `-44 dB` raw, forcing `12–18x` gain) with a real USB cardioid desk mic or beamforming array. Also consider raising `serpent`'s wake VAD floor so quiet room murmurs don't trigger `18x`-gain false wakes.
- **STT polish (`jarvis_audio/stt_engine.py`):** Trim `GeminiTranscribeLiveEngine` `custom_vocabulary` (~160 → ~25 core terms) and optionally keep a persistent WebSocket session to cut desktop turn latency.
- **Quickshell HUD (`quickshell_hud/DynamicIsland.qml`):** Scale up pill dimensions, typography, SmartCards, and spacing for desk-distance readability.
- **Minor cleanups:** Relabel/remove misleading `brave_cdp :9223` warning in `scripts/jarvis_doctor.py` and `jarvis_brain/sentinel.py`; update stale assertion in `scripts/test_wave2_brain.py:333` (`"Session rotated"` → `[Continuity: ...]`).

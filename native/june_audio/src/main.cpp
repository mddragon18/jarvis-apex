#include <unistd.h>

#include <csignal>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "aec_engine.hpp"
#include "onnx_engines.hpp"
#include "pipewire_io.hpp"
#include "preamp.hpp"
#include "protocol.hpp"
#include "ring_buffer.hpp"
#include "server.hpp"
#include "turn_engine.hpp"

namespace {

std::atomic<bool> g_stop{false};

void handle_signal(int) {
    g_stop.store(true, std::memory_order_release);
}

long read_rss_kb() {
    std::ifstream f("/proc/self/statm");
    long size = 0, resident = 0;
    if (f >> size >> resident) {
        return resident * (::sysconf(_SC_PAGESIZE) / 1024);
    }
    return 0;
}

std::string get_arg(int argc, char** argv, const std::string& flag, const std::string& def) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (flag == argv[i]) return argv[i + 1];
    }
    return def;
}

bool has_flag(int argc, char** argv, const std::string& flag) {
    for (int i = 1; i < argc; ++i) {
        if (flag == argv[i]) return true;
    }
    return false;
}

}  // namespace

int main(int argc, char** argv) {
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);
    std::signal(SIGPIPE, SIG_IGN);

    const std::string sock_path = get_arg(argc, argv, "--socket", "/run/user/1000/jarvis/audio.sock");
    const std::string ort_lib   = get_arg(
        argc, argv, "--ort-lib",
        "/home/md/Projects/jarvis-apex/.venv/lib/python3.12/site-packages/onnxruntime/capi/libonnxruntime.so.1.32.0");
    const std::string wake_dir  = get_arg(argc, argv, "--wake-dir", "/home/md/.local/share/jarvis/models/wakeword");
    const std::string silero    = get_arg(
        argc, argv, "--silero",
        "/home/md/Projects/jarvis-apex/.venv/lib/python3.12/site-packages/pipecat/audio/vad/data/silero_vad.onnx");
    const std::string smart_turn_path = get_arg(
        argc, argv, "--smart-turn",
        "/home/md/Projects/jarvis-apex/.venv/lib/python3.12/site-packages/pipecat/audio/turn/smart_turn/data/smart-turn-v3.2-cpu.onnx");
    const std::string calib_path   = get_arg(argc, argv, "--calibration", "/home/md/.local/share/jarvis/mic_calibration.json");
    const std::string capture_node = get_arg(argc, argv, "--capture-node", "default");
    const bool        no_aec       = has_flag(argc, argv, "--no-aec");

    try {
        june::OrtRuntime ort(ort_lib);
        june::SileroVadEngine vad(ort, silero);
        june::OpenWakeWordEngine wake(
            ort,
            wake_dir + "/melspectrogram.onnx",
            wake_dir + "/embedding_model.onnx",
            wake_dir + "/hey_june.onnx");
        june::SmartTurnV3Engine smart_turn(ort, smart_turn_path, /*intra_threads=*/2);
        june::DeskMicPreAmp preamp(calib_path);
        june::WebRtcAecEngine aec;
        aec.set_enabled(!no_aec);
        june::AmbientPcmRing ambient_ring(16000 * 180);  // 180s zero-copy ring (~5.76 MB)

        std::unique_ptr<june::AudioIpcServer> ipc;
        std::unique_ptr<june::PipeWireDuplex> pw;
        std::unique_ptr<june::TurnEngine> engine;

        auto send_evt = [&](june::MsgType t, uint16_t ch, const void* data, uint32_t len) {
            if (ipc) ipc->send_event(t, ch, data, len);
        };

        auto abort_play = [&](uint16_t fade_ms) {
            if (pw) pw->abort_playback(fade_ms);
        };

        engine = std::make_unique<june::TurnEngine>(vad, wake, smart_turn, preamp, aec, ambient_ring, send_evt, abort_play);
        engine->set_external_aec(no_aec);

        pw = std::make_unique<june::PipeWireDuplex>(
            capture_node,
            [&](const int16_t* pcm24, size_t n) { aec.feed_render_24k(pcm24, n); },
            [&]() { send_evt(june::MsgType::EVT_PLAYBACK_IDLE, 0, nullptr, 0); });

        ipc = std::make_unique<june::AudioIpcServer>(
            sock_path,
            [&](june::MsgType type, uint16_t ch, const uint8_t* data, uint32_t len) {
                switch (type) {
                    case june::MsgType::CMD_SET_STATE:
                        if (len >= sizeof(june::SetStatePayload)) {
                            june::SetStatePayload sp{};
                            std::memcpy(&sp, data, sizeof(sp));
                            engine->set_device_state(static_cast<june::DeviceState>(sp.state), sp.followup_ms);
                        }
                        break;
                    case june::MsgType::CMD_FORCE_CAPTURE:
                        pw->abort_playback(12);
                        engine->trigger_forced_capture();
                        break;
                    case june::MsgType::CMD_DISMISS:
                        pw->abort_playback(12);
                        engine->dismiss_desktop();
                        break;
                    case june::MsgType::CMD_PLAY_PCM24:
                        if (len >= 2) {
                            pw->enqueue_playback_24k(reinterpret_cast<const int16_t*>(data), len / 2);
                        }
                        break;
                    case june::MsgType::CMD_ABORT_PLAYBACK: {
                        uint16_t fade_ms = 12;
                        if (len >= 2) std::memcpy(&fade_ms, data, 2);
                        pw->abort_playback(fade_ms);
                        break;
                    }
                    case june::MsgType::CMD_SET_CAPTURE_NODE:
                        if (len >= 1) {
                            const uint8_t sink_mode = data[0];
                            const std::string node(reinterpret_cast<const char*>(data + 1), len - 1);
                            engine->set_sink_mode(sink_mode);
                            pw->set_capture_target(node);
                            std::cerr << "[june-audio] capture target -> " << node
                                      << " (sink_mode=" << static_cast<int>(sink_mode)
                                      << ", internal_aec3=" << aec.enabled() << ")\n";
                        }
                        break;
                    case june::MsgType::CMD_PHONE_START: {
                        const bool fu = (len >= 1 && data[0] != 0);
                        engine->phone_start(ch, fu);
                        break;
                    }
                    case june::MsgType::CMD_PHONE_PCM16:
                        if (len >= 2) {
                            engine->phone_feed_pcm16(ch, reinterpret_cast<const int16_t*>(data), len / 2);
                        }
                        break;
                    case june::MsgType::CMD_PHONE_END:
                        engine->phone_end(ch);
                        break;
                    case june::MsgType::CMD_PHONE_CANCEL:
                        engine->phone_cancel(ch);
                        break;
                    case june::MsgType::CMD_SNAPSHOT_AMBIENT: {
                        uint32_t secs = 30;
                        if (len >= 4) std::memcpy(&secs, data, 4);
                        if (secs > 180) secs = 180;
                        auto snap = ambient_ring.snapshot_last(static_cast<size_t>(secs) * 16000);
                        send_evt(june::MsgType::EVT_AMBIENT_DUMP, 0, snap.data(),
                                 static_cast<uint32_t>(snap.size() * sizeof(int16_t)));
                        break;
                    }
                    case june::MsgType::CMD_PING: {
                        std::ostringstream oss;
                        oss << "{\"ok\":true,\"engine\":\"june-audio-cpp20\",\"ort\":\"" << ort.version()
                            << "\",\"rss_kb\":" << read_rss_kb()
                            << ",\"aec3\":" << (aec.enabled() ? "true" : "false")
                            << ",\"sink_mode\":" << static_cast<int>(engine->sink_mode())
                            << ",\"preamp_gain\":" << preamp.gain()
                            << ",\"avg_frame_us\":" << engine->avg_frame_us()
                            << ",\"last_smart_turn_ms\":" << engine->last_smart_turn_ms()
                            << ",\"frames\":" << engine->frames_processed()
                            << ",\"ambient_sec\":" << (ambient_ring.size_samples() / 16000.0)
                            << ",\"capture_node\":\"" << pw->capture_target() << "\"}";
                        const std::string j = oss.str();
                        send_evt(june::MsgType::EVT_PONG, 0, j.data(), static_cast<uint32_t>(j.size()));
                        break;
                    }
                    default:
                        break;
                }
            });

        std::cerr << "[june-audio] Native C++20 engine ready | ORT=" << ort.version()
                  << " | AEC3=" << (aec.enabled() ? "ON" : "OFF")
                  << " | gain=" << preamp.gain() << "x"
                  << " | RSS=" << (read_rss_kb() / 1024.0) << " MB"
                  << " | sock=" << sock_path << "\n";

        // Dedicated real-time DSP loop: drains PipeWire capture ring -> AEC3 -> 512-sample frames -> TurnEngine
        std::vector<int16_t> raw_chunk(1024);
        std::vector<int16_t> aec_out(2048);
        std::vector<int16_t> frame_accum;
        frame_accum.reserve(2048);

        while (!g_stop.load(std::memory_order_acquire)) {
            const size_t got = pw->pop_capture(raw_chunk.data(), raw_chunk.size());
            if (got == 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(4));
                continue;
            }
            const size_t n_clean = aec.process_capture_16k(raw_chunk.data(), got, aec_out.data());
            if (n_clean > 0) {
                frame_accum.insert(frame_accum.end(), aec_out.data(), aec_out.data() + n_clean);
                while (frame_accum.size() >= june::TurnEngine::kFrameSamples) {
                    engine->process_desktop_frame_512(frame_accum.data());
                    frame_accum.erase(frame_accum.begin(), frame_accum.begin() + june::TurnEngine::kFrameSamples);
                }
            }
        }

        std::cerr << "[june-audio] Shutting down cleanly...\n";
        ipc->stop();
        pw->stop();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[june-audio] FATAL: " << e.what() << "\n";
        return 1;
    }
}

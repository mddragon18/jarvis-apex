#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "aec_engine.hpp"
#include "onnx_engines.hpp"
#include "preamp.hpp"
#include "whisper_mel.hpp"

static long read_rss_kb() {
    std::ifstream f("/proc/self/statm");
    long size = 0, resident = 0;
    if (f >> size >> resident) {
        return resident * (::sysconf(_SC_PAGESIZE) / 1024);
    }
    return 0;
}

int main(int argc, char** argv) {
    const std::string ort_lib =
        "/home/md/Projects/jarvis-apex/.venv/lib/python3.12/site-packages/onnxruntime/capi/libonnxruntime.so.1.32.0";
    const std::string wake_dir = "/home/md/.local/share/jarvis/models/wakeword";
    const std::string silero_path =
        "/home/md/Projects/jarvis-apex/.venv/lib/python3.12/site-packages/pipecat/audio/vad/data/silero_vad.onnx";
    const std::string st_path =
        "/home/md/Projects/jarvis-apex/.venv/lib/python3.12/site-packages/pipecat/audio/turn/smart_turn/data/smart-turn-v3.2-cpu.onnx";

    // Optional parity dump mode: `--parity <input_f32_bin> <out_mel_bin>`
    const bool parity_mode = (argc >= 4 && std::string(argv[1]) == "--parity");

    june::OrtRuntime ort(ort_lib);
    june::SileroVadEngine vad(ort, silero_path);
    june::OpenWakeWordEngine wake(
        ort,
        wake_dir + "/melspectrogram.onnx",
        wake_dir + "/embedding_model.onnx",
        wake_dir + "/hey_june.onnx");
    june::SmartTurnV3Engine st(ort, st_path, 2);
    june::DeskMicPreAmp preamp;
    june::WebRtcAecEngine aec;

    if (parity_mode) {
        std::ifstream ifs(argv[2], std::ios::binary);
        std::vector<float> audio(128000);
        ifs.read(reinterpret_cast<char*>(audio.data()), audio.size() * sizeof(float));

        std::vector<float> mel(80 * 800);
        auto t0 = std::chrono::steady_clock::now();
        st.mel().compute(audio.data(), audio.size(), mel.data(), true);
        double mel_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        auto t1 = std::chrono::steady_clock::now();
        float prob = st.predict_float(audio.data(), audio.size());
        double st_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();

        std::ofstream ofs(argv[3], std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(mel.data()), mel.size() * sizeof(float));

        // Also run Silero VAD on first 512 int16 samples converted from audio
        std::vector<int16_t> pcm512(512);
        for (int i = 0; i < 512; ++i) {
            pcm512[i] = static_cast<int16_t>(std::clamp(audio[i] * 32768.0f, -32768.0f, 32767.0f));
        }
        june::SileroVadState vst{};
        float vad_p = vad.prob_frame(pcm512.data(), vst);

        std::cout << std::fixed << std::setprecision(6)
                  << "{\"mel_ms\":" << mel_ms
                  << ",\"smart_turn_ms\":" << st_ms
                  << ",\"smart_turn_prob\":" << prob
                  << ",\"vad_prob\":" << vad_p
                  << ",\"rss_mb\":" << (read_rss_kb() / 1024.0) << "}\n";
        return 0;
    }

    // Synthetic 8s harmonic speech-like test signal
    std::vector<float> audio_f(128000);
    std::vector<int16_t> audio_i(128000);
    for (int i = 0; i < 128000; ++i) {
        const float t = static_cast<float>(i) / 16000.0f;
        const float v = 0.25f * std::sin(2.0f * 3.14159265f * 220.0f * t)
                      + 0.15f * std::sin(2.0f * 3.14159265f * 440.0f * t)
                      + 0.08f * std::sin(2.0f * 3.14159265f * 880.0f * t);
        audio_f[i] = v;
        audio_i[i] = static_cast<int16_t>(v * 32767.0f);
    }

    // Warmup
    std::vector<float> mel_out(80 * 800);
    st.mel().compute(audio_f.data(), audio_f.size(), mel_out.data(), true);
    volatile float warm_p = st.predict_float(audio_f.data(), audio_f.size());
    (void)warm_p;

    // 1. PreAmp (1000 frames)
    int16_t pre_out[512];
    float rdb = 0, pdb = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 1000; ++i) preamp.apply(audio_i.data(), pre_out, 512, rdb, pdb);
    double preamp_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 1000.0;

    // 2. WebRTC AEC3 (1000 x 10ms duplex frames)
    int16_t render24[240]{};
    int16_t cap16[160]{};
    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 1000; ++i) {
        aec.feed_render_24k(render24, 240);
        aec.process_capture_16k(audio_i.data(), 160, cap16);
    }
    double aec_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 1000.0;

    // 3. Silero VAD v5 (500 x 32ms frames)
    june::SileroVadState vst{};
    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 500; ++i) vad.prob_frame(audio_i.data() + (i % 200) * 512, vst);
    double vad_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 500.0;

    // 4. OpenWakeWord (100 x 80ms frames)
    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 100; ++i) wake.predict_frame(audio_i.data() + (i % 90) * 1280);
    double oww_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 100.0;

    // 5. C++20 Whisper Log-Mel (50 runs x 8s audio)
    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 50; ++i) st.mel().compute(audio_f.data(), audio_f.size(), mel_out.data(), true);
    double mel_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 50.0;

    // 6. Full Smart Turn v3.2 (20 runs)
    float last_prob = 0.0f;
    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 20; ++i) last_prob = st.predict_float(audio_f.data(), audio_f.size());
    double st_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 20.0;

    std::cout << std::fixed << std::setprecision(3)
              << "{\"preamp_us\":" << preamp_us
              << ",\"aec3_10ms_us\":" << aec_us
              << ",\"silero_vad_us\":" << vad_us
              << ",\"oww_80ms_ms\":" << oww_ms
              << ",\"whisper_mel_8s_ms\":" << mel_ms
              << ",\"smart_turn_full_ms\":" << st_ms
              << ",\"smart_turn_prob\":" << last_prob
              << ",\"rss_mb\":" << (read_rss_kb() / 1024.0) << "}\n";
    return 0;
}

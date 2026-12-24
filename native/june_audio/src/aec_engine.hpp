#pragma once

#include <atomic>
#include <cstdint>
#include <cstring>
#include <mutex>

#include "modules/audio_processing/include/audio_processing.h"

namespace june {

// Real-time WebRTC AEC3 + High-Pass Filter + Moderate Noise Suppression.
// Accepts 24 kHz TTS playback chunks (resampled 3:2 -> 16 kHz) as the reverse/render
// reference stream and cancels June's own speaker bleed from the 16 kHz desktop mic stream.
class WebRtcAecEngine {
public:
    static constexpr int kRate16k    = 16000;
    static constexpr int kFrame10ms  = 160;   // 10 ms @ 16 kHz
    static constexpr int kRender24k  = 240;   // 10 ms @ 24 kHz

    WebRtcAecEngine() {
        apm_ = rtc::scoped_refptr<webrtc::AudioProcessing>(webrtc::AudioProcessingBuilder().Create());
        webrtc::AudioProcessing::Config cfg;
        cfg.echo_canceller.enabled = true;
        cfg.echo_canceller.mobile_mode = false;
        cfg.echo_canceller.enforce_high_pass_filtering = true;
        cfg.high_pass_filter.enabled = true;
        cfg.noise_suppression.enabled = true;
        cfg.noise_suppression.level = webrtc::AudioProcessing::Config::NoiseSuppression::kModerate;
        cfg.gain_controller1.enabled = false;
        cfg.gain_controller2.enabled = false;
        apm_->ApplyConfig(cfg);
        apm_->Initialize();
    }

    void set_enabled(bool en) noexcept { enabled_.store(en, std::memory_order_relaxed); }
    bool enabled() const noexcept { return enabled_.load(std::memory_order_relaxed); }

    // Feed 24 kHz mono PCM16 render samples (e.g. TTS playback) -> resamples 3:2 -> 16 kHz
    // and passes every 10ms (160 samples) to WebRTC AEC3 `ProcessReverseStream`.
    void feed_render_24k(const int16_t* pcm24, size_t n_samples) {
        if (!enabled_.load(std::memory_order_relaxed) || !pcm24 || n_samples == 0) return;

        std::lock_guard<std::mutex> lk(mu_);
        size_t pos = 0;
        while (pos < n_samples) {
            const size_t need = kRender24k - render_24k_fill_;
            const size_t take = std::min(need, n_samples - pos);
            std::memcpy(render_24k_buf_ + render_24k_fill_, pcm24 + pos, take * sizeof(int16_t));
            render_24k_fill_ += take;
            pos += take;

            if (render_24k_fill_ == kRender24k) {
                int16_t render16[kFrame10ms];
                resample_24k_to_16k_10ms(render_24k_buf_, render16);
                const webrtc::StreamConfig sc(kRate16k, 1, false);
                apm_->ProcessReverseStream(render16, sc, sc, render16);
                render_24k_fill_ = 0;
            }
        }
    }

    // Process 16 kHz mono capture samples through AEC3 + HPF + NS in 10ms (160-sample) chunks.
    // Buffers any partial remainder cleanly across 32ms (512-sample) frames.
    // Returns number of processed samples written to `out` (always multiple of 160 or equal to n if bypassed).
    size_t process_capture_16k(const int16_t* in, size_t n, int16_t* out, int stream_delay_ms = 35) {
        if (!enabled_.load(std::memory_order_relaxed)) {
            std::memcpy(out, in, n * sizeof(int16_t));
            return n;
        }

        std::lock_guard<std::mutex> lk(mu_);
        size_t written = 0;
        size_t pos = 0;
        const webrtc::StreamConfig sc(kRate16k, 1, false);

        while (pos < n) {
            const size_t need = kFrame10ms - cap_fill_;
            const size_t take = std::min(need, n - pos);
            std::memcpy(cap_buf_ + cap_fill_, in + pos, take * sizeof(int16_t));
            cap_fill_ += take;
            pos += take;

            if (cap_fill_ == kFrame10ms) {
                apm_->set_stream_delay_ms(stream_delay_ms);
                apm_->ProcessStream(cap_buf_, sc, sc, out + written);
                written += kFrame10ms;
                cap_fill_ = 0;
            }
        }
        return written;
    }

private:
    // Exact 3:2 downsampler (240 samples @ 24kHz -> 160 samples @ 16kHz) with linear interpolation + anti-alias average
    static void resample_24k_to_16k_10ms(const int16_t* in240, int16_t* out160) noexcept {
        // Every 3 input samples produce 2 output samples:
        //   out[2k]   = in[3k]
        //   out[2k+1] = (in[3k+1] + in[3k+2]) / 2
        for (int k = 0; k < 80; ++k) {
            const int i = 3 * k;
            out160[2 * k]     = in240[i];
            out160[2 * k + 1] = static_cast<int16_t>((static_cast<int32_t>(in240[i + 1]) + static_cast<int32_t>(in240[i + 2])) >> 1);
        }
    }

    rtc::scoped_refptr<webrtc::AudioProcessing> apm_;
    std::atomic<bool> enabled_{true};
    std::mutex        mu_;

    int16_t render_24k_buf_[kRender24k]{};
    size_t  render_24k_fill_{0};
    int16_t cap_buf_[kFrame10ms]{};
    size_t  cap_fill_{0};
};

}  // namespace june

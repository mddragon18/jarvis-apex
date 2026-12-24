#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <fstream>
#include <optional>
#include <string>
#include <vector>

namespace june {

inline float compute_rms_dbfs(const int16_t* pcm, size_t n) noexcept {
    if (!pcm || n == 0) return -90.0f;
    double sum_sq = 0.0;
    constexpr double inv = 1.0 / 32768.0;
    for (size_t i = 0; i < n; ++i) {
        const double v = static_cast<double>(pcm[i]) * inv;
        sum_sq += v * v;
    }
    const double rms = std::sqrt(sum_sq / static_cast<double>(n));
    if (rms < 1e-6) return -90.0f;
    return std::max(-90.0f, static_cast<float>(20.0 * std::log10(rms)));
}

// Exact C++20 port of `jarvis_audio.vad_preamp.DeskMicPreAmp`.
// Slew-limited stateful pre-amp with tanh soft-knee limiter above -1.5 dBFS.
class DeskMicPreAmp {
public:
    explicit DeskMicPreAmp(
        const std::string& calibration_path = "/home/md/.local/share/jarvis/mic_calibration.json",
        float target_dbfs = -18.0f,
        float min_gain = 6.0f,
        float max_gain = 18.0f,
        float max_slew_db_per_sec = 2.5f)
        : target_dbfs_(target_dbfs),
          min_gain_(min_gain),
          max_gain_(max_gain),
          max_slew_db_per_sec_(max_slew_db_per_sec) {
        float seed_speech_dbfs = -48.0f;
        float seed_gain = 10.0f;

        std::ifstream ifs(calibration_path);
        if (ifs.is_open()) {
            std::string body((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            if (auto v = parse_json_number(body, "speech_median_dbfs")) {
                seed_speech_dbfs = *v;
            } else if (auto v2 = parse_json_number(body, "speech_p90_dbfs")) {
                seed_speech_dbfs = *v2;
            }
            if (auto g = parse_json_number(body, "recommended_gain")) {
                seed_gain = *g;
            }
            if (auto amb = parse_json_number(body, "ambient_median_dbfs")) {
                ambient_dbfs_ = *amb;
            }
        } else {
            seed_gain = std::pow(10.0f, (target_dbfs_ - seed_speech_dbfs) / 20.0f);
        }

        gain_ = std::clamp(seed_gain, min_gain_, max_gain_);
        speech_p50_dbfs_ = seed_speech_dbfs;
    }

    void apply(const int16_t* in, int16_t* out, size_t n, float& raw_db, float& out_db) const noexcept {
        raw_db = compute_rms_dbfs(in, n);
        const float g = gain_;
        constexpr float kKnee = 28000.0f;
        constexpr float kInvKnee = 1.0f / kKnee;
        for (size_t i = 0; i < n; ++i) {
            const float boosted = static_cast<float>(in[i]) * g;
            const float limited = kKnee * std::tanh(boosted * kInvKnee);
            const float clamped = std::clamp(limited, -32768.0f, 32767.0f);
            out[i] = static_cast<int16_t>(clamped);
        }
        out_db = compute_rms_dbfs(out, n);
    }

    void update(float raw_dbfs, float vad_prob, float frame_sec = 0.032f) {
        if (vad_prob < 0.20f && raw_dbfs > -89.0f) {
            if (ambient_hist_.size() >= 150) ambient_hist_.pop_front();
            ambient_hist_.push_back(raw_dbfs);
            if (ambient_hist_.size() >= 10) {
                ambient_dbfs_ = compute_median(ambient_hist_);
            }
        } else if (vad_prob >= 0.50f && raw_dbfs > -85.0f) {
            if (voiced_hist_.size() >= 120) voiced_hist_.pop_front();
            voiced_hist_.push_back(raw_dbfs);
            if (voiced_hist_.size() >= 10) {
                speech_p50_dbfs_ = compute_median(voiced_hist_);
            }
        }

        if (frozen || vad_prob >= 0.35f || voiced_hist_.size() < 10) {
            return;
        }

        float desired_db = target_dbfs_ - speech_p50_dbfs_;
        const float max_ambient_safe_db = -42.0f - ambient_dbfs_;
        desired_db = std::min(desired_db, std::max(8.0f, max_ambient_safe_db));
        const float desired_gain = std::clamp(std::pow(10.0f, desired_db / 20.0f), min_gain_, max_gain_);

        const float cur_db = 20.0f * std::log10(std::max(gain_, 1e-3f));
        const float tgt_db = 20.0f * std::log10(std::max(desired_gain, 1e-3f));
        const float max_step = max_slew_db_per_sec_ * frame_sec;
        const float delta = std::clamp(tgt_db - cur_db, -max_step, max_step);
        gain_ = std::clamp(std::pow(10.0f, (cur_db + delta) / 20.0f), min_gain_, max_gain_);
    }

    float gain() const noexcept { return gain_; }
    float ambient_dbfs() const noexcept { return ambient_dbfs_; }
    void  set_gain(float g) noexcept { gain_ = std::clamp(g, min_gain_, max_gain_); }

    bool frozen{false};

private:
    static std::optional<float> parse_json_number(const std::string& text, const std::string& key) {
        const std::string needle = "\"" + key + "\"";
        const auto pos = text.find(needle);
        if (pos == std::string::npos) return std::nullopt;
        const auto colon = text.find(':', pos + needle.size());
        if (colon == std::string::npos) return std::nullopt;
        try {
            return std::stof(text.substr(colon + 1));
        } catch (...) {
            return std::nullopt;
        }
    }

    static float compute_median(const std::deque<float>& dq) {
        std::vector<float> tmp(dq.begin(), dq.end());
        const size_t mid = tmp.size() / 2;
        std::nth_element(tmp.begin(), tmp.begin() + mid, tmp.end());
        if (tmp.size() % 2 == 1) return tmp[mid];
        const float hi = tmp[mid];
        const float lo = *std::max_element(tmp.begin(), tmp.begin() + mid);
        return 0.5f * (lo + hi);
    }

    float target_dbfs_;
    float min_gain_;
    float max_gain_;
    float max_slew_db_per_sec_;
    float gain_{10.0f};
    float ambient_dbfs_{-70.0f};
    float speech_p50_dbfs_{-48.0f};
    std::deque<float> ambient_hist_;
    std::deque<float> voiced_hist_;
};

}  // namespace june

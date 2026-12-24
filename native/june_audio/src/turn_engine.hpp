#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <iostream>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "aec_engine.hpp"
#include "onnx_engines.hpp"
#include "preamp.hpp"
#include "protocol.hpp"
#include "ring_buffer.hpp"

namespace june {

class TurnEngine {
public:
    using SendEventFn     = std::function<void(MsgType type, uint16_t channel_id, const void* data, uint32_t len)>;
    using AbortPlaybackFn = std::function<void(uint16_t fade_ms)>;

    static constexpr int   kSampleRate            = 16000;
    static constexpr int   kFrameSamples          = 512;    // 32 ms @ 16 kHz
    static constexpr int   kOwwChunkSamples       = 1280;   // 80 ms @ 16 kHz
    static constexpr float kWakeThreshold         = 0.50f;
    static constexpr int   kBargeInConsecFrames   = 6;      // 192 ms sustained human speech
    static constexpr float kSmartTurnCheckSilMs   = 224.0f;
    static constexpr float kSmartTurnRecheckMs    = 320.0f;
    static constexpr float kStopSecsMs            = 2200.0f;
    static constexpr float kMaxCaptureSec         = 18.0f;
    static constexpr float kInitialSpeechTimeoutS = 4.5f;

    TurnEngine(
        const SileroVadEngine& vad,
        OpenWakeWordEngine& wake,
        const SmartTurnV3Engine& smart_turn,
        DeskMicPreAmp& preamp,
        WebRtcAecEngine& aec,
        AmbientPcmRing& ambient_ring,
        SendEventFn send_event,
        AbortPlaybackFn on_abort_playback = nullptr)
        : vad_(vad),
          wake_(wake),
          smart_turn_(smart_turn),
          preamp_(preamp),
          aec_(aec),
          ambient_ring_(ambient_ring),
          send_event_(std::move(send_event)),
          on_abort_playback_(std::move(on_abort_playback)) {
        st_worker_ = std::thread(&TurnEngine::smart_turn_worker_loop, this);
    }

    ~TurnEngine() {
        {
            std::lock_guard<std::mutex> lk(st_mu_);
            st_stop_ = true;
        }
        st_cv_.notify_all();
        if (st_worker_.joinable()) st_worker_.join();
    }

    // ---- External state & command controls (from Python brain via UNIX socket) ----
    void set_device_state(DeviceState st, uint32_t followup_ms) {
        std::lock_guard<std::mutex> lk(mu_);
        const auto now = clock_now();
        if (state_ == DeviceState::SPEAKING && st != DeviceState::SPEAKING) {
            echo_tail_until_ = now + 0.45;
        }
        if (st != state_) {
            state_entered_at_ = now;
            barge_in_consec_ = 0;
        }
        state_ = st;
        if (st == DeviceState::FOLLOWUP && followup_ms > 0) {
            followup_until_ = now + static_cast<double>(followup_ms) / 1000.0;
            followup_voiced_consec_ = 0;
        } else {
            followup_until_ = 0.0;
        }
        if (st == DeviceState::IDLE || st == DeviceState::REMOTE_BUSY) {
            barge_in_consec_ = 0;
        }
    }

    void trigger_forced_capture() {
        std::lock_guard<std::mutex> lk(mu_);
        begin_desktop_capture_locked(/*forced=*/true, /*followup=*/false, 1.0f, -20.0f);
    }

    void dismiss_desktop() {
        std::lock_guard<std::mutex> lk(mu_);
        capturing_ = false;
        capture_gen_++;
        capture_pcm_.clear();
        preamp_.frozen = false;
        wake_.reset();
        oww_accum_.clear();
        barge_in_consec_ = 0;
        followup_voiced_consec_ = 0;
        state_ = DeviceState::IDLE;
    }

    // Acoustic sink mode sent by Python brain on startup & PipeWire sink hot-swap:
    //   0 = headphones/earbuds (zero speaker echo, whisper-sensitive barge-in)
    //   1 = wired speakers with external PipeWire AEC (jarvis_aec_source)
    //   2 = open / Bluetooth A2DP speaker (~200-300ms BT latency exceeds real-time AEC3)
    void set_sink_mode(uint8_t mode) {
        sink_mode_.store(mode, std::memory_order_relaxed);
        has_external_aec_.store(mode == 1, std::memory_order_relaxed);
        // Disable internal AEC3 when PipeWire already supplies external AEC (mode 1)
        aec_.set_enabled(mode != 1);
    }

    uint8_t sink_mode() const noexcept {
        return sink_mode_.load(std::memory_order_relaxed);
    }

    void set_external_aec(bool has_external_aec) {
        set_sink_mode(has_external_aec ? 1 : 0);
    }

    // ---- Desktop 32ms (512-sample) frame entry point (called from DSP thread) ----
    void process_desktop_frame_512(const int16_t* raw_512) {
        const auto t0 = std::chrono::steady_clock::now();
        std::lock_guard<std::mutex> lk(mu_);
        const double now = clock_now();

        int16_t pre_512[kFrameSamples];
        float raw_db = -90.0f;
        float pre_db = -90.0f;
        preamp_.apply(raw_512, pre_512, kFrameSamples, raw_db, pre_db);

        const float vad_conf = vad_.prob_frame(pre_512, desktop_vad_state_);
        const bool is_speech = vad_conf >= 0.45f;
        preamp_.update(raw_db, vad_conf, 0.032f);
        ambient_ring_.push(pre_512, kFrameSamples);

        // Record rolling DSP cost in microseconds
        const double frame_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        avg_frame_us_.store(0.95 * avg_frame_us_.load(std::memory_order_relaxed) + 0.05 * frame_us, std::memory_order_relaxed);
        frames_processed_.fetch_add(1, std::memory_order_relaxed);

        // Remote phone owns the floor -> desktop yields completely!
        if (state_ == DeviceState::REMOTE_BUSY && !capturing_) {
            oww_accum_.clear();
            barge_in_consec_ = 0;
            followup_voiced_consec_ = 0;
            return;
        }

        // Barge-in during SPEAKING or PROCESSING (thinking/tools):
        //   - Earbuds/Headphones (mode 0): whisper-sensitive barge-in (zero acoustic echo)
        //   - Wired External AEC (mode 1): adaptive room-floor barge-in
        //   - Open / BT A2DP Speaker (mode 2): 200-300ms wireless latency bypasses real-time AEC3,
        //     so require clear near-field human speech (>=-30 dBFS raw / >=-14 dBFS pre) during SPEAKING
        //     while keeping normal voice barge-in during PROCESSING (when speaker is silent).
        if (!capturing_ && (state_ == DeviceState::SPEAKING || state_ == DeviceState::PROCESSING)) {
            const bool is_speaking = (state_ == DeviceState::SPEAKING);
            const uint8_t smode = sink_mode_.load(std::memory_order_relaxed);
            if (is_speaking) {
                preamp_.frozen = true;  // never let playback audio corrupt mic preamp gain
            }
            const bool can_barge = !is_speaking
                ? ((now - state_entered_at_) >= 0.45)
                : (smode == 0 || smode == 1 || smode == 2);
            if (can_barge) {
                float min_raw_db = std::clamp(preamp_.ambient_dbfs() + 14.0f, -50.0f, -34.0f);
                float min_pre_db = -28.0f;
                int need_frames  = is_speaking ? kBargeInConsecFrames : (kBargeInConsecFrames + 1);
                if (is_speaking && smode == 2) {
                    // Reject BT speaker bleed (~-41 dBFS) while still allowing near-field voice (~-21..-26 dBFS)
                    min_raw_db  = -30.0f;
                    min_pre_db  = -14.0f;
                    need_frames = 7;  // 224 ms
                }
                if (vad_conf >= 0.72f && raw_db >= min_raw_db && pre_db >= min_pre_db) {
                    if (++barge_in_consec_ >= need_frames) {
                        barge_in_consec_ = 0;
                        std::cerr << "[june-audio] BARGE_IN(" << (is_speaking ? "speaking" : "thinking")
                                  << ",mode=" << static_cast<int>(smode)
                                  << ") raw_db=" << raw_db << " pre_db=" << pre_db
                                  << " min_raw=" << min_raw_db << " vad=" << vad_conf << "\n";
                        if (on_abort_playback_) on_abort_playback_(12);
                        BargeInPayload bp{raw_db, vad_conf};
                        send_event_(MsgType::EVT_BARGE_IN, 0, &bp, sizeof(bp));
                        begin_desktop_capture_locked(/*forced=*/false, /*followup=*/true, 1.0f, raw_db);
                        return;
                    }
                } else {
                    barge_in_consec_ = 0;
                }
            } else {
                oww_accum_.clear();
                barge_in_consec_ = 0;
            }
            return;
        }

        // Post-TTS echo-tail guard on open / BT A2DP speakers (absorbs ~300ms wireless tail so follow-up never self-triggers)
        if (!capturing_ && sink_mode_.load(std::memory_order_relaxed) == 2 && now < echo_tail_until_) {
            preamp_.frozen = true;
            oww_accum_.clear();
            followup_voiced_consec_ = 0;
            return;
        }
        if (!capturing_) {
            preamp_.frozen = false;
        }

        // Active desktop capture: stream audio upstream + run Smart Turn v3.2 asynchronously on pauses
        if (capturing_) {
            if (++waveform_tick_ % 3 == 0) {
                const float lvl = std::clamp((pre_db + 48.0f) / 32.0f, 0.0f, 1.0f);
                send_event_(MsgType::EVT_WAVEFORM, 0, &lvl, sizeof(lvl));
            }

            send_event_(MsgType::EVT_AUDIO_FRAME, 0, pre_512, kFrameSamples * sizeof(int16_t));
            append_capture_pcm(capture_pcm_, pre_512, kFrameSamples);

            if (is_speech) {
                voiced_ms_ += 32.0f;
                silence_ms_ = 0.0f;
                st_checked_at_ms_ = -1.0f;
            } else {
                silence_ms_ += 32.0f;
            }

            const double elapsed = now - capture_started_;
            if (elapsed >= kMaxCaptureSec) {
                finish_desktop_capture_locked("max_duration", 1.0f, 0.0f);
                return;
            }
            if (voiced_ms_ == 0.0f && elapsed >= kInitialSpeechTimeoutS) {
                finish_desktop_capture_locked("no_speech_timeout", 0.0f, 0.0f);
                return;
            }
            if (voiced_ms_ >= 256.0f && silence_ms_ >= kStopSecsMs) {
                finish_desktop_capture_locked("smart_turn_stop_secs", 1.0f, 0.0f);
                return;
            }

            // Enqueue Smart Turn v3.2 check on pauses without stalling the real-time audio thread!
            if (voiced_ms_ >= 256.0f &&
                silence_ms_ >= kSmartTurnCheckSilMs &&
                !st_in_flight_ &&
                (st_checked_at_ms_ < 0.0f || (silence_ms_ - st_checked_at_ms_) >= kSmartTurnRecheckMs)) {
                st_checked_at_ms_ = silence_ms_;
                st_in_flight_ = true;
                enqueue_smart_turn_job(/*channel_id=*/0, capture_gen_, capture_pcm_, silence_ms_);
            }
            return;
        }

        // Desktop 10s hands-free follow-up window
        if (state_ == DeviceState::FOLLOWUP && now < followup_until_) {
            if (++waveform_tick_ % 4 == 0) {
                const float lvl = std::clamp((pre_db + 48.0f) / 32.0f, 0.0f, 1.0f);
                send_event_(MsgType::EVT_WAVEFORM, 0, &lvl, sizeof(lvl));
            }
            if (vad_conf >= 0.65f && raw_db >= -44.0f) {
                if (++followup_voiced_consec_ >= 5) {  // 160 ms sustained speech
                    followup_voiced_consec_ = 0;
                    begin_desktop_capture_locked(/*forced=*/false, /*followup=*/true, vad_conf, raw_db);
                    return;
                }
            } else {
                followup_voiced_consec_ = 0;
            }
            return;
        }

        // Idle wake-word detection (OpenWakeWord hey_june.onnx @ 80ms cadence)
        if (state_ != DeviceState::IDLE || now < wake_cooldown_until_) {
            return;
        }
        oww_accum_.insert(oww_accum_.end(), pre_512, pre_512 + kFrameSamples);
        while (oww_accum_.size() >= kOwwChunkSamples) {
            const float score = wake_.predict_frame(oww_accum_.data());
            oww_accum_.erase(oww_accum_.begin(), oww_accum_.begin() + kOwwChunkSamples);
            if (score >= kWakeThreshold && vad_conf >= 0.35f) {
                wake_cooldown_until_ = now + 2.0;
                wake_.reset();
                oww_accum_.clear();
                std::cerr << "[june-audio] WAKE score=" << score << " raw_db=" << raw_db << "\n";
                begin_desktop_capture_locked(/*forced=*/false, /*followup=*/false, score, raw_db);
                return;
            }
        }
    }

    // ---- Remote Android Phone Session Commands (channel_id >= 1) ----
    void phone_start(uint16_t channel_id, bool in_followup) {
        std::lock_guard<std::mutex> lk(mu_);
        auto& ps = phone_sessions_[channel_id];
        ps.active = true;
        ps.in_followup = in_followup;
        ps.gen++;
        ps.vad_state.reset();
        ps.remainder.clear();
        ps.pcm_buf.clear();
        ps.voiced_ms = 0.0f;
        ps.silence_ms = 0.0f;
        ps.checked_at_ms = -1.0f;
        ps.st_in_flight = false;
        ps.started_at = clock_now();
    }

    void phone_feed_pcm16(uint16_t channel_id, const int16_t* samples, size_t n_samples) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = phone_sessions_.find(channel_id);
        if (it == phone_sessions_.end() || !it->second.active) return;
        auto& ps = it->second;

        ps.remainder.insert(ps.remainder.end(), samples, samples + n_samples);
        while (ps.remainder.size() >= kFrameSamples && ps.active) {
            int16_t frame[kFrameSamples];
            std::memcpy(frame, ps.remainder.data(), kFrameSamples * sizeof(int16_t));
            ps.remainder.erase(ps.remainder.begin(), ps.remainder.begin() + kFrameSamples);

            const float vad_conf = vad_.prob_frame(frame, ps.vad_state);
            const bool is_speech = vad_conf >= 0.40f;
            send_event_(MsgType::EVT_AUDIO_FRAME, channel_id, frame, kFrameSamples * sizeof(int16_t));
            append_capture_pcm(ps.pcm_buf, frame, kFrameSamples);

            if (is_speech) {
                ps.voiced_ms += 32.0f;
                ps.silence_ms = 0.0f;
                ps.checked_at_ms = -1.0f;
            } else {
                ps.silence_ms += 32.0f;
            }

            const double elapsed = clock_now() - ps.started_at;
            if (elapsed >= kMaxCaptureSec) {
                finish_phone_locked(channel_id, ps, "max_duration", 1.0f, 0.0f);
                return;
            }
            if (ps.voiced_ms >= 224.0f && ps.silence_ms >= kStopSecsMs) {
                finish_phone_locked(channel_id, ps, "smart_turn_stop_secs", 1.0f, 0.0f);
                return;
            }
            if (ps.voiced_ms >= 224.0f &&
                ps.silence_ms >= kSmartTurnCheckSilMs &&
                !ps.st_in_flight &&
                (ps.checked_at_ms < 0.0f || (ps.silence_ms - ps.checked_at_ms) >= kSmartTurnRecheckMs)) {
                ps.checked_at_ms = ps.silence_ms;
                ps.st_in_flight = true;
                enqueue_smart_turn_job(channel_id, ps.gen, ps.pcm_buf, ps.silence_ms);
            }
        }
    }

    void phone_end(uint16_t channel_id) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = phone_sessions_.find(channel_id);
        if (it == phone_sessions_.end() || !it->second.active) return;
        finish_phone_locked(channel_id, it->second, "client_eou", 1.0f, 0.0f);
    }

    void phone_cancel(uint16_t channel_id) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = phone_sessions_.find(channel_id);
        if (it == phone_sessions_.end()) return;
        it->second.active = false;
        it->second.gen++;
        it->second.remainder.clear();
        it->second.pcm_buf.clear();
        it->second.st_in_flight = false;
    }

    void phone_remove(uint16_t channel_id) {
        std::lock_guard<std::mutex> lk(mu_);
        phone_sessions_.erase(channel_id);
    }

    // Telemetry getters
    double   avg_frame_us() const noexcept { return avg_frame_us_.load(std::memory_order_relaxed); }
    double   last_smart_turn_ms() const noexcept { return last_smart_turn_ms_.load(std::memory_order_relaxed); }
    uint64_t frames_processed() const noexcept { return frames_processed_.load(std::memory_order_relaxed); }

private:
    struct PhoneSession {
        bool               active{false};
        bool               in_followup{false};
        uint64_t           gen{0};
        SileroVadState     vad_state{};
        std::vector<int16_t> remainder;
        std::vector<int16_t> pcm_buf;
        float              voiced_ms{0.0f};
        float              silence_ms{0.0f};
        float              checked_at_ms{-1.0f};
        bool               st_in_flight{false};
        double             started_at{0.0};
    };

    struct SmartTurnJob {
        uint16_t             channel_id;
        uint64_t             gen;
        std::vector<int16_t> pcm;
        float                silence_ms;
    };

    static double clock_now() noexcept {
        using namespace std::chrono;
        return duration<double>(steady_clock::now().time_since_epoch()).count();
    }

    static void append_capture_pcm(std::vector<int16_t>& buf, const int16_t* pcm, size_t n) {
        buf.insert(buf.end(), pcm, pcm + n);
        constexpr size_t kMaxKeep = WhisperLogMel::kMaxSamples;  // 8s max for Smart Turn v3
        if (buf.size() > kMaxKeep + 16000) {
            buf.erase(buf.begin(), buf.begin() + (buf.size() - kMaxKeep));
        }
    }

    void begin_desktop_capture_locked(bool forced, bool followup, float score, float raw_db) {
        capturing_ = true;
        capture_forced_ = forced;
        capture_followup_ = followup;
        capture_gen_++;
        capture_started_ = clock_now();
        voiced_ms_ = 0.0f;
        silence_ms_ = 0.0f;
        st_checked_at_ms_ = -1.0f;
        st_in_flight_ = false;
        barge_in_consec_ = 0;
        followup_voiced_consec_ = 0;
        preamp_.frozen = true;
        capture_pcm_.clear();
        state_ = DeviceState::LISTENING;

        WakeEventPayload wp{score, raw_db, static_cast<uint8_t>(forced ? 1 : 0), static_cast<uint8_t>(followup ? 1 : 0)};
        send_event_(MsgType::EVT_WAKE, 0, &wp, sizeof(wp));

        // Flush pre-roll from our zero-copy ambient ring so opening syllables never clip
        if (!forced) {
            const size_t pre_samples = followup ? (20 * kFrameSamples) : (32 * kFrameSamples);
            auto preroll = ambient_ring_.snapshot_last(pre_samples);
            if (!preroll.empty()) {
                append_capture_pcm(capture_pcm_, preroll.data(), preroll.size());
                send_event_(MsgType::EVT_AUDIO_FRAME, 0, preroll.data(), static_cast<uint32_t>(preroll.size() * sizeof(int16_t)));
            }
        }
    }

    void finish_desktop_capture_locked(const std::string& reason, float prob, float st_ms) {
        if (!capturing_) return;
        capturing_ = false;
        capture_gen_++;
        st_in_flight_ = false;
        preamp_.frozen = false;
        capture_pcm_.clear();
        wake_.reset();
        oww_accum_.clear();

        const float voiced = voiced_ms_;
        const bool forced = capture_forced_;
        const bool followup = capture_followup_;

        std::cerr << "[june-audio:desktop] capture_done reason=" << reason
                  << " voiced=" << voiced << "ms prob=" << prob << " st=" << st_ms << "ms\n";

        if (voiced < 160.0f && !forced) {
            state_ = DeviceState::IDLE;
            send_event_(MsgType::EVT_CAPTURE_ABORTED, 0, reason.data(), static_cast<uint32_t>(reason.size()));
            return;
        }

        state_ = DeviceState::PROCESSING;
        state_entered_at_ = clock_now();
        barge_in_consec_ = 0;
        emit_turn_complete(0, voiced, prob, st_ms, forced, followup, reason);
    }

    void finish_phone_locked(uint16_t ch, PhoneSession& ps, const std::string& reason, float prob, float st_ms) {
        if (!ps.active) return;
        ps.active = false;
        ps.gen++;
        ps.st_in_flight = false;
        if (!ps.remainder.empty()) {
            send_event_(MsgType::EVT_AUDIO_FRAME, ch, ps.remainder.data(),
                        static_cast<uint32_t>(ps.remainder.size() * sizeof(int16_t)));
            ps.remainder.clear();
        }
        ps.pcm_buf.clear();
        std::cerr << "[june-audio:phone-" << ch << "] capture_done reason=" << reason
                  << " voiced=" << ps.voiced_ms << "ms prob=" << prob << " st=" << st_ms << "ms\n";
        emit_turn_complete(ch, ps.voiced_ms, prob, st_ms, false, ps.in_followup, reason);
    }

    void emit_turn_complete(
        uint16_t ch, float voiced_ms, float prob, float st_ms,
        bool forced, bool followup, const std::string& reason) {
        std::vector<uint8_t> buf(sizeof(TurnCompleteHeader) + reason.size());
        TurnCompleteHeader hdr{
            voiced_ms, prob, st_ms,
            static_cast<uint8_t>(forced ? 1 : 0),
            static_cast<uint8_t>(followup ? 1 : 0),
        };
        std::memcpy(buf.data(), &hdr, sizeof(hdr));
        if (!reason.empty()) {
            std::memcpy(buf.data() + sizeof(hdr), reason.data(), reason.size());
        }
        send_event_(MsgType::EVT_TURN_COMPLETE, ch, buf.data(), static_cast<uint32_t>(buf.size()));
    }

    void enqueue_smart_turn_job(uint16_t ch, uint64_t gen, const std::vector<int16_t>& pcm, float sil_ms) {
        {
            std::lock_guard<std::mutex> lk(st_mu_);
            st_jobs_.push(SmartTurnJob{ch, gen, pcm, sil_ms});
        }
        st_cv_.notify_one();
    }

    void smart_turn_worker_loop() {
        while (true) {
            SmartTurnJob job;
            {
                std::unique_lock<std::mutex> lk(st_mu_);
                st_cv_.wait(lk, [&] { return st_stop_ || !st_jobs_.empty(); });
                if (st_stop_) return;
                job = std::move(st_jobs_.front());
                st_jobs_.pop();
            }

            const auto t0 = std::chrono::steady_clock::now();
            float prob = 0.0f;
            try {
                prob = smart_turn_.predict_pcm16(job.pcm.data(), job.pcm.size());
            } catch (const std::exception& e) {
                std::cerr << "[june-audio] smart_turn error: " << e.what() << "\n";
                prob = 0.0f;
            }
            const float elapsed_ms = std::chrono::duration<float, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            last_smart_turn_ms_.store(elapsed_ms, std::memory_order_relaxed);

            std::lock_guard<std::mutex> lk(mu_);
            if (job.channel_id == 0) {
                if (capturing_ && capture_gen_ == job.gen) {
                    st_in_flight_ = false;
                    if (prob > 0.5f) {
                        const std::string reason = "smart_turn_v3(" + std::to_string(static_cast<int>(job.silence_ms)) + "ms)";
                        finish_desktop_capture_locked(reason, prob, elapsed_ms);
                    }
                }
            } else {
                auto it = phone_sessions_.find(job.channel_id);
                if (it != phone_sessions_.end() && it->second.active && it->second.gen == job.gen) {
                    it->second.st_in_flight = false;
                    if (prob > 0.5f) {
                        const std::string reason = "smart_turn_v3(" + std::to_string(static_cast<int>(job.silence_ms)) + "ms)";
                        finish_phone_locked(job.channel_id, it->second, reason, prob, elapsed_ms);
                    }
                }
            }
        }
    }

    const SileroVadEngine&   vad_;
    OpenWakeWordEngine&      wake_;
    const SmartTurnV3Engine& smart_turn_;
    DeskMicPreAmp&           preamp_;
    WebRtcAecEngine&         aec_;
    AmbientPcmRing&          ambient_ring_;
    SendEventFn              send_event_;
    AbortPlaybackFn          on_abort_playback_;

    std::mutex               mu_;
    DeviceState              state_{DeviceState::IDLE};
    std::atomic<bool>        has_external_aec_{false};
    std::atomic<uint8_t>     sink_mode_{0};

    SileroVadState           desktop_vad_state_{};
    std::vector<int16_t>     oww_accum_;
    std::vector<int16_t>     capture_pcm_;
    bool                     capturing_{false};
    bool                     capture_forced_{false};
    bool                     capture_followup_{false};
    uint64_t                 capture_gen_{0};
    double                   capture_started_{0.0};
    float                    voiced_ms_{0.0f};
    float                    silence_ms_{0.0f};
    float                    st_checked_at_ms_{-1.0f};
    bool                     st_in_flight_{false};
    int                      barge_in_consec_{0};
    int                      followup_voiced_consec_{0};
    double                   wake_cooldown_until_{0.0};
    double                   echo_tail_until_{0.0};
    double                   followup_until_{0.0};
    double                   state_entered_at_{0.0};
    int                      waveform_tick_{0};

    std::unordered_map<uint16_t, PhoneSession> phone_sessions_;

    // Async Smart Turn v3.2 worker thread
    std::mutex               st_mu_;
    std::condition_variable  st_cv_;
    std::queue<SmartTurnJob> st_jobs_;
    bool                     st_stop_{false};
    std::thread              st_worker_;

    // Telemetry
    std::atomic<double>      avg_frame_us_{0.0};
    std::atomic<double>      last_smart_turn_ms_{0.0};
    std::atomic<uint64_t>    frames_processed_{0};
};

}  // namespace june

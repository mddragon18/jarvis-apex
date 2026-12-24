#pragma once

#include <pipewire/pipewire.h>
#include <spa/param/audio/format-utils.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <mutex>
#include <string>
#include <vector>

#include "ring_buffer.hpp"

namespace june {

// Direct native `libpipewire-0.3` duplex audio engine:
//   - Capture stream:  16 kHz mono s16le -> lock-free SpscRing -> DSP thread
//   - Playback stream: 24 kHz mono s16le <- lock-free SpscRing <- TTS/earcons
// Zero `pw-cat` subprocesses, instant click-free 12ms fade-out barge-in abort,
// sample-accurate `on_playback_idle` callback, and live capture target switching.
class PipeWireDuplex {
public:
    using RenderCallback       = std::function<void(const int16_t*, size_t)>;
    using PlaybackIdleCallback = std::function<void()>;

    PipeWireDuplex(
        const std::string& capture_target,
        RenderCallback on_render_24k,
        PlaybackIdleCallback on_playback_idle)
        : capture_target_(capture_target),
          on_render_24k_(std::move(on_render_24k)),
          on_playback_idle_(std::move(on_playback_idle)),
          cap_ring_(1 << 16),   // 65,536 samples (~4.1s @ 16kHz)
          play_ring_(1 << 19)   // 524,288 samples (~21.8s @ 24kHz)
    {
        pw_init(nullptr, nullptr);
        loop_ = pw_thread_loop_new("june-pipewire", nullptr);
        if (!loop_) throw std::runtime_error("pw_thread_loop_new failed");

        pw_thread_loop_lock(loop_);
        create_capture_stream_locked(capture_target_);
        create_playback_stream_locked();
        pw_thread_loop_unlock(loop_);

        if (pw_thread_loop_start(loop_) < 0) {
            throw std::runtime_error("pw_thread_loop_start failed");
        }
    }

    ~PipeWireDuplex() {
        stop();
    }

    PipeWireDuplex(const PipeWireDuplex&) = delete;
    PipeWireDuplex& operator=(const PipeWireDuplex&) = delete;

    void stop() {
        if (!loop_) return;
        pw_thread_loop_lock(loop_);
        if (cap_stream_) {
            pw_stream_destroy(cap_stream_);
            cap_stream_ = nullptr;
        }
        if (play_stream_) {
            pw_stream_destroy(play_stream_);
            play_stream_ = nullptr;
        }
        pw_thread_loop_unlock(loop_);
        pw_thread_loop_stop(loop_);
        pw_thread_loop_destroy(loop_);
        loop_ = nullptr;
        pw_deinit();
    }

    void set_capture_target(const std::string& new_target) {
        if (!loop_) return;
        pw_thread_loop_lock(loop_);
        capture_target_ = new_target;
        if (cap_stream_) {
            pw_stream_destroy(cap_stream_);
            cap_stream_ = nullptr;
        }
        cap_ring_.clear();
        create_capture_stream_locked(capture_target_);
        pw_thread_loop_unlock(loop_);
    }

    // Pop captured 16 kHz mono PCM16 samples from the lock-free PipeWire capture ring.
    size_t pop_capture(int16_t* out, size_t n) noexcept {
        return cap_ring_.pop(out, n);
    }

    size_t capture_available() const noexcept {
        return cap_ring_.available_read();
    }

    // Enqueue 24 kHz mono PCM16 samples for gapless PipeWire playback.
    void enqueue_playback_24k(const int16_t* pcm24, size_t n) {
        if (!pcm24 || n == 0) return;
        std::lock_guard<std::mutex> lk(play_write_mu_);
        size_t pos = 0;
        while (pos < n) {
            const size_t pushed = play_ring_.push(pcm24 + pos, n - pos);
            pos += pushed;
            if (pushed == 0) {
                // Ring full (>21s queued) — drop oldest to avoid blocking IPC
                int16_t scratch[480];
                play_ring_.pop(scratch, 480);
            }
        }
        was_playing_.store(true, std::memory_order_release);
    }

    // Instant <1ms click-free fade-out abort on barge-in / dismiss.
    void abort_playback(uint16_t fade_ms = 12) {
        std::lock_guard<std::mutex> lk(play_write_mu_);
        const size_t fade_n = std::min<size_t>(24 * fade_ms, 960);
        if (fade_n > 0 && play_ring_.available_read() > 0) {
            int16_t tail[960];
            const size_t got = play_ring_.pop(tail, fade_n);
            play_ring_.clear();
            if (got > 0) {
                for (size_t i = 0; i < got; ++i) {
                    const float gain = 1.0f - static_cast<float>(i) / static_cast<float>(got);
                    tail[i] = static_cast<int16_t>(std::lround(static_cast<float>(tail[i]) * gain));
                }
                play_ring_.push(tail, got);
            }
        } else {
            play_ring_.clear();
        }
    }

    bool is_playing() const noexcept {
        return play_ring_.available_read() > 0 || was_playing_.load(std::memory_order_acquire);
    }

    std::string capture_target() const {
        return capture_target_;
    }

private:
    static void on_capture_process_cb(void* userdata) {
        static_cast<PipeWireDuplex*>(userdata)->on_capture_process();
    }

    static void on_playback_process_cb(void* userdata) {
        static_cast<PipeWireDuplex*>(userdata)->on_playback_process();
    }

    void on_capture_process() {
        struct pw_buffer* b = pw_stream_dequeue_buffer(cap_stream_);
        if (!b) return;

        struct spa_buffer* buf = b->buffer;
        auto* samples = static_cast<const int16_t*>(buf->datas[0].data);
        if (samples && buf->datas[0].chunk->size > 0) {
            const size_t offset = buf->datas[0].chunk->offset / sizeof(int16_t);
            const size_t n = buf->datas[0].chunk->size / sizeof(int16_t);
            cap_ring_.push(samples + offset, n);
        }
        pw_stream_queue_buffer(cap_stream_, b);
    }

    void on_playback_process() {
        struct pw_buffer* b = pw_stream_dequeue_buffer(play_stream_);
        if (!b) return;

        struct spa_buffer* buf = b->buffer;
        auto* dst = static_cast<int16_t*>(buf->datas[0].data);
        if (!dst) {
            pw_stream_queue_buffer(play_stream_, b);
            return;
        }

        // Pull ~10-20ms per PipeWire quantum (480 samples = 20ms @ 24kHz max)
        uint32_t max_frames = buf->datas[0].maxsize / sizeof(int16_t);
        if (b->requested > 0 && b->requested < max_frames) {
            max_frames = static_cast<uint32_t>(b->requested);
        }
        if (max_frames > 480) max_frames = 480;

        const size_t got = play_ring_.pop(dst, max_frames);
        if (got < max_frames) {
            std::memset(dst + got, 0, (max_frames - got) * sizeof(int16_t));
        }

        // Feed exact playback samples into AEC3 reverse/render stream!
        if (on_render_24k_ && (got > 0 || was_playing_.load(std::memory_order_relaxed))) {
            on_render_24k_(dst, max_frames);
        }

        // Detect exact transition from playing -> drained
        if (got == 0 && was_playing_.exchange(false, std::memory_order_acq_rel)) {
            if (on_playback_idle_) on_playback_idle_();
        }

        buf->datas[0].chunk->offset = 0;
        buf->datas[0].chunk->stride = sizeof(int16_t);
        buf->datas[0].chunk->size   = max_frames * sizeof(int16_t);
        pw_stream_queue_buffer(play_stream_, b);
    }

    void create_capture_stream_locked(const std::string& target) {
        static const struct pw_stream_events cap_events = [] {
            struct pw_stream_events ev{};
            ev.version = PW_VERSION_STREAM_EVENTS;
            ev.process = on_capture_process_cb;
            return ev;
        }();

        struct pw_properties* props = pw_properties_new(
            PW_KEY_MEDIA_TYPE, "Audio",
            PW_KEY_MEDIA_CATEGORY, "Capture",
            PW_KEY_MEDIA_ROLE, "Communication",
            PW_KEY_NODE_NAME, "june-audio-capture",
            PW_KEY_NODE_LATENCY, "160/16000",
            nullptr);
        if (!target.empty() && target != "default") {
            pw_properties_set(props, PW_KEY_TARGET_OBJECT, target.c_str());
        }

        cap_stream_ = pw_stream_new_simple(
            pw_thread_loop_get_loop(loop_),
            "june-audio-capture",
            props,
            &cap_events,
            this);
        if (!cap_stream_) throw std::runtime_error("pw_stream_new_simple (capture) failed");

        uint8_t pod_buf[1024];
        struct spa_pod_builder b = SPA_POD_BUILDER_INIT(pod_buf, sizeof(pod_buf));
        struct spa_audio_info_raw info{};
        info.format   = SPA_AUDIO_FORMAT_S16_LE;
        info.rate     = 16000;
        info.channels = 1;
        const struct spa_pod* params[1];
        params[0] = spa_format_audio_raw_build(&b, SPA_PARAM_EnumFormat, &info);

        const int res = pw_stream_connect(
            cap_stream_,
            PW_DIRECTION_INPUT,
            PW_ID_ANY,
            static_cast<pw_stream_flags>(PW_STREAM_FLAG_AUTOCONNECT | PW_STREAM_FLAG_MAP_BUFFERS | PW_STREAM_FLAG_RT_PROCESS),
            params,
            1);
        if (res < 0) throw std::runtime_error("pw_stream_connect (capture) failed");
    }

    void create_playback_stream_locked() {
        static const struct pw_stream_events play_events = [] {
            struct pw_stream_events ev{};
            ev.version = PW_VERSION_STREAM_EVENTS;
            ev.process = on_playback_process_cb;
            return ev;
        }();

        struct pw_properties* props = pw_properties_new(
            PW_KEY_MEDIA_TYPE, "Audio",
            PW_KEY_MEDIA_CATEGORY, "Playback",
            PW_KEY_MEDIA_ROLE, "Assistant",
            PW_KEY_NODE_NAME, "june-audio-playback",
            PW_KEY_NODE_LATENCY, "480/24000",
            nullptr);

        play_stream_ = pw_stream_new_simple(
            pw_thread_loop_get_loop(loop_),
            "june-audio-playback",
            props,
            &play_events,
            this);
        if (!play_stream_) throw std::runtime_error("pw_stream_new_simple (playback) failed");

        uint8_t pod_buf[1024];
        struct spa_pod_builder b = SPA_POD_BUILDER_INIT(pod_buf, sizeof(pod_buf));
        struct spa_audio_info_raw info{};
        info.format   = SPA_AUDIO_FORMAT_S16_LE;
        info.rate     = 24000;
        info.channels = 1;
        const struct spa_pod* params[1];
        params[0] = spa_format_audio_raw_build(&b, SPA_PARAM_EnumFormat, &info);

        const int res = pw_stream_connect(
            play_stream_,
            PW_DIRECTION_OUTPUT,
            PW_ID_ANY,
            static_cast<pw_stream_flags>(PW_STREAM_FLAG_AUTOCONNECT | PW_STREAM_FLAG_MAP_BUFFERS | PW_STREAM_FLAG_RT_PROCESS),
            params,
            1);
        if (res < 0) throw std::runtime_error("pw_stream_connect (playback) failed");
    }

    std::string          capture_target_;
    RenderCallback       on_render_24k_;
    PlaybackIdleCallback on_playback_idle_;

    struct pw_thread_loop* loop_{nullptr};
    struct pw_stream*      cap_stream_{nullptr};
    struct pw_stream*      play_stream_{nullptr};

    SpscRing<int16_t>      cap_ring_;
    SpscRing<int16_t>      play_ring_;
    std::mutex             play_write_mu_;
    std::atomic<bool>      was_playing_{false};
};

}  // namespace june

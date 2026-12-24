#pragma once

#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <deque>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "onnxruntime_c_api.h"
#include "whisper_mel.hpp"

namespace june {

// Single shared ONNX Runtime dynamic loader + OrtEnv (ZERO duplicate libonnxruntime.so instances!).
class OrtRuntime {
public:
    explicit OrtRuntime(const std::string& so_path) {
        dl_handle_ = dlopen(so_path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!dl_handle_) {
            throw std::runtime_error(std::string("dlopen(") + so_path + ") failed: " + dlerror());
        }
        using GetApiBaseFn = const OrtApiBase* (*)();
        auto get_base = reinterpret_cast<GetApiBaseFn>(dlsym(dl_handle_, "OrtGetApiBase"));
        if (!get_base) {
            throw std::runtime_error("dlsym(OrtGetApiBase) failed");
        }
        const OrtApiBase* base = get_base();
        version_ = base->GetVersionString();
        api_ = base->GetApi(20);  // ABI v20 matches vendored onnxruntime_c_api.h (v1.20.1+)
        if (!api_) {
            throw std::runtime_error("OrtGetApiBase()->GetApi(20) returned NULL");
        }
        check(api_->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "june-audio", &env_));
        check(api_->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem_info_));
    }

    ~OrtRuntime() {
        if (api_) {
            if (mem_info_) api_->ReleaseMemoryInfo(mem_info_);
            if (env_) api_->ReleaseEnv(env_);
        }
        if (dl_handle_) dlclose(dl_handle_);
    }

    OrtRuntime(const OrtRuntime&) = delete;
    OrtRuntime& operator=(const OrtRuntime&) = delete;

    const OrtApi*    api() const noexcept { return api_; }
    OrtEnv*          env() const noexcept { return env_; }
    OrtMemoryInfo*   mem_info() const noexcept { return mem_info_; }
    const std::string& version() const noexcept { return version_; }

    void check(OrtStatus* st) const {
        if (st != nullptr) {
            std::string msg = api_->GetErrorMessage(st);
            api_->ReleaseStatus(st);
            throw std::runtime_error("ORT error: " + msg);
        }
    }

    OrtSession* create_session(const std::string& model_path, int intra_threads = 1, bool cpu_arena = false) const {
        OrtSessionOptions* opts = nullptr;
        check(api_->CreateSessionOptions(&opts));
        check(api_->SetIntraOpNumThreads(opts, intra_threads));
        check(api_->SetInterOpNumThreads(opts, 1));
        check(api_->SetSessionGraphOptimizationLevel(opts, ORT_ENABLE_ALL));
        if (!cpu_arena) {
            check(api_->DisableCpuMemArena(opts));
        }
        OrtSession* sess = nullptr;
        OrtStatus* st = api_->CreateSession(env_, model_path.c_str(), opts, &sess);
        api_->ReleaseSessionOptions(opts);
        check(st);
        return sess;
    }

private:
    void*          dl_handle_{nullptr};
    const OrtApi*  api_{nullptr};
    OrtEnv*        env_{nullptr};
    OrtMemoryInfo* mem_info_{nullptr};
    std::string    version_;
};

// Per-stream lightweight Silero VAD v5 state (~1.3 KB), allowing desktop + phones to share ONE OrtSession.
struct SileroVadState {
    std::array<float, 2 * 1 * 128> state{};
    std::array<float, 64>          ctx{};

    void reset() noexcept {
        state.fill(0.0f);
        ctx.fill(0.0f);
    }
};

class SileroVadEngine {
public:
    static constexpr int kFrameSamples = 512;  // 32 ms @ 16 kHz

    SileroVadEngine(const OrtRuntime& rt, const std::string& model_path) : rt_(rt) {
        sess_ = rt_.create_session(model_path, /*intra_threads=*/1, /*cpu_arena=*/false);
    }

    ~SileroVadEngine() {
        if (sess_) rt_.api()->ReleaseSession(sess_);
    }

    SileroVadEngine(const SileroVadEngine&) = delete;
    SileroVadEngine& operator=(const SileroVadEngine&) = delete;

    float prob_frame(const int16_t* pcm512, SileroVadState& st) const {
        const OrtApi* api = rt_.api();
        std::array<float, 64 + kFrameSamples> inp{};
        std::memcpy(inp.data(), st.ctx.data(), 64 * sizeof(float));
        constexpr float kInv = 1.0f / 32768.0f;
        for (int i = 0; i < kFrameSamples; ++i) {
            inp[64 + i] = static_cast<float>(pcm512[i]) * kInv;
        }
        std::memcpy(st.ctx.data(), inp.data() + kFrameSamples, 64 * sizeof(float));

        const int64_t inp_shape[2]   = {1, 64 + kFrameSamples};
        const int64_t state_shape[3] = {2, 1, 128};
        int64_t sr_val = 16000;

        OrtValue* t_inp   = nullptr;
        OrtValue* t_state = nullptr;
        OrtValue* t_sr    = nullptr;
        rt_.check(api->CreateTensorWithDataAsOrtValue(
            rt_.mem_info(), inp.data(), inp.size() * sizeof(float), inp_shape, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &t_inp));
        rt_.check(api->CreateTensorWithDataAsOrtValue(
            rt_.mem_info(), st.state.data(), st.state.size() * sizeof(float), state_shape, 3, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &t_state));
        rt_.check(api->CreateTensorWithDataAsOrtValue(
            rt_.mem_info(), &sr_val, sizeof(int64_t), nullptr, 0, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &t_sr));

        const char* in_names[3]  = {"input", "state", "sr"};
        const char* out_names[2] = {"output", "stateN"};
        const OrtValue* inputs[3] = {t_inp, t_state, t_sr};
        OrtValue* outputs[2]      = {nullptr, nullptr};

        std::lock_guard<std::mutex> lk(run_mu_);
        OrtStatus* status = api->Run(sess_, nullptr, in_names, inputs, 3, out_names, 2, outputs);
        api->ReleaseValue(t_inp);
        api->ReleaseValue(t_state);
        api->ReleaseValue(t_sr);
        rt_.check(status);

        float* out_prob = nullptr;
        float* out_st   = nullptr;
        rt_.check(api->GetTensorMutableData(outputs[0], reinterpret_cast<void**>(&out_prob)));
        rt_.check(api->GetTensorMutableData(outputs[1], reinterpret_cast<void**>(&out_st)));
        const float prob = out_prob[0];
        std::memcpy(st.state.data(), out_st, st.state.size() * sizeof(float));

        api->ReleaseValue(outputs[0]);
        api->ReleaseValue(outputs[1]);
        return prob;
    }

private:
    const OrtRuntime&  rt_;
    OrtSession*        sess_{nullptr};
    mutable std::mutex run_mu_;
};

// Bit-accurate streaming OpenWakeWord C++20 engine (`melspectrogram.onnx` + `embedding_model.onnx` + `hey_june.onnx`).
class OpenWakeWordEngine {
public:
    static constexpr int kChunkSamples = 1280;  // 80 ms @ 16 kHz
    static constexpr int kMelContext   = 480;   // 160 * 3 trailing context samples
    static constexpr int kMelBins      = 32;
    static constexpr int kMelWin       = 76;
    static constexpr int kMelMaxFrames = 970;   // 10s * 97
    static constexpr int kEmbDim       = 96;
    static constexpr int kFeatWin      = 16;
    static constexpr int kFeatMaxLen   = 120;

    OpenWakeWordEngine(
        const OrtRuntime& rt,
        const std::string& mel_path,
        const std::string& emb_path,
        const std::string& wake_path)
        : rt_(rt) {
        mel_sess_  = rt_.create_session(mel_path, 1, false);
        emb_sess_  = rt_.create_session(emb_path, 1, false);
        wake_sess_ = rt_.create_session(wake_path, 1, false);
        // Query wake input/output names dynamically so hey_june.onnx or hey_jarvis_v0.1.onnx both work
        OrtAllocator* alloc = nullptr;
        rt_.check(rt_.api()->GetAllocatorWithDefaultOptions(&alloc));
        char* in_n = nullptr;
        char* out_n = nullptr;
        rt_.check(rt_.api()->SessionGetInputName(wake_sess_, 0, alloc, &in_n));
        rt_.check(rt_.api()->SessionGetOutputName(wake_sess_, 0, alloc, &out_n));
        wake_in_name_  = in_n;
        wake_out_name_ = out_n;
        rt_.check(rt_.api()->AllocatorFree(alloc, in_n));
        rt_.check(rt_.api()->AllocatorFree(alloc, out_n));

        reset();
    }

    ~OpenWakeWordEngine() {
        const OrtApi* api = rt_.api();
        if (wake_sess_) api->ReleaseSession(wake_sess_);
        if (emb_sess_)  api->ReleaseSession(emb_sess_);
        if (mel_sess_)  api->ReleaseSession(mel_sess_);
    }

    OpenWakeWordEngine(const OpenWakeWordEngine&) = delete;
    OpenWakeWordEngine& operator=(const OpenWakeWordEngine&) = delete;

    void reset() {
        raw_ring_.clear();
        mel_buf_.assign(kMelWin * kMelBins, 1.0f);
        feat_buf_.clear();
        // Seed 16 initial feature frames with low-level noise matching OpenWakeWord `reset()`
        std::mt19937 rng(42);
        std::uniform_int_distribution<int16_t> dist(-1000, 1000);
        std::vector<int16_t> seed(16000 * 4);
        for (auto& s : seed) s = dist(rng);
        std::vector<float> spec = run_mel(seed.data(), seed.size());
        const size_t n_frames = spec.size() / kMelBins;
        for (size_t i = 0; i + kMelWin <= n_frames; i += 8) {
            std::array<float, kEmbDim> emb{};
            run_embedding(spec.data() + i * kMelBins, emb.data());
            feat_buf_.insert(feat_buf_.end(), emb.begin(), emb.end());
        }
        trim_features();
        warmup_frames_ = 0;
    }

    // Feed exactly 1280 int16 samples (80 ms @ 16 kHz) and return wake score [0..1].
    float predict_frame(const int16_t* pcm1280) {
        for (int i = 0; i < kChunkSamples; ++i) {
            raw_ring_.push_back(pcm1280[i]);
        }
        while (raw_ring_.size() > 16000 * 10) {
            raw_ring_.pop_front();
        }

        // Pull trailing (1280 + 480) samples (or all available if first frame) matching OWW `_streaming_melspectrogram`
        const size_t want = std::min(raw_ring_.size(), static_cast<size_t>(kChunkSamples + kMelContext));
        std::vector<int16_t> slice(want);
        const size_t start = raw_ring_.size() - want;
        for (size_t i = 0; i < want; ++i) slice[i] = raw_ring_[start + i];

        std::vector<float> mel_new = run_mel(slice.data(), slice.size());
        mel_buf_.insert(mel_buf_.end(), mel_new.begin(), mel_new.end());
        const size_t mel_frames = mel_buf_.size() / kMelBins;
        if (mel_frames > kMelMaxFrames) {
            const size_t drop = (mel_frames - kMelMaxFrames) * kMelBins;
            mel_buf_.erase(mel_buf_.begin(), mel_buf_.begin() + drop);
        }

        const size_t cur_mel_frames = mel_buf_.size() / kMelBins;
        if (cur_mel_frames < kMelWin) return 0.0f;

        const float* win_ptr = mel_buf_.data() + (cur_mel_frames - kMelWin) * kMelBins;
        std::array<float, kEmbDim> emb{};
        run_embedding(win_ptr, emb.data());
        feat_buf_.insert(feat_buf_.end(), emb.begin(), emb.end());
        trim_features();

        const size_t cur_feat_frames = feat_buf_.size() / kEmbDim;
        if (cur_feat_frames < kFeatWin) return 0.0f;

        // OpenWakeWord suppresses predictions for the first 5 frames after reset
        if (warmup_frames_ < 5) {
            ++warmup_frames_;
            return 0.0f;
        }

        const float* feat_win = feat_buf_.data() + (cur_feat_frames - kFeatWin) * kEmbDim;
        return run_classifier(feat_win);
    }

private:
    std::vector<float> run_mel(const int16_t* pcm, size_t n) const {
        const OrtApi* api = rt_.api();
        std::vector<float> f_in(n);
        for (size_t i = 0; i < n; ++i) f_in[i] = static_cast<float>(pcm[i]);

        const int64_t shape[2] = {1, static_cast<int64_t>(n)};
        OrtValue* t_in = nullptr;
        rt_.check(api->CreateTensorWithDataAsOrtValue(
            rt_.mem_info(), f_in.data(), f_in.size() * sizeof(float), shape, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &t_in));

        const char* in_names[1]  = {"input"};
        const char* out_names[1] = {"output"};
        OrtValue* t_out = nullptr;
        OrtStatus* st = api->Run(mel_sess_, nullptr, in_names, &t_in, 1, out_names, 1, &t_out);
        api->ReleaseValue(t_in);
        rt_.check(st);

        OrtTensorTypeAndShapeInfo* info = nullptr;
        rt_.check(api->GetTensorTypeAndShape(t_out, &info));
        size_t total_elems = 0;
        rt_.check(api->GetTensorShapeElementCount(info, &total_elems));
        api->ReleaseTensorTypeAndShapeInfo(info);

        float* raw_out = nullptr;
        rt_.check(api->GetTensorMutableData(t_out, reinterpret_cast<void**>(&raw_out)));
        std::vector<float> res(total_elems);
        for (size_t i = 0; i < total_elems; ++i) {
            res[i] = raw_out[i] * 0.1f + 2.0f;  // OpenWakeWord melspec_transform: x / 10 + 2
        }
        api->ReleaseValue(t_out);
        return res;
    }

    void run_embedding(const float* mel_76x32, float* out_96) const {
        const OrtApi* api = rt_.api();
        const int64_t shape[4] = {1, kMelWin, kMelBins, 1};
        OrtValue* t_in = nullptr;
        rt_.check(api->CreateTensorWithDataAsOrtValue(
            rt_.mem_info(), const_cast<float*>(mel_76x32), kMelWin * kMelBins * sizeof(float),
            shape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &t_in));

        const char* in_names[1]  = {"input_1"};
        const char* out_names[1] = {"conv2d_19"};
        OrtValue* t_out = nullptr;
        OrtStatus* st = api->Run(emb_sess_, nullptr, in_names, &t_in, 1, out_names, 1, &t_out);
        api->ReleaseValue(t_in);
        rt_.check(st);

        float* raw_out = nullptr;
        rt_.check(api->GetTensorMutableData(t_out, reinterpret_cast<void**>(&raw_out)));
        std::memcpy(out_96, raw_out, kEmbDim * sizeof(float));
        api->ReleaseValue(t_out);
    }

    float run_classifier(const float* feat_16x96) const {
        const OrtApi* api = rt_.api();
        const int64_t shape[3] = {1, kFeatWin, kEmbDim};
        OrtValue* t_in = nullptr;
        rt_.check(api->CreateTensorWithDataAsOrtValue(
            rt_.mem_info(), const_cast<float*>(feat_16x96), kFeatWin * kEmbDim * sizeof(float),
            shape, 3, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &t_in));

        const char* in_names[1]  = {wake_in_name_.c_str()};
        const char* out_names[1] = {wake_out_name_.c_str()};
        OrtValue* t_out = nullptr;
        OrtStatus* st = api->Run(wake_sess_, nullptr, in_names, &t_in, 1, out_names, 1, &t_out);
        api->ReleaseValue(t_in);
        rt_.check(st);

        float* raw_out = nullptr;
        rt_.check(api->GetTensorMutableData(t_out, reinterpret_cast<void**>(&raw_out)));
        const float score = raw_out[0];
        api->ReleaseValue(t_out);
        return score;
    }

    void trim_features() {
        const size_t n_frames = feat_buf_.size() / kEmbDim;
        if (n_frames > kFeatMaxLen) {
            const size_t drop = (n_frames - kFeatMaxLen) * kEmbDim;
            feat_buf_.erase(feat_buf_.begin(), feat_buf_.begin() + drop);
        }
    }

    const OrtRuntime&  rt_;
    OrtSession*        mel_sess_{nullptr};
    OrtSession*        emb_sess_{nullptr};
    OrtSession*        wake_sess_{nullptr};
    std::string        wake_in_name_;
    std::string        wake_out_name_;

    std::deque<int16_t> raw_ring_;
    std::vector<float>  mel_buf_;
    std::vector<float>  feat_buf_;
    int                 warmup_frames_{0};
};

// Smart Turn v3.2 end-of-turn neural classifier backed by our C++20 WhisperLogMel + single OrtSession.
class SmartTurnV3Engine {
public:
    SmartTurnV3Engine(const OrtRuntime& rt, const std::string& model_path, int intra_threads = 2) : rt_(rt) {
        sess_ = rt_.create_session(model_path, intra_threads, /*cpu_arena=*/false);
    }

    ~SmartTurnV3Engine() {
        if (sess_) rt_.api()->ReleaseSession(sess_);
    }

    SmartTurnV3Engine(const SmartTurnV3Engine&) = delete;
    SmartTurnV3Engine& operator=(const SmartTurnV3Engine&) = delete;

    // Input: 16 kHz mono int16 PCM buffer (trailing 8s analyzed).
    // Returns sigmoid probability [0..1] where > 0.5 means COMPLETE turn.
    float predict_pcm16(const int16_t* pcm, size_t n_samples) const {
        const size_t take = std::min(n_samples, static_cast<size_t>(WhisperLogMel::kMaxSamples));
        const int16_t* src = pcm + (n_samples - take);
        std::vector<float> f_audio(take);
        constexpr float kInv = 1.0f / 32768.0f;
        for (size_t i = 0; i < take; ++i) {
            f_audio[i] = static_cast<float>(src[i]) * kInv;
        }
        return predict_float(f_audio.data(), f_audio.size());
    }

    float predict_float(const float* audio, size_t n_samples) const {
        std::vector<float> features(WhisperLogMel::kNMels * WhisperLogMel::kNFrames);
        mel_.compute(audio, n_samples, features.data(), /*do_normalize=*/true);

        const OrtApi* api = rt_.api();
        const int64_t shape[3] = {1, WhisperLogMel::kNMels, WhisperLogMel::kNFrames};
        OrtValue* t_in = nullptr;
        rt_.check(api->CreateTensorWithDataAsOrtValue(
            rt_.mem_info(), features.data(), features.size() * sizeof(float),
            shape, 3, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &t_in));

        const char* in_names[1]  = {"input_features"};
        const char* out_names[1] = {"logits"};
        OrtValue* t_out = nullptr;

        std::lock_guard<std::mutex> lk(run_mu_);
        OrtStatus* st = api->Run(sess_, nullptr, in_names, &t_in, 1, out_names, 1, &t_out);
        api->ReleaseValue(t_in);
        rt_.check(st);

        float* raw_out = nullptr;
        rt_.check(api->GetTensorMutableData(t_out, reinterpret_cast<void**>(&raw_out)));
        const float prob = raw_out[0];
        api->ReleaseValue(t_out);
        return prob;
    }

    const WhisperLogMel& mel() const noexcept { return mel_; }

private:
    const OrtRuntime&  rt_;
    OrtSession*        sess_{nullptr};
    WhisperLogMel      mel_;
    mutable std::mutex run_mu_;
};

}  // namespace june

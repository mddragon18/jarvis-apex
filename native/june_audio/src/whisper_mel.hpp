#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace june {

// Ultra-fast pure C++20 Whisper-style Log-Mel extractor matching Pipecat's
// `compute_whisper_log_mel_features(audio, do_normalize=True)` bit-accurately (<1e-4 diff).
//
// Key optimizations over NumPy:
//   1. Exact mixed-radix 400-point real FFT (400 = 16 * 25: 25-pt 5x5 + twiddles + 16-pt radix-2)
//      with zero dynamic allocations and precomputed trig tables.
//   2. Sparse CSR Slaney 80-bin triangular mel filterbank (~8 nonzero bins/filter vs 201 dense),
//      cutting the mel projection by ~20x.
//   3. Output shape: [80][800] row-major float32 (exact input for `smart-turn-v3.2-cpu.onnx`).
class WhisperLogMel {
public:
    static constexpr int kSampleRate = 16000;
    static constexpr int kMaxSeconds = 8;
    static constexpr int kMaxSamples = kSampleRate * kMaxSeconds;  // 128000
    static constexpr int kNFft       = 400;
    static constexpr int kHalfFft    = kNFft / 2 + 1;              // 201
    static constexpr int kHopLength  = 160;
    static constexpr int kNMels      = 80;
    static constexpr int kNFrames    = 800;                        // (128000 / 160), trailing frame dropped

    WhisperLogMel() {
        init_hann();
        init_fft_tables();
        init_sparse_mel_filters();
    }

    // Input: 16 kHz float32 audio in [-1, 1], arbitrary length.
    // Truncates to last 8s or left-zero-pads to 8s (matching Pipecat `LocalSmartTurnAnalyzerV3`).
    // Output: `out_80x800` must have size >= 80 * 800.
    void compute(const float* audio, size_t n_in, float* out_80x800, bool do_normalize = true) const {
        // 1. Left-pad or keep trailing 8 seconds (128,000 samples)
        std::vector<float> x(kMaxSamples, 0.0f);
        if (n_in >= static_cast<size_t>(kMaxSamples)) {
            std::copy_n(audio + (n_in - kMaxSamples), kMaxSamples, x.data());
        } else if (n_in > 0) {
            const size_t pad_left = kMaxSamples - n_in;
            std::copy_n(audio, n_in, x.data() + pad_left);
        }

        // 2. Zero-mean unit-variance waveform normalization (float32, matching transformers/Pipecat)
        if (do_normalize) {
            double sum = 0.0;
            for (int i = 0; i < kMaxSamples; ++i) sum += x[i];
            const float mean = static_cast<float>(sum / static_cast<double>(kMaxSamples));
            double var_sum = 0.0;
            for (int i = 0; i < kMaxSamples; ++i) {
                const float d = x[i] - mean;
                x[i] = d;
                var_sum += static_cast<double>(d) * static_cast<double>(d);
            }
            const float inv_std = 1.0f / std::sqrt(static_cast<float>(var_sum / static_cast<double>(kMaxSamples)) + 1e-7f);
            for (int i = 0; i < kMaxSamples; ++i) x[i] *= inv_std;
        }

        // 3. Reflect-pad by pad = 200 on both ends
        constexpr int kPad = kNFft / 2;  // 200
        std::vector<double> padded(kMaxSamples + 2 * kPad);
        for (int i = 0; i < kPad; ++i) {
            padded[i] = static_cast<double>(x[kPad - i]);
        }
        for (int i = 0; i < kMaxSamples; ++i) {
            padded[kPad + i] = static_cast<double>(x[i]);
        }
        for (int i = 0; i < kPad; ++i) {
            padded[kPad + kMaxSamples + i] = static_cast<double>(x[kMaxSamples - 2 - i]);
        }

        // 4. For each of the 800 frames: window -> 400-pt RFFT -> power -> sparse mel -> log10
        std::array<double, kNFft> windowed{};
        std::array<double, kHalfFft> power{};
        float max_log = -1e30f;

        for (int f = 0; f < kNFrames; ++f) {
            const double* src = padded.data() + f * kHopLength;
            for (int n = 0; n < kNFft; ++n) {
                windowed[n] = src[n] * hann_[n];
            }
            rfft_400_power(windowed.data(), power.data());

            for (int m = 0; m < kNMels; ++m) {
                const auto& filt = mel_filters_[m];
                double acc = 0.0;
                const int end = filt.end;
                for (int b = filt.start, w = 0; b < end; ++b, ++w) {
                    acc += power[b] * filt.weights[w];
                }
                if (acc < 1e-10) acc = 1e-10;
                const float lg = static_cast<float>(std::log10(acc));
                out_80x800[m * kNFrames + f] = lg;
                if (lg > max_log) max_log = lg;
            }
        }

        // 5. Dynamic range clamp [max - 8.0, max] and Whisper scaling (x + 4) / 4
        const float floor_val = max_log - 8.0f;
        constexpr int kTotal = kNMels * kNFrames;
        for (int i = 0; i < kTotal; ++i) {
            float v = out_80x800[i];
            if (v < floor_val) v = floor_val;
            out_80x800[i] = (v + 4.0f) * 0.25f;
        }
    }

private:
    struct SparseMelFilter {
        int start{0};
        int end{0};
        std::vector<double> weights;
    };

    static double hz_to_mel_slaney(double freq) noexcept {
        constexpr double min_log_hz  = 1000.0;
        constexpr double min_log_mel = 15.0;
        const double logstep = 27.0 / std::log(6.4);
        if (freq >= min_log_hz) {
            return min_log_mel + std::log(freq / min_log_hz) * logstep;
        }
        return 3.0 * freq / 200.0;
    }

    static double mel_to_hz_slaney(double mel) noexcept {
        constexpr double min_log_hz  = 1000.0;
        constexpr double min_log_mel = 15.0;
        const double logstep = std::log(6.4) / 27.0;
        if (mel >= min_log_mel) {
            return min_log_hz * std::exp(logstep * (mel - min_log_mel));
        }
        return 200.0 * mel / 3.0;
    }

    void init_hann() {
        constexpr double two_pi = 6.283185307179586476925286766559;
        // Periodic Hann window matching np.hanning(401)[:-1] / torch.hann_window(400)
        for (int n = 0; n < kNFft; ++n) {
            hann_[n] = 0.5 - 0.5 * std::cos(two_pi * static_cast<double>(n) / static_cast<double>(kNFft));
        }
    }

    void init_fft_tables() {
        constexpr double two_pi = 6.283185307179586476925286766559;
        // Mixed-radix 400 = 16 (N1) * 25 (N2)
        // Twiddle W_400^(k1 * n2) for k1 in [0..15], n2 in [0..24]
        for (int k1 = 0; k1 < 16; ++k1) {
            for (int n2 = 0; n2 < 25; ++n2) {
                const double ang = -two_pi * static_cast<double>(k1 * n2) / 400.0;
                tw400_re_[k1][n2] = std::cos(ang);
                tw400_im_[k1][n2] = std::sin(ang);
            }
        }
        // Radix-25 = 5 * 5 twiddles W_25^(k * n) for k in [0..4], n in [0..4]
        for (int k = 0; k < 5; ++k) {
            for (int n = 0; n < 5; ++n) {
                const double ang = -two_pi * static_cast<double>(k * n) / 25.0;
                tw25_re_[k][n] = std::cos(ang);
                tw25_im_[k][n] = std::sin(ang);
            }
        }
        // Radix-16 stage twiddles W_16^k
        for (int k = 0; k < 8; ++k) {
            const double ang = -two_pi * static_cast<double>(k) / 16.0;
            tw16_re_[k] = std::cos(ang);
            tw16_im_[k] = std::sin(ang);
        }
    }

    void init_sparse_mel_filters() {
        const double mel_min = hz_to_mel_slaney(0.0);
        const double mel_max = hz_to_mel_slaney(static_cast<double>(kSampleRate) / 2.0);

        std::array<double, kNMels + 2> filter_freqs{};
        for (int i = 0; i < kNMels + 2; ++i) {
            const double m = mel_min + (mel_max - mel_min) * static_cast<double>(i) / static_cast<double>(kNMels + 1);
            filter_freqs[i] = mel_to_hz_slaney(m);
        }

        std::array<double, kHalfFft> fft_freqs{};
        for (int b = 0; b < kHalfFft; ++b) {
            fft_freqs[b] = (static_cast<double>(kSampleRate / 2) * static_cast<double>(b)) / static_cast<double>(kHalfFft - 1);
        }

        for (int m = 0; m < kNMels; ++m) {
            const double f_left   = filter_freqs[m];
            const double f_center = filter_freqs[m + 1];
            const double f_right  = filter_freqs[m + 2];
            const double enorm    = 2.0 / (f_right - f_left);
            const double inv_down = 1.0 / (f_center - f_left);
            const double inv_up   = 1.0 / (f_right - f_center);

            SparseMelFilter sf;
            int first = -1, last = -1;
            std::array<double, kHalfFft> dense{};
            for (int b = 0; b < kHalfFft; ++b) {
                const double down = (fft_freqs[b] - f_left) * inv_down;
                const double up   = (f_right - fft_freqs[b]) * inv_up;
                const double w    = std::max(0.0, std::min(down, up)) * enorm;
                dense[b] = w;
                if (w > 0.0) {
                    if (first < 0) first = b;
                    last = b + 1;
                }
            }
            if (first >= 0) {
                sf.start = first;
                sf.end   = last;
                sf.weights.assign(dense.begin() + first, dense.begin() + last);
            }
            mel_filters_[m] = std::move(sf);
        }
    }

    // 5-point complex DFT (unrolled Winograd/Rader constants)
    static inline void dft5(
        const double* ir, const double* ii,
        double* or_, double* oi) noexcept {
        constexpr double c1 =  0.30901699437494742410;   //  cos(2pi/5)
        constexpr double s1 =  0.95105651629515357212;   //  sin(2pi/5)
        constexpr double c2 = -0.80901699437494742410;   //  cos(4pi/5)
        constexpr double s2 =  0.58778525229247312917;   //  sin(4pi/5)

        const double t1r = ir[1] + ir[4], t1i = ii[1] + ii[4];
        const double t2r = ir[2] + ir[3], t2i = ii[2] + ii[3];
        const double t3r = ir[1] - ir[4], t3i = ii[1] - ii[4];
        const double t4r = ir[2] - ir[3], t4i = ii[2] - ii[3];

        or_[0] = ir[0] + t1r + t2r;
        oi[0]  = ii[0] + t1i + t2i;

        const double m1r = ir[0] + c1 * t1r + c2 * t2r;
        const double m1i = ii[0] + c1 * t1i + c2 * t2i;
        const double m2r = s1 * t3r + s2 * t4r;
        const double m2i = s1 * t3i + s2 * t4i;

        or_[1] = m1r + m2i;
        oi[1]  = m1i - m2r;
        or_[4] = m1r - m2i;
        oi[4]  = m1i + m2r;

        const double m3r = ir[0] + c2 * t1r + c1 * t2r;
        const double m3i = ii[0] + c2 * t1i + c1 * t2i;
        const double m4r = s2 * t3r - s1 * t4r;
        const double m4i = s2 * t3i - s1 * t4i;

        or_[2] = m3r + m4i;
        oi[2]  = m3i - m4r;
        or_[3] = m3r - m4i;
        oi[3]  = m3i + m4r;
    }

    // 16-point radix-2 DIF/DIT complex FFT (in-place)
    inline void fft16(double* re, double* im) const noexcept {
        // Bit-reversal permutation for N=16
        static constexpr int kRev[16] = {0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15};
        double tr[16], ti[16];
        for (int i = 0; i < 16; ++i) {
            tr[i] = re[kRev[i]];
            ti[i] = im[kRev[i]];
        }
        // Stage 1 (len=2)
        for (int i = 0; i < 16; i += 2) {
            const double ar = tr[i], ai = ti[i], br = tr[i + 1], bi = ti[i + 1];
            tr[i] = ar + br; ti[i] = ai + bi;
            tr[i + 1] = ar - br; ti[i + 1] = ai - bi;
        }
        // Stage 2 (len=4, twiddles 1, -i)
        for (int i = 0; i < 16; i += 4) {
            const double a0r = tr[i],     a0i = ti[i];
            const double a1r = tr[i + 1], a1i = ti[i + 1];
            const double b0r = tr[i + 2], b0i = ti[i + 2];
            const double b1r = ti[i + 3], b1i = -tr[i + 3];  // * (-i)
            tr[i]     = a0r + b0r; ti[i]     = a0i + b0i;
            tr[i + 2] = a0r - b0r; ti[i + 2] = a0i - b0i;
            tr[i + 1] = a1r + b1r; ti[i + 1] = a1i + b1i;
            tr[i + 3] = a1r - b1r; ti[i + 3] = a1i - b1i;
        }
        // Stage 3 (len=8)
        for (int i = 0; i < 16; i += 8) {
            for (int k = 0; k < 4; ++k) {
                const double wr = tw16_re_[k * 2];
                const double wi = tw16_im_[k * 2];
                const double br = tr[i + k + 4] * wr - ti[i + k + 4] * wi;
                const double bi = tr[i + k + 4] * wi + ti[i + k + 4] * wr;
                const double ar = tr[i + k], ai = ti[i + k];
                tr[i + k]     = ar + br; ti[i + k]     = ai + bi;
                tr[i + k + 4] = ar - br; ti[i + k + 4] = ai - bi;
            }
        }
        // Stage 4 (len=16)
        for (int k = 0; k < 8; ++k) {
            const double wr = tw16_re_[k];
            const double wi = tw16_im_[k];
            const double br = tr[k + 8] * wr - ti[k + 8] * wi;
            const double bi = tr[k + 8] * wi + ti[k + 8] * wr;
            const double ar = tr[k], ai = ti[k];
            re[k]     = ar + br; im[k]     = ai + bi;
            re[k + 8] = ar - br; im[k + 8] = ai - bi;
        }
    }

    // 25-point complex DFT via 5x5 Cooley-Tukey
    inline void dft25(const double* in_re, const double* in_im, double* out_re, double* out_im) const noexcept {
        double mid_re[5][5], mid_im[5][5];
        double r5[5], i5[5], o5r[5], o5i[5];

        // 5 column DFTs (stride 5)
        for (int n2 = 0; n2 < 5; ++n2) {
            for (int n1 = 0; n1 < 5; ++n1) {
                r5[n1] = in_re[5 * n1 + n2];
                i5[n1] = in_im[5 * n1 + n2];
            }
            dft5(r5, i5, o5r, o5i);
            for (int k1 = 0; k1 < 5; ++k1) {
                const double wr = tw25_re_[k1][n2];
                const double wi = tw25_im_[k1][n2];
                mid_re[k1][n2] = o5r[k1] * wr - o5i[k1] * wi;
                mid_im[k1][n2] = o5r[k1] * wi + o5i[k1] * wr;
            }
        }
        // 5 row DFTs
        for (int k1 = 0; k1 < 5; ++k1) {
            dft5(mid_re[k1], mid_im[k1], o5r, o5i);
            for (int k2 = 0; k2 < 5; ++k2) {
                const int idx = k1 + 5 * k2;
                out_re[idx] = o5r[k2];
                out_im[idx] = o5i[k2];
            }
        }
    }

    // Exact 400-point real-input power spectrum |RFFT(x)|^2 for bins 0..200.
    // Factors N = 400 = 16 (N1) * 25 (N2) via Cooley-Tukey.
    inline void rfft_400_power(const double* x, double* out_power_201) const noexcept {
        // Step 1: 25 independent 16-pt FFTs on columns n = 25 * n1 + n2
        double stage1_re[16][25];
        double stage1_im[16][25];
        double col_re[16], col_im[16];

        for (int n2 = 0; n2 < 25; ++n2) {
            for (int n1 = 0; n1 < 16; ++n1) {
                col_re[n1] = x[25 * n1 + n2];
                col_im[n1] = 0.0;
            }
            fft16(col_re, col_im);
            for (int k1 = 0; k1 < 16; ++k1) {
                const double wr = tw400_re_[k1][n2];
                const double wi = tw400_im_[k1][n2];
                stage1_re[k1][n2] = col_re[k1] * wr - col_im[k1] * wi;
                stage1_im[k1][n2] = col_re[k1] * wi + col_im[k1] * wr;
            }
        }

        // Step 2: 16 independent 25-pt DFTs -> output bin k = k1 + 16 * k2
        // Since x is real, we only need k <= 200.
        double row_re[25], row_im[25];
        for (int k1 = 0; k1 < 16; ++k1) {
            dft25(stage1_re[k1], stage1_im[k1], row_re, row_im);
            for (int k2 = 0; k2 < 25; ++k2) {
                const int k = k1 + 16 * k2;
                if (k <= kHalfFft - 1) {
                    out_power_201[k] = row_re[k2] * row_re[k2] + row_im[k2] * row_im[k2];
                }
            }
        }
    }

    std::array<double, kNFft> hann_{};
    double tw400_re_[16][25]{};
    double tw400_im_[16][25]{};
    double tw25_re_[5][5]{};
    double tw25_im_[5][5]{};
    double tw16_re_[8]{};
    double tw16_im_[8]{};
    std::array<SparseMelFilter, kNMels> mel_filters_{};
};

}  // namespace june

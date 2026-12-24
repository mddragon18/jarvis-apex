#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

namespace june {

// Lock-free single-producer single-consumer ring buffer for real-time PipeWire callbacks.
// Capacity must be a power of 2.
template <typename T>
class SpscRing {
public:
    explicit SpscRing(size_t pow2_capacity)
        : buf_(pow2_capacity), mask_(pow2_capacity - 1) {}

    size_t capacity() const noexcept { return buf_.size() - 1; }

    size_t available_read() const noexcept {
        const size_t w = write_idx_.load(std::memory_order_acquire);
        const size_t r = read_idx_.load(std::memory_order_relaxed);
        return (w - r) & mask_;
    }

    size_t available_write() const noexcept {
        return capacity() - available_read();
    }

    size_t push(const T* data, size_t count) noexcept {
        const size_t w = write_idx_.load(std::memory_order_relaxed);
        const size_t r = read_idx_.load(std::memory_order_acquire);
        const size_t free_space = (r - w - 1) & mask_;
        const size_t n = std::min(count, free_space);
        if (n == 0) return 0;

        const size_t first = std::min(n, buf_.size() - w);
        std::memcpy(buf_.data() + w, data, first * sizeof(T));
        if (n > first) {
            std::memcpy(buf_.data(), data + first, (n - first) * sizeof(T));
        }
        write_idx_.store((w + n) & mask_, std::memory_order_release);
        return n;
    }

    size_t pop(T* out, size_t count) noexcept {
        const size_t r = read_idx_.load(std::memory_order_relaxed);
        const size_t w = write_idx_.load(std::memory_order_acquire);
        const size_t avail = (w - r) & mask_;
        const size_t n = std::min(count, avail);
        if (n == 0) return 0;

        const size_t first = std::min(n, buf_.size() - r);
        std::memcpy(out, buf_.data() + r, first * sizeof(T));
        if (n > first) {
            std::memcpy(out + first, buf_.data(), (n - first) * sizeof(T));
        }
        read_idx_.store((r + n) & mask_, std::memory_order_release);
        return n;
    }

    void clear() noexcept {
        read_idx_.store(write_idx_.load(std::memory_order_acquire), std::memory_order_release);
    }

private:
    std::vector<T>      buf_;
    size_t              mask_;
    alignas(64) std::atomic<size_t> write_idx_{0};
    alignas(64) std::atomic<size_t> read_idx_{0};
};

// Fixed-allocation continuous 16 kHz mono PCM16 ring buffer (default 180s = 5.76 MB).
// Serves both sub-second wake pre-roll AND Phase 2 ambient "dashcam" snapshots with zero allocations.
class AmbientPcmRing {
public:
    explicit AmbientPcmRing(size_t max_samples = 16000 * 180)
        : buf_(max_samples, 0), cap_(max_samples) {}

    void push(const int16_t* samples, size_t n) {
        if (!samples || n == 0) return;
        std::lock_guard<std::mutex> lk(mu_);
        if (n >= cap_) {
            std::memcpy(buf_.data(), samples + (n - cap_), cap_ * sizeof(int16_t));
            head_ = 0;
            size_ = cap_;
            return;
        }
        const size_t first = std::min(n, cap_ - head_);
        std::memcpy(buf_.data() + head_, samples, first * sizeof(int16_t));
        if (n > first) {
            std::memcpy(buf_.data(), samples + first, (n - first) * sizeof(int16_t));
        }
        head_ = (head_ + n) % cap_;
        size_ = std::min(cap_, size_ + n);
    }

    std::vector<int16_t> snapshot_last(size_t requested_samples) const {
        std::lock_guard<std::mutex> lk(mu_);
        const size_t n = std::min(requested_samples, size_);
        std::vector<int16_t> out(n);
        if (n == 0) return out;

        const size_t start = (head_ + cap_ - n) % cap_;
        const size_t first = std::min(n, cap_ - start);
        std::memcpy(out.data(), buf_.data() + start, first * sizeof(int16_t));
        if (n > first) {
            std::memcpy(out.data() + first, buf_.data(), (n - first) * sizeof(int16_t));
        }
        return out;
    }

    void clear() {
        std::lock_guard<std::mutex> lk(mu_);
        head_ = 0;
        size_ = 0;
    }

    size_t size_samples() const {
        std::lock_guard<std::mutex> lk(mu_);
        return size_;
    }

private:
    mutable std::mutex   mu_;
    std::vector<int16_t> buf_;
    size_t               cap_;
    size_t               head_{0};
    size_t               size_{0};
};

}  // namespace june

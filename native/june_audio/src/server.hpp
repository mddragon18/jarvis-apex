#pragma once

#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "protocol.hpp"

namespace june {

// Clean full-duplex binary-framed UNIX domain socket server (`/run/user/1000/jarvis/audio.sock`).
// Supports automatic client re-attachment if `jarvis_voice` restarts while `june-audio` stays warm.
class AudioIpcServer {
public:
    using CommandHandler = std::function<void(MsgType type, uint16_t channel_id, const uint8_t* payload, uint32_t len)>;

    AudioIpcServer(const std::string& sock_path, CommandHandler on_cmd)
        : sock_path_(sock_path), on_cmd_(std::move(on_cmd)) {
        std::filesystem::path p(sock_path_);
        if (p.has_parent_path()) {
            std::filesystem::create_directories(p.parent_path());
        }
        ::unlink(sock_path_.c_str());

        listen_fd_ = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
        if (listen_fd_ < 0) throw std::runtime_error("socket(AF_UNIX) failed");

        struct sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        std::strncpy(addr.sun_path, sock_path_.c_str(), sizeof(addr.sun_path) - 1);
        if (::bind(listen_fd_, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) < 0) {
            ::close(listen_fd_);
            throw std::runtime_error("bind(" + sock_path_ + ") failed: " + std::strerror(errno));
        }
        ::chmod(sock_path_.c_str(), 0600);
        if (::listen(listen_fd_, 4) < 0) {
            ::close(listen_fd_);
            throw std::runtime_error("listen() failed");
        }
        accept_thread_ = std::thread(&AudioIpcServer::accept_loop, this);
    }

    ~AudioIpcServer() {
        stop();
    }

    void stop() {
        if (stop_.exchange(true)) return;
        if (listen_fd_ >= 0) {
            ::shutdown(listen_fd_, SHUT_RDWR);
            ::close(listen_fd_);
            listen_fd_ = -1;
        }
        {
            std::lock_guard<std::mutex> lk(write_mu_);
            if (client_fd_ >= 0) {
                ::shutdown(client_fd_, SHUT_RDWR);
                ::close(client_fd_);
                client_fd_ = -1;
            }
        }
        if (accept_thread_.joinable()) accept_thread_.join();
        ::unlink(sock_path_.c_str());
    }

    bool send_event(MsgType type, uint16_t channel_id, const void* payload, uint32_t len) {
        std::lock_guard<std::mutex> lk(write_mu_);
        if (client_fd_ < 0) return false;

        FrameHeader hdr{static_cast<uint8_t>(type), 0, channel_id, len};
        if (!write_all(client_fd_, &hdr, sizeof(hdr))) {
            close_client_locked();
            return false;
        }
        if (len > 0 && payload != nullptr) {
            if (!write_all(client_fd_, payload, len)) {
                close_client_locked();
                return false;
            }
        }
        return true;
    }

    bool has_client() const noexcept {
        return has_client_.load(std::memory_order_relaxed);
    }

private:
    static bool read_exact(int fd, void* dst, size_t n) {
        auto* p = static_cast<uint8_t*>(dst);
        size_t got = 0;
        while (got < n) {
            const ssize_t r = ::recv(fd, p + got, n - got, 0);
            if (r == 0) return false;
            if (r < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            got += static_cast<size_t>(r);
        }
        return true;
    }

    static bool write_all(int fd, const void* src, size_t n) {
        auto* p = static_cast<const uint8_t*>(src);
        size_t sent = 0;
        while (sent < n) {
            const ssize_t w = ::send(fd, p + sent, n - sent, MSG_NOSIGNAL);
            if (w <= 0) {
                if (w < 0 && errno == EINTR) continue;
                return false;
            }
            sent += static_cast<size_t>(w);
        }
        return true;
    }

    void close_client_locked() {
        if (client_fd_ >= 0) {
            ::close(client_fd_);
            client_fd_ = -1;
        }
        has_client_.store(false, std::memory_order_relaxed);
    }

    void accept_loop() {
        while (!stop_.load(std::memory_order_relaxed)) {
            int fd = ::accept4(listen_fd_, nullptr, nullptr, SOCK_CLOEXEC);
            if (fd < 0) {
                if (errno == EINTR) continue;
                if (stop_.load(std::memory_order_relaxed)) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
                continue;
            }

            // Enlarge socket buffers for smooth 24kHz TTS bursts
            int buf_sz = 1 << 20;
            ::setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf_sz, sizeof(buf_sz));
            ::setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf_sz, sizeof(buf_sz));

            {
                std::lock_guard<std::mutex> lk(write_mu_);
                close_client_locked();
                client_fd_ = fd;
                has_client_.store(true, std::memory_order_relaxed);
            }
            std::cerr << "[june-audio:ipc] Brain client connected on " << sock_path_ << "\n";

            std::vector<uint8_t> payload;
            while (!stop_.load(std::memory_order_relaxed)) {
                FrameHeader hdr{};
                if (!read_exact(fd, &hdr, sizeof(hdr))) break;
                if (hdr.payload_len > 16 * 1024 * 1024) break;
                payload.resize(hdr.payload_len);
                if (hdr.payload_len > 0 && !read_exact(fd, payload.data(), hdr.payload_len)) break;
                if (on_cmd_) {
                    on_cmd_(static_cast<MsgType>(hdr.type), hdr.channel_id, payload.data(), hdr.payload_len);
                }
            }

            {
                std::lock_guard<std::mutex> lk(write_mu_);
                if (client_fd_ == fd) {
                    close_client_locked();
                } else {
                    ::close(fd);
                }
            }
            std::cerr << "[june-audio:ipc] Brain client disconnected\n";
        }
    }

    std::string       sock_path_;
    CommandHandler    on_cmd_;
    int               listen_fd_{-1};
    int               client_fd_{-1};
    std::mutex        write_mu_;
    std::atomic<bool> has_client_{false};
    std::atomic<bool> stop_{false};
    std::thread       accept_thread_;
};

}  // namespace june

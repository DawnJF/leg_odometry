#include "leg_odometry/udp_sender.hpp"

#include <cerrno>
#include <cstring>
#include <netdb.h>
#include <stdexcept>
#include <sys/socket.h>
#include <unistd.h>

namespace leg_odometry {

struct UdpSender::Impl {
    int fd = -1;
    sockaddr_storage address{};
    socklen_t address_length = 0;
    std::string target;

    ~Impl() {
        if (fd >= 0) ::close(fd);
    }
};

UdpSender::UdpSender(const std::string& host, int port) : impl_(std::make_unique<Impl>()) {
    if (host.empty()) throw std::runtime_error("empty UDP destination host");
    if (port <= 0 || port > 65535) throw std::runtime_error("invalid UDP destination port");
    addrinfo hints{};
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_DGRAM;
    const std::string service = std::to_string(port);
    addrinfo* result = nullptr;
    const int status = getaddrinfo(host.c_str(), service.c_str(), &hints, &result);
    if (status != 0) {
        throw std::runtime_error("cannot resolve UDP destination " + host + ": " + gai_strerror(status));
    }
    impl_->fd = ::socket(result->ai_family, result->ai_socktype, result->ai_protocol);
    if (impl_->fd < 0) {
        const std::string error = std::strerror(errno);
        freeaddrinfo(result);
        throw std::runtime_error("cannot create UDP socket: " + error);
    }
    int enabled = 1;
    setsockopt(impl_->fd, SOL_SOCKET, SO_BROADCAST, &enabled, sizeof(enabled));
    std::memcpy(&impl_->address, result->ai_addr, result->ai_addrlen);
    impl_->address_length = static_cast<socklen_t>(result->ai_addrlen);
    impl_->target = host + ":" + service;
    freeaddrinfo(result);
}

UdpSender::~UdpSender() = default;
UdpSender::UdpSender(UdpSender&&) noexcept = default;
UdpSender& UdpSender::operator=(UdpSender&&) noexcept = default;

bool UdpSender::send(const std::string& payload) {
    if (!impl_ || impl_->fd < 0 || payload.empty()) return false;
    for (;;) {
        const ssize_t written = ::sendto(impl_->fd, payload.data(), payload.size(), MSG_DONTWAIT,
                                         reinterpret_cast<const sockaddr*>(&impl_->address),
                                         impl_->address_length);
        if (written >= 0) return true;
        if (errno == EINTR) continue;
        return false;
    }
}

std::string UdpSender::target() const {
    return impl_ ? impl_->target : std::string();
}

}

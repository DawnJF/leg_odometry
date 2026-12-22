#pragma once

#include <memory>
#include <string>

namespace leg_odometry {

class UdpSender {
public:
    UdpSender(const std::string& host, int port);
    ~UdpSender();
    UdpSender(const UdpSender&) = delete;
    UdpSender& operator=(const UdpSender&) = delete;
    UdpSender(UdpSender&&) noexcept;
    UdpSender& operator=(UdpSender&&) noexcept;

    bool send(const std::string& payload);
    std::string target() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}

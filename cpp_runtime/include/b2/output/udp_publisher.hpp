#pragma once

#include <cstdint>
#include <string>
#include <string_view>

namespace b2 {

class UdpJsonPublisher {
public:
    UdpJsonPublisher(const std::string& host, std::uint16_t port);
    ~UdpJsonPublisher() noexcept;

    UdpJsonPublisher(const UdpJsonPublisher&) = delete;
    UdpJsonPublisher& operator=(const UdpJsonPublisher&) = delete;

    [[nodiscard]] bool is_open() const noexcept { return open_; }
    bool publish(std::string_view json_payload) noexcept;
    void close() noexcept;

private:
    bool open_{false};
    std::intptr_t sock_{-1};
    bool wsa_initialized_{false};
    std::string host_;
    std::uint16_t port_{0};
};

}  // namespace b2

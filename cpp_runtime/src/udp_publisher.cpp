#include "b2/output/udp_publisher.hpp"

#include <cstring>

#ifdef B2_WITH_UDP
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif
#endif

namespace b2 {

UdpJsonPublisher::UdpJsonPublisher(const std::string& host, std::uint16_t port)
    : host_(host), port_(port) {
#ifdef B2_WITH_UDP
    if (host.empty() || port == 0) {
        return;
    }
#ifdef _WIN32
    WSADATA wsa_data{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa_data) != 0) {
        return;
    }
    wsa_initialized_ = true;
    SOCKET s = ::socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    if (s == INVALID_SOCKET) {
        WSACleanup();
        wsa_initialized_ = false;
        return;
    }
    sock_ = static_cast<std::intptr_t>(s);
#else
    const int s = ::socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    if (s < 0) {
        return;
    }
    sock_ = static_cast<std::intptr_t>(s);
#endif
    open_ = true;
#else
    (void)host;
    (void)port;
#endif
}

UdpJsonPublisher::~UdpJsonPublisher() noexcept {
    close();
}

bool UdpJsonPublisher::publish(std::string_view json_payload) noexcept {
#ifdef B2_WITH_UDP
    if (!open_ || json_payload.empty() || json_payload.size() > 65000U) {
        return false;
    }
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port_);
    if (inet_pton(AF_INET, host_.c_str(), &addr.sin_addr) != 1) {
        return false;
    }
#ifdef _WIN32
    const int sent = ::sendto(
        static_cast<SOCKET>(sock_),
        json_payload.data(),
        static_cast<int>(json_payload.size()),
        0,
        reinterpret_cast<const sockaddr*>(&addr),
        static_cast<int>(sizeof(addr))
    );
    return sent == static_cast<int>(json_payload.size());
#else
    const ssize_t sent = ::sendto(
        static_cast<int>(sock_),
        json_payload.data(),
        json_payload.size(),
        0,
        reinterpret_cast<const sockaddr*>(&addr),
        static_cast<socklen_t>(sizeof(addr))
    );
    return sent == static_cast<ssize_t>(json_payload.size());
#endif
#else
    (void)json_payload;
    return false;
#endif
}

void UdpJsonPublisher::close() noexcept {
#ifdef B2_WITH_UDP
    if (open_) {
#ifdef _WIN32
        const SOCKET s = static_cast<SOCKET>(sock_);
        if (s != INVALID_SOCKET) {
            ::closesocket(s);
        }
#else
        if (sock_ >= 0) {
            ::close(static_cast<int>(sock_));
        }
#endif
    }
    sock_ = -1;
    open_ = false;
#ifdef _WIN32
    if (wsa_initialized_) {
        WSACleanup();
        wsa_initialized_ = false;
    }
#endif
#endif
}

}  // namespace b2

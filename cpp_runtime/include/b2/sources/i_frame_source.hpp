#pragma once

#include "b2/types.hpp"

namespace b2 {

class IFrameSource {
public:
    IFrameSource() = default;
    virtual ~IFrameSource() = default;

    IFrameSource(const IFrameSource&) = delete;
    IFrameSource& operator=(const IFrameSource&) = delete;
    IFrameSource(IFrameSource&&) = delete;
    IFrameSource& operator=(IFrameSource&&) = delete;

    // Reads the next frame into out_packet, reusing out_packet's internal buffers.
    // Returns false on EOF, error, disconnect, or after close().
    virtual bool read(FramePacket& out_packet) = 0;

    [[nodiscard]] virtual bool is_stream() const noexcept = 0;
    [[nodiscard]] virtual SourceType source_type() const noexcept = 0;
    virtual void close() noexcept = 0;
};

}  // namespace b2

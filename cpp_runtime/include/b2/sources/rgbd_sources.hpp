#pragma once

#include <cstddef>
#include <filesystem>
#include <memory>
#include <optional>
#include <vector>

#include "b2/sources/i_frame_source.hpp"
#include "b2/types.hpp"

namespace b2 {

class MockRgbdSource final : public IFrameSource {
public:
    explicit MockRgbdSource(std::filesystem::path dataset_dir);

    bool read(FramePacket& out_packet) override;

    [[nodiscard]] bool is_stream() const noexcept override { return true; }
    [[nodiscard]] SourceType source_type() const noexcept override { return SourceType::Rgbd; }
    void close() noexcept override;

    [[nodiscard]] std::size_t pair_count() const noexcept { return pairs_.size(); }

private:
    struct FramePair {
        std::filesystem::path rgb_path;
        std::filesystem::path depth_path;
    };

    std::filesystem::path dataset_dir_;
    std::vector<FramePair> pairs_;
    std::optional<CameraIntrinsics> intrinsics_;
    std::size_t cursor_{0};
    std::uint64_t next_frame_id_{0};
    bool closed_{false};
};

class RealSenseSource final : public IFrameSource {
public:
    explicit RealSenseSource(std::string serial_or_empty = {});
    ~RealSenseSource() override;

    RealSenseSource(const RealSenseSource&) = delete;
    RealSenseSource& operator=(const RealSenseSource&) = delete;

    bool read(FramePacket& out_packet) override;

    [[nodiscard]] bool is_stream() const noexcept override { return true; }
    [[nodiscard]] SourceType source_type() const noexcept override { return SourceType::Rgbd; }
    void close() noexcept override;
    [[nodiscard]] bool is_available() const noexcept { return available_; }

private:
    bool available_{false};
    std::uint64_t next_frame_id_{0};
#ifdef B2_WITH_REALSENSE
    struct Impl;
    std::unique_ptr<Impl> impl_;
#endif
};

class OrbbecSource final : public IFrameSource {
public:
    explicit OrbbecSource(std::string device_id_or_empty = {});
    ~OrbbecSource() override;

    OrbbecSource(const OrbbecSource&) = delete;
    OrbbecSource& operator=(const OrbbecSource&) = delete;

    bool read(FramePacket& out_packet) override;

    [[nodiscard]] bool is_stream() const noexcept override { return true; }
    [[nodiscard]] SourceType source_type() const noexcept override { return SourceType::Rgbd; }
    void close() noexcept override;
    [[nodiscard]] bool is_available() const noexcept { return available_; }

private:
    bool available_{false};
};

[[nodiscard]] std::unique_ptr<IFrameSource> create_rgbd_source(
    const std::filesystem::path& target_or_device
);

}  // namespace b2

#pragma once

#include "b2/sources/i_frame_source.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <vector>

#ifdef B2_HAS_OPENCV
#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>
#endif

namespace b2 {

class ImageSource final : public IFrameSource {
public:
    explicit ImageSource(std::filesystem::path image_path);
    ~ImageSource() override = default;

    bool read(FramePacket& out_packet) override;

    [[nodiscard]] bool is_stream() const noexcept override {
        return false;
    }

    [[nodiscard]] SourceType source_type() const noexcept override {
        return SourceType::Image;
    }

    void close() noexcept override;

private:
    std::filesystem::path image_path_;
    bool consumed_{false};
    bool closed_{false};
    std::uint64_t next_frame_id_{0};
};

class VideoSource final : public IFrameSource {
public:
    explicit VideoSource(std::filesystem::path video_or_frames_dir);
    ~VideoSource() override;

    bool read(FramePacket& out_packet) override;

    [[nodiscard]] bool is_stream() const noexcept override {
        return true;
    }

    [[nodiscard]] SourceType source_type() const noexcept override {
        return SourceType::Video;
    }

    void close() noexcept override;

private:
    std::vector<std::filesystem::path> frame_paths_;
    std::size_t frame_index_{0};
    bool use_directory_mode_{false};
    bool closed_{false};
    std::uint64_t next_frame_id_{0};

#ifdef B2_HAS_OPENCV
    cv::VideoCapture capture_;
    cv::Mat frame_scratch_;
#endif
};

class WebcamSource final : public IFrameSource {
public:
    explicit WebcamSource(
        int camera_index = 0,
        int max_frames = -1,
        std::filesystem::path fallback_frames_dir = {});
    ~WebcamSource() override;

    bool read(FramePacket& out_packet) override;

    [[nodiscard]] bool is_stream() const noexcept override {
        return true;
    }

    [[nodiscard]] SourceType source_type() const noexcept override {
        return SourceType::Webcam;
    }

    void close() noexcept override;

private:
    int max_frames_{-1};
    std::vector<std::filesystem::path> fallback_paths_;
    std::size_t fallback_index_{0};
    bool use_fallback_dir_{false};
    bool closed_{false};
    std::uint64_t next_frame_id_{0};

#ifdef B2_HAS_OPENCV
    cv::VideoCapture capture_;
    cv::Mat frame_scratch_;
#endif
};

}  // namespace b2

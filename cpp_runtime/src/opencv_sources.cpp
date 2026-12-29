#include "b2/sources/opencv_sources.hpp"

#include "b2/util/image_io.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <string>
#include <system_error>
#include <utility>

namespace b2 {

namespace {

[[nodiscard]] std::int64_t current_timestamp_ms() noexcept {
    const auto now = std::chrono::system_clock::now();
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               now.time_since_epoch())
        .count();
}

[[nodiscard]] std::string to_lower_ascii(std::string value) {
    for (char& ch : value) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return value;
}

[[nodiscard]] bool is_supported_frame_extension(const std::filesystem::path& path) {
    const std::string ext = to_lower_ascii(path.extension().string());
    return ext == ".bmp" || ext == ".ppm" || ext == ".png" || ext == ".jpg" || ext == ".jpeg";
}

[[nodiscard]] std::vector<std::filesystem::path> collect_sorted_frame_paths(
    const std::filesystem::path& dir_path) {
    std::vector<std::filesystem::path> paths;
    std::error_code ec;
    if (dir_path.empty() || !std::filesystem::is_directory(dir_path, ec) || ec) {
        return paths;
    }

    std::filesystem::directory_iterator it(dir_path, ec);
    if (ec) {
        return paths;
    }

    for (const auto& entry : it) {
        std::error_code entry_ec;
        if (!entry.is_regular_file(entry_ec) || entry_ec) {
            continue;
        }
        const std::filesystem::path& candidate = entry.path();
        if (is_supported_frame_extension(candidate)) {
            paths.push_back(candidate);
        }
    }

    std::sort(
        paths.begin(),
        paths.end(),
        [](const std::filesystem::path& lhs, const std::filesystem::path& rhs) {
            return lhs.filename().generic_string() < rhs.filename().generic_string();
        });

    return paths;
}

void finalize_rgb_packet(
    FramePacket& out_packet,
    std::uint64_t& next_frame_id,
    SourceType source_type) noexcept {
    out_packet.frame_id = next_frame_id++;
    out_packet.timestamp_ms = current_timestamp_ms();
    out_packet.source_type = source_type;
    out_packet.depth_mm.clear();
    out_packet.intrinsics.reset();
}

#ifdef B2_HAS_OPENCV
[[nodiscard]] bool copy_cv_mat_to_bgr_buffer(const cv::Mat& src, ImageBuffer& dst) {
    if (src.empty() || src.depth() != CV_8U) {
        return false;
    }

    const int width = src.cols;
    const int height = src.rows;
    const int channels = src.channels();
    if (width <= 0 || height <= 0) {
        return false;
    }

    if (channels == 3) {
        dst.resize(width, height, 3);
        const std::size_t row_bytes = dst.step_bytes();
        if (src.isContinuous()) {
            std::copy_n(src.data, dst.size_bytes(), dst.data());
        } else {
            for (int y = 0; y < height; ++y) {
                std::copy_n(src.ptr<std::uint8_t>(y), row_bytes, dst.ptr_row(y));
            }
        }
        return true;
    }

    if (channels == 4) {
        dst.resize(width, height, 3);
        for (int y = 0; y < height; ++y) {
            const std::uint8_t* src_row = src.ptr<std::uint8_t>(y);
            std::uint8_t* dst_row = dst.ptr_row(y);
            for (int x = 0; x < width; ++x) {
                const std::size_t src_idx = static_cast<std::size_t>(x) * 4U;
                const std::size_t dst_idx = static_cast<std::size_t>(x) * 3U;
                dst_row[dst_idx + 0U] = src_row[src_idx + 0U];
                dst_row[dst_idx + 1U] = src_row[src_idx + 1U];
                dst_row[dst_idx + 2U] = src_row[src_idx + 2U];
            }
        }
        return true;
    }

    if (channels == 1) {
        dst.resize(width, height, 3);
        for (int y = 0; y < height; ++y) {
            const std::uint8_t* src_row = src.ptr<std::uint8_t>(y);
            std::uint8_t* dst_row = dst.ptr_row(y);
            for (int x = 0; x < width; ++x) {
                const std::uint8_t gray = src_row[x];
                const std::size_t dst_idx = static_cast<std::size_t>(x) * 3U;
                dst_row[dst_idx + 0U] = gray;
                dst_row[dst_idx + 1U] = gray;
                dst_row[dst_idx + 2U] = gray;
            }
        }
        return true;
    }

    return false;
}
#endif

}  // namespace

ImageSource::ImageSource(std::filesystem::path image_path)
    : image_path_(std::move(image_path)) {}

bool ImageSource::read(FramePacket& out_packet) {
    if (closed_ || consumed_) {
        return false;
    }
    consumed_ = true;

    if (image_path_.empty() || !b2::io::load_color_image(image_path_, out_packet.color_bgr)) {
        return false;
    }

    finalize_rgb_packet(out_packet, next_frame_id_, SourceType::Image);
    return true;
}

void ImageSource::close() noexcept {
    closed_ = true;
}

VideoSource::VideoSource(std::filesystem::path video_or_frames_dir) {
    std::error_code ec;
    if (std::filesystem::is_directory(video_or_frames_dir, ec) && !ec) {
        use_directory_mode_ = true;
        frame_paths_ = collect_sorted_frame_paths(video_or_frames_dir);
        return;
    }

#ifdef B2_HAS_OPENCV
    if (!video_or_frames_dir.empty()) {
        capture_.open(video_or_frames_dir.string());
    }
#else
    (void)video_or_frames_dir;
#endif
}

VideoSource::~VideoSource() {
    close();
}

bool VideoSource::read(FramePacket& out_packet) {
    if (closed_) {
        return false;
    }

    if (use_directory_mode_) {
        while (frame_index_ < frame_paths_.size()) {
            const std::filesystem::path& path = frame_paths_[frame_index_++];
            if (b2::io::load_color_image(path, out_packet.color_bgr)) {
                finalize_rgb_packet(out_packet, next_frame_id_, SourceType::Video);
                return true;
            }
        }
        return false;
    }

#ifdef B2_HAS_OPENCV
    if (!capture_.isOpened()) {
        return false;
    }
    if (!capture_.read(frame_scratch_) || frame_scratch_.empty()) {
        return false;
    }
    if (!copy_cv_mat_to_bgr_buffer(frame_scratch_, out_packet.color_bgr)) {
        return false;
    }
    finalize_rgb_packet(out_packet, next_frame_id_, SourceType::Video);
    return true;
#else
    (void)out_packet;
    return false;
#endif
}

void VideoSource::close() noexcept {
    closed_ = true;
    frame_paths_.clear();
    frame_index_ = 0;
#ifdef B2_HAS_OPENCV
    try {
        if (capture_.isOpened()) {
            capture_.release();
        }
        frame_scratch_.release();
    } catch (...) {
    }
#endif
}

WebcamSource::WebcamSource(
    int camera_index,
    int max_frames,
    std::filesystem::path fallback_frames_dir)
    : max_frames_(max_frames) {
#ifdef B2_HAS_OPENCV
    if (camera_index >= 0) {
        capture_.open(camera_index);
    }
    if (!capture_.isOpened() && !fallback_frames_dir.empty()) {
        fallback_paths_ = collect_sorted_frame_paths(fallback_frames_dir);
        use_fallback_dir_ = !fallback_paths_.empty();
    }
#else
    (void)camera_index;
    if (!fallback_frames_dir.empty()) {
        fallback_paths_ = collect_sorted_frame_paths(fallback_frames_dir);
        use_fallback_dir_ = !fallback_paths_.empty();
    }
#endif
}

WebcamSource::~WebcamSource() {
    close();
}

bool WebcamSource::read(FramePacket& out_packet) {
    if (closed_) {
        return false;
    }
    if (max_frames_ >= 0 && next_frame_id_ >= static_cast<std::uint64_t>(max_frames_)) {
        return false;
    }

    if (use_fallback_dir_) {
        while (fallback_index_ < fallback_paths_.size()) {
            const std::filesystem::path& path = fallback_paths_[fallback_index_++];
            if (b2::io::load_color_image(path, out_packet.color_bgr)) {
                finalize_rgb_packet(out_packet, next_frame_id_, SourceType::Webcam);
                return true;
            }
        }
        return false;
    }

#ifdef B2_HAS_OPENCV
    if (!capture_.isOpened()) {
        return false;
    }
    if (!capture_.read(frame_scratch_) || frame_scratch_.empty()) {
        return false;
    }
    if (!copy_cv_mat_to_bgr_buffer(frame_scratch_, out_packet.color_bgr)) {
        return false;
    }
    finalize_rgb_packet(out_packet, next_frame_id_, SourceType::Webcam);
    return true;
#else
    (void)out_packet;
    return false;
#endif
}

void WebcamSource::close() noexcept {
    closed_ = true;
    fallback_paths_.clear();
    fallback_index_ = 0;
#ifdef B2_HAS_OPENCV
    try {
        if (capture_.isOpened()) {
            capture_.release();
        }
        frame_scratch_.release();
    } catch (...) {
    }
#endif
}

}  // namespace b2

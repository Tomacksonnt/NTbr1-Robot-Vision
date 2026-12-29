#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#ifdef B2_HAS_OPENCV
#include <opencv2/core.hpp>
#endif

namespace b2 {

enum class SourceType {
    Image,
    Video,
    Webcam,
    Rgbd,
};

[[nodiscard]] constexpr std::string_view to_string(SourceType type) noexcept {
    switch (type) {
        case SourceType::Image:
            return "image";
        case SourceType::Video:
            return "video";
        case SourceType::Webcam:
            return "webcam";
        case SourceType::Rgbd:
            return "rgbd";
    }
    return "image";
}

struct CameraIntrinsics {
    float fx{0.0f};
    float fy{0.0f};
    float cx{0.0f};
    float cy{0.0f};
    int width{0};
    int height{0};
};

class ImageBuffer {
public:
    void resize(int width, int height, int channels = 3) {
        if (width < 0 || height < 0 || channels < 1 || channels > 4) {
            throw std::invalid_argument("ImageBuffer::resize: invalid dimensions or channels");
        }

        const std::size_t w = static_cast<std::size_t>(width);
        const std::size_t h = static_cast<std::size_t>(height);
        const std::size_t c = static_cast<std::size_t>(channels);
        constexpr std::size_t kMaxSize = std::numeric_limits<std::size_t>::max();

        if (w > 0U && c > kMaxSize / w) {
            throw std::overflow_error("ImageBuffer::resize: row byte size overflow");
        }
        const std::size_t row_bytes = w * c;

        if (row_bytes > 0U && h > kMaxSize / row_bytes) {
            throw std::overflow_error("ImageBuffer::resize: total byte size overflow");
        }
        const std::size_t total_bytes = row_bytes * h;

        if (total_bytes > data_.max_size()) {
            throw std::overflow_error("ImageBuffer::resize: buffer size exceeds vector max_size");
        }

        if (total_bytes > data_.capacity()) {
            data_.reserve(total_bytes);
        }
        data_.resize(total_bytes);
        width_ = width;
        height_ = height;
        channels_ = channels;
    }

    void clear() noexcept {
        width_ = 0;
        height_ = 0;
    }

    [[nodiscard]] bool empty() const noexcept {
        return width_ <= 0 || height_ <= 0 || data_.empty();
    }

    [[nodiscard]] int width() const noexcept {
        return width_;
    }

    [[nodiscard]] int height() const noexcept {
        return height_;
    }

    [[nodiscard]] int channels() const noexcept {
        return channels_;
    }

    [[nodiscard]] std::size_t step_bytes() const noexcept {
        if (width_ <= 0 || channels_ <= 0) {
            return 0U;
        }
        return static_cast<std::size_t>(width_) * static_cast<std::size_t>(channels_);
    }

    [[nodiscard]] std::size_t size_bytes() const noexcept {
        if (height_ <= 0) {
            return 0U;
        }
        return static_cast<std::size_t>(height_) * step_bytes();
    }

    [[nodiscard]] std::uint8_t* data() noexcept {
        return empty() ? nullptr : data_.data();
    }

    [[nodiscard]] const std::uint8_t* data() const noexcept {
        return empty() ? nullptr : data_.data();
    }

    [[nodiscard]] std::uint8_t* ptr_row(int y) noexcept {
        if (y < 0 || y >= height_ || empty()) {
            return nullptr;
        }
        return data_.data() + (static_cast<std::size_t>(y) * step_bytes());
    }

    [[nodiscard]] const std::uint8_t* ptr_row(int y) const noexcept {
        if (y < 0 || y >= height_ || empty()) {
            return nullptr;
        }
        return data_.data() + (static_cast<std::size_t>(y) * step_bytes());
    }

    [[nodiscard]] const std::vector<std::uint8_t>& buffer() const noexcept {
        return data_;
    }

    [[nodiscard]] std::vector<std::uint8_t>& buffer() noexcept {
        return data_;
    }

#ifdef B2_HAS_OPENCV
    [[nodiscard]] cv::Mat as_cv_mat() noexcept {
        if (empty()) {
            return {};
        }
        return cv::Mat(height_, width_, CV_8UC(channels_), data_.data(), step_bytes());
    }

    [[nodiscard]] static ImageBuffer from_cv_mat(const cv::Mat& mat) {
        ImageBuffer out;
        if (mat.empty()) {
            return out;
        }
        if (mat.depth() != CV_8U) {
            throw std::invalid_argument("ImageBuffer::from_cv_mat: expected CV_8U matrix");
        }
        const int ch = mat.channels();
        if (ch < 1 || ch > 4) {
            throw std::invalid_argument("ImageBuffer::from_cv_mat: expected 1..4 channels");
        }
        out.resize(mat.cols, mat.rows, ch);
        const std::size_t row_bytes = out.step_bytes();
        if (mat.isContinuous()) {
            std::copy_n(mat.data, out.size_bytes(), out.data_.data());
        } else {
            for (int y = 0; y < mat.rows; ++y) {
                std::copy_n(mat.ptr<std::uint8_t>(y), row_bytes, out.ptr_row(y));
            }
        }
        return out;
    }
#endif

private:
    std::vector<std::uint8_t> data_;
    int width_{0};
    int height_{0};
    int channels_{3};
};

class DepthBuffer {
public:
    void resize(int width, int height) {
        if (width < 0 || height < 0) {
            throw std::invalid_argument("DepthBuffer::resize: negative dimensions");
        }

        const std::size_t w = static_cast<std::size_t>(width);
        const std::size_t h = static_cast<std::size_t>(height);
        constexpr std::size_t kMaxSize = std::numeric_limits<std::size_t>::max();

        if (w > 0U && h > kMaxSize / w) {
            throw std::overflow_error("DepthBuffer::resize: element count overflow");
        }
        const std::size_t total_elements = w * h;

        if (total_elements > data_.max_size()) {
            throw std::overflow_error("DepthBuffer::resize: buffer size exceeds vector max_size");
        }

        if (total_elements > data_.capacity()) {
            data_.reserve(total_elements);
        }
        data_.resize(total_elements);
        width_ = width;
        height_ = height;
    }

    void clear() noexcept {
        width_ = 0;
        height_ = 0;
    }

    [[nodiscard]] bool empty() const noexcept {
        return width_ <= 0 || height_ <= 0 || data_.empty();
    }

    [[nodiscard]] int width() const noexcept {
        return width_;
    }

    [[nodiscard]] int height() const noexcept {
        return height_;
    }

    [[nodiscard]] std::uint16_t* data() noexcept {
        return empty() ? nullptr : data_.data();
    }

    [[nodiscard]] const std::uint16_t* data() const noexcept {
        return empty() ? nullptr : data_.data();
    }

    [[nodiscard]] std::uint16_t at_mm(int y, int x) const noexcept {
        if (x < 0 || x >= width_ || y < 0 || y >= height_ || empty()) {
            return 0U;
        }
        return data_[static_cast<std::size_t>(y) * static_cast<std::size_t>(width_) +
                     static_cast<std::size_t>(x)];
    }

    void set_mm(int y, int x, std::uint16_t val) noexcept {
        if (x < 0 || x >= width_ || y < 0 || y >= height_ || empty()) {
            return;
        }
        data_[static_cast<std::size_t>(y) * static_cast<std::size_t>(width_) +
              static_cast<std::size_t>(x)] = val;
    }

#ifdef B2_HAS_OPENCV
    [[nodiscard]] cv::Mat as_cv_mat() noexcept {
        if (empty()) {
            return {};
        }
        return cv::Mat(
            height_,
            width_,
            CV_16UC1,
            data_.data(),
            static_cast<std::size_t>(width_) * sizeof(std::uint16_t)
        );
    }
#endif

private:
    std::vector<std::uint16_t> data_;
    int width_{0};
    int height_{0};
};

struct FramePacket {
    std::uint64_t frame_id{0};
    std::int64_t timestamp_ms{0};
    SourceType source_type{SourceType::Image};
    ImageBuffer color_bgr;
    DepthBuffer depth_mm;
    std::optional<CameraIntrinsics> intrinsics;

    [[nodiscard]] bool has_depth() const noexcept {
        return !depth_mm.empty() && depth_mm.width() == color_bgr.width() &&
               depth_mm.height() == color_bgr.height();
    }
};

struct BBox {
    float x1{0.0f};
    float y1{0.0f};
    float x2{0.0f};
    float y2{0.0f};

    [[nodiscard]] constexpr float width() const noexcept {
        return x2 > x1 ? (x2 - x1) : 0.0f;
    }

    [[nodiscard]] constexpr float height() const noexcept {
        return y2 > y1 ? (y2 - y1) : 0.0f;
    }

    [[nodiscard]] constexpr float area() const noexcept {
        return width() * height();
    }

    [[nodiscard]] constexpr std::pair<float, float> center() const noexcept {
        return {0.5f * (x1 + x2), 0.5f * (y1 + y2)};
    }
};

struct Detection {
    std::string label;
    int class_id{0};
    float confidence{0.0f};
    BBox bbox;
    float center_x{0.0f};
    float center_y{0.0f};
    std::optional<int> track_id;
    std::optional<float> depth_mm;
};

struct ClassMeta {
    int id{0};
    std::string name;
    float conf_threshold{0.50f};
    float min_box_area_ratio{0.0005f};
    float max_box_area_ratio{0.95f};
};

struct TemporalFilterConfig {
    bool enabled{true};
    int window_size_m{5};
    int min_hits_k{3};
    int max_age{10};
    float ema_alpha{0.65f};
};

struct ModelMeta {
    std::string model_name{"b2net_n"};
    std::array<std::int64_t, 4> input_shape{1, 3, 640, 640};
    std::vector<int> strides{8, 16, 32};
    int reg_max{16};
    bool nms_enabled{true};
    std::string output_format{"xywh_scores_transposed"};
    std::vector<ClassMeta> classes;
    float nms_iou_threshold{0.45f};
    float agnostic_nms_iou_threshold{0.80f};
    TemporalFilterConfig temporal_filter;
};

struct RuntimeConfig {
    std::vector<std::string> execution_provider_priority{
        "tensorrt",
        "cuda",
        "openvino",
        "xnnpack",
        "cpu",
    };
    int intra_op_threads{4};
    int memory_arena_limit_mb{512};
    float conf_floor{0.25f};
    float static_image_conf_boost{0.05f};
    float nms_iou_threshold{0.45f};
    float agnostic_nms_iou_threshold{0.80f};
    float min_aspect_ratio{0.08f};
    float max_aspect_ratio{12.0f};
    float depth_core_ratio{0.30f};
    std::uint16_t min_valid_depth_mm{50};
    std::uint16_t max_valid_depth_mm{10000};
    bool require_valid_depth_for_rgbd{false};
    TemporalFilterConfig temporal_filter;
    bool udp_enabled{false};
    std::string udp_host{"127.0.0.1"};
    std::uint16_t udp_port{5555};
};

struct LetterboxTransform {
    float scale{1.0f};
    int pad_x{0};
    int pad_y{0};
    int orig_w{0};
    int orig_h{0};
    int target_w{640};
    int target_h{640};
};

struct RawCandidate {
    float cx{0.0f};
    float cy{0.0f};
    float w{0.0f};
    float h{0.0f};
    int class_id{0};
    float score{0.0f};
};

struct DetectionResult {
    std::uint64_t frame_id{0};
    std::int64_t timestamp_ms{0};
    SourceType source_type{SourceType::Image};
    int image_width{0};
    int image_height{0};
    double inference_time_ms{0.0};
    std::vector<Detection> detections;
};

}  // namespace b2

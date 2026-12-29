#pragma once

#include <array>
#include <cstddef>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "b2/engine/preprocessor.hpp"
#include "b2/postprocess/nms_filter.hpp"
#include "b2/postprocess/temporal_tracker.hpp"
#include "b2/types.hpp"

namespace b2 {

using CustomInferCallback = std::function<void(
    std::span<const float> input_nchw,
    std::vector<float>& out_raw,
    std::size_t& out_channels_plus_4,
    std::size_t& out_anchors
)>;

struct RawInferenceOutput {
    std::span<const float> data;
    std::size_t channels_plus_4{0};
    std::size_t num_anchors{0};
};

class OrtDetector {
public:
    OrtDetector(
        const std::filesystem::path& onnx_path,
        const std::filesystem::path& meta_json_path,
        RuntimeConfig config = {}
    );

    OrtDetector(
        ModelMeta meta,
        CustomInferCallback callback,
        RuntimeConfig config = {}
    );

    ~OrtDetector();

    OrtDetector(const OrtDetector&) = delete;
    OrtDetector& operator=(const OrtDetector&) = delete;
    OrtDetector(OrtDetector&&) noexcept;
    OrtDetector& operator=(OrtDetector&&) noexcept;

    [[nodiscard]] RawInferenceOutput infer(std::span<float> input_nchw);

    [[nodiscard]] const ModelMeta& model_meta() const noexcept { return meta_; }
    [[nodiscard]] const RuntimeConfig& config() const noexcept { return config_; }
    [[nodiscard]] const std::string& active_execution_provider() const noexcept { return active_ep_; }
    [[nodiscard]] int input_width() const noexcept { return static_cast<int>(meta_.input_shape[3]); }
    [[nodiscard]] int input_height() const noexcept { return static_cast<int>(meta_.input_shape[2]); }
    [[nodiscard]] bool uses_onnxruntime() const noexcept { return using_ort_; }

private:
    struct OrtImpl;

    ModelMeta meta_;
    RuntimeConfig config_;
    CustomInferCallback custom_callback_;
    std::unique_ptr<OrtImpl> ort_impl_;
    std::vector<float> output_buffer_;
    std::string active_ep_{"cpu"};
    bool using_ort_{false};
};

class B2DetectionPipeline {
public:
    explicit B2DetectionPipeline(std::unique_ptr<OrtDetector> detector);

    void process_frame(const FramePacket& packet, bool is_stream, DetectionResult& out_result);
    void reset_tracker() noexcept { tracker_.reset(); }

    [[nodiscard]] const OrtDetector& detector() const noexcept { return *detector_; }
    [[nodiscard]] const Preprocessor& preprocessor() const noexcept { return preprocessor_; }
    [[nodiscard]] const TemporalTracker& tracker() const noexcept { return tracker_; }

private:
    std::unique_ptr<OrtDetector> detector_;
    Preprocessor preprocessor_;
    NmsFilter nms_filter_;
    TemporalTracker tracker_;
    std::vector<Detection> nms_scratch_;
};

}  // namespace b2

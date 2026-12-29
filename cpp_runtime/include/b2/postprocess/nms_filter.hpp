#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "b2/types.hpp"

namespace b2 {

class NmsFilter {
public:
    explicit NmsFilter(RuntimeConfig config = {});

    void filter(
        std::span<const float> raw_output,
        std::size_t num_channels_plus_4,
        std::size_t num_anchors,
        const LetterboxTransform& transform,
        const ModelMeta& meta,
        bool is_static_image,
        const DepthBuffer* depth_mm,
        std::vector<Detection>& out_detections
    );

    [[nodiscard]] static float compute_iou(const BBox& a, const BBox& b) noexcept;

    [[nodiscard]] const RuntimeConfig& config() const noexcept { return config_; }
    void set_config(RuntimeConfig config) noexcept { config_ = std::move(config); }

private:
    struct ScoredCandidate {
        BBox bbox;
        int class_id{0};
        float confidence{0.0f};
        float norm_score{0.0f};
    };

    [[nodiscard]] std::optional<float> estimate_core_depth_mm(
        const BBox& bbox,
        const DepthBuffer& depth_mm
    );

    RuntimeConfig config_;
    std::vector<ScoredCandidate> candidates_;
    std::vector<std::uint8_t> suppressed_;
    std::vector<std::uint16_t> depth_samples_;
};

}  // namespace b2

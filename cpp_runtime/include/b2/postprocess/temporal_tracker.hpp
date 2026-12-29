#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "b2/types.hpp"

namespace b2 {

class TemporalTracker {
public:
    explicit TemporalTracker(
        TemporalFilterConfig config = {},
        float match_iou_threshold = 0.30f,
        std::size_t max_active_tracks = 256
    );

    void update(
        const std::vector<Detection>& frame_detections,
        bool is_stream,
        std::vector<Detection>& out_confirmed
    );

    void reset() noexcept;

    [[nodiscard]] std::size_t active_track_count() const noexcept { return tracks_.size(); }
    [[nodiscard]] const TemporalFilterConfig& config() const noexcept { return config_; }
    void set_config(const TemporalFilterConfig& config) noexcept { config_ = config; }

private:
    struct TrackState {
        int track_id{0};
        int class_id{0};
        std::string label;
        BBox ema_bbox;
        float last_confidence{0.0f};
        std::optional<float> last_depth_mm;
        std::uint32_t hit_history{0};
        int age_since_update{0};
    };

    struct MatchCandidate {
        std::size_t track_idx{0};
        std::size_t det_idx{0};
        float iou{0.0f};
    };

    TemporalFilterConfig config_;
    float match_iou_threshold_{0.30f};
    std::size_t max_active_tracks_{256};
    int next_track_id_{1};
    std::vector<TrackState> tracks_;
    std::vector<MatchCandidate> matches_;
    std::vector<std::uint8_t> track_matched_;
    std::vector<std::uint8_t> det_matched_;
};

}  // namespace b2

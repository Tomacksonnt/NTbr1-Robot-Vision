#include "b2/postprocess/temporal_tracker.hpp"

#include <algorithm>
#include <bit>
#include <limits>

#include "b2/postprocess/nms_filter.hpp"

namespace b2 {

TemporalTracker::TemporalTracker(
    TemporalFilterConfig config,
    float match_iou_threshold,
    std::size_t max_active_tracks
)
    : config_(config),
      match_iou_threshold_(match_iou_threshold),
      max_active_tracks_(std::max<std::size_t>(1U, max_active_tracks)) {
    tracks_.reserve(64);
    matches_.reserve(128);
    track_matched_.reserve(64);
    det_matched_.reserve(64);
}

void TemporalTracker::reset() noexcept {
    tracks_.clear();
    matches_.clear();
    track_matched_.clear();
    det_matched_.clear();
    next_track_id_ = 1;
}

void TemporalTracker::update(
    const std::vector<Detection>& frame_detections,
    bool is_stream,
    std::vector<Detection>& out_confirmed
) {
    out_confirmed.clear();
    if (!is_stream || !config_.enabled) {
        out_confirmed = frame_detections;
        for (auto& det : out_confirmed) {
            det.track_id.reset();
        }
        return;
    }

    const int window_m = std::clamp(config_.window_size_m, 1, 32);
    const int min_hits_k = std::clamp(config_.min_hits_k, 1, window_m);
    const int max_age = std::max(0, config_.max_age);
    const float alpha = std::clamp(config_.ema_alpha, 0.05f, 1.0f);
    const std::uint32_t window_mask = (window_m == 32) ? 0xFFFFFFFFu : ((1u << window_m) - 1u);

    matches_.clear();
    for (std::size_t t = 0; t < tracks_.size(); ++t) {
        for (std::size_t d = 0; d < frame_detections.size(); ++d) {
            if (tracks_[t].class_id != frame_detections[d].class_id) {
                continue;
            }
            const float iou = NmsFilter::compute_iou(tracks_[t].ema_bbox, frame_detections[d].bbox);
            if (iou >= match_iou_threshold_) {
                matches_.push_back(MatchCandidate{t, d, iou});
            }
        }
    }

    std::sort(matches_.begin(), matches_.end(), [](const MatchCandidate& a, const MatchCandidate& b) {
        return a.iou > b.iou;
    });

    track_matched_.assign(tracks_.size(), 0U);
    det_matched_.assign(frame_detections.size(), 0U);

    for (const auto& m : matches_) {
        if (track_matched_[m.track_idx] != 0U || det_matched_[m.det_idx] != 0U) {
            continue;
        }
        track_matched_[m.track_idx] = 1U;
        det_matched_[m.det_idx] = 1U;

        auto& tr = tracks_[m.track_idx];
        const auto& det = frame_detections[m.det_idx];
        tr.hit_history = ((tr.hit_history << 1U) | 1U) & window_mask;
        tr.ema_bbox.x1 = alpha * det.bbox.x1 + (1.0f - alpha) * tr.ema_bbox.x1;
        tr.ema_bbox.y1 = alpha * det.bbox.y1 + (1.0f - alpha) * tr.ema_bbox.y1;
        tr.ema_bbox.x2 = alpha * det.bbox.x2 + (1.0f - alpha) * tr.ema_bbox.x2;
        tr.ema_bbox.y2 = alpha * det.bbox.y2 + (1.0f - alpha) * tr.ema_bbox.y2;
        tr.last_confidence = det.confidence;
        tr.last_depth_mm = det.depth_mm;
        tr.label = det.label;
        tr.age_since_update = 0;
    }

    for (std::size_t t = 0; t < tracks_.size(); ++t) {
        if (track_matched_[t] == 0U) {
            tracks_[t].hit_history = (tracks_[t].hit_history << 1U) & window_mask;
            ++tracks_[t].age_since_update;
        }
    }

    for (std::size_t d = 0; d < frame_detections.size(); ++d) {
        if (det_matched_[d] != 0U) {
            continue;
        }
        if (tracks_.size() >= max_active_tracks_) {
            const auto oldest = std::max_element(
                tracks_.begin(),
                tracks_.end(),
                [](const TrackState& a, const TrackState& b) {
                    return a.age_since_update < b.age_since_update;
                }
            );
            if (oldest != tracks_.end()) {
                tracks_.erase(oldest);
            }
        }
        const auto& det = frame_detections[d];
        TrackState tr;
        tr.track_id = next_track_id_;
        next_track_id_ = (next_track_id_ >= std::numeric_limits<int>::max()) ? 1 : (next_track_id_ + 1);
        tr.class_id = det.class_id;
        tr.label = det.label;
        tr.ema_bbox = det.bbox;
        tr.last_confidence = det.confidence;
        tr.last_depth_mm = det.depth_mm;
        tr.hit_history = 1U & window_mask;
        tr.age_since_update = 0;
        tracks_.push_back(std::move(tr));
    }

    // Remove stale tracks to guarantee bounded memory over 24/7 robot operation.
    tracks_.erase(
        std::remove_if(
            tracks_.begin(),
            tracks_.end(),
            [max_age](const TrackState& tr) { return tr.age_since_update > max_age; }
        ),
        tracks_.end()
    );

    for (const auto& tr : tracks_) {
        if (tr.age_since_update == 0 && static_cast<int>(std::popcount(tr.hit_history)) >= min_hits_k) {
            Detection out;
            out.label = tr.label;
            out.class_id = tr.class_id;
            out.confidence = tr.last_confidence;
            out.bbox = tr.ema_bbox;
            const auto [cx, cy] = tr.ema_bbox.center();
            out.center_x = cx;
            out.center_y = cy;
            out.track_id = tr.track_id;
            out.depth_mm = tr.last_depth_mm;
            out_confirmed.push_back(std::move(out));
        }
    }
}

}  // namespace b2

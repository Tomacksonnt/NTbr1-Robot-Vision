#include "b2/postprocess/nms_filter.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "b2/engine/preprocessor.hpp"

namespace b2 {

NmsFilter::NmsFilter(RuntimeConfig config) : config_(std::move(config)) {
    candidates_.reserve(256);
    suppressed_.reserve(256);
    depth_samples_.reserve(256);
}

float NmsFilter::compute_iou(const BBox& a, const BBox& b) noexcept {
    const float ix1 = std::max(a.x1, b.x1);
    const float iy1 = std::max(a.y1, b.y1);
    const float ix2 = std::min(a.x2, b.x2);
    const float iy2 = std::min(a.y2, b.y2);
    const float iw = ix2 > ix1 ? (ix2 - ix1) : 0.0f;
    const float ih = iy2 > iy1 ? (iy2 - iy1) : 0.0f;
    const float inter = iw * ih;
    if (inter <= 0.0f) {
        return 0.0f;
    }
    const float union_area = a.area() + b.area() - inter;
    return union_area > 1e-6f ? (inter / union_area) : 0.0f;
}

std::optional<float> NmsFilter::estimate_core_depth_mm(
    const BBox& bbox,
    const DepthBuffer& depth_mm
) {
    if (depth_mm.empty()) {
        return std::nullopt;
    }
    const float bw = bbox.width();
    const float bh = bbox.height();
    const auto [cx, cy] = bbox.center();
    const float half_w = 0.5f * bw * std::clamp(config_.depth_core_ratio, 0.05f, 1.0f);
    const float half_h = 0.5f * bh * std::clamp(config_.depth_core_ratio, 0.05f, 1.0f);

    const int x_start = std::clamp(static_cast<int>(std::floor(cx - half_w)), 0, depth_mm.width() - 1);
    const int x_end = std::clamp(static_cast<int>(std::ceil(cx + half_w)), x_start, depth_mm.width() - 1);
    const int y_start = std::clamp(static_cast<int>(std::floor(cy - half_h)), 0, depth_mm.height() - 1);
    const int y_end = std::clamp(static_cast<int>(std::ceil(cy + half_h)), y_start, depth_mm.height() - 1);

    depth_samples_.clear();
    for (int y = y_start; y <= y_end; ++y) {
        for (int x = x_start; x <= x_end; ++x) {
            const std::uint16_t d = depth_mm.at_mm(y, x);
            if (d >= config_.min_valid_depth_mm && d <= config_.max_valid_depth_mm) {
                depth_samples_.push_back(d);
            }
        }
    }
    if (depth_samples_.empty()) {
        return std::nullopt;
    }
    const std::size_t mid = depth_samples_.size() / 2U;
    std::nth_element(depth_samples_.begin(), depth_samples_.begin() + static_cast<std::ptrdiff_t>(mid), depth_samples_.end());
    return static_cast<float>(depth_samples_[mid]);
}

void NmsFilter::filter(
    std::span<const float> raw_output,
    std::size_t num_channels_plus_4,
    std::size_t num_anchors,
    const LetterboxTransform& transform,
    const ModelMeta& meta,
    bool is_static_image,
    const DepthBuffer* depth_mm,
    std::vector<Detection>& out_detections
) {
    out_detections.clear();
    const bool is_xywh_transposed = (meta.output_format == "xywh_scores_transposed");
    const bool is_xyxy_scores = (meta.output_format == "xyxy_scores");
    if (!is_xywh_transposed && !is_xyxy_scores) {
        throw std::invalid_argument(
            "NmsFilter::filter: unsupported output_format '" + meta.output_format + "'"
        );
    }

    if (num_channels_plus_4 <= 4U || num_anchors == 0U) {
        return;
    }
    if (transform.orig_w <= 0 || transform.orig_h <= 0) {
        return;
    }
    if (num_anchors > std::numeric_limits<std::size_t>::max() / num_channels_plus_4 ||
        raw_output.size() < num_channels_plus_4 * num_anchors) {
        throw std::invalid_argument("NmsFilter::filter: raw_output buffer smaller than declared shape");
    }

    const std::size_t num_classes = num_channels_plus_4 - 4U;
    const float img_area = static_cast<float>(transform.orig_w) * static_cast<float>(transform.orig_h);
    const float static_boost = is_static_image ? config_.static_image_conf_boost : 0.0f;

    candidates_.clear();
    for (std::size_t a = 0; a < num_anchors; ++a) {
        int best_cls = -1;
        float best_score = 0.0f;
        float best_thresh = 1.0f;

        for (std::size_t c = 0; c < num_classes; ++c) {
            const float score = is_xywh_transposed
                ? raw_output[(4U + c) * num_anchors + a]
                : raw_output[a * num_channels_plus_4 + (4U + c)];
            if (!std::isfinite(score) || score < config_.conf_floor) {
                continue;
            }
            float base_thresh = 0.50f;
            if (c < meta.classes.size()) {
                base_thresh = meta.classes[c].conf_threshold;
            }
            const float eff_thresh = std::clamp(std::max(config_.conf_floor, base_thresh + static_boost), 0.0f, 1.0f);
            if (score >= eff_thresh && score > best_score) {
                best_score = score;
                best_cls = static_cast<int>(c);
                best_thresh = eff_thresh;
            }
        }

        if (best_cls < 0) {
            continue;
        }

        BBox box{};
        if (is_xywh_transposed) {
            const float cx = raw_output[0U * num_anchors + a];
            const float cy = raw_output[1U * num_anchors + a];
            const float bw_lb = raw_output[2U * num_anchors + a];
            const float bh_lb = raw_output[3U * num_anchors + a];
            if (!std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(bw_lb) || !std::isfinite(bh_lb) ||
                bw_lb <= 0.0f || bh_lb <= 0.0f) {
                continue;
            }
            box = Preprocessor::unletterbox_xywh_to_xyxy(cx, cy, bw_lb, bh_lb, transform);
        } else {
            const std::size_t row_off = a * num_channels_plus_4;
            const float x1_lb = raw_output[row_off + 0U];
            const float y1_lb = raw_output[row_off + 1U];
            const float x2_lb = raw_output[row_off + 2U];
            const float y2_lb = raw_output[row_off + 3U];
            if (!std::isfinite(x1_lb) || !std::isfinite(y1_lb) || !std::isfinite(x2_lb) || !std::isfinite(y2_lb) ||
                x2_lb <= x1_lb || y2_lb <= y1_lb) {
                continue;
            }
            if (!std::isfinite(transform.scale) || transform.scale <= 0.0f) {
                continue;
            }
            const float pad_xf = static_cast<float>(transform.pad_x);
            const float pad_yf = static_cast<float>(transform.pad_y);
            const float inv_scale = 1.0f / transform.scale;
            const float max_x = static_cast<float>(transform.orig_w - 1);
            const float max_y = static_cast<float>(transform.orig_h - 1);

            float ux1 = std::clamp((x1_lb - pad_xf) * inv_scale, 0.0f, max_x);
            float uy1 = std::clamp((y1_lb - pad_yf) * inv_scale, 0.0f, max_y);
            float ux2 = std::clamp((x2_lb - pad_xf) * inv_scale, 0.0f, max_x);
            float uy2 = std::clamp((y2_lb - pad_yf) * inv_scale, 0.0f, max_y);
            if (ux2 < ux1) ux2 = ux1;
            if (uy2 < uy1) uy2 = uy1;
            box = BBox{ux1, uy1, ux2, uy2};
        }
        const float w = box.width();
        const float h = box.height();
        if (w < 2.0f || h < 2.0f) {
            continue;
        }
        const float aspect = w / h;
        if (aspect < config_.min_aspect_ratio || aspect > config_.max_aspect_ratio) {
            continue;
        }
        const float area_ratio = (w * h) / std::max(img_area, 1.0f);
        float min_area = 0.0005f;
        float max_area = 0.95f;
        if (static_cast<std::size_t>(best_cls) < meta.classes.size()) {
            min_area = meta.classes[static_cast<std::size_t>(best_cls)].min_box_area_ratio;
            max_area = meta.classes[static_cast<std::size_t>(best_cls)].max_box_area_ratio;
        }
        if (area_ratio < min_area || area_ratio > max_area) {
            continue;
        }

        ScoredCandidate cand;
        cand.bbox = box;
        cand.class_id = best_cls;
        cand.confidence = std::clamp(best_score, 0.0f, 1.0f);
        cand.norm_score = best_score / std::max(best_thresh, 1e-4f);
        candidates_.push_back(cand);
    }

    std::sort(candidates_.begin(), candidates_.end(), [](const ScoredCandidate& lhs, const ScoredCandidate& rhs) {
        if (lhs.norm_score != rhs.norm_score) {
            return lhs.norm_score > rhs.norm_score;
        }
        return lhs.confidence > rhs.confidence;
    });

    suppressed_.assign(candidates_.size(), 0U);
    if (meta.nms_enabled) {
        const float class_iou = meta.nms_iou_threshold > 0.0f ? meta.nms_iou_threshold : config_.nms_iou_threshold;
        const float agnostic_iou = meta.agnostic_nms_iou_threshold > 0.0f
                                       ? meta.agnostic_nms_iou_threshold
                                       : config_.agnostic_nms_iou_threshold;

        // Pass 1: class-aware NMS.
        for (std::size_t i = 0; i < candidates_.size(); ++i) {
            if (suppressed_[i] != 0U) continue;
            for (std::size_t j = i + 1U; j < candidates_.size(); ++j) {
                if (suppressed_[j] != 0U) continue;
                if (candidates_[i].class_id == candidates_[j].class_id &&
                    compute_iou(candidates_[i].bbox, candidates_[j].bbox) > class_iou) {
                    suppressed_[j] = 1U;
                }
            }
        }

        // Pass 2: class-agnostic NMS to prevent overlapping dual labels on the same object.
        for (std::size_t i = 0; i < candidates_.size(); ++i) {
            if (suppressed_[i] != 0U) continue;
            for (std::size_t j = i + 1U; j < candidates_.size(); ++j) {
                if (suppressed_[j] != 0U) continue;
                if (compute_iou(candidates_[i].bbox, candidates_[j].bbox) > agnostic_iou) {
                    suppressed_[j] = 1U;
                }
            }
        }
    }

    for (std::size_t i = 0; i < candidates_.size(); ++i) {
        if (suppressed_[i] != 0U) continue;
        const auto& c = candidates_[i];

        std::optional<float> depth_val;
        if (depth_mm != nullptr && !depth_mm->empty()) {
            depth_val = estimate_core_depth_mm(c.bbox, *depth_mm);
            if (!depth_val.has_value() && config_.require_valid_depth_for_rgbd) {
                continue;
            }
        }

        Detection det;
        det.class_id = c.class_id;
        det.label = (static_cast<std::size_t>(c.class_id) < meta.classes.size() &&
                     !meta.classes[static_cast<std::size_t>(c.class_id)].name.empty())
                        ? meta.classes[static_cast<std::size_t>(c.class_id)].name
                        : ("class_" + std::to_string(c.class_id));
        det.confidence = c.confidence;
        det.bbox = c.bbox;
        const auto [cx, cy] = c.bbox.center();
        det.center_x = cx;
        det.center_y = cy;
        det.depth_mm = depth_val;
        out_detections.push_back(std::move(det));
    }
}

}  // namespace b2

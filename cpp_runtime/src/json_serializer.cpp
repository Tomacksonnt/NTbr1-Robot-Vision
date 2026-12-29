#include "b2/output/json_serializer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include "b2/util/json_lite.hpp"

namespace b2 {

namespace {

inline double finite_or_zero(double v) noexcept {
    return std::isfinite(v) ? v : 0.0;
}

void append_double(std::string& out, double v, int precision = 3) {
    char buf[64];
    const int n = std::snprintf(buf, sizeof(buf), "%.*f", precision, finite_or_zero(v));
    if (n > 0) {
        const std::size_t len = std::min<std::size_t>(static_cast<std::size_t>(n), sizeof(buf) - 1U);
        out.append(buf, len);
    } else {
        out.push_back('0');
    }
}

}  // namespace

void JsonSerializer::serialize_into(const DetectionResult& result, std::string& out_json) {
    out_json.clear();
    if (out_json.capacity() < 256) {
        out_json.reserve(256 + result.detections.size() * 128);
    }

    out_json += "{\"schema_version\":\"1.0\",\"frame_id\":";
    out_json += std::to_string(result.frame_id);
    out_json += ",\"timestamp_ms\":";
    out_json += std::to_string(result.timestamp_ms < 0 ? 0 : result.timestamp_ms);
    out_json += ",\"source_type\":";
    out_json += b2::json::escape_string(to_string(result.source_type));
    out_json += ",\"image_size\":[";
    out_json += std::to_string(std::max(1, result.image_width));
    out_json.push_back(',');
    out_json += std::to_string(std::max(1, result.image_height));
    out_json += "],\"inference_time_ms\":";
    append_double(out_json, std::max(0.0, result.inference_time_ms), 3);
    out_json += ",\"detections\":[";

    for (std::size_t i = 0; i < result.detections.size(); ++i) {
        if (i > 0U) {
            out_json.push_back(',');
        }
        const auto& d = result.detections[i];
        out_json += "{\"label\":";
        out_json += b2::json::escape_string(d.label.empty() ? "unknown" : d.label);
        out_json += ",\"class_id\":";
        out_json += std::to_string(std::max(0, d.class_id));
        out_json += ",\"confidence\":";
        append_double(out_json, std::clamp(static_cast<double>(d.confidence), 0.0, 1.0), 4);
        out_json += ",\"bbox\":[";
        append_double(out_json, d.bbox.x1, 2);
        out_json.push_back(',');
        append_double(out_json, d.bbox.y1, 2);
        out_json.push_back(',');
        append_double(out_json, d.bbox.x2, 2);
        out_json.push_back(',');
        append_double(out_json, d.bbox.y2, 2);
        out_json += "],\"center\":[";
        append_double(out_json, d.center_x, 2);
        out_json.push_back(',');
        append_double(out_json, d.center_y, 2);
        out_json += "],\"track_id\":";
        if (d.track_id.has_value()) {
            out_json += std::to_string(*d.track_id);
        } else {
            out_json += "null";
        }
        out_json += ",\"depth_mm\":";
        if (d.depth_mm.has_value() && std::isfinite(*d.depth_mm) && *d.depth_mm >= 0.0f) {
            append_double(out_json, *d.depth_mm, 1);
        } else {
            out_json += "null";
        }
        out_json.push_back('}');
    }
    out_json += "]}";
}

std::string JsonSerializer::serialize(const DetectionResult& result) {
    std::string out;
    serialize_into(result, out);
    return out;
}

}  // namespace b2

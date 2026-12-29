#include "b2/sources/rgbd_sources.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <fstream>
#include <map>
#include <sstream>

#include "b2/util/image_io.hpp"
#include "b2/util/json_lite.hpp"

namespace b2 {

namespace {

std::int64_t now_epoch_ms() noexcept {
    const auto now = std::chrono::system_clock::now();
    return std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();
}

std::string to_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

bool is_rgb_ext(const std::string& ext) {
    return ext == ".bmp" || ext == ".ppm" || ext == ".png" || ext == ".jpg" || ext == ".jpeg";
}

bool is_depth_ext(const std::string& ext) {
    return ext == ".pgm" || ext == ".png";
}

std::string extract_pair_key(const std::string& stem, const std::string& prefix) {
    if (stem.size() >= prefix.size() && stem.compare(0, prefix.size(), prefix) == 0) {
        return stem.substr(prefix.size());
    }
    return stem;
}

std::optional<CameraIntrinsics> load_intrinsics_file(const std::filesystem::path& path) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec)) {
        return std::nullopt;
    }
    std::ifstream ifs(path);
    if (!ifs) {
        return std::nullopt;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    try {
        const auto root = b2::json::parse(oss.str());
        if (!root.is_object()) {
            return std::nullopt;
        }
        CameraIntrinsics intr;
        if (const auto* p = root.find("fx")) intr.fx = static_cast<float>(p->as_number(0.0));
        if (const auto* p = root.find("fy")) intr.fy = static_cast<float>(p->as_number(0.0));
        if (const auto* p = root.find("cx")) intr.cx = static_cast<float>(p->as_number(0.0));
        if (const auto* p = root.find("cy")) intr.cy = static_cast<float>(p->as_number(0.0));
        if (const auto* p = root.find("width")) intr.width = static_cast<int>(p->as_int(0));
        if (const auto* p = root.find("height")) intr.height = static_cast<int>(p->as_int(0));
        return intr;
    } catch (...) {
        return std::nullopt;
    }
}

}  // namespace

MockRgbdSource::MockRgbdSource(std::filesystem::path dataset_dir)
    : dataset_dir_(std::move(dataset_dir)) {
    std::error_code ec;
    if (!std::filesystem::is_directory(dataset_dir_, ec)) {
        closed_ = true;
        return;
    }

    intrinsics_ = load_intrinsics_file(dataset_dir_ / "intrinsics.json");

    std::map<std::string, std::filesystem::path> rgb_map;
    std::map<std::string, std::filesystem::path> depth_map;

    for (const auto& entry : std::filesystem::directory_iterator(dataset_dir_, ec)) {
        if (ec || !entry.is_regular_file()) {
            continue;
        }
        const auto& path = entry.path();
        const std::string ext = to_lower(path.extension().string());
        const std::string stem = to_lower(path.stem().string());

        if (stem.rfind("rgb_", 0) == 0 && is_rgb_ext(ext)) {
            rgb_map[extract_pair_key(stem, "rgb_")] = path;
        } else if (stem.rfind("depth_", 0) == 0 && is_depth_ext(ext)) {
            depth_map[extract_pair_key(stem, "depth_")] = path;
        }
    }

    for (const auto& [key, rgb_path] : rgb_map) {
        const auto it = depth_map.find(key);
        if (it != depth_map.end()) {
            pairs_.push_back(FramePair{rgb_path, it->second});
        }
    }
}

bool MockRgbdSource::read(FramePacket& out_packet) {
    while (!closed_ && cursor_ < pairs_.size()) {
        const FramePair& pair = pairs_[cursor_++];
        std::string err;
        if (!b2::io::load_color_image(pair.rgb_path, out_packet.color_bgr, &err)) {
            continue;
        }
        if (!b2::io::load_depth_mm_image(pair.depth_path, out_packet.depth_mm, &err)) {
            out_packet.depth_mm.clear();
            continue;
        }
        if (out_packet.color_bgr.width() != out_packet.depth_mm.width() ||
            out_packet.color_bgr.height() != out_packet.depth_mm.height()) {
            out_packet.depth_mm.clear();
            continue;
        }
        out_packet.frame_id = next_frame_id_++;
        out_packet.timestamp_ms = now_epoch_ms();
        out_packet.source_type = SourceType::Rgbd;
        out_packet.intrinsics = intrinsics_;
        return true;
    }
    return false;
}

void MockRgbdSource::close() noexcept {
    closed_ = true;
}

}  // namespace b2

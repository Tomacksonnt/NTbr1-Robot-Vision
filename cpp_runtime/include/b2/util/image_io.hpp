#pragma once

#include "b2/types.hpp"

#include <filesystem>
#include <string>

namespace b2::io {

// Load BGR 8-bit image (BMP 24-bit uncompressed or PPM P6; uses OpenCV if available).
[[nodiscard]] bool load_color_image(
    const std::filesystem::path& path,
    ImageBuffer& out_bgr,
    std::string* err = nullptr);

// Save BGR 8-bit image (BMP 24-bit uncompressed or PPM P6; uses OpenCV if available).
[[nodiscard]] bool save_color_image(
    const std::filesystem::path& path,
    const ImageBuffer& bgr,
    std::string* err = nullptr);

// Load 16-bit depth image in millimeters (PGM P5 maxval=65535; uses OpenCV if available).
[[nodiscard]] bool load_depth_mm_image(
    const std::filesystem::path& path,
    DepthBuffer& out_depth,
    std::string* err = nullptr);

// Save 16-bit depth image in millimeters (PGM P5 maxval=65535).
[[nodiscard]] bool save_depth_mm_image(
    const std::filesystem::path& path,
    const DepthBuffer& depth,
    std::string* err = nullptr);

// Load ModelMeta from JSON file (matches schemas/model_meta.schema.json).
[[nodiscard]] ModelMeta load_model_meta_json(const std::filesystem::path& json_path);

}  // namespace b2::io

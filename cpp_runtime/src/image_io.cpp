#include "b2/util/image_io.hpp"

#include "b2/util/json_lite.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <vector>

#ifdef B2_HAS_OPENCV
#include <opencv2/imgcodecs.hpp>
#endif

namespace b2::io {

namespace {

constexpr int kMaxImageDim = 16384;
constexpr std::size_t kMaxFileBytes = 64u * 1024u * 1024u;

std::string lower_ext(const std::filesystem::path& p) {
    std::string ext = p.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return ext;
}

std::uint16_t read_u16_le(const std::uint8_t* p) noexcept {
    return static_cast<std::uint16_t>(p[0]) |
           static_cast<std::uint16_t>(static_cast<std::uint16_t>(p[1]) << 8);
}

std::uint32_t read_u32_le(const std::uint8_t* p) noexcept {
    return static_cast<std::uint32_t>(p[0]) |
           (static_cast<std::uint32_t>(p[1]) << 8) |
           (static_cast<std::uint32_t>(p[2]) << 16) |
           (static_cast<std::uint32_t>(p[3]) << 24);
}

std::int32_t read_i32_le(const std::uint8_t* p) noexcept {
    return static_cast<std::int32_t>(read_u32_le(p));
}

void write_u16_le(std::uint8_t* p, std::uint16_t v) noexcept {
    p[0] = static_cast<std::uint8_t>(v & 0xFFu);
    p[1] = static_cast<std::uint8_t>((v >> 8) & 0xFFu);
}

void write_u32_le(std::uint8_t* p, std::uint32_t v) noexcept {
    p[0] = static_cast<std::uint8_t>(v & 0xFFu);
    p[1] = static_cast<std::uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<std::uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<std::uint8_t>((v >> 24) & 0xFFu);
}

bool read_file_bytes(const std::filesystem::path& path, std::vector<std::uint8_t>& out, std::string* err) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        if (err) *err = "Failed to open file: " + path.string();
        return false;
    }
    const auto sz = ifs.tellg();
    if (sz < 0 || static_cast<std::size_t>(sz) > kMaxFileBytes) {
        if (err) *err = "File size invalid or exceeds safety limit: " + path.string();
        return false;
    }
    out.resize(static_cast<std::size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    if (sz > 0 && !ifs.read(reinterpret_cast<char*>(out.data()), sz)) {
        if (err) *err = "Failed to read file bytes: " + path.string();
        return false;
    }
    return true;
}

bool load_bmp_24(const std::vector<std::uint8_t>& bytes, ImageBuffer& out_bgr, std::string* err) {
    if (bytes.size() < 54 || bytes[0] != 'B' || bytes[1] != 'M') {
        if (err) *err = "Invalid BMP header";
        return false;
    }
    const std::uint32_t pixel_offset = read_u32_le(bytes.data() + 10);
    const std::uint32_t dib_size = read_u32_le(bytes.data() + 14);
    if (dib_size < 40) {
        if (err) *err = "Unsupported BMP DIB header size";
        return false;
    }
    const std::int32_t width = read_i32_le(bytes.data() + 18);
    const std::int32_t raw_height = read_i32_le(bytes.data() + 22);
    const std::uint16_t planes = read_u16_le(bytes.data() + 26);
    const std::uint16_t bpp = read_u16_le(bytes.data() + 28);
    const std::uint32_t compression = read_u32_le(bytes.data() + 30);

    if (planes != 1 || bpp != 24 || compression != 0) {
        if (err) *err = "Only uncompressed 24-bit BMP is supported";
        return false;
    }
    const bool top_down = raw_height < 0;
    const std::int64_t abs_h = top_down ? -static_cast<std::int64_t>(raw_height) : static_cast<std::int64_t>(raw_height);
    if (width <= 0 || abs_h <= 0 || width > kMaxImageDim || abs_h > kMaxImageDim) {
        if (err) *err = "BMP dimensions out of allowed bounds";
        return false;
    }
    const int w = static_cast<int>(width);
    const int h = static_cast<int>(abs_h);
    const std::size_t row_bytes = static_cast<std::size_t>(w) * 3u;
    const std::size_t row_stride = (row_bytes + 3u) & ~std::size_t{3u};
    if (pixel_offset < 54u || static_cast<std::size_t>(pixel_offset) > bytes.size()) {
        if (err) *err = "Invalid BMP pixel offset";
        return false;
    }
    const std::size_t payload_avail = bytes.size() - static_cast<std::size_t>(pixel_offset);
    if (static_cast<std::size_t>(h) > payload_avail / row_stride) {
        if (err) *err = "Truncated BMP pixel data";
        return false;
    }

    out_bgr.resize(w, h, 3);
    for (int y = 0; y < h; ++y) {
        const int src_y = top_down ? y : (h - 1 - y);
        const std::uint8_t* src = bytes.data() + pixel_offset + static_cast<std::size_t>(src_y) * row_stride;
        std::uint8_t* dst = out_bgr.ptr_row(y);
        std::copy_n(src, row_bytes, dst);
    }
    return true;
}

bool save_bmp_24(const std::filesystem::path& path, const ImageBuffer& bgr, std::string* err) {
    if (bgr.empty() || bgr.channels() != 3 || bgr.width() > kMaxImageDim || bgr.height() > kMaxImageDim) {
        if (err) *err = "Invalid BGR buffer for BMP output";
        return false;
    }
    const int w = bgr.width();
    const int h = bgr.height();
    const std::size_t row_bytes = static_cast<std::size_t>(w) * 3u;
    const std::size_t row_stride = (row_bytes + 3u) & ~std::size_t{3u};
    const std::size_t pad = row_stride - row_bytes;
    const std::uint32_t data_size = static_cast<std::uint32_t>(row_stride * static_cast<std::size_t>(h));
    const std::uint32_t file_size = 54u + data_size;

    if (path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) {
        if (err) *err = "Failed to open BMP output path: " + path.string();
        return false;
    }
    std::uint8_t hdr[54]{};
    hdr[0] = 'B';
    hdr[1] = 'M';
    write_u32_le(hdr + 2, file_size);
    write_u32_le(hdr + 10, 54u);
    write_u32_le(hdr + 14, 40u);
    write_u32_le(hdr + 18, static_cast<std::uint32_t>(w));
    write_u32_le(hdr + 22, static_cast<std::uint32_t>(h));
    write_u16_le(hdr + 26, 1u);
    write_u16_le(hdr + 28, 24u);
    write_u32_le(hdr + 34, data_size);
    ofs.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));

    const std::uint8_t zeros[3]{0, 0, 0};
    for (int y = h - 1; y >= 0; --y) {
        ofs.write(reinterpret_cast<const char*>(bgr.ptr_row(y)), static_cast<std::streamsize>(row_bytes));
        if (pad > 0) {
            ofs.write(reinterpret_cast<const char*>(zeros), static_cast<std::streamsize>(pad));
        }
    }
    return static_cast<bool>(ofs);
}

bool parse_int_strict(const std::string& token, int& out) noexcept {
    if (token.empty()) return false;
    const char* begin = token.data();
    const char* end = begin + token.size();
    const auto res = std::from_chars(begin, end, out);
    return res.ec == std::errc{} && res.ptr == end;
}

bool read_pnm_token(const std::vector<std::uint8_t>& bytes, std::size_t& pos, std::string& token) {
    constexpr std::size_t kMaxTokenLen = 64u;
    token.clear();
    while (pos < bytes.size()) {
        const unsigned char c = bytes[pos];
        if (std::isspace(c)) {
            ++pos;
        } else if (c == '#') {
            while (pos < bytes.size() && bytes[pos] != '\n') ++pos;
        } else {
            break;
        }
    }
    while (pos < bytes.size() && !std::isspace(bytes[pos]) && bytes[pos] != '#') {
        if (token.size() >= kMaxTokenLen) return false;
        token.push_back(static_cast<char>(bytes[pos++]));
    }
    return !token.empty();
}

bool load_ppm_p6(const std::vector<std::uint8_t>& bytes, ImageBuffer& out_bgr, std::string* err) {
    std::size_t pos = 0;
    std::string magic, ws, hs, maxs;
    if (!read_pnm_token(bytes, pos, magic) || magic != "P6" ||
        !read_pnm_token(bytes, pos, ws) || !read_pnm_token(bytes, pos, hs) ||
        !read_pnm_token(bytes, pos, maxs)) {
        if (err) *err = "Invalid PPM P6 header";
        return false;
    }
    int w = 0;
    int h = 0;
    int maxv = 0;
    if (!parse_int_strict(ws, w) || !parse_int_strict(hs, h) || !parse_int_strict(maxs, maxv)) {
        if (err) *err = "Invalid numeric token in PPM P6 header";
        return false;
    }
    if (w <= 0 || h <= 0 || w > kMaxImageDim || h > kMaxImageDim || maxv != 255) {
        if (err) *err = "Unsupported PPM P6 parameters";
        return false;
    }
    if (pos >= bytes.size() || !std::isspace(bytes[pos])) {
        if (err) *err = "Missing whitespace before PPM pixel payload";
        return false;
    }
    ++pos;
    const std::size_t count = static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 3u;
    if (pos + count > bytes.size()) {
        if (err) *err = "Truncated PPM P6 pixel payload";
        return false;
    }
    out_bgr.resize(w, h, 3);
    const std::uint8_t* src = bytes.data() + pos;
    std::uint8_t* dst = out_bgr.data();
    // Convert RGB -> BGR
    for (std::size_t i = 0; i < count; i += 3u) {
        dst[i] = src[i + 2u];
        dst[i + 1u] = src[i + 1u];
        dst[i + 2u] = src[i];
    }
    return true;
}

bool save_ppm_p6(const std::filesystem::path& path, const ImageBuffer& bgr, std::string* err) {
    if (bgr.empty() || bgr.channels() != 3) {
        if (err) *err = "Invalid BGR buffer for PPM output";
        return false;
    }
    if (path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) {
        if (err) *err = "Failed to open PPM output path: " + path.string();
        return false;
    }
    ofs << "P6\n" << bgr.width() << " " << bgr.height() << "\n255\n";
    const std::size_t pixels = static_cast<std::size_t>(bgr.width()) * static_cast<std::size_t>(bgr.height());
    std::vector<std::uint8_t> rgb(pixels * 3u);
    const std::uint8_t* src = bgr.data();
    for (std::size_t i = 0; i < pixels * 3u; i += 3u) {
        rgb[i] = src[i + 2u];
        rgb[i + 1u] = src[i + 1u];
        rgb[i + 2u] = src[i];
    }
    ofs.write(reinterpret_cast<const char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
    return static_cast<bool>(ofs);
}

}  // namespace

bool load_color_image(const std::filesystem::path& path, ImageBuffer& out_bgr, std::string* err) {
#ifdef B2_HAS_OPENCV
    cv::Mat mat = cv::imread(path.string(), cv::IMREAD_COLOR);
    if (!mat.empty()) {
        out_bgr = ImageBuffer::from_cv_mat(mat);
        return true;
    }
#endif
    std::vector<std::uint8_t> bytes;
    if (!read_file_bytes(path, bytes, err)) return false;
    const std::string ext = lower_ext(path);
    if (ext == ".bmp" || (bytes.size() >= 2 && bytes[0] == 'B' && bytes[1] == 'M')) {
        return load_bmp_24(bytes, out_bgr, err);
    }
    if (ext == ".ppm" || (bytes.size() >= 2 && bytes[0] == 'P' && bytes[1] == '6')) {
        return load_ppm_p6(bytes, out_bgr, err);
    }
    if (err) *err = "Unsupported image format (use BMP/PPM, or enable OpenCV for PNG/JPEG): " + path.string();
    return false;
}

bool save_color_image(const std::filesystem::path& path, const ImageBuffer& bgr, std::string* err) {
#ifdef B2_HAS_OPENCV
    if (path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    ImageBuffer mutable_copy = bgr;
    if (cv::imwrite(path.string(), mutable_copy.as_cv_mat())) {
        return true;
    }
#endif
    const std::string ext = lower_ext(path);
    if (ext == ".ppm") return save_ppm_p6(path, bgr, err);
    return save_bmp_24(path, bgr, err);
}

bool load_depth_mm_image(const std::filesystem::path& path, DepthBuffer& out_depth, std::string* err) {
#ifdef B2_HAS_OPENCV
    cv::Mat mat = cv::imread(path.string(), cv::IMREAD_UNCHANGED);
    if (!mat.empty() && mat.type() == CV_16UC1) {
        out_depth.resize(mat.cols, mat.rows);
        for (int y = 0; y < mat.rows; ++y) {
            const auto* src = mat.ptr<std::uint16_t>(y);
            std::copy_n(src, static_cast<std::size_t>(mat.cols), out_depth.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(mat.cols));
        }
        return true;
    }
#endif
    std::vector<std::uint8_t> bytes;
    if (!read_file_bytes(path, bytes, err)) return false;
    std::size_t pos = 0;
    std::string magic, ws, hs, maxs;
    if (!read_pnm_token(bytes, pos, magic) || magic != "P5" ||
        !read_pnm_token(bytes, pos, ws) || !read_pnm_token(bytes, pos, hs) ||
        !read_pnm_token(bytes, pos, maxs)) {
        if (err) *err = "Invalid PGM P5 depth header";
        return false;
    }
    int w = 0;
    int h = 0;
    int maxv = 0;
    if (!parse_int_strict(ws, w) || !parse_int_strict(hs, h) || !parse_int_strict(maxs, maxv)) {
        if (err) *err = "Invalid numeric token in PGM depth header";
        return false;
    }
    if (w <= 0 || h <= 0 || w > kMaxImageDim || h > kMaxImageDim || maxv <= 255 || maxv > 65535) {
        if (err) *err = "PGM depth image must be 16-bit (256..65535)";
        return false;
    }
    if (pos >= bytes.size() || !std::isspace(bytes[pos])) {
        if (err) *err = "Missing whitespace before PGM depth payload";
        return false;
    }
    ++pos;
    const std::size_t n_pixels = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
    if (pos + n_pixels * 2u > bytes.size()) {
        if (err) *err = "Truncated PGM 16-bit depth payload";
        return false;
    }
    out_depth.resize(w, h);
    const std::uint8_t* src = bytes.data() + pos;
    for (std::size_t i = 0; i < n_pixels; ++i) {
        // PGM P5 16-bit is big-endian per Netpbm spec.
        const auto hi = static_cast<std::uint16_t>(src[i * 2u]);
        const auto lo = static_cast<std::uint16_t>(src[i * 2u + 1u]);
        out_depth.data()[i] = static_cast<std::uint16_t>((hi << 8) | lo);
    }
    return true;
}

bool save_depth_mm_image(const std::filesystem::path& path, const DepthBuffer& depth, std::string* err) {
    if (depth.empty()) {
        if (err) *err = "Empty depth buffer";
        return false;
    }
    if (path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) {
        if (err) *err = "Failed to open PGM depth output path: " + path.string();
        return false;
    }
    ofs << "P5\n" << depth.width() << " " << depth.height() << "\n65535\n";
    const std::size_t n_pixels = static_cast<std::size_t>(depth.width()) * static_cast<std::size_t>(depth.height());
    std::vector<std::uint8_t> raw(n_pixels * 2u);
    for (std::size_t i = 0; i < n_pixels; ++i) {
        const std::uint16_t v = depth.data()[i];
        raw[i * 2u] = static_cast<std::uint8_t>((v >> 8) & 0xFFu);
        raw[i * 2u + 1u] = static_cast<std::uint8_t>(v & 0xFFu);
    }
    ofs.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
    return static_cast<bool>(ofs);
}

ModelMeta load_model_meta_json(const std::filesystem::path& json_path) {
    constexpr std::size_t kMaxMetaBytes = 4u * 1024u * 1024u;
    std::vector<std::uint8_t> raw;
    std::string err;
    if (!read_file_bytes(json_path, raw, &err) || raw.size() > kMaxMetaBytes) {
        throw std::runtime_error("Cannot load model_meta.json (missing or >4MB): " + json_path.string());
    }
    const b2::json::JsonValue root = b2::json::parse(
        std::string_view(reinterpret_cast<const char*>(raw.data()), raw.size())
    );
    if (!root.is_object()) {
        throw std::runtime_error("model_meta.json root must be a JSON object");
    }

    ModelMeta meta;
    if (const auto* v = root.find("model_name"); v && v->is_string()) meta.model_name = v->as_string();
    if (const auto* v = root.find("output_format"); v && v->is_string()) meta.output_format = v->as_string();
    if (const auto* v = root.find("reg_max"); v && v->is_number()) meta.reg_max = static_cast<int>(v->as_int(16));
    if (const auto* v = root.find("nms_enabled"); v && v->is_bool()) meta.nms_enabled = v->as_bool(true);
    if (const auto* v = root.find("nms_iou_threshold"); v && v->is_number()) {
        meta.nms_iou_threshold = static_cast<float>(v->as_number(0.45));
    }
    if (const auto* v = root.find("agnostic_nms_iou_threshold"); v && v->is_number()) {
        meta.agnostic_nms_iou_threshold = static_cast<float>(v->as_number(0.80));
    }
    if (const auto* v = root.find("input_shape"); v && v->is_array()) {
        const auto& arr = v->as_array();
        if (arr.size() != 4) {
            throw std::runtime_error("model_meta.json input_shape must have 4 elements");
        }
        for (std::size_t i = 0; i < 4; ++i) {
            meta.input_shape[i] = arr[i].as_int(1);
        }
    }
    if (const auto* v = root.find("strides"); v && v->is_array()) {
        meta.strides.clear();
        for (const auto& item : v->as_array()) {
            meta.strides.push_back(static_cast<int>(item.as_int(8)));
        }
    }
    if (const auto* v = root.find("classes"); v && v->is_array()) {
        meta.classes.clear();
        for (const auto& item : v->as_array()) {
            ClassMeta cm;
            if (const auto* p = item.find("id")) cm.id = static_cast<int>(p->as_int(0));
            if (const auto* p = item.find("name"); p && p->is_string()) cm.name = p->as_string();
            if (const auto* p = item.find("conf_threshold")) cm.conf_threshold = static_cast<float>(p->as_number(0.50));
            if (const auto* p = item.find("min_box_area_ratio")) cm.min_box_area_ratio = static_cast<float>(p->as_number(0.0005));
            if (const auto* p = item.find("max_box_area_ratio")) cm.max_box_area_ratio = static_cast<float>(p->as_number(0.95));
            meta.classes.push_back(std::move(cm));
        }
    }
    if (const auto* tf = root.find("temporal_filter"); tf && tf->is_object()) {
        if (const auto* p = tf->find("enabled")) meta.temporal_filter.enabled = p->as_bool(true);
        if (const auto* p = tf->find("window_size_m")) meta.temporal_filter.window_size_m = static_cast<int>(p->as_int(5));
        if (const auto* p = tf->find("min_hits_k")) meta.temporal_filter.min_hits_k = static_cast<int>(p->as_int(3));
        if (const auto* p = tf->find("max_age")) meta.temporal_filter.max_age = static_cast<int>(p->as_int(10));
        if (const auto* p = tf->find("ema_alpha")) meta.temporal_filter.ema_alpha = static_cast<float>(p->as_number(0.65));
    }
    return meta;
}

}  // namespace b2::io

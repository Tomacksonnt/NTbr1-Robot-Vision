#include "b2/output/visualizer.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>

#ifdef B2_HAS_OPENCV
#include <opencv2/imgproc.hpp>
#endif

namespace b2 {

namespace {

struct ColorBGR {
    std::uint8_t b;
    std::uint8_t g;
    std::uint8_t r;
};

constexpr std::array<ColorBGR, 8> kPalette = {{
    {40, 40, 235},
    {40, 210, 40},
    {235, 110, 30},
    {30, 210, 230},
    {220, 40, 210},
    {210, 210, 40},
    {80, 140, 255},
    {180, 180, 180},
}};

inline void set_pixel(ImageBuffer& img, int x, int y, ColorBGR c) noexcept {
    if (x < 0 || x >= img.width() || y < 0 || y >= img.height() || img.channels() != 3) {
        return;
    }
    std::uint8_t* row = img.ptr_row(y);
    if (!row) return;
    const std::size_t off = static_cast<std::size_t>(x) * 3U;
    row[off] = c.b;
    row[off + 1U] = c.g;
    row[off + 2U] = c.r;
}

void draw_filled_rect(ImageBuffer& img, int x1, int y1, int x2, int y2, ColorBGR c) noexcept {
    const int lx = std::clamp(x1, 0, img.width() - 1);
    const int rx = std::clamp(x2, 0, img.width() - 1);
    const int ty = std::clamp(y1, 0, img.height() - 1);
    const int by = std::clamp(y2, 0, img.height() - 1);
    for (int y = ty; y <= by; ++y) {
        for (int x = lx; x <= rx; ++x) {
            set_pixel(img, x, y, c);
        }
    }
}

void draw_rect_outline(ImageBuffer& img, int x1, int y1, int x2, int y2, ColorBGR c, int thickness) noexcept {
    for (int t = 0; t < thickness; ++t) {
        for (int x = x1 - t; x <= x2 + t; ++x) {
            set_pixel(img, x, y1 - t, c);
            set_pixel(img, x, y2 + t, c);
        }
        for (int y = y1 - t; y <= y2 + t; ++y) {
            set_pixel(img, x1 - t, y, c);
            set_pixel(img, x2 + t, y, c);
        }
    }
}

// Compact 5x7 ASCII bitmap glyph lookup (3 columns x 5 rows scaled for crisp label rendering).
std::uint16_t glyph_3x5(char ch) noexcept {
    const char u = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
    switch (u) {
        case '0': return 0b111'101'101'101'111;
        case '1': return 0b010'110'010'010'111;
        case '2': return 0b111'001'111'100'111;
        case '3': return 0b111'001'111'001'111;
        case '4': return 0b101'101'111'001'001;
        case '5': return 0b111'100'111'001'111;
        case '6': return 0b111'100'111'101'111;
        case '7': return 0b111'001'001'010'010;
        case '8': return 0b111'101'111'101'111;
        case '9': return 0b111'101'111'001'111;
        case 'A': return 0b010'101'111'101'101;
        case 'B': return 0b110'101'110'101'110;
        case 'C': return 0b111'100'100'100'111;
        case 'D': return 0b110'101'101'101'110;
        case 'E': return 0b111'100'110'100'111;
        case 'F': return 0b111'100'110'100'100;
        case 'G': return 0b111'100'101'101'111;
        case 'H': return 0b101'101'111'101'101;
        case 'I': return 0b111'010'010'010'111;
        case 'J': return 0b001'001'001'101'111;
        case 'K': return 0b101'101'110'101'101;
        case 'L': return 0b100'100'100'100'111;
        case 'M': return 0b101'111'101'101'101;
        case 'N': return 0b111'101'101'101'101;
        case 'O': return 0b111'101'101'101'111;
        case 'P': return 0b111'101'111'100'100;
        case 'Q': return 0b111'101'101'111'001;
        case 'R': return 0b110'101'110'101'101;
        case 'S': return 0b111'100'111'001'111;
        case 'T': return 0b111'010'010'010'010;
        case 'U': return 0b101'101'101'101'111;
        case 'V': return 0b101'101'101'101'010;
        case 'W': return 0b101'101'101'111'101;
        case 'X': return 0b101'101'010'101'101;
        case 'Y': return 0b101'101'010'010'010;
        case 'Z': return 0b111'001'010'100'111;
        case '.': return 0b000'000'000'000'010;
        case ':': return 0b000'010'000'010'000;
        case '-': return 0b000'000'111'000'000;
        case '_': return 0b000'000'000'000'111;
        default:  return 0b000'000'000'000'000;
    }
}

void draw_text_3x5(ImageBuffer& img, int x, int y, std::string_view text, ColorBGR fg) noexcept {
    int cur_x = x;
    for (char ch : text) {
        const std::uint16_t bits = glyph_3x5(ch);
        for (int row = 0; row < 5; ++row) {
            for (int col = 0; col < 3; ++col) {
                const int bit_idx = (4 - row) * 3 + (2 - col);
                if ((bits >> bit_idx) & 1u) {
                    set_pixel(img, cur_x + col, y + row, fg);
                }
            }
        }
        cur_x += 4;
    }
}

inline int safe_clamp_round(float v, int lo, int hi) noexcept {
    if (!std::isfinite(v)) return lo;
    const double clamped = std::clamp(static_cast<double>(v), static_cast<double>(lo), static_cast<double>(hi));
    return static_cast<int>(std::lround(clamped));
}

}  // namespace

void Visualizer::draw_detections(ImageBuffer& bgr, const DetectionResult& result) noexcept {
    if (bgr.empty() || bgr.channels() != 3) {
        return;
    }

#ifdef B2_HAS_OPENCV
    try {
        cv::Mat mat = bgr.as_cv_mat();
        for (const auto& det : result.detections) {
            const ColorBGR col = kPalette[static_cast<std::size_t>(std::max(0, det.class_id)) % kPalette.size()];
            const cv::Scalar scalar(col.b, col.g, col.r);
            const cv::Point p1(safe_clamp_round(det.bbox.x1, 0, bgr.width() - 1), safe_clamp_round(det.bbox.y1, 0, bgr.height() - 1));
            const cv::Point p2(safe_clamp_round(det.bbox.x2, 0, bgr.width() - 1), safe_clamp_round(det.bbox.y2, 0, bgr.height() - 1));
            cv::rectangle(mat, p1, p2, scalar, 2);
            cv::circle(mat, cv::Point(safe_clamp_round(det.center_x, 0, bgr.width() - 1), safe_clamp_round(det.center_y, 0, bgr.height() - 1)), 3, scalar, -1);

            char text_buf[128];
            if (det.depth_mm.has_value() && std::isfinite(*det.depth_mm)) {
                std::snprintf(text_buf, sizeof(text_buf), "%s %.2f %.0fmm", det.label.c_str(), det.confidence, *det.depth_mm);
            } else {
                std::snprintf(text_buf, sizeof(text_buf), "%s %.2f", det.label.c_str(), det.confidence);
            }
            cv::putText(mat, text_buf, cv::Point(p1.x, std::max(12, p1.y - 4)), cv::FONT_HERSHEY_SIMPLEX, 0.45, scalar, 1);
        }
    } catch (...) {
    }
    return;
#endif

    for (const auto& det : result.detections) {
        const ColorBGR col = kPalette[static_cast<std::size_t>(std::max(0, det.class_id)) % kPalette.size()];
        const int x1 = safe_clamp_round(det.bbox.x1, 0, bgr.width() - 1);
        const int y1 = safe_clamp_round(det.bbox.y1, 0, bgr.height() - 1);
        const int x2 = safe_clamp_round(det.bbox.x2, 0, bgr.width() - 1);
        const int y2 = safe_clamp_round(det.bbox.y2, 0, bgr.height() - 1);

        draw_rect_outline(bgr, x1, y1, x2, y2, col, 2);

        const int cx = safe_clamp_round(det.center_x, 0, bgr.width() - 1);
        const int cy = safe_clamp_round(det.center_y, 0, bgr.height() - 1);
        draw_filled_rect(bgr, cx - 2, cy - 2, cx + 2, cy + 2, ColorBGR{255, 255, 255});

        char text_buf[128];
        int cap_len = 0;
        if (det.depth_mm.has_value() && std::isfinite(*det.depth_mm)) {
            cap_len = std::snprintf(text_buf, sizeof(text_buf), "%s %.2f %.0fmm", det.label.c_str(), det.confidence, *det.depth_mm);
        } else {
            cap_len = std::snprintf(text_buf, sizeof(text_buf), "%s %.2f", det.label.c_str(), det.confidence);
        }
        const std::size_t safe_len = cap_len > 0 ? std::min<std::size_t>(static_cast<std::size_t>(cap_len), sizeof(text_buf) - 1U) : 0U;
        const std::string_view caption(text_buf, safe_len);
        const int box_w = static_cast<int>(caption.size()) * 4 + 2;
        const int label_y = y1 >= 9 ? (y1 - 8) : (y1 + 2);
        draw_filled_rect(bgr, x1, label_y, x1 + box_w, label_y + 7, col);
        draw_text_3x5(bgr, x1 + 1, label_y + 1, caption, ColorBGR{255, 255, 255});
    }
}

}  // namespace b2

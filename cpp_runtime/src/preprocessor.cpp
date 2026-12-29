#include "b2/engine/preprocessor.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace b2 {

namespace {

constexpr float kInv255 = 1.0f / 255.0f;

}  // namespace

Preprocessor::Preprocessor(int target_w, int target_h, std::uint8_t pad_value)
    : pool_(target_w, target_h, 3, 2),
      target_w_(target_w),
      target_h_(target_h),
      pad_value_(pad_value),
      pad_norm_(static_cast<float>(pad_value) * kInv255) {}

std::span<float> Preprocessor::process(
    const ImageBuffer& src_bgr,
    LetterboxTransform& out_transform
) {
    if (src_bgr.empty() || src_bgr.data() == nullptr) {
        throw std::invalid_argument("Preprocessor::process: source image buffer is empty");
    }
    if (src_bgr.channels() != 3) {
        throw std::invalid_argument("Preprocessor::process: source image must have 3 BGR channels");
    }
    if (src_bgr.buffer().size() < src_bgr.size_bytes()) {
        throw std::invalid_argument("Preprocessor::process: source image buffer size mismatch");
    }

    const int orig_w = src_bgr.width();
    const int orig_h = src_bgr.height();

    const float scale_w = static_cast<float>(target_w_) / static_cast<float>(orig_w);
    const float scale_h = static_cast<float>(target_h_) / static_cast<float>(orig_h);
    const float scale = std::min(scale_w, scale_h);

    const int new_w = std::clamp(
        static_cast<int>(std::round(static_cast<float>(orig_w) * scale)),
        1,
        target_w_
    );
    const int new_h = std::clamp(
        static_cast<int>(std::round(static_cast<float>(orig_h) * scale)),
        1,
        target_h_
    );

    const int pad_x = (target_w_ - new_w) / 2;
    const int pad_y = (target_h_ - new_h) / 2;

    out_transform.scale = scale;
    out_transform.pad_x = pad_x;
    out_transform.pad_y = pad_y;
    out_transform.orig_w = orig_w;
    out_transform.orig_h = orig_h;
    out_transform.target_w = target_w_;
    out_transform.target_h = target_h_;

    std::span<float> tensor = pool_.acquire();

    const std::size_t dst_w = static_cast<std::size_t>(target_w_);
    const std::size_t dst_h = static_cast<std::size_t>(target_h_);
    const std::size_t plane_size = dst_w * dst_h;

    float* const dst_r = tensor.data();
    float* const dst_g = dst_r + plane_size;
    float* const dst_b = dst_g + plane_size;

    const std::uint8_t* const src_data = src_bgr.data();
    const std::size_t src_step = src_bgr.step_bytes();

    const float inv_resize_x = static_cast<float>(orig_w) / static_cast<float>(new_w);
    const float inv_resize_y = static_cast<float>(orig_h) / static_cast<float>(new_h);
    const float max_src_x = static_cast<float>(orig_w - 1);
    const float max_src_y = static_cast<float>(orig_h - 1);

    const int valid_x_end = pad_x + new_w;
    const int valid_y_end = pad_y + new_h;

    for (int dy = 0; dy < target_h_; ++dy) {
        const std::size_t row_offset = static_cast<std::size_t>(dy) * dst_w;
        float* const row_r = dst_r + row_offset;
        float* const row_g = dst_g + row_offset;
        float* const row_b = dst_b + row_offset;

        if (dy < pad_y || dy >= valid_y_end) {
            std::fill_n(row_r, dst_w, pad_norm_);
            std::fill_n(row_g, dst_w, pad_norm_);
            std::fill_n(row_b, dst_w, pad_norm_);
            continue;
        }

        const float raw_sy = (static_cast<float>(dy - pad_y) + 0.5f) * inv_resize_y - 0.5f;
        const float sy = std::clamp(raw_sy, 0.0f, max_src_y);
        const int y0 = std::clamp(static_cast<int>(sy), 0, orig_h - 1);
        const int y1 = std::clamp(y0 + 1, 0, orig_h - 1);
        const float wy = std::clamp(sy - static_cast<float>(y0), 0.0f, 1.0f);
        const float wy0 = 1.0f - wy;

        const std::uint8_t* const src_row0 = src_data + static_cast<std::size_t>(y0) * src_step;
        const std::uint8_t* const src_row1 = src_data + static_cast<std::size_t>(y1) * src_step;

        for (int dx = 0; dx < target_w_; ++dx) {
            const std::size_t col = static_cast<std::size_t>(dx);
            if (dx < pad_x || dx >= valid_x_end) {
                row_r[col] = pad_norm_;
                row_g[col] = pad_norm_;
                row_b[col] = pad_norm_;
                continue;
            }

            const float raw_sx = (static_cast<float>(dx - pad_x) + 0.5f) * inv_resize_x - 0.5f;
            const float sx = std::clamp(raw_sx, 0.0f, max_src_x);
            const int x0 = std::clamp(static_cast<int>(sx), 0, orig_w - 1);
            const int x1 = std::clamp(x0 + 1, 0, orig_w - 1);
            const float wx = std::clamp(sx - static_cast<float>(x0), 0.0f, 1.0f);
            const float wx0 = 1.0f - wx;

            const float w00 = wy0 * wx0;
            const float w01 = wy0 * wx;
            const float w10 = wy * wx0;
            const float w11 = wy * wx;

            const std::uint8_t* const p00 = src_row0 + static_cast<std::size_t>(x0) * 3U;
            const std::uint8_t* const p01 = src_row0 + static_cast<std::size_t>(x1) * 3U;
            const std::uint8_t* const p10 = src_row1 + static_cast<std::size_t>(x0) * 3U;
            const std::uint8_t* const p11 = src_row1 + static_cast<std::size_t>(x1) * 3U;

            const float b_val = (w00 * static_cast<float>(p00[0]) +
                                 w01 * static_cast<float>(p01[0]) +
                                 w10 * static_cast<float>(p10[0]) +
                                 w11 * static_cast<float>(p11[0])) * kInv255;

            const float g_val = (w00 * static_cast<float>(p00[1]) +
                                 w01 * static_cast<float>(p01[1]) +
                                 w10 * static_cast<float>(p10[1]) +
                                 w11 * static_cast<float>(p11[1])) * kInv255;

            const float r_val = (w00 * static_cast<float>(p00[2]) +
                                 w01 * static_cast<float>(p01[2]) +
                                 w10 * static_cast<float>(p10[2]) +
                                 w11 * static_cast<float>(p11[2])) * kInv255;

            row_r[col] = std::clamp(r_val, 0.0f, 1.0f);
            row_g[col] = std::clamp(g_val, 0.0f, 1.0f);
            row_b[col] = std::clamp(b_val, 0.0f, 1.0f);
        }
    }

    return tensor;
}

BBox Preprocessor::unletterbox_xywh_to_xyxy(
    float cx,
    float cy,
    float w,
    float h,
    const LetterboxTransform& tf
) noexcept {
    if (tf.orig_w <= 0 || tf.orig_h <= 0 || !std::isfinite(tf.scale) || tf.scale <= 0.0f) {
        return BBox{0.0f, 0.0f, 0.0f, 0.0f};
    }
    if (!std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(w) || !std::isfinite(h)) {
        return BBox{0.0f, 0.0f, 0.0f, 0.0f};
    }

    const float safe_w = w > 0.0f ? w : 0.0f;
    const float safe_h = h > 0.0f ? h : 0.0f;
    const float half_w = 0.5f * safe_w;
    const float half_h = 0.5f * safe_h;

    const float pad_xf = static_cast<float>(tf.pad_x);
    const float pad_yf = static_cast<float>(tf.pad_y);
    const float inv_scale = 1.0f / tf.scale;

    const float max_x = static_cast<float>(tf.orig_w - 1);
    const float max_y = static_cast<float>(tf.orig_h - 1);

    float x1 = std::clamp(((cx - half_w) - pad_xf) * inv_scale, 0.0f, max_x);
    float y1 = std::clamp(((cy - half_h) - pad_yf) * inv_scale, 0.0f, max_y);
    float x2 = std::clamp(((cx + half_w) - pad_xf) * inv_scale, 0.0f, max_x);
    float y2 = std::clamp(((cy + half_h) - pad_yf) * inv_scale, 0.0f, max_y);

    if (x2 < x1) {
        x2 = x1;
    }
    if (y2 < y1) {
        y2 = y1;
    }

    return BBox{x1, y1, x2, y2};
}

}  // namespace b2

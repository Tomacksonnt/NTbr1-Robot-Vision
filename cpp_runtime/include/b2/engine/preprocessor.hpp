#pragma once

#include <cstdint>
#include <span>

#include "b2/engine/memory_pool.hpp"
#include "b2/types.hpp"

namespace b2 {

class Preprocessor {
public:
    Preprocessor(int target_w = 640, int target_h = 640, std::uint8_t pad_value = 114);

    [[nodiscard]] std::span<float> process(
        const ImageBuffer& src_bgr,
        LetterboxTransform& out_transform
    );

    [[nodiscard]] static BBox unletterbox_xywh_to_xyxy(
        float cx,
        float cy,
        float w,
        float h,
        const LetterboxTransform& tf
    ) noexcept;

    [[nodiscard]] const TensorPool& pool() const noexcept {
        return pool_;
    }

private:
    TensorPool pool_;
    int target_w_{640};
    int target_h_{640};
    std::uint8_t pad_value_{114};
    float pad_norm_{114.0f / 255.0f};
};

}  // namespace b2

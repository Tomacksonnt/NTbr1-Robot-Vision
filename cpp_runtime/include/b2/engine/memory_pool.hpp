#pragma once

#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace b2 {

class TensorPool {
public:
    TensorPool(int target_w, int target_h, int channels = 3, std::size_t slots = 2)
        : target_w_(target_w),
          target_h_(target_h),
          channels_(channels) {
        if (target_w <= 0 || target_h <= 0 || channels <= 0 || slots < 1U) {
            throw std::invalid_argument(
                "TensorPool: target_w, target_h, channels must be > 0 and slots >= 1"
            );
        }

        const std::size_t w = static_cast<std::size_t>(target_w);
        const std::size_t h = static_cast<std::size_t>(target_h);
        const std::size_t c = static_cast<std::size_t>(channels);
        constexpr std::size_t kMaxSize = std::numeric_limits<std::size_t>::max();

        if (h > kMaxSize / w) {
            throw std::overflow_error("TensorPool: spatial size overflow");
        }
        const std::size_t plane_elements = w * h;

        if (c > kMaxSize / plane_elements) {
            throw std::overflow_error("TensorPool: tensor element count overflow");
        }
        elements_per_tensor_ = plane_elements * c;

        if (slots > kMaxSize / elements_per_tensor_) {
            throw std::overflow_error("TensorPool: total pool element count overflow");
        }
        constexpr std::size_t kMaxPoolBytes = 256U * 1024U * 1024U;
        if (slots * elements_per_tensor_ > kMaxPoolBytes / sizeof(float)) {
            throw std::overflow_error("TensorPool: requested pool exceeds 256 MB safety cap");
        }

        const std::vector<float> prototype;
        if (elements_per_tensor_ > prototype.max_size()) {
            throw std::overflow_error("TensorPool: tensor size exceeds vector max_size");
        }

        slots_.reserve(slots);
        for (std::size_t i = 0; i < slots; ++i) {
            slots_.emplace_back(elements_per_tensor_, 0.0f);
        }
        allocation_count_ = 1U;
    }

    [[nodiscard]] std::span<float> acquire() noexcept {
        next_slot_ = (next_slot_ + 1U) % slots_.size();
        return std::span<float>(slots_[next_slot_]);
    }

    [[nodiscard]] std::size_t allocation_count() const noexcept {
        return allocation_count_;
    }

    [[nodiscard]] std::size_t elements_per_tensor() const noexcept {
        return elements_per_tensor_;
    }

    [[nodiscard]] int target_w() const noexcept {
        return target_w_;
    }

    [[nodiscard]] int target_h() const noexcept {
        return target_h_;
    }

    [[nodiscard]] int channels() const noexcept {
        return channels_;
    }

private:
    int target_w_{0};
    int target_h_{0};
    int channels_{0};
    std::size_t elements_per_tensor_{0};
    std::vector<std::vector<float>> slots_;
    std::size_t next_slot_{0};
    std::size_t allocation_count_{0};
};

}  // namespace b2

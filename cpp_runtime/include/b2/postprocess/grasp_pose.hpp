#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>

#include "b2/types.hpp"

namespace b2 {

struct GraspPoseConfig {
    std::uint16_t min_valid_depth_mm{50};
    std::uint16_t max_valid_depth_mm{10000};
    int sor_k{16};
    float sor_std_ratio{1.5f};
    int ransac_iters{60};
    float ransac_dist_m{0.012f};
    int min_object_points{15};
    std::uint32_t seed{2026U};
};

struct GraspPoseResult {
    std::string label;
    int class_id{0};
    float confidence{0.0f};
    BBox bbox;
    int num_roi_points{0};
    int num_filtered_points{0};
    float median_depth_mm{0.0f};
    std::array<float, 3> centroid_cam_m{0.0f, 0.0f, 0.0f};
    std::array<float, 3> principal_axis_cam{1.0f, 0.0f, 0.0f};
    std::array<float, 3> approach_axis_cam{0.0f, 0.0f, 1.0f};
    std::array<float, 9> rotation_matrix_cam{
        1.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 1.0f
    };
    std::array<float, 4> quaternion_cam_xyzw{0.0f, 0.0f, 0.0f, 1.0f};
    float yaw_cam_rad{0.0f};
    float grasp_width_m{0.0f};
    std::array<float, 3> centroid_base_m{0.0f, 0.0f, 0.0f};
    std::array<float, 9> rotation_matrix_base{
        1.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 1.0f
    };
    std::array<float, 4> quaternion_base_xyzw{0.0f, 0.0f, 0.0f, 1.0f};
    float yaw_base_rad{0.0f};
};

[[nodiscard]] std::array<float, 16> default_cam_to_base_matrix() noexcept;

class GraspPoseEstimator {
public:
    explicit GraspPoseEstimator(GraspPoseConfig config = {}) noexcept;

    [[nodiscard]] std::optional<GraspPoseResult> estimate(
        const FramePacket& packet,
        const Detection& detection,
        const std::optional<std::array<float, 16>>& t_cam_to_base = std::nullopt
    ) const;

    [[nodiscard]] const GraspPoseConfig& config() const noexcept { return config_; }
    void set_config(GraspPoseConfig config) noexcept { config_ = config; }

private:
    GraspPoseConfig config_;
};

}  // namespace b2

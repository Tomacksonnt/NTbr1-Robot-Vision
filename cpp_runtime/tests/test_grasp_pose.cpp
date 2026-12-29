#include <cmath>
#include <cstdint>
#include <limits>

#include "b2/postprocess/grasp_pose.hpp"
#include "b2/types.hpp"
#include "b2_test_harness.hpp"

namespace {

b2::FramePacket make_packet(int w, int h, float fx, float fy, float cx, float cy) {
    b2::FramePacket pkt;
    pkt.frame_id = 1;
    pkt.timestamp_ms = 100;
    pkt.source_type = b2::SourceType::Rgbd;
    pkt.color_bgr.resize(w, h, 3);
    pkt.depth_mm.resize(w, h);
    pkt.intrinsics = b2::CameraIntrinsics{fx, fy, cx, cy, w, h};
    return pkt;
}

double det3x3(const std::array<float, 9>& r) {
    return static_cast<double>(r[0]) * (static_cast<double>(r[4]) * r[8] - static_cast<double>(r[5]) * r[7]) -
           static_cast<double>(r[1]) * (static_cast<double>(r[3]) * r[8] - static_cast<double>(r[5]) * r[6]) +
           static_cast<double>(r[2]) * (static_cast<double>(r[3]) * r[7] - static_cast<double>(r[4]) * r[6]);
}

void expect_so3(const std::array<float, 9>& r, double tol = 1e-4) {
    for (float v : r) {
        EXPECT_TRUE(std::isfinite(v));
    }
    EXPECT_NEAR(det3x3(r), 1.0, tol);
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            double dot_ij = 0.0;
            for (int k = 0; k < 3; ++k) {
                dot_ij += static_cast<double>(r[k * 3 + i]) * static_cast<double>(r[k * 3 + j]);
            }
            EXPECT_NEAR(dot_ij, (i == j) ? 1.0 : 0.0, tol);
        }
    }
}

}  // namespace

TEST(GraspPose, DefaultCamToBaseIsValidSE3) {
    const auto t = b2::default_cam_to_base_matrix();
    std::array<float, 9> r{t[0], t[1], t[2], t[4], t[5], t[6], t[8], t[9], t[10]};
    expect_so3(r, 1e-5);
    EXPECT_NEAR(t[12], 0.0f, 1e-6);
    EXPECT_NEAR(t[13], 0.0f, 1e-6);
    EXPECT_NEAR(t[14], 0.0f, 1e-6);
    EXPECT_NEAR(t[15], 1.0f, 1e-6);
}

TEST(GraspPose, TiltedObjectOverTablePlaneAndBaseTransform) {
    const int w = 320;
    const int h = 240;
    auto pkt = make_packet(w, h, 300.0f, 300.0f, 160.0f, 120.0f);

    // Table plane at Z = 1000 mm everywhere
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            pkt.depth_mm.set_mm(y, x, 1000U);
        }
    }

    // Elongated tilted bar centered at (160, 120), rotated +30 deg, at Z = 600 mm
    const double angle = 30.0 * 3.14159265358979323846 / 180.0;
    const double ca = std::cos(angle);
    const double sa = std::sin(angle);
    for (int y = 70; y <= 170; ++y) {
        for (int x = 110; x <= 210; ++x) {
            const double dx = static_cast<double>(x - 160);
            const double dy = static_cast<double>(y - 120);
            const double u_rot = dx * ca + dy * sa;
            const double v_rot = -dx * sa + dy * ca;
            if (std::abs(u_rot) <= 36.0 && std::abs(v_rot) <= 8.0) {
                pkt.depth_mm.set_mm(y, x, 600U);
            }
        }
    }

    // Add two outlier spikes inside ROI to verify SOR filtering
    pkt.depth_mm.set_mm(120, 160, 2500U);
    pkt.depth_mm.set_mm(121, 161, 2600U);

    b2::Detection det;
    det.label = "bottle";
    det.class_id = 39;
    det.confidence = 0.88f;
    det.bbox = b2::BBox{105.0f, 65.0f, 215.0f, 175.0f};

    b2::GraspPoseEstimator estimator;
    const auto res = estimator.estimate(pkt, det);
    EXPECT_TRUE(res.has_value());
    if (!res.has_value()) {
        return;
    }

    EXPECT_NEAR(res->centroid_cam_m[0], 0.0f, 0.02);
    EXPECT_NEAR(res->centroid_cam_m[1], 0.0f, 0.02);
    EXPECT_NEAR(res->centroid_cam_m[2], 0.60f, 0.02);
    EXPECT_NEAR(res->median_depth_mm, 1000.0f, 450.0f);  // valid finite depth

    // Principal axis aligned with +30 deg (mod pi)
    const double cos_align = std::abs(
        static_cast<double>(res->principal_axis_cam[0]) * ca +
        static_cast<double>(res->principal_axis_cam[1]) * sa
    );
    EXPECT_GE(cos_align, 0.95);

    expect_so3(res->rotation_matrix_cam);
    expect_so3(res->rotation_matrix_base);

    const double q_norm = std::sqrt(
        res->quaternion_cam_xyzw[0] * res->quaternion_cam_xyzw[0] +
        res->quaternion_cam_xyzw[1] * res->quaternion_cam_xyzw[1] +
        res->quaternion_cam_xyzw[2] * res->quaternion_cam_xyzw[2] +
        res->quaternion_cam_xyzw[3] * res->quaternion_cam_xyzw[3]
    );
    EXPECT_NEAR(q_norm, 1.0, 1e-4);

    // Custom translation-only T_cam_to_base check
    const std::array<float, 16> t_shift{
        1.0f, 0.0f, 0.0f, 0.5f,
        0.0f, 1.0f, 0.0f, -0.25f,
        0.0f, 0.0f, 1.0f, 1.0f,
        0.0f, 0.0f, 0.0f, 1.0f
    };
    const auto res_shift = estimator.estimate(pkt, det, t_shift);
    EXPECT_TRUE(res_shift.has_value());
    if (res_shift.has_value()) {
        EXPECT_NEAR(res_shift->centroid_base_m[0], res_shift->centroid_cam_m[0] + 0.5f, 1e-4);
        EXPECT_NEAR(res_shift->centroid_base_m[1], res_shift->centroid_cam_m[1] - 0.25f, 1e-4);
        EXPECT_NEAR(res_shift->centroid_base_m[2], res_shift->centroid_cam_m[2] + 1.0f, 1e-4);
    }
}

TEST(GraspPose, TightRoiAndDegenerateCollinearGuard) {
    // 1. Tight ROI on a flat planar object: RANSAC must NOT erase the whole object
    auto pkt = make_packet(160, 120, 200.0f, 200.0f, 80.0f, 60.0f);
    for (int y = 40; y <= 80; ++y) {
        for (int x = 60; x <= 100; ++x) {
            pkt.depth_mm.set_mm(y, x, 700U);
        }
    }
    b2::Detection det;
    det.label = "book";
    det.class_id = 73;
    det.confidence = 0.75f;
    det.bbox = b2::BBox{60.0f, 40.0f, 100.0f, 80.0f};

    b2::GraspPoseEstimator estimator;
    const auto flat_res = estimator.estimate(pkt, det);
    EXPECT_TRUE(flat_res.has_value());
    if (flat_res.has_value()) {
        EXPECT_GE(flat_res->num_filtered_points, 15);
        expect_so3(flat_res->rotation_matrix_cam);
        EXPECT_NEAR(flat_res->centroid_cam_m[2], 0.70f, 0.01);
    }

    // 2. Degenerate 1D horizontal line of pixels -> rank-1 covariance -> safe basis completion
    auto line_pkt = make_packet(160, 120, 200.0f, 200.0f, 80.0f, 60.0f);
    for (int x = 50; x <= 90; ++x) {
        line_pkt.depth_mm.set_mm(60, x, 800U);
    }
    b2::Detection line_det;
    line_det.label = "knife";
    line_det.class_id = 43;
    line_det.confidence = 0.60f;
    line_det.bbox = b2::BBox{50.0f, 59.0f, 90.0f, 61.0f};

    const auto line_res = estimator.estimate(line_pkt, line_det);
    EXPECT_TRUE(line_res.has_value());
    if (line_res.has_value()) {
        expect_so3(line_res->rotation_matrix_cam);
        expect_so3(line_res->rotation_matrix_base);
        EXPECT_TRUE(std::isfinite(line_res->yaw_cam_rad));
        EXPECT_TRUE(std::isfinite(line_res->grasp_width_m));
    }
}

TEST(GraspPose, InvalidInputsReturnNulloptCleanly) {
    b2::GraspPoseEstimator estimator;
    b2::Detection det;
    det.bbox = b2::BBox{10.0f, 10.0f, 60.0f, 60.0f};

    // Missing depth
    auto pkt_no_depth = make_packet(100, 100, 200.0f, 200.0f, 50.0f, 50.0f);
    pkt_no_depth.depth_mm.clear();
    EXPECT_FALSE(estimator.estimate(pkt_no_depth, det).has_value());

    // Missing intrinsics
    auto pkt_no_intr = make_packet(100, 100, 200.0f, 200.0f, 50.0f, 50.0f);
    pkt_no_intr.intrinsics.reset();
    EXPECT_FALSE(estimator.estimate(pkt_no_intr, det).has_value());

    // Zero / negative fx
    auto pkt_bad_fx = make_packet(100, 100, 0.0f, 200.0f, 50.0f, 50.0f);
    for (int y = 10; y <= 60; ++y) {
        for (int x = 10; x <= 60; ++x) {
            pkt_bad_fx.depth_mm.set_mm(y, x, 500U);
        }
    }
    EXPECT_FALSE(estimator.estimate(pkt_bad_fx, det).has_value());

    // Insufficient valid depth points (< min_object_points)
    auto pkt_sparse = make_packet(100, 100, 200.0f, 200.0f, 50.0f, 50.0f);
    for (int x = 10; x < 15; ++x) {
        pkt_sparse.depth_mm.set_mm(20, x, 500U);
    }
    EXPECT_FALSE(estimator.estimate(pkt_sparse, det).has_value());

    // NaN bbox
    auto pkt_ok = make_packet(100, 100, 200.0f, 200.0f, 50.0f, 50.0f);
    for (int y = 10; y <= 60; ++y) {
        for (int x = 10; x <= 60; ++x) {
            pkt_ok.depth_mm.set_mm(y, x, 500U);
        }
    }
    b2::Detection bad_det = det;
    bad_det.bbox.x1 = std::numeric_limits<float>::quiet_NaN();
    EXPECT_FALSE(estimator.estimate(pkt_ok, bad_det).has_value());

    // Out-of-bounds bboxes (right/bottom and negative/left-top)
    auto pkt_oob = make_packet(320, 240, 300.0f, 300.0f, 160.0f, 120.0f);
    for (int y = 0; y < 240; ++y) {
        for (int x = 0; x < 320; ++x) {
            pkt_oob.depth_mm.set_mm(y, x, 600U);
        }
    }
    b2::Detection oob_right = det;
    oob_right.bbox = b2::BBox{700.0f, 100.0f, 750.0f, 200.0f};
    EXPECT_FALSE(estimator.estimate(pkt_oob, oob_right).has_value());

    b2::Detection oob_neg = det;
    oob_neg.bbox = b2::BBox{-50.0f, -50.0f, -10.0f, -10.0f};
    EXPECT_FALSE(estimator.estimate(pkt_oob, oob_neg).has_value());
}

int main() {
    return b2test::run_all();
}

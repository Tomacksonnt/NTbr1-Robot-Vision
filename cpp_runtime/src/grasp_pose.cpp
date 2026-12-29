#include "b2/postprocess/grasp_pose.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

namespace b2 {

namespace {

struct Vec3 {
    double x{0.0};
    double y{0.0};
    double z{0.0};

    [[nodiscard]] Vec3 operator+(const Vec3& o) const noexcept {
        return {x + o.x, y + o.y, z + o.z};
    }
    [[nodiscard]] Vec3 operator-(const Vec3& o) const noexcept {
        return {x - o.x, y - o.y, z - o.z};
    }
    [[nodiscard]] Vec3 operator*(double s) const noexcept {
        return {x * s, y * s, z * s};
    }
};

[[nodiscard]] double dot(const Vec3& a, const Vec3& b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

[[nodiscard]] Vec3 cross(const Vec3& a, const Vec3& b) noexcept {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}

[[nodiscard]] double norm(const Vec3& v) noexcept {
    return std::sqrt(dot(v, v));
}

[[nodiscard]] Vec3 normalize_or(const Vec3& v, const Vec3& fallback) noexcept {
    const double n = norm(v);
    if (n > 1e-12) {
        const double inv = 1.0 / n;
        return {v.x * inv, v.y * inv, v.z * inv};
    }
    return fallback;
}

void complete_orthonormal_basis(const Vec3& v1_raw, Vec3& v1, Vec3& v2, Vec3& v3) noexcept {
    v1 = normalize_or(v1_raw, Vec3{1.0, 0.0, 0.0});
    const Vec3 ref = (std::abs(v1.z) < 0.9) ? Vec3{0.0, 0.0, 1.0} : Vec3{1.0, 0.0, 0.0};
    const double proj = dot(ref, v1);
    v3 = normalize_or(ref - v1 * proj, Vec3{0.0, 0.0, 1.0});
    if (v3.z < 0.0) {
        v3 = v3 * -1.0;
    }
    v2 = normalize_or(cross(v3, v1), Vec3{0.0, 1.0, 0.0});
    v1 = normalize_or(cross(v2, v3), Vec3{1.0, 0.0, 0.0});
}

[[nodiscard]] std::array<float, 4> rot_to_quat_xyzw(const std::array<double, 9>& r) noexcept {
    const double r00 = r[0], r01 = r[1], r02 = r[2];
    const double r10 = r[3], r11 = r[4], r12 = r[5];
    const double r20 = r[6], r21 = r[7], r22 = r[8];

    const double trace = r00 + r11 + r22;
    double qx = 0.0, qy = 0.0, qz = 0.0, qw = 1.0;

    if (trace > 0.0) {
        const double s = 2.0 * std::sqrt(std::max(1.0 + trace, 1e-12));
        qw = 0.25 * s;
        qx = (r21 - r12) / s;
        qy = (r02 - r20) / s;
        qz = (r10 - r01) / s;
    } else if (r00 >= r11 && r00 >= r22) {
        const double s = 2.0 * std::sqrt(std::max(1.0 + r00 - r11 - r22, 1e-12));
        qw = (r21 - r12) / s;
        qx = 0.25 * s;
        qy = (r01 + r10) / s;
        qz = (r02 + r20) / s;
    } else if (r11 >= r22) {
        const double s = 2.0 * std::sqrt(std::max(1.0 + r11 - r00 - r22, 1e-12));
        qw = (r02 - r20) / s;
        qx = (r01 + r10) / s;
        qy = 0.25 * s;
        qz = (r12 + r21) / s;
    } else {
        const double s = 2.0 * std::sqrt(std::max(1.0 + r22 - r00 - r11, 1e-12));
        qw = (r10 - r01) / s;
        qx = (r02 + r20) / s;
        qy = (r12 + r21) / s;
        qz = 0.25 * s;
    }

    const double qn = std::sqrt(qx * qx + qy * qy + qz * qz + qw * qw);
    if (qn <= 1e-12) {
        return {0.0f, 0.0f, 0.0f, 1.0f};
    }
    const double inv = 1.0 / qn;
    return {
        static_cast<float>(qx * inv),
        static_cast<float>(qy * inv),
        static_cast<float>(qz * inv),
        static_cast<float>(qw * inv)
    };
}

void jacobi_eigen_3x3(
    std::array<double, 9> a,
    std::array<double, 3>& evals,
    std::array<double, 9>& evecs
) noexcept {
    evecs = {
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0
    };

    for (int iter = 0; iter < 50; ++iter) {
        int p = 0;
        int q = 1;
        double max_off = std::abs(a[1]);
        if (std::abs(a[2]) > max_off) {
            max_off = std::abs(a[2]);
            p = 0;
            q = 2;
        }
        if (std::abs(a[5]) > max_off) {
            max_off = std::abs(a[5]);
            p = 1;
            q = 2;
        }
        if (max_off < 1e-15) {
            break;
        }

        const double app = a[p * 3 + p];
        const double aqq = a[q * 3 + q];
        const double apq = a[p * 3 + q];
        const double tau = (aqq - app) / (2.0 * apq);
        const double t = (tau >= 0.0)
            ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
            : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
        const double c = 1.0 / std::sqrt(1.0 + t * t);
        const double s = t * c;

        a[p * 3 + p] = app - t * apq;
        a[q * 3 + q] = aqq + t * apq;
        a[p * 3 + q] = 0.0;
        a[q * 3 + p] = 0.0;

        for (int r = 0; r < 3; ++r) {
            if (r == p || r == q) {
                continue;
            }
            const double arp = a[r * 3 + p];
            const double arq = a[r * 3 + q];
            a[r * 3 + p] = c * arp - s * arq;
            a[p * 3 + r] = a[r * 3 + p];
            a[r * 3 + q] = s * arp + c * arq;
            a[q * 3 + r] = a[r * 3 + q];
        }

        for (int r = 0; r < 3; ++r) {
            const double vrp = evecs[r * 3 + p];
            const double vrq = evecs[r * 3 + q];
            evecs[r * 3 + p] = c * vrp - s * vrq;
            evecs[r * 3 + q] = s * vrp + c * vrq;
        }
    }

    evals = {a[0], a[4], a[8]};
}

[[nodiscard]] bool validate_intrinsics(const CameraIntrinsics& intr) noexcept {
    return std::isfinite(intr.fx) && intr.fx > 0.0f &&
           std::isfinite(intr.fy) && intr.fy > 0.0f &&
           std::isfinite(intr.cx) && std::isfinite(intr.cy) &&
           intr.width > 0 && intr.height > 0;
}

}  // namespace

std::array<float, 16> default_cam_to_base_matrix() noexcept {
    constexpr double kPi = 3.14159265358979323846;
    const double theta = 35.0 * (kPi / 180.0);
    const double c = std::cos(theta);
    const double s = std::sin(theta);

    // R = R_tilt(Y, +35deg) * R0
    // R0 = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
    // R  = [[0, -s, c], [-1, 0, 0], [0, -c, -s]]
    return {
        0.0f, static_cast<float>(-s), static_cast<float>(c), 0.15f,
        -1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, static_cast<float>(-c), static_cast<float>(-s), 0.72f,
        0.0f, 0.0f, 0.0f, 1.0f
    };
}

GraspPoseEstimator::GraspPoseEstimator(GraspPoseConfig config) noexcept
    : config_(config) {}

std::optional<GraspPoseResult> GraspPoseEstimator::estimate(
    const FramePacket& packet,
    const Detection& detection,
    const std::optional<std::array<float, 16>>& t_cam_to_base
) const {
    if (!packet.has_depth() || !packet.intrinsics.has_value()) {
        return std::nullopt;
    }

    const CameraIntrinsics& intr = *packet.intrinsics;
    if (!validate_intrinsics(intr)) {
        return std::nullopt;
    }

    if (packet.depth_mm.width() != intr.width || packet.depth_mm.height() != intr.height) {
        return std::nullopt;
    }

    const std::array<float, 16> t_cb = t_cam_to_base.value_or(default_cam_to_base_matrix());
    for (float v : t_cb) {
        if (!std::isfinite(v)) {
            return std::nullopt;
        }
    }

    const BBox& bbox = detection.bbox;
    if (!std::isfinite(bbox.x1) || !std::isfinite(bbox.y1) ||
        !std::isfinite(bbox.x2) || !std::isfinite(bbox.y2) ||
        bbox.x2 <= bbox.x1 || bbox.y2 <= bbox.y1) {
        return std::nullopt;
    }

    const int w = intr.width;
    const int h = intr.height;
    if (bbox.x2 <= 0.0f || bbox.y2 <= 0.0f ||
        bbox.x1 >= static_cast<float>(w) || bbox.y1 >= static_cast<float>(h)) {
        return std::nullopt;
    }

    const int u0 = std::max(0, static_cast<int>(std::floor(bbox.x1)));
    const int v0 = std::max(0, static_cast<int>(std::floor(bbox.y1)));
    const int u1 = std::min(w - 1, static_cast<int>(std::ceil(bbox.x2)));
    const int v1 = std::min(h - 1, static_cast<int>(std::ceil(bbox.y2)));
    if (u1 < u0 || v1 < v0) {
        return std::nullopt;
    }

    const std::size_t roi_w = static_cast<std::size_t>(u1 - u0 + 1);
    const std::size_t roi_h = static_cast<std::size_t>(v1 - v0 + 1);
    const std::size_t roi_area = roi_w * roi_h;
    const int stride = (roi_area > 4096U)
        ? std::max(1, static_cast<int>(std::ceil(std::sqrt(static_cast<double>(roi_area) / 4096.0))))
        : 1;

    std::vector<Vec3> pts;
    std::vector<std::uint16_t> valid_depths;
    const std::size_t max_samples = ((roi_w + static_cast<std::size_t>(stride) - 1U) / static_cast<std::size_t>(stride)) *
                                    ((roi_h + static_cast<std::size_t>(stride) - 1U) / static_cast<std::size_t>(stride));
    pts.reserve(max_samples);
    valid_depths.reserve(max_samples);

    const double inv_fx = 1.0 / static_cast<double>(intr.fx);
    const double inv_fy = 1.0 / static_cast<double>(intr.fy);
    const double cx0 = static_cast<double>(intr.cx);
    const double cy0 = static_cast<double>(intr.cy);

    for (int v = v0; v <= v1; v += stride) {
        for (int u = u0; u <= u1; u += stride) {
            const std::uint16_t d = packet.depth_mm.at_mm(v, u);
            if (d < config_.min_valid_depth_mm || d > config_.max_valid_depth_mm) {
                continue;
            }
            const double z = static_cast<double>(d) * 0.001;
            const double x = (static_cast<double>(u) - cx0) * z * inv_fx;
            const double y = (static_cast<double>(v) - cy0) * z * inv_fy;
            if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
                continue;
            }
            pts.push_back(Vec3{x, y, z});
            valid_depths.push_back(d);
        }
    }

    const int min_pts = std::max(1, config_.min_object_points);
    const int num_roi_points = static_cast<int>(pts.size());
    if (num_roi_points < min_pts) {
        return std::nullopt;
    }

    // Median depth (mm)
    float median_depth_mm = 0.0f;
    {
        const std::size_t n_d = valid_depths.size();
        const std::size_t mid = n_d / 2U;
        std::nth_element(
            valid_depths.begin(),
            valid_depths.begin() + static_cast<std::ptrdiff_t>(mid),
            valid_depths.end()
        );
        if ((n_d % 2U) == 1U) {
            median_depth_mm = static_cast<float>(valid_depths[mid]);
        } else {
            const auto max_low = *std::max_element(
                valid_depths.begin(),
                valid_depths.begin() + static_cast<std::ptrdiff_t>(mid)
            );
            median_depth_mm = 0.5f * (static_cast<float>(max_low) + static_cast<float>(valid_depths[mid]));
        }
    }

    // Statistical Outlier Removal (SOR)
    const int sor_k = std::min(config_.sor_k, static_cast<int>(pts.size()) - 1);
    if (sor_k >= 1) {
        const std::size_t n = pts.size();
        std::vector<double> mean_knn(n, 0.0);
        std::vector<double> sq_dists;
        sq_dists.reserve(n - 1U);

        for (std::size_t i = 0; i < n; ++i) {
            sq_dists.clear();
            const Vec3& pi = pts[i];
            for (std::size_t j = 0; j < n; ++j) {
                if (i == j) {
                    continue;
                }
                const Vec3 diff = pts[j] - pi;
                sq_dists.push_back(dot(diff, diff));
            }
            const std::size_t k_sz = static_cast<std::size_t>(sor_k);
            std::nth_element(
                sq_dists.begin(),
                sq_dists.begin() + static_cast<std::ptrdiff_t>(k_sz - 1U),
                sq_dists.end()
            );
            double sum_d = 0.0;
            for (std::size_t m = 0; m < k_sz; ++m) {
                sum_d += std::sqrt(sq_dists[m]);
            }
            mean_knn[i] = sum_d / static_cast<double>(k_sz);
        }

        const double mu = std::accumulate(mean_knn.begin(), mean_knn.end(), 0.0) / static_cast<double>(n);
        double var = 0.0;
        for (double val : mean_knn) {
            const double delta = val - mu;
            var += delta * delta;
        }
        const double sigma = std::sqrt(var / static_cast<double>(n));
        const double thresh = mu + static_cast<double>(config_.sor_std_ratio) * sigma;

        std::vector<Vec3> sor_pts;
        sor_pts.reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            if (mean_knn[i] <= thresh) {
                sor_pts.push_back(pts[i]);
            }
        }
        pts = std::move(sor_pts);
    }

    if (static_cast<int>(pts.size()) < min_pts) {
        return std::nullopt;
    }

    // Seeded RANSAC table-plane removal
    if (pts.size() >= 3U && config_.ransac_iters > 0) {
        std::mt19937 rng(config_.seed);
        std::uniform_int_distribution<std::size_t> dist(0U, pts.size() - 1U);

        bool found_plane = false;
        Vec3 best_n{};
        double best_d = 0.0;
        std::size_t best_count = 0U;
        const double dist_thresh = static_cast<double>(config_.ransac_dist_m);

        for (int iter = 0; iter < config_.ransac_iters; ++iter) {
            const std::size_t i0 = dist(rng);
            std::size_t i1 = dist(rng);
            std::size_t i2 = dist(rng);
            int guard = 0;
            while ((i1 == i0) && guard++ < 10) {
                i1 = dist(rng);
            }
            guard = 0;
            while ((i2 == i0 || i2 == i1) && guard++ < 10) {
                i2 = dist(rng);
            }
            if (i0 == i1 || i0 == i2 || i1 == i2) {
                continue;
            }

            const Vec3& p0 = pts[i0];
            const Vec3& p1 = pts[i1];
            const Vec3& p2 = pts[i2];
            Vec3 normal = cross(p1 - p0, p2 - p0);
            const double n_len = norm(normal);
            if (n_len < 1e-9) {
                continue;
            }
            normal = normal * (1.0 / n_len);
            const double d = -dot(normal, p0);

            std::size_t count = 0U;
            for (const Vec3& p : pts) {
                if (std::abs(dot(normal, p) + d) <= dist_thresh) {
                    ++count;
                }
            }
            if (count > best_count) {
                best_count = count;
                best_n = normal;
                best_d = d;
                found_plane = true;
            }
        }

        if (found_plane && best_count >= 3U) {
            std::vector<Vec3> fg_pts;
            fg_pts.reserve(pts.size());
            for (const Vec3& p : pts) {
                if (std::abs(dot(best_n, p) + best_d) > dist_thresh) {
                    fg_pts.push_back(p);
                }
            }
            if (static_cast<int>(fg_pts.size()) >= min_pts) {
                pts = std::move(fg_pts);
            }
        }
    }

    const int num_filtered_points = static_cast<int>(pts.size());
    if (num_filtered_points < min_pts) {
        return std::nullopt;
    }

    // Centroid
    Vec3 centroid{};
    for (const Vec3& p : pts) {
        centroid = centroid + p;
    }
    const double inv_n = 1.0 / static_cast<double>(num_filtered_points);
    centroid = centroid * inv_n;
    if (!std::isfinite(centroid.x) || !std::isfinite(centroid.y) || !std::isfinite(centroid.z)) {
        return std::nullopt;
    }

    // 3x3 Covariance matrix
    std::array<double, 9> cov{};
    for (const Vec3& p : pts) {
        const double dx = p.x - centroid.x;
        const double dy = p.y - centroid.y;
        const double dz = p.z - centroid.z;
        cov[0] += dx * dx;
        cov[1] += dx * dy;
        cov[2] += dx * dz;
        cov[4] += dy * dy;
        cov[5] += dy * dz;
        cov[8] += dz * dz;
    }
    cov[3] = cov[1];
    cov[6] = cov[2];
    cov[7] = cov[5];
    for (double& v : cov) {
        v *= inv_n;
    }

    std::array<double, 3> evals{};
    std::array<double, 9> evecs{};
    jacobi_eigen_3x3(cov, evals, evecs);

    std::array<int, 3> order{0, 1, 2};
    std::sort(order.begin(), order.end(), [&](int i, int j) { return evals[i] < evals[j]; });

    const double eval_mid = evals[order[1]];
    const double eval_max = evals[order[2]];

    Vec3 ax1{evecs[order[2]], evecs[3 + order[2]], evecs[6 + order[2]]};
    Vec3 ax3{evecs[order[0]], evecs[3 + order[0]], evecs[6 + order[0]]};
    Vec3 ax2{};

    if (eval_max <= 1e-9 || eval_mid <= 1e-9 || norm(cross(ax3, ax1)) < 1e-8) {
        const Vec3 ax1_seed = (eval_max > 1e-9) ? ax1 : Vec3{1.0, 0.0, 0.0};
        complete_orthonormal_basis(ax1_seed, ax1, ax2, ax3);
    } else {
        if (dot(ax3, centroid) < 0.0) {
            ax3 = ax3 * -1.0;
        }
        ax3 = normalize_or(ax3, Vec3{0.0, 0.0, 1.0});
        const Vec3 raw_ax2 = cross(ax3, ax1);
        if (norm(raw_ax2) < 1e-8) {
            complete_orthonormal_basis(ax1, ax1, ax2, ax3);
        } else {
            ax2 = normalize_or(raw_ax2, Vec3{0.0, 1.0, 0.0});
            ax1 = normalize_or(cross(ax2, ax3), Vec3{1.0, 0.0, 0.0});
        }
    }

    std::array<double, 9> r_cam{
        ax1.x, ax2.x, ax3.x,
        ax1.y, ax2.y, ax3.y,
        ax1.z, ax2.z, ax3.z
    };
    const double det_cam =
        r_cam[0] * (r_cam[4] * r_cam[8] - r_cam[5] * r_cam[7]) -
        r_cam[1] * (r_cam[3] * r_cam[8] - r_cam[5] * r_cam[6]) +
        r_cam[2] * (r_cam[3] * r_cam[7] - r_cam[4] * r_cam[6]);
    if (det_cam < 0.0) {
        ax2 = ax2 * -1.0;
        r_cam[1] = ax2.x;
        r_cam[4] = ax2.y;
        r_cam[7] = ax2.z;
    }

    double min_proj = std::numeric_limits<double>::infinity();
    double max_proj = -std::numeric_limits<double>::infinity();
    for (const Vec3& p : pts) {
        const double proj = dot(p - centroid, ax2);
        min_proj = std::min(min_proj, proj);
        max_proj = std::max(max_proj, proj);
    }
    const float grasp_width_m = (max_proj > min_proj) ? static_cast<float>(max_proj - min_proj) : 0.0f;

    // Transform to robot base frame
    const double cb00 = t_cb[0], cb01 = t_cb[1], cb02 = t_cb[2], tx = t_cb[3];
    const double cb10 = t_cb[4], cb11 = t_cb[5], cb12 = t_cb[6], ty = t_cb[7];
    const double cb20 = t_cb[8], cb21 = t_cb[9], cb22 = t_cb[10], tz = t_cb[11];

    const Vec3 centroid_base{
        cb00 * centroid.x + cb01 * centroid.y + cb02 * centroid.z + tx,
        cb10 * centroid.x + cb11 * centroid.y + cb12 * centroid.z + ty,
        cb20 * centroid.x + cb21 * centroid.y + cb22 * centroid.z + tz
    };

    std::array<double, 9> r_base{};
    for (int row = 0; row < 3; ++row) {
        const double a0 = static_cast<double>(t_cb[row * 4 + 0]);
        const double a1 = static_cast<double>(t_cb[row * 4 + 1]);
        const double a2 = static_cast<double>(t_cb[row * 4 + 2]);
        for (int col = 0; col < 3; ++col) {
            r_base[row * 3 + col] =
                a0 * r_cam[0 * 3 + col] +
                a1 * r_cam[1 * 3 + col] +
                a2 * r_cam[2 * 3 + col];
        }
    }

    GraspPoseResult res;
    res.label = detection.label;
    res.class_id = detection.class_id;
    res.confidence = detection.confidence;
    res.bbox = detection.bbox;
    res.num_roi_points = num_roi_points;
    res.num_filtered_points = num_filtered_points;
    res.median_depth_mm = median_depth_mm;
    res.centroid_cam_m = {
        static_cast<float>(centroid.x),
        static_cast<float>(centroid.y),
        static_cast<float>(centroid.z)
    };
    res.principal_axis_cam = {
        static_cast<float>(ax1.x),
        static_cast<float>(ax1.y),
        static_cast<float>(ax1.z)
    };
    res.approach_axis_cam = {
        static_cast<float>(ax3.x),
        static_cast<float>(ax3.y),
        static_cast<float>(ax3.z)
    };
    for (std::size_t i = 0; i < 9U; ++i) {
        res.rotation_matrix_cam[i] = static_cast<float>(r_cam[i]);
        res.rotation_matrix_base[i] = static_cast<float>(r_base[i]);
    }
    res.quaternion_cam_xyzw = rot_to_quat_xyzw(r_cam);
    res.yaw_cam_rad = static_cast<float>(std::atan2(ax1.y, ax1.x));
    res.grasp_width_m = grasp_width_m;
    res.centroid_base_m = {
        static_cast<float>(centroid_base.x),
        static_cast<float>(centroid_base.y),
        static_cast<float>(centroid_base.z)
    };
    res.quaternion_base_xyzw = rot_to_quat_xyzw(r_base);
    res.yaw_base_rad = static_cast<float>(std::atan2(r_base[3], r_base[0]));

    return res;
}

}  // namespace b2

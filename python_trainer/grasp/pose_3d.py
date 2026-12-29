"""3D RGB-D grasping pose estimation from 2D detections, depth_mm, and intrinsics."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np
from scipy.spatial import cKDTree

__all__ = [
    "CameraIntrinsics",
    "GraspPoseResult",
    "default_cam_to_base_matrix",
    "generate_synthetic_depth_and_intrinsics",
    "GraspPoseEstimator",
    "draw_grasp_overlay",
]


@dataclass
class CameraIntrinsics:
    """Pinhole camera intrinsics matching FramePacket.intrinsics (fx, fy, cx_0, cy_0)."""

    fx: float
    fy: float
    cx_0: float
    cy_0: float
    width: int
    height: int

    def __post_init__(self) -> None:
        self.fx = float(self.fx)
        self.fy = float(self.fy)
        self.cx_0 = float(self.cx_0)
        self.cy_0 = float(self.cy_0)
        self.width = int(self.width)
        self.height = int(self.height)

        if not (math.isfinite(self.fx) and self.fx > 0.0):
            raise ValueError(f"CameraIntrinsics fx must be finite and > 0, got {self.fx}")
        if not (math.isfinite(self.fy) and self.fy > 0.0):
            raise ValueError(f"CameraIntrinsics fy must be finite and > 0, got {self.fy}")
        if not math.isfinite(self.cx_0) or not math.isfinite(self.cy_0):
            raise ValueError("CameraIntrinsics principal point must be finite")
        if self.width <= 0 or self.height <= 0:
            raise ValueError(
                f"CameraIntrinsics width/height must be > 0, got ({self.width}, {self.height})"
            )

    @property
    def cx(self) -> float:
        return self.cx_0

    @property
    def cy(self) -> float:
        return self.cy_0

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CameraIntrinsics":
        cx_val = data["cx_0"] if "cx_0" in data else data["cx"]
        cy_val = data["cy_0"] if "cy_0" in data else data["cy"]
        return cls(
            fx=float(data["fx"]),
            fy=float(data["fy"]),
            cx_0=float(cx_val),
            cy_0=float(cy_val),
            width=int(data["width"]),
            height=int(data["height"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "fx": self.fx,
            "fy": self.fy,
            "cx_0": self.cx_0,
            "cy_0": self.cy_0,
            "width": self.width,
            "height": self.height,
        }


@dataclass
class GraspPoseResult:
    """Estimated 3D 4-DoF/6-DoF grasp pose in both camera and robot-base frames."""

    label: str
    class_id: int
    confidence: float
    bbox: list[float]
    depth_mode: str
    num_roi_points: int
    num_filtered_points: int
    median_depth_mm: float
    centroid_cam_m: list[float]
    principal_axis_cam: list[float]
    approach_axis_cam: list[float]
    rotation_matrix_cam: list[list[float]]
    quaternion_cam_xyzw: list[float]
    yaw_cam_rad: float
    grasp_width_m: float
    centroid_base_m: list[float]
    rotation_matrix_base: list[list[float]]
    quaternion_base_xyzw: list[float]
    yaw_base_rad: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def default_cam_to_base_matrix() -> np.ndarray:
    """Return a default 4x4 SE(3) T_cam_to_base matrix (tilted ~35 deg tabletop mount)."""
    theta = math.radians(35.0)
    c = math.cos(theta)
    s = math.sin(theta)
    # Base: +X forward, +Y left, +Z up. Camera: +X right, +Y down, +Z forward.
    r0 = np.array(
        [
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )
    r_tilt = np.array(
        [
            [c, 0.0, s],
            [0.0, 1.0, 0.0],
            [-s, 0.0, c],
        ],
        dtype=np.float64,
    )
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = r_tilt @ r0
    mat[:3, 3] = np.array([0.15, 0.0, 0.72], dtype=np.float64)
    return mat


def _rot_to_quat_xyzw(rot: np.ndarray) -> list[float]:
    """Convert a 3x3 SO(3) rotation matrix to unit quaternion [qx, qy, qz, qw]."""
    r = np.asarray(rot, dtype=np.float64)
    trace = float(r[0, 0] + r[1, 1] + r[2, 2])
    if trace > 0.0:
        s = 2.0 * math.sqrt(max(1.0 + trace, 1e-12))
        qw = 0.25 * s
        qx = (r[2, 1] - r[1, 2]) / s
        qy = (r[0, 2] - r[2, 0]) / s
        qz = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] >= r[1, 1] and r[0, 0] >= r[2, 2]:
        s = 2.0 * math.sqrt(max(1.0 + r[0, 0] - r[1, 1] - r[2, 2], 1e-12))
        qw = (r[2, 1] - r[1, 2]) / s
        qx = 0.25 * s
        qy = (r[0, 1] + r[1, 0]) / s
        qz = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] >= r[2, 2]:
        s = 2.0 * math.sqrt(max(1.0 + r[1, 1] - r[0, 0] - r[2, 2], 1e-12))
        qw = (r[0, 2] - r[2, 0]) / s
        qx = (r[0, 1] + r[1, 0]) / s
        qy = 0.25 * s
        qz = (r[1, 2] + r[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(max(1.0 + r[2, 2] - r[0, 0] - r[1, 1], 1e-12))
        qw = (r[1, 0] - r[0, 1]) / s
        qx = (r[0, 2] + r[2, 0]) / s
        qy = (r[1, 2] + r[2, 1]) / s
        qz = 0.25 * s

    q = np.array([qx, qy, qz, qw], dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if norm <= 1e-12:
        return [0.0, 0.0, 0.0, 1.0]
    q /= norm
    return [float(q[0]), float(q[1]), float(q[2]), float(q[3])]


def _complete_orthonormal_basis(v1_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic right-handed SO(3) basis (v1, v2, v3) from primary direction."""
    n1 = float(np.linalg.norm(v1_raw))
    v1 = v1_raw / n1 if n1 > 1e-9 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    ref = (
        np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if abs(float(v1[2])) < 0.9
        else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    )
    v3 = ref - float(np.dot(ref, v1)) * v1
    v3 /= max(float(np.linalg.norm(v3)), 1e-12)
    if float(v3[2]) < 0.0:
        v3 = -v3
    v2 = np.cross(v3, v1)
    v2 /= max(float(np.linalg.norm(v2)), 1e-12)
    v1 = np.cross(v2, v3)
    v1 /= max(float(np.linalg.norm(v1)), 1e-12)
    return v1, v2, v3


def generate_synthetic_depth_and_intrinsics(
    image_bgr: np.ndarray,
    detections: Sequence[dict[str, Any]] | None = None,
    intrinsics: CameraIntrinsics | None = None,
) -> tuple[np.ndarray, CameraIntrinsics]:
    """Synthesize deterministic uint16 depth_mm (table plane + object domes) and intrinsics."""
    img = np.asarray(image_bgr)
    if img.ndim < 2 or img.shape[0] <= 0 or img.shape[1] <= 0:
        raise ValueError(f"Expected non-empty image, got shape {img.shape}")

    h, w = int(img.shape[0]), int(img.shape[1])
    if intrinsics is None:
        focal = 0.9 * float(max(w, h))
        intr = CameraIntrinsics(
            fx=focal,
            fy=focal,
            cx_0=0.5 * float(w),
            cy_0=0.5 * float(h),
            width=w,
            height=h,
        )
    else:
        intr = intrinsics

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    norm_x = (xx - 0.5 * float(w)) / float(max(w, 1))
    norm_y = (yy - 0.5 * float(h)) / float(max(h, 1))
    depth = 980.0 - 110.0 * norm_y + 20.0 * norm_x

    placed = False
    if detections:
        for det in detections:
            bbox = det.get("bbox")
            if not bbox or len(bbox) != 4:
                continue
            x1, y1, x2, y2 = (float(v) for v in bbox)
            x1 = max(0.0, min(float(w - 1), x1))
            y1 = max(0.0, min(float(h - 1), y1))
            x2 = max(0.0, min(float(w - 1), x2))
            y2 = max(0.0, min(float(h - 1), y2))
            bw = x2 - x1
            bh = y2 - y1
            if bw < 2.0 or bh < 2.0:
                continue
            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            rx = max(0.45 * bw, 2.0)
            ry = max(0.45 * bh, 2.0)
            r2 = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
            mask = r2 <= 1.0
            if np.any(mask):
                dome = 620.0 + 48.0 * r2 + 12.0 * ((xx - cx) / rx)
                depth[mask] = np.minimum(depth[mask], dome[mask])
                placed = True

    if not placed:
        cx = 0.5 * float(w)
        cy = 0.5 * float(h)
        rx = max(0.18 * float(w), 4.0)
        ry = max(0.18 * float(h), 4.0)
        r2 = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
        mask = r2 <= 1.0
        dome = 620.0 + 48.0 * r2 + 12.0 * ((xx - cx) / rx)
        depth[mask] = np.minimum(depth[mask], dome[mask])

    depth_u16 = np.clip(np.rint(depth), 50.0, 10000.0).astype(np.uint16)
    return depth_u16, intr


class GraspPoseEstimator:
    """Estimates 3D grasp poses by ROI back-projection, SOR, RANSAC, PCA, and T_cam_to_base."""

    def __init__(
        self,
        min_valid_depth_mm: int = 50,
        max_valid_depth_mm: int = 10000,
        sor_k: int = 16,
        sor_std_ratio: float = 1.5,
        ransac_iters: int = 60,
        ransac_dist_m: float = 0.012,
        min_object_points: int = 15,
        seed: int = 2026,
    ) -> None:
        self.min_valid_depth_mm = int(min_valid_depth_mm)
        self.max_valid_depth_mm = int(max_valid_depth_mm)
        self.sor_k = int(sor_k)
        self.sor_std_ratio = float(sor_std_ratio)
        self.ransac_iters = int(ransac_iters)
        self.ransac_dist_m = float(ransac_dist_m)
        self.min_object_points = int(min_object_points)
        self.seed = int(seed)

    @staticmethod
    def _validate_intrinsics(intrinsics: CameraIntrinsics | None) -> bool:
        if intrinsics is None:
            return False
        try:
            fx = float(intrinsics.fx)
            fy = float(intrinsics.fy)
            cx_0 = float(intrinsics.cx_0)
            cy_0 = float(intrinsics.cy_0)
            width = int(intrinsics.width)
            height = int(intrinsics.height)
        except (AttributeError, TypeError, ValueError):
            return False
        return (
            math.isfinite(fx)
            and fx > 0.0
            and math.isfinite(fy)
            and fy > 0.0
            and math.isfinite(cx_0)
            and math.isfinite(cy_0)
            and width > 0
            and height > 0
        )

    @staticmethod
    def _resolve_transform(T_cam_to_base: np.ndarray | None) -> np.ndarray | None:
        if T_cam_to_base is None:
            return default_cam_to_base_matrix()
        mat = np.asarray(T_cam_to_base, dtype=np.float64)
        if mat.shape != (4, 4) or not np.all(np.isfinite(mat)):
            return None
        return mat

    def _apply_sor(self, pts: np.ndarray) -> np.ndarray:
        n = pts.shape[0]
        k = min(self.sor_k, n - 1)
        if k < 1:
            return pts
        tree = cKDTree(pts)
        dists, _ = tree.query(pts, k=k + 1)
        mean_knn = np.mean(dists[:, 1:], axis=1)
        mu = float(np.mean(mean_knn))
        sigma = float(np.std(mean_knn))
        thresh = mu + self.sor_std_ratio * sigma
        return pts[mean_knn <= thresh]

    def _remove_table_plane_ransac(self, pts: np.ndarray) -> np.ndarray:
        n = pts.shape[0]
        if n < 3 or self.ransac_iters <= 0:
            return pts

        rng = np.random.default_rng(self.seed)
        best_inliers: np.ndarray | None = None
        best_count = 0

        for _ in range(self.ransac_iters):
            idx = rng.choice(n, size=3, replace=False)
            p0, p1, p2 = pts[idx[0]], pts[idx[1]], pts[idx[2]]
            normal = np.cross(p1 - p0, p2 - p0)
            norm = float(np.linalg.norm(normal))
            if norm < 1e-9:
                continue
            normal /= norm
            d = -float(np.dot(normal, p0))
            distances = np.abs(pts @ normal + d)
            inliers = distances <= self.ransac_dist_m
            count = int(np.count_nonzero(inliers))
            if count > best_count:
                best_count = count
                best_inliers = inliers

        if best_inliers is None or best_count < 3:
            return pts

        fg_mask = ~best_inliers
        if int(np.count_nonzero(fg_mask)) >= self.min_object_points:
            return pts[fg_mask]
        return pts

    def estimate_for_detection(
        self,
        detection: Mapping[str, Any],
        depth_mm: np.ndarray,
        intrinsics: CameraIntrinsics | None,
        T_cam_to_base: np.ndarray | None = None,
        depth_mode: str = "real",
    ) -> GraspPoseResult | None:
        """Estimate a 3D grasp pose for one 2D detection, returning None on invalid inputs."""
        if not self._validate_intrinsics(intrinsics):
            return None
        assert intrinsics is not None

        if depth_mm is None:
            return None
        depth_arr = np.asarray(depth_mm)
        if depth_arr.ndim != 2 or depth_arr.shape != (intrinsics.height, intrinsics.width):
            return None

        T = self._resolve_transform(T_cam_to_base)
        if T is None:
            return None

        bbox_raw = detection.get("bbox")
        if bbox_raw is None or len(bbox_raw) != 4:
            return None
        try:
            bx1, by1, bx2, by2 = (float(v) for v in bbox_raw)
        except (TypeError, ValueError):
            return None
        if not (
            math.isfinite(bx1)
            and math.isfinite(by1)
            and math.isfinite(bx2)
            and math.isfinite(by2)
        ):
            return None
        if bx2 <= bx1 or by2 <= by1:
            return None
        if (
            bx2 <= 0.0
            or by2 <= 0.0
            or bx1 >= float(intrinsics.width)
            or by1 >= float(intrinsics.height)
        ):
            return None

        u0 = max(0, int(math.floor(bx1)))
        v0 = max(0, int(math.floor(by1)))
        u1 = min(intrinsics.width - 1, int(math.ceil(bx2)))
        v1 = min(intrinsics.height - 1, int(math.ceil(by2)))
        if u1 < u0 or v1 < v0:
            return None

        roi_w = u1 - u0 + 1
        roi_h = v1 - v0 + 1
        roi_area = roi_w * roi_h
        stride = max(1, int(math.ceil(math.sqrt(float(roi_area) / 4096.0)))) if roi_area > 4096 else 1

        us = np.arange(u0, u1 + 1, stride, dtype=np.float64)
        vs = np.arange(v0, v1 + 1, stride, dtype=np.float64)
        grid_u, grid_v = np.meshgrid(us, vs)
        roi_depth = depth_arr[v0 : v1 + 1 : stride, u0 : u1 + 1 : stride].astype(
            np.float64, copy=False
        )

        valid_mask = (
            np.isfinite(roi_depth)
            & (roi_depth >= float(self.min_valid_depth_mm))
            & (roi_depth <= float(self.max_valid_depth_mm))
        )
        num_roi_points = int(np.count_nonzero(valid_mask))
        if num_roi_points < self.min_object_points:
            return None

        d_valid = roi_depth[valid_mask]
        u_valid = grid_u[valid_mask]
        v_valid = grid_v[valid_mask]

        z_m = d_valid / 1000.0
        x_m = (u_valid - intrinsics.cx_0) * z_m / intrinsics.fx
        y_m = (v_valid - intrinsics.cy_0) * z_m / intrinsics.fy
        pts = np.stack([x_m, y_m, z_m], axis=1)

        if not np.all(np.isfinite(pts)):
            return None

        median_depth_mm = float(np.median(d_valid))

        pts = self._apply_sor(pts)
        if pts.shape[0] < self.min_object_points:
            return None

        pts = self._remove_table_plane_ransac(pts)
        if pts.shape[0] < self.min_object_points:
            return None

        num_filtered_points = int(pts.shape[0])
        centroid = np.mean(pts, axis=0)
        if not np.all(np.isfinite(centroid)):
            return None

        centered = pts - centroid
        cov = (centered.T @ centered) / float(num_filtered_points)
        eigvals, eigvecs = np.linalg.eigh(cov)

        v1 = eigvecs[:, 2].copy()
        v3 = eigvecs[:, 0].copy()

        # Degenerate/coplanar guard: when covariance is rank-deficient (line/point)
        # or v1 x v3 collapses, construct a deterministic right-handed SO(3) frame.
        if (
            float(eigvals[2]) <= 1e-9
            or float(eigvals[1]) <= 1e-9
            or float(np.linalg.norm(np.cross(v3, v1))) < 1e-8
        ):
            v1_seed = (
                v1
                if float(eigvals[2]) > 1e-9
                else np.array([1.0, 0.0, 0.0], dtype=np.float64)
            )
            v1, v2, v3 = _complete_orthonormal_basis(v1_seed)
        else:
            if float(np.dot(v3, centroid)) < 0.0:
                v3 = -v3
            v3 /= max(float(np.linalg.norm(v3)), 1e-12)
            v2 = np.cross(v3, v1)
            n2 = float(np.linalg.norm(v2))
            if n2 < 1e-8:
                v1, v2, v3 = _complete_orthonormal_basis(v1)
            else:
                v2 /= n2
                v1 = np.cross(v2, v3)
                v1 /= max(float(np.linalg.norm(v1)), 1e-12)

        R_cam = np.column_stack([v1, v2, v3])
        if float(np.linalg.det(R_cam)) < 0.0:
            v2 = -v2
            R_cam = np.column_stack([v1, v2, v3])

        yaw_cam_rad = float(math.atan2(v1[1], v1[0]))
        proj_v2 = centered @ v2
        grasp_width_m = max(0.0, float(np.max(proj_v2) - np.min(proj_v2)))
        quat_cam = _rot_to_quat_xyzw(R_cam)

        R_cb = T[:3, :3]
        t_cb = T[:3, 3]
        centroid_base = R_cb @ centroid + t_cb
        R_base = R_cb @ R_cam
        quat_base = _rot_to_quat_xyzw(R_base)
        yaw_base_rad = float(math.atan2(R_base[1, 0], R_base[0, 0]))

        return GraspPoseResult(
            label=str(detection.get("label", f"class_{detection.get('class_id', 0)}")),
            class_id=int(detection.get("class_id", 0)),
            confidence=float(detection.get("confidence", 0.0)),
            bbox=[bx1, by1, bx2, by2],
            depth_mode=str(depth_mode),
            num_roi_points=num_roi_points,
            num_filtered_points=num_filtered_points,
            median_depth_mm=median_depth_mm,
            centroid_cam_m=[float(centroid[0]), float(centroid[1]), float(centroid[2])],
            principal_axis_cam=[float(v1[0]), float(v1[1]), float(v1[2])],
            approach_axis_cam=[float(v3[0]), float(v3[1]), float(v3[2])],
            rotation_matrix_cam=[
                [float(R_cam[r, c]) for c in range(3)] for r in range(3)
            ],
            quaternion_cam_xyzw=quat_cam,
            yaw_cam_rad=yaw_cam_rad,
            grasp_width_m=grasp_width_m,
            centroid_base_m=[
                float(centroid_base[0]),
                float(centroid_base[1]),
                float(centroid_base[2]),
            ],
            rotation_matrix_base=[
                [float(R_base[r, c]) for c in range(3)] for r in range(3)
            ],
            quaternion_base_xyzw=quat_base,
            yaw_base_rad=yaw_base_rad,
        )


def _project_point(
    pt_cam: Sequence[float],
    intrinsics: CameraIntrinsics,
) -> tuple[int, int] | None:
    x, y, z = float(pt_cam[0]), float(pt_cam[1]), float(pt_cam[2])
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)) or z <= 1e-4:
        return None
    u = int(round(intrinsics.fx * x / z + intrinsics.cx_0))
    v = int(round(intrinsics.fy * y / z + intrinsics.cy_0))
    return u, v


def draw_grasp_overlay(
    image_bgr: np.ndarray,
    detections: Sequence[Mapping[str, Any]],
    poses: Sequence[GraspPoseResult | None],
    intrinsics: CameraIntrinsics,
) -> np.ndarray:
    """Render 2D bounding boxes, labels, projected 3D centroids, and PCA grasp axes."""
    vis = np.asarray(image_bgr).copy()
    h, w = vis.shape[:2]

    pose_by_idx: dict[int, GraspPoseResult] = {}
    if len(poses) == len(detections):
        for idx, pose in enumerate(poses):
            if pose is not None:
                pose_by_idx[idx] = pose
    else:
        for pose in poses:
            if pose is None:
                continue
            for idx, det in enumerate(detections):
                if idx in pose_by_idx:
                    continue
                db = det.get("bbox")
                if (
                    db
                    and len(db) == 4
                    and int(det.get("class_id", -1)) == pose.class_id
                    and all(abs(float(db[k]) - float(pose.bbox[k])) < 1e-3 for k in range(4))
                ):
                    pose_by_idx[idx] = pose
                    break

    for idx, det in enumerate(detections):
        bbox = det.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        x1 = int(np.clip(round(float(bbox[0])), 0, max(w - 1, 0)))
        y1 = int(np.clip(round(float(bbox[1])), 0, max(h - 1, 0)))
        x2 = int(np.clip(round(float(bbox[2])), 0, max(w - 1, 0)))
        y2 = int(np.clip(round(float(bbox[3])), 0, max(h - 1, 0)))

        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 215, 255), 2)
        label = str(det.get("label", f"cls_{det.get('class_id', 0)}"))
        conf = float(det.get("confidence", 0.0))
        pose = pose_by_idx.get(idx)
        if pose is not None:
            text = f"{label} {conf:.2f} | {pose.median_depth_mm:.0f}mm ({pose.depth_mode})"
        else:
            text = f"{label} {conf:.2f}"

        ty = max(16, y1 - 6)
        cv2.putText(
            vis,
            text,
            (x1, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 215, 255),
            1,
            cv2.LINE_AA,
        )

        if pose is not None:
            c_cam = np.array(pose.centroid_cam_m, dtype=np.float64)
            rot = np.array(pose.rotation_matrix_cam, dtype=np.float64)
            origin_px = _project_point(c_cam, intrinsics)
            if origin_px is not None:
                axis_len = 0.08
                colors_bgr = [
                    (0, 0, 255),    # v1 principal axis -> Red
                    (0, 255, 0),    # v2 minor axis -> Green
                    (255, 0, 0),    # v3 approach axis -> Blue
                ]
                for col_idx, color in enumerate(colors_bgr):
                    tip = c_cam + axis_len * rot[:, col_idx]
                    tip_px = _project_point(tip, intrinsics)
                    if tip_px is not None:
                        cv2.arrowedLine(
                            vis,
                            origin_px,
                            tip_px,
                            color,
                            2,
                            tipLength=0.25,
                        )
                cv2.circle(vis, origin_px, 4, (255, 255, 255), -1)

    return vis

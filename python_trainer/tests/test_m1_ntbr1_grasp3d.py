"""Black-box acceptance and regression tests for Milestone 1:
- Epoch 9 NTbr1 80-class COCO detector (`NTbr1Detector`)
- 3D RGB-D grasping pose estimator (`GraspPoseEstimator`) in real & synthetic modes
- Degenerate / boundary guards and 2D+3D overlay rendering (`draw_grasp_overlay`)
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from python_trainer.grasp import (  # noqa: E402
    CameraIntrinsics,
    GraspPoseEstimator,
    GraspPoseResult,
    NTbr1Detector,
    default_cam_to_base_matrix,
    draw_grasp_overlay,
    generate_synthetic_depth_and_intrinsics,
)
from python_trainer.training.ntbr1_coco import COCO80_NAMES  # noqa: E402

NTBR1_CKPT = REPO_ROOT / "runs" / "kaggle_ntbr1" / "checkpoints" / "NTbr1_best.pt"
NTBR1_PRESET = REPO_ROOT / "configs" / "presets" / "ntbr1_coco80.yaml"
B2NET_S_CFG = REPO_ROOT / "configs" / "models" / "b2net_s.yaml"


def _build_structured_test_scene(height: int = 480, width: int = 640) -> np.ndarray:
    """Create a high-contrast BGR scene with familiar tabletop/indoor silhouettes."""
    img = np.full((height, width, 3), 210, dtype=np.uint8)
    # Floor / desk surface
    cv2.rectangle(img, (0, int(height * 0.62)), (width, height), (145, 130, 115), -1)
    cv2.line(img, (0, int(height * 0.62)), (width, int(height * 0.62)), (90, 80, 70), 2)

    # Monitor / TV silhouette on desk
    cv2.rectangle(img, (170, 90), (470, 290), (25, 25, 30), -1)
    cv2.rectangle(img, (184, 104), (456, 272), (70, 125, 195), -1)
    cv2.circle(img, (320, 188), 46, (235, 220, 175), -1)
    cv2.rectangle(img, (300, 290), (340, 325), (35, 35, 40), -1)
    cv2.rectangle(img, (255, 325), (385, 340), (35, 35, 40), -1)

    # Bottle & cup silhouettes on foreground desk
    cv2.rectangle(img, (95, 235), (142, 375), (45, 155, 65), -1)
    cv2.rectangle(img, (108, 205), (129, 235), (55, 175, 75), -1)
    cv2.rectangle(img, (110, 196), (127, 206), (220, 220, 230), -1)
    cv2.rectangle(img, (505, 290), (565, 372), (40, 60, 205), -1)
    cv2.ellipse(img, (535, 290), (30, 8), 0, 0, 360, (190, 190, 200), -1)

    # Person-like silhouette on the left
    cv2.circle(img, (64, 140), 26, (60, 80, 120), -1)
    cv2.rectangle(img, (32, 168), (96, 305), (45, 55, 140), -1)
    return img


def _make_rgbd_box_scene(
    *,
    width: int = 640,
    height: int = 480,
    roi: tuple[int, int, int, int] = (210, 150, 430, 330),
    obj_box: tuple[int, int, int, int] = (250, 190, 390, 290),
    obj_depth_mm: float = 650.0,
    table_base_mm: float = 980.0,
) -> tuple[np.ndarray, CameraIntrinsics, tuple[float, float, float]]:
    """Build synthetic noisy table plane + elevated rectangular object + depth outliers."""
    rng = np.random.default_rng(2026)
    intr = CameraIntrinsics(
        fx=520.0,
        fy=520.0,
        cx_0=width * 0.5,
        cy_0=height * 0.5,
        width=width,
        height=height,
    )

    yy, xx = np.mgrid[0:height, 0:width]
    # Tilted noisy table plane (~930..1030 mm)
    table_mm = (
        table_base_mm
        + 0.08 * (xx - intr.cx_0)
        + 0.12 * (yy - intr.cy_0)
        + rng.normal(0.0, 2.5, size=(height, width))
    )
    depth_mm = np.clip(np.rint(table_mm), 100, 9000).astype(np.uint16)

    ox1, oy1, ox2, oy2 = obj_box
    # Slightly dome-shaped elevated box so PCA has 3 non-degenerate axes
    cx_px = 0.5 * (ox1 + ox2)
    cy_px = 0.5 * (oy1 + oy2)
    dx = (xx[oy1:oy2, ox1:ox2] - cx_px) / max(1.0, 0.5 * (ox2 - ox1))
    dy = (yy[oy1:oy2, ox1:ox2] - cy_px) / max(1.0, 0.5 * (oy2 - oy1))
    obj_patch = obj_depth_mm - 18.0 * (1.0 - 0.5 * (dx**2 + dy**2)) + rng.normal(0.0, 1.0, size=(oy2 - oy1, ox2 - ox1))
    depth_mm[oy1:oy2, ox1:ox2] = np.clip(np.rint(obj_patch), 100, 9000).astype(np.uint16)

    # Inject extreme depth outliers inside ROI outside object core for SOR/RANSAC filtering
    rx1, ry1, rx2, ry2 = roi
    depth_mm[ry1 + 4 : ry1 + 8, rx1 + 4 : rx1 + 8] = 80
    depth_mm[ry2 - 8 : ry2 - 4, rx2 - 8 : rx2 - 4] = 4800

    # Expected 3D centroid of the object patch
    obj_u = xx[oy1:oy2, ox1:ox2].astype(np.float64)
    obj_v = yy[oy1:oy2, ox1:ox2].astype(np.float64)
    obj_z = depth_mm[oy1:oy2, ox1:ox2].astype(np.float64) / 1000.0
    exp_x = float(np.mean((obj_u - intr.cx_0) * obj_z / intr.fx))
    exp_y = float(np.mean((obj_v - intr.cy_0) * obj_z / intr.fy))
    exp_z = float(np.mean(obj_z))
    return depth_mm, intr, (exp_x, exp_y, exp_z)


def test_ntbr1_detector_loads_epoch9_and_predicts_coco80() -> None:
    assert NTBR1_CKPT.is_file(), f"Missing read-only NTbr1 checkpoint: {NTBR1_CKPT}"
    assert NTBR1_PRESET.is_file()
    assert B2NET_S_CFG.is_file()

    detector = NTbr1Detector(
        checkpoint_path=NTBR1_CKPT,
        preset_path=NTBR1_PRESET,
        model_cfg_path=B2NET_S_CFG,
        use_ema=True,
        device="cpu",
    )

    if hasattr(detector, "class_names"):
        assert len(detector.class_names) == 80
    if hasattr(detector, "num_classes"):
        assert detector.num_classes == 80

    scene_bgr = _build_structured_test_scene(480, 640)
    dets = detector.predict(scene_bgr, conf_threshold=0.25)
    assert isinstance(dets, list)
    assert len(dets) >= 1, "Expected >= 1 valid NTbr1 detection on structured scene at conf=0.25"

    prev_conf = 1.0
    for det in dets:
        assert set(["class_id", "label", "confidence", "bbox", "center"]).issubset(det.keys())
        cid = int(det["class_id"])
        assert 0 <= cid < 80
        assert det["label"] == COCO80_NAMES[cid]
        conf = float(det["confidence"])
        assert 0.25 <= conf <= 1.0
        assert conf <= prev_conf + 1e-9
        prev_conf = conf

        x1, y1, x2, y2 = [float(v) for v in det["bbox"]]
        cx, cy = [float(v) for v in det["center"]]
        assert 0.0 <= x1 < x2 <= 639.0 + 1e-3
        assert 0.0 <= y1 < y2 <= 479.0 + 1e-3
        assert x1 - 1e-3 <= cx <= x2 + 1e-3
        assert y1 - 1e-3 <= cy <= y2 + 1e-3

    # Very high threshold returns empty list cleanly
    assert detector.predict(np.zeros((240, 320, 3), dtype=np.uint8), conf_threshold=0.99) == []


def test_grasp_pose_estimator_real_rgbd_and_transform() -> None:
    roi = (210, 150, 430, 330)
    depth_mm, intr, (exp_x, exp_y, exp_z) = _make_rgbd_box_scene(roi=roi)

    det = {
        "class_id": 41,
        "label": "cup",
        "confidence": 0.85,
        "bbox": [float(roi[0]), float(roi[1]), float(roi[2]), float(roi[3])],
        "center": [320.0, 240.0],
    }

    estimator = GraspPoseEstimator()
    T_cam_to_base = default_cam_to_base_matrix()
    assert T_cam_to_base.shape == (4, 4)
    assert np.allclose(T_cam_to_base[3, :], [0.0, 0.0, 0.0, 1.0], atol=1e-6)
    assert np.allclose(T_cam_to_base[:3, :3] @ T_cam_to_base[:3, :3].T, np.eye(3), atol=1e-6)
    assert abs(float(np.linalg.det(T_cam_to_base[:3, :3])) - 1.0) < 1e-6

    pose = estimator.estimate_for_detection(
        det,
        depth_mm,
        intr,
        T_cam_to_base=T_cam_to_base,
        depth_mode="real",
    )
    assert isinstance(pose, GraspPoseResult)
    assert pose.depth_mode == "real"
    assert pose.num_roi_points > pose.num_filtered_points >= 15

    # Centroid near expected elevated object center (not pulled down to 980mm table)
    c_cam = np.asarray(pose.centroid_cam_m, dtype=np.float64)
    assert c_cam.shape == (3,)
    assert np.all(np.isfinite(c_cam))
    assert abs(c_cam[0] - exp_x) < 0.03
    assert abs(c_cam[1] - exp_y) < 0.03
    assert abs(c_cam[2] - exp_z) < 0.025

    # Orthonormal det=+1 SO(3) rotation & unit quaternion
    R_cam = np.asarray(pose.rotation_matrix_cam, dtype=np.float64)
    assert R_cam.shape == (3, 3)
    assert np.all(np.isfinite(R_cam))
    assert np.allclose(R_cam @ R_cam.T, np.eye(3), atol=1e-5)
    assert abs(float(np.linalg.det(R_cam)) - 1.0) < 1e-5

    q_cam = np.asarray(pose.quaternion_cam_xyzw, dtype=np.float64)
    assert q_cam.shape == (4,)
    assert np.all(np.isfinite(q_cam))
    assert abs(float(np.linalg.norm(q_cam)) - 1.0) < 1e-5

    p_axis = np.asarray(pose.principal_axis_cam, dtype=np.float64)
    a_axis = np.asarray(pose.approach_axis_cam, dtype=np.float64)
    assert abs(float(np.linalg.norm(p_axis)) - 1.0) < 1e-5
    assert abs(float(np.linalg.norm(a_axis)) - 1.0) < 1e-5

    assert math.isfinite(pose.yaw_cam_rad)
    assert math.isfinite(pose.grasp_width_m) and 0.0 < pose.grasp_width_m < 0.5

    # Verify T_cam_to_base rigid transformation accuracy
    c_base = np.asarray(pose.centroid_base_m, dtype=np.float64)
    expected_c_base = T_cam_to_base[:3, :3] @ c_cam + T_cam_to_base[:3, 3]
    assert np.allclose(c_base, expected_c_base, atol=1e-5)

    R_base = np.asarray(pose.rotation_matrix_base, dtype=np.float64)
    assert np.allclose(R_base, T_cam_to_base[:3, :3] @ R_cam, atol=1e-5)
    assert abs(float(np.linalg.det(R_base)) - 1.0) < 1e-5

    q_base = np.asarray(pose.quaternion_base_xyzw, dtype=np.float64)
    assert abs(float(np.linalg.norm(q_base)) - 1.0) < 1e-5
    assert math.isfinite(pose.yaw_base_rad)


def test_grasp_pose_estimator_synthetic_depth_fallback_and_overlay() -> None:
    scene_bgr = _build_structured_test_scene(480, 640)
    det = {
        "class_id": 39,
        "label": "bottle",
        "confidence": 0.72,
        "bbox": [95.0, 196.0, 145.0, 375.0],
        "center": [120.0, 285.5],
    }

    syn_depth_a, syn_intr_a = generate_synthetic_depth_and_intrinsics(scene_bgr, [det])
    syn_depth_b, syn_intr_b = generate_synthetic_depth_and_intrinsics(scene_bgr, [det])
    assert syn_depth_a.dtype == np.uint16
    assert syn_depth_a.shape == (480, 640)
    assert np.array_equal(syn_depth_a, syn_depth_b)
    assert syn_intr_a == syn_intr_b
    assert syn_intr_a.fx > 0 and syn_intr_a.fy > 0
    assert syn_intr_a.width == 640 and syn_intr_a.height == 480

    # Also verify fallback works when detections list is empty/None
    empty_depth, empty_intr = generate_synthetic_depth_and_intrinsics(scene_bgr, None)
    assert empty_depth.shape == (480, 640) and empty_depth.dtype == np.uint16
    assert empty_intr.width == 640 and empty_intr.height == 480

    estimator = GraspPoseEstimator()
    pose = estimator.estimate_for_detection(
        det,
        syn_depth_a,
        syn_intr_a,
        depth_mode="synthetic",
    )
    assert isinstance(pose, GraspPoseResult)
    assert pose.depth_mode == "synthetic"
    assert np.all(np.isfinite(pose.centroid_cam_m))
    assert np.all(np.isfinite(pose.centroid_base_m))
    R_cam = np.asarray(pose.rotation_matrix_cam, dtype=np.float64)
    assert abs(float(np.linalg.det(R_cam)) - 1.0) < 1e-5
    assert math.isfinite(pose.yaw_cam_rad) and math.isfinite(pose.grasp_width_m)

    # draw_grasp_overlay must return modified uint8 BGR image without mutating input
    before_copy = scene_bgr.copy()
    overlay = draw_grasp_overlay(scene_bgr, [det], [pose], syn_intr_a)
    assert np.array_equal(scene_bgr, before_copy)
    assert overlay.dtype == np.uint8
    assert overlay.shape == scene_bgr.shape
    assert not np.array_equal(overlay, scene_bgr)


def test_grasp_pose_degenerate_and_boundary_cases() -> None:
    estimator = GraspPoseEstimator(min_object_points=15)
    valid_intr = CameraIntrinsics(fx=500.0, fy=500.0, cx_0=320.0, cy_0=240.0, width=640, height=480)
    valid_depth = np.full((480, 640), 750, dtype=np.uint16)
    det = {
        "class_id": 0,
        "label": "person",
        "confidence": 0.9,
        "bbox": [260.0, 180.0, 380.0, 300.0],
        "center": [320.0, 240.0],
    }

    # CameraIntrinsics rejects invalid fx <= 0 on construction
    with pytest.raises(ValueError):
        CameraIntrinsics(fx=0.0, fy=500.0, cx_0=320.0, cy_0=240.0, width=640, height=480)

    # Boundary guards return None cleanly without NaN/Inf or unhandled exceptions
    assert estimator.estimate_for_detection(det, valid_depth, None) is None  # type: ignore[arg-type]

    bad_fx_intr = SimpleNamespace(fx=0.0, fy=500.0, cx_0=320.0, cy_0=240.0, cx=320.0, cy=240.0, width=640, height=480)
    assert estimator.estimate_for_detection(det, valid_depth, bad_fx_intr) is None  # type: ignore[arg-type]

    wrong_shape_depth = np.full((240, 320), 750, dtype=np.uint16)
    assert estimator.estimate_for_detection(det, wrong_shape_depth, valid_intr) is None

    sparse_depth = np.zeros((480, 640), dtype=np.uint16)
    sparse_depth[200:203, 300:303] = 750  # only 9 points < 15
    assert estimator.estimate_for_detection(det, sparse_depth, valid_intr) is None

    # Coplanar / rank-deficient cloud (perfectly flat Z=750 across ROI) -> valid SO(3) det=+1
    flat_pose = estimator.estimate_for_detection(det, valid_depth, valid_intr, depth_mode="real")
    assert flat_pose is not None
    assert np.all(np.isfinite(flat_pose.centroid_cam_m))
    R_flat = np.asarray(flat_pose.rotation_matrix_cam, dtype=np.float64)
    assert np.all(np.isfinite(R_flat))
    assert np.allclose(R_flat @ R_flat.T, np.eye(3), atol=1e-5)
    assert abs(float(np.linalg.det(R_flat)) - 1.0) < 1e-5

    # Strongly rank-deficient 1D line of points (collinear along X at constant Y and Z)
    line_depth = np.zeros((480, 640), dtype=np.uint16)
    line_depth[240, 270:370] = 700
    line_pose = estimator.estimate_for_detection(det, line_depth, valid_intr, depth_mode="real")
    assert line_pose is not None
    R_line = np.asarray(line_pose.rotation_matrix_cam, dtype=np.float64)
    assert np.all(np.isfinite(R_line))
    assert np.allclose(R_line @ R_line.T, np.eye(3), atol=1e-5)
    assert abs(float(np.linalg.det(R_line)) - 1.0) < 1e-5

"""Deterministic offline sample RGB-D scenes for the Part 4 Gradio showcase."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from python_trainer.b2_model.yoloworld import build_showcase_tabletop_image
from python_trainer.grasp.pose_3d import (
    CameraIntrinsics,
    default_cam_to_base_matrix,
    generate_synthetic_depth_and_intrinsics,
)

__all__ = [
    "build_ntbr1_sample_scene",
    "build_tabletop_sample_scene",
    "build_yoloworld_sample_scene",
]


def build_ntbr1_sample_scene() -> tuple[
    np.ndarray, np.ndarray, dict[str, Any], np.ndarray
]:
    """Build a deterministic 480x640 RGB-D indoor tabletop scene verified with NTbr1_best.pt.

    Returns:
        Tuple of ``(rgb_bgr, depth_mm, intrinsics_dict, T_cam_to_base)`` where:
        - ``rgb_bgr`` is ``uint8`` ``(480, 640, 3)`` in BGR channel order.
        - ``depth_mm`` is ``uint16`` ``(480, 640)`` in millimeters.
        - ``intrinsics_dict`` has ``fx, fy, cx_0, cy_0, width, height``.
        - ``T_cam_to_base`` is a ``float64`` ``(4, 4)`` SE(3) matrix.
    """
    height, width = 480, 640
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

    intr = CameraIntrinsics(
        fx=520.0,
        fy=520.0,
        cx_0=float(width) * 0.5,
        cy_0=float(height) * 0.5,
        width=width,
        height=height,
    )
    scene_rois = [
        {"bbox": [170.0, 90.0, 470.0, 340.0]},   # monitor
        {"bbox": [95.0, 196.0, 142.0, 375.0]},   # bottle
        {"bbox": [505.0, 282.0, 565.0, 372.0]},  # cup
        {"bbox": [32.0, 114.0, 96.0, 305.0]},    # person
    ]
    depth_mm, intr = generate_synthetic_depth_and_intrinsics(
        img, detections=scene_rois, intrinsics=intr
    )
    T_cam_to_base = default_cam_to_base_matrix()
    return img, depth_mm, intr.to_dict(), T_cam_to_base


def build_yoloworld_sample_scene() -> tuple[
    np.ndarray, np.ndarray, dict[str, Any], np.ndarray
]:
    """Build the calibrated 480x640 tabletop RGB-D scene for YOLO-World open-vocab showcase."""
    img_bgr, gts = build_showcase_tabletop_image(width=640, height=480, seed=2026)
    intr = CameraIntrinsics(
        fx=520.0,
        fy=520.0,
        cx_0=320.0,
        cy_0=240.0,
        width=640,
        height=480,
    )
    depth_mm, intr = generate_synthetic_depth_and_intrinsics(
        img_bgr, detections=gts, intrinsics=intr
    )
    T_cam_to_base = default_cam_to_base_matrix()
    return img_bgr, depth_mm, intr.to_dict(), T_cam_to_base


def build_tabletop_sample_scene() -> tuple[
    np.ndarray, np.ndarray, dict[str, Any], np.ndarray
]:
    """Build a deterministic 480x640 tabletop RGB-D scene compatible with RT-DETR & YOLO-World."""
    return build_yoloworld_sample_scene()

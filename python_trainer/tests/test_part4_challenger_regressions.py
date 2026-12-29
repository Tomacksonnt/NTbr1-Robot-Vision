"""Gate 2 Challenger regression tests for Part 4 edge cases & differential bugs."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from python_trainer.app.gradio_showcase import ShowcaseRuntime  # noqa: E402
from python_trainer.app.sample_assets import build_ntbr1_sample_scene  # noqa: E402
from python_trainer.grasp import CameraIntrinsics, GraspPoseEstimator  # noqa: E402


_CPP_OOB_PROBE_SRC = r"""
#include <iostream>
#include "b2/postprocess/grasp_pose.hpp"
#include "b2/types.hpp"

int main() {
    const int w = 320, h = 240;
    b2::FramePacket pkt;
    pkt.frame_id = 1;
    pkt.source_type = b2::SourceType::Rgbd;
    pkt.color_bgr.resize(w, h, 3);
    pkt.depth_mm.resize(w, h);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            pkt.depth_mm.set_mm(y, x, 600U);
        }
    }
    pkt.intrinsics = b2::CameraIntrinsics{300.0f, 300.0f, 160.0f, 120.0f, w, h};

    b2::GraspPoseEstimator est;

    b2::Detection oob_right;
    oob_right.bbox = b2::BBox{700.0f, 100.0f, 750.0f, 200.0f};
    const bool right_has_val = est.estimate(pkt, oob_right).has_value();

    b2::GraspPoseConfig cfg1;
    cfg1.min_object_points = 1;
    b2::GraspPoseEstimator est1(cfg1);

    b2::Detection oob_neg;
    oob_neg.bbox = b2::BBox{-50.0f, -50.0f, -10.0f, -10.0f};
    const bool neg_has_val = est1.estimate(pkt, oob_neg).has_value();

    std::cout << (right_has_val ? 1 : 0) << " " << (neg_has_val ? 1 : 0) << "\n";
    return 0;
}
"""


def test_cpp_grasp_pose_rejects_out_of_bounds_bbox(tmp_path: Path) -> None:
    """C++20 GraspPoseEstimator must reject completely out-of-bounds bboxes like Python."""
    w, h = 320, 240
    depth = np.full((h, w), 600, dtype=np.uint16)
    intr = CameraIntrinsics(fx=300.0, fy=300.0, cx_0=160.0, cy_0=120.0, width=w, height=h)

    py_est = GraspPoseEstimator()
    py_est1 = GraspPoseEstimator(min_object_points=1)
    assert py_est.estimate_for_detection({"bbox": [700.0, 100.0, 750.0, 200.0]}, depth, intr) is None
    assert py_est1.estimate_for_detection({"bbox": [-50.0, -50.0, -10.0, -10.0]}, depth, intr) is None

    gpp = shutil.which("g++")
    if gpp is None:
        pytest.skip("g++ not installed in PATH")

    src_path = tmp_path / "oob_probe.cpp"
    exe_path = tmp_path / "oob_probe.exe"
    src_path.write_text(_CPP_OOB_PROBE_SRC, encoding="utf-8")

    subprocess.run(
        [
            gpp,
            "-std=c++20",
            "-O2",
            f"-I{REPO_ROOT / 'cpp_runtime' / 'include'}",
            str(src_path),
            str(REPO_ROOT / "cpp_runtime" / "src" / "grasp_pose.cpp"),
            "-o",
            str(exe_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    proc = subprocess.run([str(exe_path)], check=True, capture_output=True, text=True)
    right_val, neg_val = (int(tok) for tok in proc.stdout.strip().split())
    assert right_val == 0, "C++ GraspPoseEstimator accepted completely out-of-bounds +x bbox"
    assert neg_val == 0, "C++ GraspPoseEstimator accepted completely out-of-bounds -xy bbox"


@pytest.mark.parametrize("bad_json", ['{"a": 1}', "[[{}]]", '{"matrix": []}'])
def test_gradio_run_ntbr1_grasp_rejects_non_matrix_json_object_with_gr_error(
    tmp_path: Path, bad_json: str
) -> None:
    """run_ntbr1_grasp must raise gr.Error (not uncaught TypeError) for JSON objects."""
    rt = ShowcaseRuntime(cache_dir=tmp_path / "cache")
    ntbr1_bgr, _, intr, _ = build_ntbr1_sample_scene()
    ntbr1_rgb = cv2.cvtColor(ntbr1_bgr, cv2.COLOR_BGR2RGB)

    with pytest.raises(gr.Error):
        rt.run_ntbr1_grasp(
            image_rgb=ntbr1_rgb,
            depth_file=None,
            use_synthetic_depth=True,
            fx=intr["fx"],
            fy=intr["fy"],
            cx_0=intr["cx_0"],
            cy_0=intr["cy_0"],
            t_cam_to_base_json=bad_json,
            conf_threshold=0.25,
        )

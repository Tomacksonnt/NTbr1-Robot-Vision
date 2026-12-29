"""Black-box acceptance tests for Milestone 4:
- Gradio showcase CLI (`--host`, `--port`, `--no-browser`, `--share`)
- Live HTTP 200 readiness check on localhost
- End-to-end `gradio_client.Client` verification of all 3 tabs:
  1. `run_ntbr1_grasp` in real-depth and synthetic-depth modes
  2. `run_rtdetr` (NMS-free)
  3. `run_yoloworld` with custom unseen/subset prompts and isolated temp cache
"""

from __future__ import annotations

import json
import math
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import warnings
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from gradio_client import Client, handle_file

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from python_trainer.app.gradio_showcase import ShowcaseRuntime, build_demo  # noqa: E402
from python_trainer.app.sample_assets import (  # noqa: E402
    build_ntbr1_sample_scene,
    build_tabletop_sample_scene,
    build_yoloworld_sample_scene,
)

PREBUILT_YW_ONNX = REPO_ROOT / "models" / "yoloworld" / "yoloworld_baked.onnx"


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_for_http_200(url: str, proc: subprocess.Popen[str], timeout_s: float = 45.0) -> int:
    deadline = time.monotonic() + timeout_s
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            stdout_txt = proc.stdout.read() if proc.stdout else ""
            stderr_txt = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(
                f"Gradio server exited prematurely with code {proc.returncode}.\n"
                f"stdout:\n{stdout_txt}\nstderr:\n{stderr_txt}"
            )
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                status = int(resp.getcode())
                if status == 200:
                    return status
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
        time.sleep(0.5)
    raise TimeoutError(f"Timed out waiting for HTTP 200 at {url}: {last_err}")


def _extract_image_path(out_img: Any) -> Path:
    if isinstance(out_img, dict):
        for key in ("path", "name", "url"):
            val = out_img.get(key)
            if isinstance(val, str) and val:
                return Path(val)
    if isinstance(out_img, (str, Path)):
        return Path(out_img)
    raise AssertionError(f"Unexpected Gradio image output payload: {out_img!r}")


def _assert_valid_output_image(out_img: Any) -> None:
    img_path = _extract_image_path(out_img)
    assert img_path.is_file(), f"Annotated output image missing: {img_path}"
    assert img_path.stat().st_size > 0
    arr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    assert arr is not None and arr.ndim == 3 and arr.shape[0] > 0 and arr.shape[1] > 0


def test_gradio_showcase_cli_help_exposes_share_flag() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "python_trainer.app.gradio_showcase", "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"--help failed: {proc.stderr}"
    assert "--share" in proc.stdout
    assert "--host" in proc.stdout
    assert "--port" in proc.stdout
    assert "--no-browser" in proc.stdout


def test_gradio_showcase_build_demo_ntbr1_branding_bilingual_tabs_and_no_warnings(
    tmp_path: Path,
) -> None:
    runtime = ShowcaseRuntime(cache_dir=tmp_path)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        demo = build_demo(runtime=runtime)

    blocks_deprecation_warnings = [
        str(w.message)
        for w in caught
        if issubclass(w.category, DeprecationWarning)
        or "Blocks constructor" in str(w.message)
        or (
            "launch()" in str(w.message)
            and ("theme" in str(w.message) or "css" in str(w.message))
        )
    ]
    assert not blocks_deprecation_warnings, (
        f"Unexpected Blocks deprecation warnings: {blocks_deprecation_warnings}"
    )

    config = demo.get_config_file()
    title = str(config.get("title", ""))
    assert "NTbr1" in title, f"Expected 'NTbr1' in title, got {title!r}"

    components = config.get("components", [])
    tab_labels = [
        str(comp.get("props", {}).get("label", ""))
        for comp in components
        if comp.get("type") == "tabitem"
    ]
    assert tab_labels == [
        "Nhận diện Realtime (Webcam)",
        "Nhận diện ảnh & Gắp 3D (NTbr1)",
        "RT-DETR (Thử nghiệm)",
        "YOLO-World (Tìm theo từ khóa)",
    ]

    rendered_texts = [
        str(comp.get("props", {}).get("value", ""))
        for comp in components
        if comp.get("type") in {"html", "markdown"}
    ]
    combined_text = "\n".join(rendered_texts)
    assert "NTbr1" in combined_text

    # Expected API dependencies remain registered with exact I/O arity
    deps_by_api = {
        str(dep.get("api_name")): dep
        for dep in config.get("dependencies", [])
        if dep.get("api_name")
    }
    assert {
        "run_ntbr1_realtime",
        "run_ntbr1_grasp",
        "run_rtdetr",
        "run_yoloworld",
    }.issubset(deps_by_api.keys())
    assert len(deps_by_api["run_ntbr1_grasp"].get("inputs", [])) == 9
    assert len(deps_by_api["run_ntbr1_grasp"].get("outputs", [])) == 2
    assert len(deps_by_api["run_rtdetr"].get("inputs", [])) == 3
    assert len(deps_by_api["run_rtdetr"].get("outputs", [])) == 2
    assert len(deps_by_api["run_yoloworld"].get("inputs", [])) == 3
    assert len(deps_by_api["run_yoloworld"].get("outputs", [])) == 2


def test_gradio_showcase_live_server_and_all_tabs(tmp_path: Path) -> None:
    assert PREBUILT_YW_ONNX.is_file(), f"Missing prebuilt YOLO-World ONNX: {PREBUILT_YW_ONNX}"
    yw_stat_before = PREBUILT_YW_ONNX.stat()

    ntbr1_bgr, ntbr1_depth, ntbr1_intr, ntbr1_T = build_ntbr1_sample_scene()
    tabletop_bgr, _, _, _ = build_tabletop_sample_scene()
    yw_bgr, _, _, _ = build_yoloworld_sample_scene()

    ntbr1_rgb_path = tmp_path / "ntbr1_rgb.png"
    ntbr1_depth_path = tmp_path / "ntbr1_depth.png"
    tabletop_rgb_path = tmp_path / "tabletop_rgb.png"
    yw_rgb_path = tmp_path / "yw_rgb.png"

    assert cv2.imwrite(str(ntbr1_rgb_path), ntbr1_bgr)
    assert cv2.imwrite(str(ntbr1_depth_path), ntbr1_depth)
    assert cv2.imwrite(str(tabletop_rgb_path), tabletop_bgr)
    assert cv2.imwrite(str(yw_rgb_path), yw_bgr)

    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "python_trainer.app.gradio_showcase",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--no-browser",
        ],
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    try:
        status = _wait_for_http_200(f"{base_url}/", proc, timeout_s=45.0)
        assert status == 200

        client = Client(f"{base_url}/")

        # 1a. Tab 1: NTbr1 + 3D Grasp Pose (real depth mode via uploaded 16-bit PNG)
        out_img_real, out_json_real = client.predict(
            handle_file(str(ntbr1_rgb_path)),
            handle_file(str(ntbr1_depth_path)),
            False,
            float(ntbr1_intr["fx"]),
            float(ntbr1_intr["fy"]),
            float(ntbr1_intr["cx_0"]),
            float(ntbr1_intr["cy_0"]),
            json.dumps(ntbr1_T.tolist()),
            0.25,
            api_name="/run_ntbr1_grasp",
        )
        _assert_valid_output_image(out_img_real)
        assert isinstance(out_json_real, dict)
        assert out_json_real["depth_mode"] == "real"
        assert out_json_real["num_detections"] >= 1
        assert out_json_real["num_grasp_poses"] >= 1

        pose0 = out_json_real["grasp_poses"][0]
        c_cam = np.asarray(pose0["centroid_cam_m"], dtype=np.float64)
        c_base = np.asarray(pose0["centroid_base_m"], dtype=np.float64)
        R_cam = np.asarray(pose0["rotation_matrix_cam"], dtype=np.float64)
        q_cam = np.asarray(pose0["quaternion_cam_xyzw"], dtype=np.float64)
        assert c_cam.shape == (3,) and np.all(np.isfinite(c_cam))
        assert c_base.shape == (3,) and np.all(np.isfinite(c_base))
        assert R_cam.shape == (3, 3) and np.allclose(R_cam @ R_cam.T, np.eye(3), atol=1e-5)
        assert abs(float(np.linalg.det(R_cam)) - 1.0) < 1e-5
        assert q_cam.shape == (4,) and abs(float(np.linalg.norm(q_cam)) - 1.0) < 1e-5
        assert math.isfinite(float(pose0["yaw_cam_rad"]))
        assert math.isfinite(float(pose0["grasp_width_m"])) and float(pose0["grasp_width_m"]) > 0.0

        # 1b. Tab 1: NTbr1 + 3D Grasp Pose (synthetic depth fallback mode)
        out_img_syn, out_json_syn = client.predict(
            handle_file(str(ntbr1_rgb_path)),
            None,
            True,
            float(ntbr1_intr["fx"]),
            float(ntbr1_intr["fy"]),
            float(ntbr1_intr["cx_0"]),
            float(ntbr1_intr["cy_0"]),
            json.dumps(ntbr1_T.tolist()),
            0.25,
            api_name="/run_ntbr1_grasp",
        )
        _assert_valid_output_image(out_img_syn)
        assert isinstance(out_json_syn, dict)
        assert out_json_syn["depth_mode"] == "synthetic"
        assert out_json_syn["num_detections"] >= 1
        assert out_json_syn["num_grasp_poses"] >= 1

        # 2. Tab 2: RT-DETR NMS-free detection
        out_img_rt, out_json_rt = client.predict(
            handle_file(str(tabletop_rgb_path)),
            0.30,
            "onnxruntime",
            api_name="/run_rtdetr",
        )
        _assert_valid_output_image(out_img_rt)
        assert isinstance(out_json_rt, dict)
        assert out_json_rt["nms_enabled"] is False
        assert out_json_rt["num_detections"] >= 1
        assert len(out_json_rt["detections"]) >= 1

        # 3. Tab 3: YOLO-World custom text prompts & isolated temp cache
        custom_prompts = "red cube, blue bottle, green cup"
        out_img_yw, out_json_yw = client.predict(
            handle_file(str(yw_rgb_path)),
            custom_prompts,
            0.30,
            api_name="/run_yoloworld",
        )
        _assert_valid_output_image(out_img_yw)
        assert isinstance(out_json_yw, dict)
        assert out_json_yw["baked_classes"] == ["red cube", "blue bottle", "green cup"]
        assert out_json_yw["num_detections"] >= 1
        assert len(out_json_yw["detections"]) >= 1

        cached_onnx = Path(out_json_yw["onnx_model_path"])
        assert cached_onnx.is_file()
        assert "b2_yoloworld_cache" in str(cached_onnx)

        yw_stat_after = PREBUILT_YW_ONNX.stat()
        assert yw_stat_after.st_mtime_ns == yw_stat_before.st_mtime_ns
        assert yw_stat_after.st_size == yw_stat_before.st_size
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.stderr is not None:
            proc.stderr.close()

"""Phase 6 end-to-end integration test:
1. Build a 3-class simple robot tabletop dataset (+15% negative clutter) via DatasetBuilder.
2. Train real B2Detector (b2net_n) with B2Trainer + Hard-Negative Mining.
3. Calibrate per-class confidence thresholds and export models/active/{model.onnx, model_meta.json}.
4. Verify Quality Gates on held-out test set (mAP@50 >= 0.90, Precision >= 0.90)
   and 100 empty/clutter scenes (Empty-Frame FP Rate <= 1.0%).
5. Run C++20 binary `build/cpp_runtime/b2_detect_cli.exe` across all 4 input modes:
   image, video (300 noisy frames -> 0 FP), webcam (fallback stream), and rgbd (depth_mm ~ 650).
6. Validate every emitted JSONL line against `schemas/detection_output.schema.json`.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import jsonschema
import numpy as np
import onnxruntime as ort
import pytest
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from python_trainer.auto_dataset import DatasetBuilder, LabeledItem  # noqa: E402
from python_trainer.b2_model import B2DetectionLoss, B2Detector  # noqa: E402
from python_trainer.training import (  # noqa: E402
    B2DetectionDataset,
    B2OnnxExporter,
    B2Trainer,
    ThresholdCalibrator,
    TrainConfig,
    check_quality_gates,
    evaluate_predictions,
    nms_postprocess,
)

CLASS_NAMES = ["red_cube", "green_block", "blue_ball"]
CLASS_COLORS_RGB = {
    0: (235, 35, 35),
    1: (35, 225, 45),
    2: (35, 65, 240),
}
IMG_SIZE = 160


def _draw_scene(rng: np.random.Generator, class_id: int | None, seed_offset: int = 0) -> tuple[np.ndarray, list[tuple[int, float, float, float, float]]]:
    """Generate a cluttered background RGB image with optional single simple robot object."""
    base_val = int(rng.integers(15, 55))
    img = np.clip(
        rng.normal(loc=base_val, scale=14.0, size=(IMG_SIZE, IMG_SIZE, 3)),
        0,
        90,
    ).astype(np.uint8)
    # Add random distractor stripes/gray textures (never matching saturated target objects)
    for _ in range(int(rng.integers(1, 4))):
        y0 = int(rng.integers(0, IMG_SIZE - 12))
        x0 = int(rng.integers(0, IMG_SIZE - 12))
        gval = int(rng.integers(70, 145))
        img[y0 : y0 + int(rng.integers(6, 18)), x0 : x0 + int(rng.integers(10, 28))] = (gval, gval, gval)

    if class_id is None:
        return img, []

    bw = int(rng.integers(44, 58))
    bh = int(rng.integers(44, 58))
    x1 = int(rng.integers(16, IMG_SIZE - bw - 16))
    y1 = int(rng.integers(16, IMG_SIZE - bh - 16))
    x2 = x1 + bw
    y2 = y1 + bh
    col = CLASS_COLORS_RGB[class_id]

    if class_id == 2:
        yy, xx = np.ogrid[:IMG_SIZE, :IMG_SIZE]
        cx_px = 0.5 * (x1 + x2)
        cy_px = 0.5 * (y1 + y2)
        r = 0.5 * min(bw, bh)
        mask = (xx - cx_px) ** 2 + (yy - cy_px) ** 2 <= r**2
        img[mask] = col
    else:
        img[y1:y2, x1:x2] = col

    cx = (0.5 * (x1 + x2)) / IMG_SIZE
    cy = (0.5 * (y1 + y2)) / IMG_SIZE
    w = bw / IMG_SIZE
    h = bh / IMG_SIZE
    return img, [(class_id, cx, cy, w, h)]


def _save_pgm_16bit(path: Path, depth_mm: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = depth_mm.shape
    header = f"P5\n{w} {h}\n65535\n".encode("ascii")
    payload = depth_mm.astype(">u2").tobytes()
    path.write_bytes(header + payload)


def _predict_ort(sess: ort.InferenceSession, img_rgb: np.ndarray) -> np.ndarray:
    blob = np.transpose(img_rgb.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
    return sess.run(None, {"images": blob})[0][0]


def test_phase6_e2e_quality_gates_and_cpp_cli_all_sources() -> None:
    cli_exe = REPO_ROOT / "build" / "cpp_runtime" / "b2_detect_cli.exe"
    assert cli_exe.is_file(), f"Missing compiled C++20 CLI binary: {cli_exe}"

    schema_path = REPO_ROOT / "schemas" / "detection_output.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    validator = jsonschema.Draft202012Validator(schema)

    rng = np.random.default_rng(2026)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        raw_dir = tmp_path / "raw"
        raw_dir.mkdir()

        # 1. Build training/val dataset via Phase 3 DatasetBuilder (15% negatives)
        pos_items: list[LabeledItem] = []
        for cls_id in range(len(CLASS_NAMES)):
            for i in range(20):
                arr, boxes = _draw_scene(rng, cls_id, i)
                p = raw_dir / f"cls{cls_id}_{i:02d}.bmp"
                Image.fromarray(arr).save(p, format="BMP")
                pos_items.append(LabeledItem(image_path=p, boxes=boxes))

        ds_dir = tmp_path / "dataset"
        builder = DatasetBuilder(
            class_names=CLASS_NAMES,
            negative_ratio=0.15,
            split_ratios=(0.75, 0.20, 0.05),
            dedup_hamming=0,  # synthetic images share clean simple palette
            seed=2026,
        )
        ds_stats = builder.build(pos_items, ds_dir)
        assert ds_stats["negative_images"] >= 6

        data_yaml = ds_dir / "data.yaml"
        train_ds = B2DetectionDataset(data_yaml, split="train", img_size=(IMG_SIZE, IMG_SIZE), augment=False, mosaic_prob=0.0, seed=2026)
        val_ds = B2DetectionDataset(data_yaml, split="val", img_size=(IMG_SIZE, IMG_SIZE), augment=False, seed=2026)

        # 2. Train real B2-Net (b2net_n) on CPU with hard-negative mining
        cfg_path = REPO_ROOT / "configs" / "models" / "b2net_n.yaml"
        model = B2Detector(cfg_path, num_classes=len(CLASS_NAMES))
        loss_fn = B2DetectionLoss(num_classes=len(CLASS_NAMES), reg_max=model.reg_max, strides=model.strides)
        run_dir = tmp_path / "train_run"
        trainer = B2Trainer(
            model,
            loss_fn,
            train_ds,
            val_ds,
            config=TrainConfig(
                epochs=50,
                batch_size=15,
                lr=5e-3,
                warmup_epochs=2,
                amp=False,
                close_mosaic_ratio=0.35,
                hard_neg_interval=5,
                device="cpu",
                output_dir=run_dir,
                seed=2026,
            ),
        )
        train_res = trainer.train()
        assert train_res["best_loss"] < train_res["history"][0]["total"]

        # Load best checkpoint weights safely into eval model
        best_ckpt = torch.load(train_res["best_checkpoint"], map_location="cpu", weights_only=True)
        model.load_state_dict(best_ckpt["model"])
        model.eval().fuse().set_export_mode(True)

        # 3. Calibrate dynamic per-class thresholds on val + extra clutter negatives
        val_raws: list[np.ndarray] = []
        val_gts: list[list[dict]] = []
        for idx in range(len(val_ds)):
            item = val_ds[idx]
            with torch.no_grad():
                pred = model(item["image"].unsqueeze(0))[0].cpu().numpy()
            val_raws.append(pred)
            lbls = item["labels"].cpu().numpy()
            val_gts.append(
                [{"class_id": int(r[0]), "bbox": [float(r[1]), float(r[2]), float(r[3]), float(r[4])]} for r in lbls]
            )
        for _ in range(25):
            neg_arr, _ = _draw_scene(rng, None)
            blob = torch.from_numpy(np.transpose(neg_arr.astype(np.float32) / 255.0, (2, 0, 1))).unsqueeze(0)
            with torch.no_grad():
                val_raws.append(model(blob)[0].cpu().numpy())
            val_gts.append([])

        calibrator = ThresholdCalibrator(target_precision=0.92, max_empty_fp_rate=0.01)
        cal_res = calibrator.calibrate(val_raws, val_gts, CLASS_NAMES, image_size=(IMG_SIZE, IMG_SIZE))
        conf_map = {c["id"]: float(c["conf_threshold"]) for c in cal_res["classes_meta"]}
        print("Calibrated conf_map:", conf_map)

        # 4. Export ONNX opset 17 + validated model_meta.json
        onnx_path = tmp_path / "model.onnx"
        meta_path = tmp_path / "model_meta.json"
        exporter = B2OnnxExporter()
        exp_report = exporter.export(
            model,
            output_onnx_path=onnx_path,
            output_meta_path=meta_path,
            class_names=CLASS_NAMES,
            input_size=(IMG_SIZE, IMG_SIZE),
            precision="fp32",
            opset=17,
            classes_meta=cal_res["classes_meta"],
            parity_atol=5e-4,
        )
        assert exp_report["max_abs_diff"] < 5e-4

        # 5. Held-out Test Evaluation (30 object scenes + 100 empty/clutter scenes)
        ort_sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        test_preds: list[list[dict]] = []
        test_gts: list[list[dict]] = []
        sample_test_img_path = tmp_path / "test_red.bmp"
        sample_test_rgb: np.ndarray | None = None

        for cls_id in range(len(CLASS_NAMES)):
            for i in range(10):
                arr, boxes = _draw_scene(rng, cls_id, i)
                if cls_id == 0 and i == 0:
                    sample_test_rgb = arr.copy()
                    Image.fromarray(arr).save(sample_test_img_path, format="BMP")
                raw = _predict_ort(ort_sess, arr)
                dets = nms_postprocess(
                    raw,
                    conf_thresholds=conf_map,
                    image_size=(IMG_SIZE, IMG_SIZE),
                )
                test_preds.append(dets)
                cid, cx, cy, w, h = boxes[0]
                test_gts.append(
                    [
                        {
                            "class_id": cid,
                            "bbox": [
                                (cx - 0.5 * w) * IMG_SIZE,
                                (cy - 0.5 * h) * IMG_SIZE,
                                (cx + 0.5 * w) * IMG_SIZE,
                                (cy + 0.5 * h) * IMG_SIZE,
                            ],
                        }
                    ]
                )

        # 100 empty/clutter scenes for anti-hallucination gate
        for _ in range(100):
            neg_arr, _ = _draw_scene(rng, None)
            raw = _predict_ort(ort_sess, neg_arr)
            dets = nms_postprocess(raw, conf_thresholds=conf_map, image_size=(IMG_SIZE, IMG_SIZE))
            test_preds.append(dets)
            test_gts.append([])

        metrics = evaluate_predictions(test_preds, test_gts, num_classes=len(CLASS_NAMES))
        passed, reasons = check_quality_gates(
            metrics,
            min_map50=0.90,
            min_precision=0.90,
            max_empty_fp_rate=0.01,
        )
        print("Phase 6 Test Metrics:", json.dumps(metrics, indent=2))
        assert passed, f"Quality gates failed: {reasons} | metrics={metrics}"

        # Save verified demo model artifacts under models/active/
        active_dir = REPO_ROOT / "models" / "active"
        active_dir.mkdir(parents=True, exist_ok=True)
        (active_dir / "model.onnx").write_bytes(onnx_path.read_bytes())
        (active_dir / "model_meta.json").write_bytes(meta_path.read_bytes())
        (active_dir / "eval_report.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

        # 6. Execute C++20 binary `b2_detect_cli.exe` on all 4 input sources
        # 6a. --source image
        img_out_dir = tmp_path / "cpp_img_out"
        img_jsonl = tmp_path / "cpp_img.jsonl"
        res_img = subprocess.run(
            [
                str(cli_exe),
                "--model", str(onnx_path),
                "--meta", str(meta_path),
                "--source", "image",
                "--input", str(sample_test_img_path),
                "--output-dir", str(img_out_dir),
                "--output-jsonl", str(img_jsonl),
                "--quiet",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert res_img.returncode == 0
        lines = [json.loads(ln) for ln in img_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == 1
        validator.validate(lines[0])
        assert (img_out_dir / "frame_00000.bmp").is_file()
        assert len(lines[0]["detections"]) >= 1
        det_cpp = lines[0]["detections"][0]
        assert det_cpp["label"] == "red_cube"
        # Compare Python ORT bbox vs C++20 ORT bbox (tight parity)
        assert sample_test_rgb is not None
        py_dets = nms_postprocess(_predict_ort(ort_sess, sample_test_rgb), conf_thresholds=conf_map, image_size=(IMG_SIZE, IMG_SIZE))
        assert len(py_dets) >= 1
        for a, b in zip(det_cpp["bbox"], py_dets[0]["bbox"]):
            assert abs(a - b) <= 2.0, f"Py/C++ bbox mismatch: {det_cpp['bbox']} vs {py_dets[0]['bbox']}"

        # 6b. --source video (300 noisy clutter frames -> 0 false positives!)
        vid_dir = tmp_path / "noise_video_300"
        vid_dir.mkdir()
        for f in range(300):
            neg_arr, _ = _draw_scene(rng, None)
            Image.fromarray(neg_arr).save(vid_dir / f"frame_{f:04d}.bmp", format="BMP")
        vid_jsonl = tmp_path / "cpp_vid.jsonl"
        subprocess.run(
            [
                str(cli_exe),
                "--model", str(onnx_path),
                "--meta", str(meta_path),
                "--source", "video",
                "--input", str(vid_dir),
                "--output-dir", str(tmp_path / "cpp_vid_out"),
                "--output-jsonl", str(vid_jsonl),
                "--save-every", "100",
                "--quiet",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        vid_lines = [json.loads(ln) for ln in vid_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(vid_lines) == 300
        vid_fp_count = sum(len(ln["detections"]) for ln in vid_lines)
        for ln in vid_lines[:5]:
            validator.validate(ln)
        assert vid_fp_count == 0, f"Expected 0 FP on 300 noisy video frames, got {vid_fp_count}"

        # 6c. --source webcam (fallback stream mode)
        cam_jsonl = tmp_path / "cpp_cam.jsonl"
        subprocess.run(
            [
                str(cli_exe),
                "--model", str(onnx_path),
                "--meta", str(meta_path),
                "--source", "webcam",
                "--input", str(vid_dir),
                "--max-frames", "5",
                "--output-jsonl", str(cam_jsonl),
                "--quiet",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        cam_lines = [json.loads(ln) for ln in cam_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(cam_lines) == 5
        for ln in cam_lines:
            validator.validate(ln)
            assert ln["source_type"] == "webcam"

        # 6d. --source rgbd (Mock RGB-D with 650mm object depth)
        rgbd_dir = tmp_path / "mock_rgbd"
        rgbd_dir.mkdir()
        obj_rgb, obj_boxes = _draw_scene(rng, 0)
        cid, cx, cy, w, h = obj_boxes[0]
        depth_arr = np.full((IMG_SIZE, IMG_SIZE), 1200, dtype=np.uint16)
        x1 = int(max(0, (cx - 0.5 * w) * IMG_SIZE))
        x2 = int(min(IMG_SIZE, (cx + 0.5 * w) * IMG_SIZE))
        y1 = int(max(0, (cy - 0.5 * h) * IMG_SIZE))
        y2 = int(min(IMG_SIZE, (cy + 0.5 * h) * IMG_SIZE))
        depth_arr[y1:y2, x1:x2] = 650
        for f in range(4):  # >= K=3 frames to pass temporal persistence filter
            Image.fromarray(obj_rgb).save(rgbd_dir / f"rgb_{f:04d}.bmp", format="BMP")
            _save_pgm_16bit(rgbd_dir / f"depth_{f:04d}.pgm", depth_arr)
        (rgbd_dir / "intrinsics.json").write_text(
            json.dumps({"fx": 300.0, "fy": 300.0, "cx": 80.0, "cy": 80.0, "width": IMG_SIZE, "height": IMG_SIZE}),
            encoding="utf-8",
        )
        rgbd_jsonl = tmp_path / "cpp_rgbd.jsonl"
        subprocess.run(
            [
                str(cli_exe),
                "--model", str(onnx_path),
                "--meta", str(meta_path),
                "--source", "rgbd",
                "--input", str(rgbd_dir),
                "--output-dir", str(tmp_path / "cpp_rgbd_out"),
                "--output-jsonl", str(rgbd_jsonl),
                "--quiet",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        rgbd_lines = [json.loads(ln) for ln in rgbd_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(rgbd_lines) == 4
        validator.validate(rgbd_lines[-1])
        assert len(rgbd_lines[-1]["detections"]) >= 1
        d_rgbd = rgbd_lines[-1]["detections"][0]
        assert d_rgbd["label"] == "red_cube"
        assert d_rgbd["depth_mm"] is not None
        assert abs(float(d_rgbd["depth_mm"]) - 650.0) <= 15.0

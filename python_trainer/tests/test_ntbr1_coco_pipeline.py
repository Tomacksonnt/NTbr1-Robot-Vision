"""Black-box acceptance and regression tests for the NTbr1 80-class MS COCO pipeline."""

from __future__ import annotations

import ast
import json
import os
import stat
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import jsonschema
import nbformat
import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image
import pytest
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from python_trainer.auto_dataset.safety import safe_extract_archive  # noqa: E402
from python_trainer.remote.base import is_forbidden_secret_file  # noqa: E402
from python_trainer.scripts.build_ntbr1_packages import build_packages  # noqa: E402
from python_trainer.training.ntbr1_coco import (  # noqa: E402
    COCO80_NAMES,
    COCO91_SKIPPED_IDS,
    COCO91_TO_COCO80,
    CocoImageRecord,
    NTbr1CocoDataset,
    build_parser,
    discover_resume_checkpoint,
    main as ntbr1_main,
    run_ntbr1_session,
    select_balanced_coco_half,
    strip_module_prefix,
)


def _write_bmp_24(path: Path, rgb: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb, mode="RGB").save(path, format="BMP")
    return path


def _make_synthetic_coco_dataset(
    root: Path,
    *,
    num_pos: int = 4,
    num_neg: int = 1,
    img_hw: tuple[int, int] = (96, 96),
    split: str = "train2017",
    category_ids: tuple[int, ...] = (1, 90),
    file_prefix: str = "",
) -> tuple[Path, Path]:
    images_dir = root / split
    images_dir.mkdir(parents=True, exist_ok=True)
    ann_path = root / f"instances_{split}.json"

    h, w = img_hw
    rng = np.random.default_rng(20261228)
    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    ann_id = 1

    for idx in range(num_pos):
        fname = f"{file_prefix}pos_{idx:03d}.bmp"
        arr = rng.integers(20, 60, size=(h, w, 3), dtype=np.uint8)
        arr[16 : h // 2 + 12, 16 : w // 2 + 12] = [220, 40, 40]
        _write_bmp_24(images_dir / fname, arr)

        img_id = idx + 1
        images.append(
            {
                "id": img_id,
                "file_name": fname,
                "width": w,
                "height": h,
            }
        )
        cat_id = category_ids[idx % len(category_ids)]
        annotations.append(
            {
                "id": ann_id,
                "image_id": img_id,
                "category_id": int(cat_id),
                "bbox": [16.0, 16.0, float(w // 2 - 4), float(h // 2 - 4)],
                "area": float((w // 2 - 4) * (h // 2 - 4)),
                "iscrowd": 0,
            }
        )
        ann_id += 1

    for j in range(num_neg):
        fname = f"{file_prefix}neg_{j:03d}.bmp"
        arr = rng.integers(0, 45, size=(h, w, 3), dtype=np.uint8)
        _write_bmp_24(images_dir / fname, arr)
        img_id = num_pos + j + 1
        images.append(
            {
                "id": img_id,
                "file_name": fname,
                "width": w,
                "height": h,
            }
        )

    categories = [{"id": cid, "name": f"cat_{cid}"} for cid in sorted(set(category_ids))]
    payload = {
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }
    ann_path.write_text(json.dumps(payload), encoding="utf-8")
    return ann_path, images_dir


def test_ntbr1_preset_yaml_contract() -> None:
    preset_path = REPO_ROOT / "configs" / "presets" / "ntbr1_coco80.yaml"
    with preset_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    assert isinstance(cfg, dict)
    assert cfg["model_name"] == "NTbr1"
    assert cfg["architecture_config"] == "configs/models/b2net_s.yaml"
    assert cfg["input_size"] == [640, 640]

    classes = cfg["classes"]
    assert isinstance(classes, dict)
    assert set(classes.keys()) == set(range(80))
    assert classes[52] == "hot dog"
    assert classes[62] == "tv"

    names = [classes[i] for i in range(80)]
    assert all(isinstance(name, str) and name.strip() for name in names)
    assert len(set(names)) == 80


def test_coco80_names_and_coco91_mapping() -> None:
    assert len(COCO80_NAMES) == 80
    assert len(set(COCO80_NAMES)) == 80
    assert COCO80_NAMES[52] == "hot dog"
    assert COCO80_NAMES[62] == "tv"

    expected_skipped = {12, 26, 29, 30, 45, 66, 68, 69, 71, 83}
    assert set(COCO91_SKIPPED_IDS) == expected_skipped
    assert len(COCO91_TO_COCO80) == 80
    for skipped_id in expected_skipped:
        assert skipped_id not in COCO91_TO_COCO80

    assert COCO91_TO_COCO80[1] == 0
    assert COCO91_TO_COCO80[90] == 79
    assert set(COCO91_TO_COCO80.values()) == set(range(80))


def test_select_balanced_coco_half_determinism_and_edge_cases(tmp_path: Path) -> None:
    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    ann_id = 1

    # Images 1..20: common class id=1 (-> 0) and id=2 (-> 1)
    for img_id in range(1, 21):
        images.append(
            {"id": img_id, "file_name": f"common_{img_id:03d}.bmp", "width": 100, "height": 100}
        )
        annotations.append(
            {
                "id": ann_id,
                "image_id": img_id,
                "category_id": 1 if img_id <= 14 else 2,
                "bbox": [10, 10, 30, 30],
                "iscrowd": 0,
            }
        )
        ann_id += 1

    # Rare class max valid COCO ID 90 (-> 79) on image 21, plus skipped ID 12 and invalid/crowd boxes
    images.append({"id": 21, "file_name": "rare_90.bmp", "width": 100, "height": 100})
    annotations.extend(
        [
            {"id": ann_id, "image_id": 21, "category_id": 90, "bbox": [5, 5, 40, 40], "iscrowd": 0},
            {"id": ann_id + 1, "image_id": 21, "category_id": 12, "bbox": [5, 5, 20, 20], "iscrowd": 0},
            {"id": ann_id + 2, "image_id": 21, "category_id": 1, "bbox": [5, 5, 0, 20], "iscrowd": 0},
            {"id": ann_id + 3, "image_id": 21, "category_id": 1, "bbox": [5, 5, 20, 20], "iscrowd": 1},
        ]
    )
    ann_id += 4

    # Image 22 has ONLY skipped COCO ID 12 -> becomes empty background image cleanly
    images.append({"id": 22, "file_name": "skipped_only_12.bmp", "width": 100, "height": 100})
    annotations.append(
        {"id": ann_id, "image_id": 22, "category_id": 12, "bbox": [10, 10, 20, 20], "iscrowd": 0}
    )
    ann_id += 1

    # Images 23..40: 18 explicitly empty background images (total 40 images, 19 empty)
    for img_id in range(23, 41):
        images.append(
            {"id": img_id, "file_name": f"empty_{img_id:03d}.bmp", "width": 100, "height": 100}
        )

    ann_path = tmp_path / "instances_edge.json"
    ann_path.write_text(
        json.dumps({"images": images, "annotations": annotations}),
        encoding="utf-8",
    )

    recs_a, sha_a, stats_a = select_balanced_coco_half(
        ann_path, sample_fraction=0.50, seed=20261228, max_empty_ratio=0.05
    )
    recs_b, sha_b, stats_b = select_balanced_coco_half(
        ann_path, sample_fraction=0.50, seed=20261228, max_empty_ratio=0.05
    )

    assert sha_a == sha_b
    assert stats_a == stats_b
    assert len(recs_a) == 20  # 50% of 40 images
    assert [r.image_id for r in recs_a] == [r.image_id for r in recs_b]
    assert stats_a["empty_ratio"] <= 0.05

    # Rare class 90 -> coco80 class 79 must be preserved, skipped ID 12 excluded
    assert 79 in stats_a["per_class_image_counts"]
    assert stats_a["per_class_image_counts"][79] == 1
    rare_rec = next(r for r in recs_a if r.image_id == 21)
    assert rare_rec.boxes_xyxy.shape == (1, 5)
    assert int(rare_rec.boxes_xyxy[0, 0]) == 79

    with pytest.raises(ValueError):
        select_balanced_coco_half(ann_path, sample_fraction=0.0)
    with pytest.raises(ValueError):
        select_balanced_coco_half(ann_path, max_empty_ratio=1.5)


def test_ntbr1_coco_dataset_guards_and_mosaic_close(tmp_path: Path) -> None:
    images_dir = tmp_path / "train2017"
    img_a = _write_bmp_24(images_dir / "img_a.bmp", np.full((64, 64, 3), 120, dtype=np.uint8))
    _write_bmp_24(images_dir / "train2017" / "img_b.bmp", np.full((64, 64, 3), 90, dtype=np.uint8))
    assert img_a.is_file()

    # len(records) < 4 must safely bypass mosaic_4 even with mosaic_prob=1.0
    records = [
        CocoImageRecord(
            image_id=1,
            file_name="img_a.bmp",
            width=64,
            height=64,
            boxes_xyxy=np.array([[0.0, 10.0, 10.0, 40.0, 40.0]], dtype=np.float32),
        ),
        CocoImageRecord(
            image_id=2,
            file_name="train2017/img_b.bmp",
            width=64,
            height=64,
            boxes_xyxy=np.empty((0, 5), dtype=np.float32),
        ),
    ]
    ds = NTbr1CocoDataset(
        records=records,
        images_dir=images_dir,
        img_size=(128, 128),
        augment=True,
        mosaic_prob=1.0,
        split_prefix="train2017",
    )
    sample0 = ds[0]
    sample1 = ds[1]
    assert sample0["image"].shape == (3, 128, 128)
    assert sample0["labels"].shape == (1, 5)
    assert sample0["is_negative"] is False
    assert sample0["image_path"] == "train2017/img_a.bmp"

    assert sample1["is_negative"] is True
    assert sample1["image_path"] == "train2017/img_b.bmp"  # no double "train2017/train2017/"

    ds.close_mosaic()
    assert ds.mosaic_prob == 0.0

    for bad_name in ("../escape.bmp", "/etc/passwd", "C:\\evil.bmp", "bad\x00.bmp"):
        bad_rec = CocoImageRecord(
            image_id=99,
            file_name=bad_name,
            width=64,
            height=64,
            boxes_xyxy=np.empty((0, 5), dtype=np.float32),
        )
        with pytest.raises(ValueError):
            NTbr1CocoDataset(records=[bad_rec], images_dir=images_dir)


def test_ntbr1_cli_parser_and_scale_resolution(tmp_path: Path) -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "--train-annotations",
            "train.json",
            "--train-images-dir",
            "train_imgs",
            "--scale",
            "m",
            "--epochs",
            "5",
            "--max-session-hours",
            "11.0",
            "--resume",
            "auto",
            "--extra-resume-root",
            "/kaggle/input",
        ]
    )
    assert args.scale == "m"
    assert args.epochs == 5
    assert args.max_session_hours == pytest.approx(11.0)
    assert args.extra_resume_root == ["/kaggle/input"]

    with pytest.raises(SystemExit):
        parser.parse_args(
            ["--train-annotations", "t.json", "--train-images-dir", "d", "--scale", "xl"]
        )

    ann_path, imgs_dir = _make_synthetic_coco_dataset(
        tmp_path / "coco", num_pos=4, num_neg=0, img_hw=(64, 64)
    )
    for scale in ("n", "s", "m", "l"):
        out_dir = tmp_path / f"cli_{scale}"
        summary = ntbr1_main(
            [
                "--train-annotations",
                str(ann_path),
                "--train-images-dir",
                str(imgs_dir),
                "--output-dir",
                str(out_dir),
                "--scale",
                scale,
                "--epochs",
                "1",
                "--batch-size-per-gpu",
                "2",
                "--sample-fraction",
                "1.0",
                "--max-session-hours",
                "0.0",
                "--resume",
                "none",
                "--device",
                "cpu",
                "--no-amp",
            ]
        )
        assert summary["stopped_early"] is True
        progress = json.loads(Path(summary["progress_path"]).read_text(encoding="utf-8"))
        assert progress["epoch"] == -1
        assert progress["status"] == "time_limit_snapshot"

    with pytest.raises(ValueError):
        run_ntbr1_session(
            train_annotations=ann_path,
            train_images_dir=imgs_dir,
            output_dir=tmp_path / "bad_scale",
            scale="invalid",
        )


def test_cross_platform_resume_timeout_and_export(tmp_path: Path) -> None:
    train_ann, train_imgs = _make_synthetic_coco_dataset(
        tmp_path / "data", num_pos=4, num_neg=1, img_hw=(96, 96), split="train2017"
    )
    val_ann, val_imgs = _make_synthetic_coco_dataset(
        tmp_path / "data", num_pos=2, num_neg=1, img_hw=(96, 96), split="val2017"
    )

    # 1. Timeout at max_session_hours=0.0 -> epoch == -1 snapshot, then resume from epoch 0
    timeout_out = tmp_path / "timeout_run"
    timeout_summary = run_ntbr1_session(
        train_annotations=train_ann,
        train_images_dir=train_imgs,
        output_dir=timeout_out,
        scale="n",
        epochs=2,
        batch_size_per_gpu=2,
        sample_fraction=1.0,
        max_empty_ratio=0.5,
        max_session_hours=0.0,
        resume="none",
        device="cpu",
        amp=False,
        export_on_timeout=True,
    )
    assert timeout_summary["stopped_early"] is True
    timeout_progress = json.loads(
        Path(timeout_summary["progress_path"]).read_text(encoding="utf-8")
    )
    assert timeout_progress["epoch"] == -1
    assert timeout_progress["status"] == "time_limit_snapshot"
    timeout_ckpt = torch.load(
        timeout_summary["last_checkpoint"], map_location="cpu", weights_only=True
    )
    assert timeout_ckpt["epoch"] == -1

    resumed_from_timeout = run_ntbr1_session(
        train_annotations=train_ann,
        train_images_dir=train_imgs,
        output_dir=timeout_out,
        scale="n",
        epochs=1,
        batch_size_per_gpu=2,
        sample_fraction=1.0,
        max_empty_ratio=0.5,
        resume="auto",
        device="cpu",
        amp=False,
        export_on_finish=False,
    )
    assert resumed_from_timeout["epochs_completed"] == 1
    resumed_progress = json.loads(
        Path(resumed_from_timeout["progress_path"]).read_text(encoding="utf-8")
    )
    assert resumed_progress["epoch"] == 0
    assert resumed_progress["status"] == "completed"

    # 2. Session 1 (epochs=2) -> simulate DataParallel "module." prefix -> Session 2 (epochs=3)
    s1_out = tmp_path / "session1"
    s1_summary = run_ntbr1_session(
        train_annotations=train_ann,
        train_images_dir=train_imgs,
        val_annotations=val_ann,
        val_images_dir=val_imgs,
        output_dir=s1_out,
        scale="n",
        epochs=2,
        batch_size_per_gpu=2,
        sample_fraction=1.0,
        max_empty_ratio=0.5,
        val_every_epochs=1,
        resume="none",
        device="cpu",
        amp=False,
        export_on_finish=False,
    )
    assert s1_summary["epochs_completed"] == 2
    s1_ckpt_path = Path(s1_summary["last_checkpoint"])
    assert s1_ckpt_path.is_file()
    s1_ckpt = torch.load(str(s1_ckpt_path), map_location="cpu", weights_only=True)
    assert s1_ckpt["epoch"] == 1
    assert all(not k.startswith("module.") for k in s1_ckpt["model"])

    # Simulate a DataParallel checkpoint in an external root and test discovery priority
    dp_dir = tmp_path / "kaggle_input_ckpt"
    dp_dir.mkdir(parents=True, exist_ok=True)
    dp_ckpt = dict(s1_ckpt)
    dp_ckpt["model"] = {f"module.{k}": v for k, v in s1_ckpt["model"].items()}
    dp_ckpt["ema"] = {
        "ema_state": {f"module.{k}": v for k, v in s1_ckpt["ema"]["ema_state"].items()},
        "updates": s1_ckpt["ema"]["updates"],
    }
    dp_ckpt_path = dp_dir / "NTbr1_last.pt"
    torch.save(dp_ckpt, str(dp_ckpt_path))
    assert set(strip_module_prefix(dp_ckpt["model"]).keys()) == set(s1_ckpt["model"].keys())

    # Lower-epoch local checkpoint should lose to higher-epoch dp_ckpt_path in discover_resume_checkpoint
    s2_ckpt_dir = tmp_path / "session2" / "checkpoints"
    s2_ckpt_dir.mkdir(parents=True, exist_ok=True)
    stale_ckpt = dict(s1_ckpt)
    stale_ckpt["epoch"] = 0
    torch.save(stale_ckpt, str(s2_ckpt_dir / "NTbr1_last.pt"))

    discovered = discover_resume_checkpoint(
        "auto", s2_ckpt_dir, extra_search_roots=[dp_dir]
    )
    assert discovered is not None and discovered.resolve() == dp_ckpt_path.resolve()

    # Verify subset_sha256 mismatch raises ValueError
    mismatch_ann, mismatch_imgs = _make_synthetic_coco_dataset(
        tmp_path / "mismatch_data",
        num_pos=3,
        num_neg=0,
        img_hw=(96, 96),
        file_prefix="other_",
    )
    with pytest.raises(ValueError, match="subset_sha256 mismatch"):
        run_ntbr1_session(
            train_annotations=mismatch_ann,
            train_images_dir=mismatch_imgs,
            output_dir=tmp_path / "mismatch_run",
            checkpoints_dir=dp_dir,
            scale="n",
            epochs=3,
            batch_size_per_gpu=2,
            sample_fraction=1.0,
            resume="auto",
            device="cpu",
            amp=False,
        )

    # Session 2 resumes from epoch 2 -> runs epoch 3 -> exports NTbr1.onnx [1, 84, 8400] + NTbr1_meta.json
    s2_out = tmp_path / "session2"
    s2_summary = run_ntbr1_session(
        train_annotations=train_ann,
        train_images_dir=train_imgs,
        val_annotations=val_ann,
        val_images_dir=val_imgs,
        output_dir=s2_out,
        checkpoints_dir=s2_ckpt_dir,
        scale="n",
        epochs=3,
        batch_size_per_gpu=2,
        sample_fraction=1.0,
        max_empty_ratio=0.5,
        val_every_epochs=1,
        resume="auto",
        extra_resume_roots=[dp_dir],
        device="cpu",
        amp=False,
        max_calibration_images=2,
        export_on_finish=True,
    )
    assert s2_summary["epochs_completed"] == 1
    assert s2_summary["subset_sha256"] == s1_summary["subset_sha256"]

    onnx_path = Path(s2_summary["onnx_path"])
    meta_path = Path(s2_summary["meta_path"])
    assert onnx_path.name == "NTbr1.onnx" and onnx_path.is_file()
    assert meta_path.name == "NTbr1_meta.json" and meta_path.is_file()

    onnx.checker.check_model(str(onnx_path))
    ort_sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inp = ort_sess.get_inputs()[0]
    ort_out = ort_sess.run(None, {inp.name: np.zeros((1, 3, 640, 640), dtype=np.float32)})[0]
    assert ort_out.shape == (1, 84, 8400)

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    schema = json.loads(
        (REPO_ROOT / "schemas" / "model_meta.schema.json").read_text(encoding="utf-8")
    )
    jsonschema.Draft202012Validator(schema).validate(meta)
    assert meta["model_name"] == "NTbr1"
    assert meta["input_shape"] == [1, 3, 640, 640]
    assert len(meta["classes"]) == 80
    assert meta["classes"][52]["name"] == "hot dog"
    assert meta["classes"][62]["name"] == "tv"


def test_cloud_packages_build_and_security(tmp_path: Path) -> None:
    built = build_packages(repo_root=REPO_ROOT, output_dir=tmp_path / "cloud_build")
    dist_dir = REPO_ROOT / "dist" / "ntbr1_cloud"

    for root_dir in (tmp_path / "cloud_build", dist_dir):
        colab_nb_path = root_dir / "colab" / "NTbr1_Colab_Train.ipynb"
        kaggle_nb_path = root_dir / "kaggle" / "NTbr1_Kaggle_T4x2.ipynb"
        meta_path = root_dir / "kaggle" / "kernel-metadata.json"
        script_path = root_dir / "kaggle" / "ntbr1_kaggle_kernel.py"
        guide_path = root_dir / "HUONG_DAN_NTbr1_COLAB_KAGGLE.md"
        bundle_path = root_dir / "NTbr1_code_bundle.zip"

        for p in (colab_nb_path, kaggle_nb_path, meta_path, script_path, guide_path, bundle_path):
            assert p.is_file(), f"Missing cloud artifact: {p}"

        for nb_path in (colab_nb_path, kaggle_nb_path):
            nb = nbformat.read(nb_path, as_version=4)
            nbformat.validate(nb, version=4)

        kmeta = json.loads(meta_path.read_text(encoding="utf-8"))
        assert "awsaf49/coco-2017-dataset" in kmeta["dataset_sources"]
        assert kmeta["enable_gpu"] is True
        assert kmeta["code_file"] == "ntbr1_kaggle_kernel.py"

        ast.parse(script_path.read_text(encoding="utf-8"))

        guide_text = guide_path.read_text(encoding="utf-8")
        assert "NTbr1.onnx" in guide_text
        assert "NTbr1_meta.json" in guide_text
        assert "b2_detect_cli.exe" in guide_text

    # Inspect and safely extract the freshly built code bundle
    bundle_zip = built["code_bundle"]
    with zipfile.ZipFile(bundle_zip, mode="r") as zf:
        infos = zf.infolist()
        assert len(infos) > 0
        for info in infos:
            member_path = Path(info.filename)
            assert not is_forbidden_secret_file(member_path)
            assert "__pycache__" not in member_path.parts
            assert not info.filename.endswith((".pyc", ".pyo"))
            mode = (info.external_attr >> 16) & 0xFFFF
            ftype = stat.S_IFMT(mode)
            assert ftype != stat.S_IFLNK

    extract_dir = tmp_path / "extracted_bundle"
    extracted = safe_extract_archive(bundle_zip, extract_dir)
    assert len(extracted) > 0

    env = dict(os.environ)
    env["PYTHONPATH"] = str(extract_dir)
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import python_trainer.remote.base as b; "
                "import python_trainer.training.ntbr1_coco as n; "
                "assert len(n.COCO80_NAMES) == 80"
            ),
        ],
        cwd=str(extract_dir),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Bundle import failed: {proc.stderr}"


def test_cpp_cli_inference_with_ntbr1_onnx(tmp_path: Path) -> None:
    cli_exe = REPO_ROOT / "build" / "cpp_runtime" / "b2_detect_cli.exe"
    assert cli_exe.is_file(), f"Missing C++ CLI binary: {cli_exe}"

    train_ann, train_imgs = _make_synthetic_coco_dataset(
        tmp_path / "cpp_data", num_pos=2, num_neg=0, img_hw=(64, 64)
    )
    export_dir = tmp_path / "cpp_export"
    summary = run_ntbr1_session(
        train_annotations=train_ann,
        train_images_dir=train_imgs,
        output_dir=export_dir,
        scale="s",
        epochs=1,
        batch_size_per_gpu=2,
        sample_fraction=1.0,
        max_session_hours=0.0,
        resume="none",
        device="cpu",
        amp=False,
        max_calibration_images=1,
        export_on_timeout=True,
    )

    onnx_path = Path(summary["onnx_path"])
    meta_path = Path(summary["meta_path"])
    assert onnx_path.is_file() and meta_path.is_file()

    # Verify default b2net_s 640x640 ONNX shape [1, 84, 8400]
    ort_sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inp = ort_sess.get_inputs()[0]
    ort_out = ort_sess.run(None, {inp.name: np.zeros((1, 3, 640, 640), dtype=np.float32)})[0]
    assert ort_out.shape == (1, 84, 8400)

    sample_bmp = _write_bmp_24(
        tmp_path / "synthetic_test.bmp",
        np.full((128, 128, 3), 140, dtype=np.uint8),
    )
    out_jsonl = tmp_path / "detections.jsonl"

    proc = subprocess.run(
        [
            str(cli_exe),
            "--model",
            str(onnx_path),
            "--meta",
            str(meta_path),
            "--source",
            "image",
            "--input",
            str(sample_bmp),
            "--output-jsonl",
            str(out_jsonl),
            "--quiet",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"b2_detect_cli.exe failed (rc={proc.returncode}): stdout={proc.stdout!r}, stderr={proc.stderr!r}"
    )
    assert out_jsonl.is_file()

    lines = [ln for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) >= 1

    det_schema = json.loads(
        (REPO_ROOT / "schemas" / "detection_output.schema.json").read_text(encoding="utf-8")
    )
    validator = jsonschema.Draft202012Validator(det_schema)
    for line in lines:
        record = json.loads(line)
        validator.validate(record)
        assert record["source_type"] == "image"
        assert record["image_size"] == [128, 128]

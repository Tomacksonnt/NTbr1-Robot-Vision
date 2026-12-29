"""Phase 4 tests for dataset/augmentations, trainer resume, evaluator, calibrator, ONNX export, remote backends, and CLI."""

from __future__ import annotations

import json
import sys
import tempfile
import zipfile
from pathlib import Path

import nbformat
import numpy as np
import onnx
import pytest
import torch
import yaml
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from python_trainer import cli  # noqa: E402
from python_trainer.b2_model import B2DetectionLoss, B2Detector  # noqa: E402
from python_trainer.remote import (  # noqa: E402
    ColabRemoteTrainer,
    KaggleRemoteTrainer,
    RemoteJobSpec,
    RemoteJobStatus,
    SshApiRemoteTrainer,
    redact_secrets,
    validate_remote_path,
)
from python_trainer.training import (  # noqa: E402
    B2DetectionDataset,
    B2OnnxExporter,
    B2Trainer,
    ThresholdCalibrator,
    TrainConfig,
    b2_collate_fn,
    check_quality_gates,
    compute_ap_coco101,
    evaluate_predictions,
    load_checkpoint_safely,
    mosaic_4,
    nms_postprocess,
)


def _create_mini_dataset(root: Path) -> Path:
    rng = np.random.default_rng(123)
    for split, n_pos, n_neg in [("train", 4, 2), ("val", 2, 1)]:
        img_dir = root / "images" / split
        lbl_dir = root / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for i in range(n_pos):
            arr = rng.integers(10, 40, size=(160, 160, 3), dtype=np.uint8)
            if i % 2 == 0:
                arr[30:90, 30:90] = (230, 30, 30)
                lbl = "0 0.375 0.375 0.375 0.375\n"
            else:
                arr[60:120, 70:130] = (30, 30, 230)
                lbl = "1 0.625 0.5625 0.375 0.375\n"
            Image.fromarray(arr).save(img_dir / f"pos_{i}.jpg", format="JPEG")
            (lbl_dir / f"pos_{i}.txt").write_text(lbl, encoding="utf-8")
        for j in range(n_neg):
            arr = rng.integers(0, 60, size=(160, 160, 3), dtype=np.uint8)
            Image.fromarray(arr).save(img_dir / f"neg_{j}.jpg", format="JPEG")
            (lbl_dir / f"neg_{j}.txt").write_text("", encoding="utf-8")

    data_yaml = root / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(root),
                "train": "images/train",
                "val": "images/val",
                "test": "images/val",
                "nc": 2,
                "names": {0: "red_cube", 1: "blue_box"},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return data_yaml


def test_dataset_mosaic_and_trainer_resume() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        data_yaml = _create_mini_dataset(tmp_path / "ds")
        ds = B2DetectionDataset(data_yaml, split="train", img_size=(160, 160), augment=True, mosaic_prob=1.0)
        assert len(ds) == 6

        # Test mosaic_4 including negative samples
        s_pos = (np.zeros((160, 160, 3), dtype=np.uint8), np.array([[0, 20, 20, 80, 80]], dtype=np.float32))
        s_neg = (np.zeros((160, 160, 3), dtype=np.uint8), np.zeros((0, 5), dtype=np.float32))
        m_img, m_boxes = mosaic_4([s_pos, s_neg, s_neg, s_neg], target_size=(160, 160))
        assert m_img.shape == (160, 160, 3)
        assert m_boxes.shape[1] == 5

        batch = b2_collate_fn([ds[0], ds[4]])
        assert batch["images"].shape == (2, 3, 160, 160)

        ds.close_mosaic()
        assert ds.mosaic_prob == 0.0

        # Smoke-train 2 epochs, save, then resume to epoch 3
        cfg_path = REPO_ROOT / "configs" / "models" / "b2net_n.yaml"
        model = B2Detector(cfg_path, num_classes=2)
        loss_fn = B2DetectionLoss(num_classes=2, reg_max=model.reg_max, strides=model.strides)
        run_dir = tmp_path / "run"
        trainer = B2Trainer(
            model,
            loss_fn,
            ds,
            val_dataset=B2DetectionDataset(data_yaml, split="val", img_size=(160, 160), augment=False),
            config=TrainConfig(
                epochs=2,
                batch_size=2,
                lr=1e-3,
                amp=False,
                close_mosaic_ratio=0.5,
                hard_neg_interval=1,
                device="cpu",
                output_dir=run_dir,
            ),
        )
        res = trainer.train()
        assert Path(res["last_checkpoint"]).exists()
        assert Path(res["best_checkpoint"]).exists()

        # Verify weights_only=True safe load
        ckpt = load_checkpoint_safely(res["last_checkpoint"])
        assert ckpt["epoch"] == 1

        # Resume for 1 more epoch (total 3)
        model2 = B2Detector(cfg_path, num_classes=2)
        loss_fn2 = B2DetectionLoss(num_classes=2, reg_max=model2.reg_max, strides=model2.strides)
        trainer2 = B2Trainer(
            model2,
            loss_fn2,
            ds,
            val_dataset=None,
            config=TrainConfig(epochs=3, batch_size=2, lr=1e-3, amp=False, device="cpu", output_dir=run_dir),
        )
        start_ep = trainer2.resume(res["last_checkpoint"])
        assert start_ep == 2
        res2 = trainer2.train(start_epoch=start_ep)
        assert len(res2["history"]) == 1


def test_evaluator_calibrator_and_onnx_exporter() -> None:
    # 1. COCO 101-point AP sanity
    ap = compute_ap_coco101(np.array([0.0, 0.5, 1.0]), np.array([1.0, 1.0, 1.0]))
    assert pytest.approx(ap, abs=1e-4) == 1.0

    # 2. NMS double suppression + evaluator metrics
    raw = np.zeros((4 + 2, 3), dtype=np.float32)
    raw[:, 0] = [100, 100, 60, 60, 0.92, 0.05]  # valid cls 0
    raw[:, 1] = [102, 101, 60, 60, 0.70, 0.02]  # dup cls 0 (suppressed)
    raw[:, 2] = [100, 100, 60, 60, 0.03, 0.85]  # agnostic dup cls 1 (suppressed)
    dets = nms_postprocess(raw, conf_thresholds={0: 0.5, 1: 0.5}, image_size=(320, 320))
    assert len(dets) == 1 and dets[0]["class_id"] == 0

    metrics = evaluate_predictions(
        predictions_by_image=[dets, []],
        ground_truths_by_image=[[{"class_id": 0, "bbox": [70, 70, 130, 130]}], []],
        num_classes=2,
    )
    assert metrics["empty_frame_fp_rate"] == 0.0
    assert metrics["precision"] >= 0.99
    passed, _ = check_quality_gates(
        {"mAP50": 0.95, "precision": 0.93, "empty_frame_fp_rate": 0.005}
    )
    assert passed is True

    # 3. Threshold calibrator
    cal = ThresholdCalibrator(target_precision=0.90, max_empty_fp_rate=0.01)
    raw_neg = np.zeros((6, 1), dtype=np.float32)
    raw_neg[:, 0] = [100, 100, 60, 60, 0.30, 0.10]  # low-conf FP on empty image
    cal_res = cal.calibrate(
        raw_preds_by_image=[raw, raw_neg],
        ground_truths_by_image=[[{"class_id": 0, "bbox": [70, 70, 130, 130]}], []],
        class_names=["red_cube", "blue_box"],
        image_size=(320, 320),
    )
    assert len(cal_res["classes_meta"]) == 2
    assert cal_res["classes_meta"][0]["conf_threshold"] > 0.30

    # 4. ONNX Exporter + schema validation + parity check
    cfg_path = REPO_ROOT / "configs" / "models" / "b2net_n.yaml"
    model = B2Detector(cfg_path, num_classes=2)
    exporter = B2OnnxExporter()
    with tempfile.TemporaryDirectory() as tmp:
        out_onnx = Path(tmp) / "model.onnx"
        out_meta = Path(tmp) / "model_meta.json"
        report = exporter.export(
            model,
            output_onnx_path=out_onnx,
            output_meta_path=out_meta,
            class_names=["red_cube", "blue_box"],
            input_size=(320, 320),
            precision="fp32",
            opset=17,
            classes_meta=cal_res["classes_meta"],
            parity_atol=1e-4,
        )
        onnx.checker.check_model(str(out_onnx))
        assert report["max_abs_diff"] < 1e-4
        assert out_meta.exists()
        meta = json.loads(out_meta.read_text(encoding="utf-8"))
        assert meta["output_format"] == "xywh_scores_transposed"


def test_remote_backends_and_cli_dry_run(monkeypatch: pytest.MonkeyPatch) -> None:
    assert redact_secrets("token=supersecret123", ["supersecret123"]) == "token=[REDACTED]"
    with pytest.raises(Exception):
        validate_remote_path("/tmp/ok; rm -rf /")
    with pytest.raises(Exception):
        validate_remote_path("/tmp/../etc/passwd")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        ds_dir = tmp_path / "ds"
        _create_mini_dataset(ds_dir)
        spec = RemoteJobSpec(
            job_id="b2-test-job",
            dataset_dir=ds_dir,
            model_config_path=REPO_ROOT / "configs" / "models" / "b2net_n.yaml",
            epochs=2,
            batch_size=2,
            img_size=(160, 160),
        )

        # 1. Kaggle backend mock lifecycle
        monkeypatch.setenv("KAGGLE_USERNAME", "demouser")
        monkeypatch.setenv("KAGGLE_KEY", "secret-kaggle-key-xyz")

        class _FakeKaggleClient:
            def __init__(self):
                self.calls = []

            def dataset_create_new(self, folder, public=False, quiet=True, dir_mode="zip"):
                self.calls.append("dataset_create_new")

            def kernels_push(self, folder):
                self.calls.append("kernels_push")

            def kernels_status(self, kernel_id):
                return {"status": "complete"}

            def kernels_output(self, kernel_id, path, force=True, quiet=True):
                out_dir = Path(path)
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / "model.onnx").write_bytes(b"ONNX")
                (out_dir / "model_meta.json").write_text("{}", encoding="utf-8")
                (out_dir / "eval_report.json").write_text('{"mAP50": 0.95}', encoding="utf-8")

        fake_client = _FakeKaggleClient()
        k_trainer = KaggleRemoteTrainer(
            {
                "username_env": "KAGGLE_USERNAME",
                "key_env": "KAGGLE_KEY",
                "dataset_slug_prefix": "b2-dataset",
                "kernel_slug_prefix": "b2-train",
                "is_private": True,
                "enable_gpu": True,
            },
            api_client=fake_client,
        )
        arts = k_trainer.run_full_lifecycle(spec, tmp_path / "k_work", tmp_path / "k_out", poll_interval_s=0.0)
        assert arts.onnx_path is not None and arts.onnx_path.exists()
        assert "dataset_create_new" in fake_client.calls
        assert "kernels_push" in fake_client.calls

        # 2. Google Colab backend notebook v4 validation + Drive sync watcher
        drive_dir = tmp_path / "gdrive"
        c_trainer = ColabRemoteTrainer({"notebook_name": "b2_colab_train.ipynb"}, drive_sync_dir=drive_dir)
        bundle = c_trainer.prepare_bundle(spec, tmp_path / "c_work")
        assert bundle.exists()
        nb = nbformat.read(tmp_path / "c_work" / "b2_colab_train.ipynb", as_version=4)
        nbformat.validate(nb)
        nb_text = "\n".join(cell["source"] for cell in nb["cells"])
        assert "weights_only=True" in nb_text
        assert "last.pt" in nb_text

        job_id = c_trainer.submit_job(bundle, spec)
        assert c_trainer.poll_status(job_id) == RemoteJobStatus.PENDING
        out_job = drive_dir / "jobs" / job_id / "output"
        out_job.mkdir(parents=True, exist_ok=True)
        (out_job / "model.onnx").write_bytes(b"ONNX")
        (out_job / "model_meta.json").write_text("{}", encoding="utf-8")
        (out_job / "DONE.flag").write_text("ok", encoding="utf-8")
        assert c_trainer.poll_status(job_id) == RemoteJobStatus.SUCCEEDED
        c_arts = c_trainer.fetch_artifacts(job_id, tmp_path / "c_out")
        assert c_arts.onnx_path is not None and c_arts.onnx_path.exists()

        # 3. SSH/API Trainer validation
        s_trainer = SshApiRemoteTrainer(
            {"mode": "ssh", "remote_work_dir": "/var/tmp/b2_jobs", "known_hosts_check": True}
        )
        assert isinstance(s_trainer, SshApiRemoteTrainer)

        # 4. CLI --dry-run across all 3 profiles
        for profile in ["kaggle_gpu", "colab_drive", "linux_ssh_api"]:
            monkeypatch.setenv("B2_COLAB_DRIVE_DIR", str(tmp_path / f"drive_{profile}"))
            rc = cli.main(
                [
                    "expand",
                    "--classes",
                    "red_cube",
                    "blue_box",
                    "--profile",
                    profile,
                    "--profiles-file",
                    str(REPO_ROOT / "configs" / "remote_profiles.example.yaml"),
                    "--scale",
                    "n",
                    "--output-dir",
                    str(tmp_path / f"cli_{profile}"),
                    "--dry-run",
                ]
            )
            assert rc == 0

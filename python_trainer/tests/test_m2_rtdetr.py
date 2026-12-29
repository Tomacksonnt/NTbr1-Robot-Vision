"""Black-box acceptance and regression tests for Milestone 2:
- RT-DETR (`HybridEncoder` + `RTDETRDecoder` + `B2RTDETRDetector`)
- Training dict forward + `RTDETRSimpleLoss` backward gradient step
- Eval/export `(B, 4 + C, Q)` NMS-free ONNX export & ORT parity
- C++20 `b2_detect_cli.exe --source image` end-to-end JSONL verification
"""

from __future__ import annotations

import inspect
import json
import subprocess
import sys
from pathlib import Path

import jsonschema
import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from python_trainer.b2_model.rtdetr import B2RTDETRDetector  # noqa: E402
from python_trainer.b2_model.rtdetr_decoder import RTDETRDecoder, RTDETRSimpleLoss  # noqa: E402
from python_trainer.b2_model.rtdetr_encoder import HybridEncoder  # noqa: E402
from python_trainer.training import B2OnnxExporter  # noqa: E402

RTDETR_CFG = REPO_ROOT / "configs" / "models" / "b2_rtdetr_s.yaml"
PREBUILT_RTDETR_ONNX = REPO_ROOT / "models" / "rtdetr" / "rtdetr_s.onnx"
PREBUILT_RTDETR_META = REPO_ROOT / "models" / "rtdetr" / "rtdetr_s_meta.json"
CLI_EXE = REPO_ROOT / "build" / "cpp_runtime" / "b2_detect_cli.exe"
MODEL_META_SCHEMA = REPO_ROOT / "schemas" / "model_meta.schema.json"
DET_OUTPUT_SCHEMA = REPO_ROOT / "schemas" / "detection_output.schema.json"


def _make_tabletop_sample_rgb(height: int = 320, width: int = 320) -> np.ndarray:
    """Create a deterministic tabletop RGB scene matching simple robot objects."""
    img = np.full((height, width, 3), 38, dtype=np.uint8)
    # Gray distractor stripe
    img[20:42, 25:90] = (95, 95, 95)
    # Red cube
    y1, y2 = int(height * 0.25), int(height * 0.55)
    x1, x2 = int(width * 0.18), int(width * 0.45)
    img[y1:y2, x1:x2] = (235, 35, 35)
    # Green block
    gy1, gy2 = int(height * 0.45), int(height * 0.75)
    gx1, gx2 = int(width * 0.55), int(width * 0.82)
    img[gy1:gy2, gx1:gx2] = (35, 225, 45)
    return img


def _compute_simple_loss(
    loss_fn: RTDETRSimpleLoss,
    outputs: dict,
    batch_size: int,
) -> torch.Tensor:
    """Invoke RTDETRSimpleLoss using either (outputs, targets_list) or tensor-packed args."""
    sig = inspect.signature(loss_fn.forward)
    params = [
        p
        for p in sig.parameters.values()
        if p.name != "self"
    ]
    if len(params) <= 2:
        targets = [
            {
                "labels": torch.tensor([0], dtype=torch.long),
                "boxes": torch.tensor([[0.5, 0.5, 0.25, 0.25]], dtype=torch.float32),
            }
            for _ in range(batch_size)
        ]
        res = loss_fn(outputs, targets)
    else:
        gt_labels = torch.zeros((batch_size, 1, 1), dtype=torch.long)
        gt_bboxes = torch.tensor([[[0.5, 0.5, 0.25, 0.25]]] * batch_size, dtype=torch.float32)
        mask_gt = torch.ones((batch_size, 1, 1), dtype=torch.bool)
        res = loss_fn(outputs, gt_labels, gt_bboxes, mask_gt)

    if isinstance(res, tuple):
        return res[0]
    if isinstance(res, dict):
        return res.get("loss", sum(res.values()))
    return res


def test_hybrid_encoder_and_decoder_modules() -> None:
    encoder = HybridEncoder(in_channels=(128, 256, 512), hidden_dim=128, num_heads=4, dim_feedforward=256).eval()
    decoder = RTDETRDecoder(num_classes=3, hidden_dim=128, num_queries=50, num_decoder_layers=2).eval()

    p3 = torch.randn(2, 128, 40, 40)
    p4 = torch.randn(2, 256, 20, 20)
    p5 = torch.randn(2, 512, 10, 10)
    with torch.no_grad():
        s3, s4, s5 = encoder((p3, p4, p5))
    assert s3.shape == (2, 128, 40, 40)
    assert s4.shape == (2, 128, 20, 20)
    assert s5.shape == (2, 128, 10, 10)

    decoder.set_export_mode(True)
    with torch.no_grad():
        out = decoder([s3, s4, s5])
    assert out.shape == (2, 7, 50)
    assert torch.isfinite(out).all()


def test_rtdetr_training_forward_and_backward_step() -> None:
    assert RTDETR_CFG.is_file(), f"Missing RT-DETR config: {RTDETR_CFG}"
    num_classes = 3
    model = B2RTDETRDetector(RTDETR_CFG, num_classes=num_classes)
    model.set_export_mode(False)
    model.train()

    x = torch.randn(2, 3, 320, 320)
    outputs = model(x)
    assert isinstance(outputs, dict)
    for key in ("pred_logits", "pred_boxes", "enc_logits", "enc_boxes", "aux_outputs"):
        assert key in outputs, f"Missing training output key: {key}"

    pred_logits = outputs["pred_logits"]
    pred_boxes = outputs["pred_boxes"]
    enc_logits = outputs["enc_logits"]
    enc_boxes = outputs["enc_boxes"]
    aux_outputs = outputs["aux_outputs"]

    assert pred_logits.ndim == 3 and pred_logits.shape[0] == 2 and pred_logits.shape[2] == num_classes
    q = pred_logits.shape[1]
    assert pred_boxes.shape == (2, q, 4)
    assert enc_logits.ndim == 3 and enc_logits.shape[0] == 2 and enc_logits.shape[2] == num_classes
    assert enc_boxes.shape == (2, enc_logits.shape[1], 4)
    assert isinstance(aux_outputs, list) and len(aux_outputs) >= 1
    assert torch.isfinite(pred_logits).all() and torch.isfinite(pred_boxes).all()
    assert (pred_boxes >= 0.0).all() and (pred_boxes <= 1.0).all()
    assert (enc_boxes >= 0.0).all() and (enc_boxes <= 1.0).all()

    loss_fn = RTDETRSimpleLoss(num_classes=num_classes)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    optimizer.zero_grad()
    loss = _compute_simple_loss(loss_fn, outputs, batch_size=2)
    assert torch.isfinite(loss) and loss.item() > 0.0
    loss.backward()

    grad_norms = [
        float(p.grad.detach().abs().sum().item())
        for p in model.parameters()
        if p.requires_grad and p.grad is not None
    ]
    assert len(grad_norms) > 0, "Expected non-empty parameter gradients after backward()"
    assert all(np.isfinite(g) for g in grad_norms)
    assert sum(grad_norms) > 0.0, "Expected non-zero gradients after backward()"
    optimizer.step()


@pytest.mark.parametrize("img_size", [320, 640])
def test_rtdetr_eval_export_shape_and_onnx_parity(tmp_path: Path, img_size: int) -> None:
    num_classes = 3
    model = B2RTDETRDetector(RTDETR_CFG, num_classes=num_classes)
    assert model.nms_enabled is False
    assert model.output_format == "xywh_scores_transposed"

    model.eval().fuse().set_export_mode(True)
    x = torch.randn(1, 3, img_size, img_size)
    with torch.no_grad():
        pt_out = model(x)

    assert isinstance(pt_out, torch.Tensor)
    assert pt_out.ndim == 3 and pt_out.shape[0] == 1 and pt_out.shape[1] == 4 + num_classes
    assert pt_out.shape[2] >= 50
    assert torch.isfinite(pt_out).all()
    # Scores rows (post-sigmoid) must lie in [0, 1]
    scores = pt_out[:, 4:, :]
    assert (scores >= 0.0).all() and (scores <= 1.0).all()

    if img_size == 320:
        onnx_path = tmp_path / "rtdetr_test.onnx"
        meta_path = tmp_path / "rtdetr_test_meta.json"
        exporter = B2OnnxExporter(schema_path=MODEL_META_SCHEMA)
        report = exporter.export(
            model,
            output_onnx_path=onnx_path,
            output_meta_path=meta_path,
            class_names=["red_cube", "green_block", "blue_ball"],
            input_size=(img_size, img_size),
            precision="fp32",
            opset=17,
            parity_atol=5e-4,
        )
        assert report["max_abs_diff"] < 5e-4
        onnx.checker.check_model(str(onnx_path))

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        schema = json.loads(MODEL_META_SCHEMA.read_text(encoding="utf-8"))
        jsonschema.Draft202012Validator(schema).validate(meta)
        assert meta["nms_enabled"] is False
        assert meta["output_format"] == "xywh_scores_transposed"

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        inp = sess.get_inputs()[0]
        ort_out = sess.run(None, {inp.name: x.numpy()})[0]
        assert ort_out.shape == tuple(pt_out.shape)
        max_abs_diff = float(np.max(np.abs(pt_out.numpy() - ort_out)))
        assert max_abs_diff < 5e-4


def test_rtdetr_prebuilt_cpp_cli_end_to_end(tmp_path: Path) -> None:
    assert CLI_EXE.is_file(), f"Missing compiled C++ CLI: {CLI_EXE}"
    assert PREBUILT_RTDETR_ONNX.is_file(), f"Missing prebuilt RT-DETR ONNX: {PREBUILT_RTDETR_ONNX}"
    assert PREBUILT_RTDETR_META.is_file(), f"Missing prebuilt RT-DETR meta: {PREBUILT_RTDETR_META}"

    meta = json.loads(PREBUILT_RTDETR_META.read_text(encoding="utf-8"))
    meta_schema = json.loads(MODEL_META_SCHEMA.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator(meta_schema).validate(meta)
    assert meta["nms_enabled"] is False

    in_h, in_w = int(meta["input_shape"][2]), int(meta["input_shape"][3])
    sample_rgb = _make_tabletop_sample_rgb(height=in_h, width=in_w)
    sample_bmp = tmp_path / "rtdetr_sample.bmp"
    Image.fromarray(sample_rgb, mode="RGB").save(sample_bmp, format="BMP")

    out_jsonl = tmp_path / "rtdetr_out.jsonl"
    proc = subprocess.run(
        [
            str(CLI_EXE),
            "--model",
            str(PREBUILT_RTDETR_ONNX),
            "--meta",
            str(PREBUILT_RTDETR_META),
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
    assert proc.returncode == 0, f"b2_detect_cli.exe failed: stdout={proc.stdout!r}, stderr={proc.stderr!r}"
    assert out_jsonl.is_file()

    lines = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 1
    det_schema = json.loads(DET_OUTPUT_SCHEMA.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator(det_schema).validate(lines[0])
    assert lines[0]["source_type"] == "image"
    assert len(lines[0]["detections"]) >= 1, f"Expected non-empty RT-DETR C++ detections, got: {lines[0]}"

"""Phase 2 unit and ONNX export verification tests for B2-Net PyTorch architecture."""

from __future__ import annotations

import inspect
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from python_trainer.b2_model import (  # noqa: E402
    C2PSA,
    C3k2,
    SPPF,
    Attention,
    B2Backbone,
    B2DetectionLoss,
    B2Detector,
    B2PanFpnNeck,
    Bottleneck,
    ConvBNAct,
    DWConv,
    TaskAlignedAssigner,
)


def _export_onnx_opset17(model: torch.nn.Module, dummy: torch.Tensor, path: Path) -> None:
    kwargs: dict = {
        "opset_version": 17,
        "do_constant_folding": True,
        "input_names": ["x"],
        "output_names": ["y"],
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False
    torch.onnx.export(model, dummy, str(path), **kwargs)


def test_conv_bn_act_fuse_accuracy() -> None:
    torch.manual_seed(0)
    block = ConvBNAct(32, 32, k=3, s=1)
    # Populate non-trivial running stats
    for _ in range(3):
        _ = block(torch.randn(4, 32, 16, 16))
    block.eval()
    x = torch.randn(2, 32, 64, 64)
    with torch.no_grad():
        y_before = block(x)
        block.fuse_conv_bn()
        y_after = block(x)
    assert y_before.shape == (2, 32, 64, 64)
    assert (y_before - y_after).abs().max().item() < 1e-5

    dw = DWConv(32, 32, k=3, s=1)
    bn = Bottleneck(32, 32, shortcut=True)
    assert dw(x).shape == (2, 32, 64, 64)
    assert bn(x).shape == (2, 32, 64, 64)


def test_blocks_onnx_export_and_c2psa_backward() -> None:
    x = torch.randn(1, 64, 20, 20, requires_grad=True)
    c3k2 = C3k2(64, 64, n=2, c3k=True).eval()
    sppf = SPPF(64, 64, k=5).eval()
    c2psa = C2PSA(64, 64, n=2).train()
    attn = Attention(64, num_heads=4)

    # Check backward has no NaN on C2PSA
    out = c2psa(x)
    out.sum().backward()
    assert torch.isfinite(x.grad).all()
    assert attn(torch.randn(1, 64, 10, 10)).shape == (1, 64, 10, 10)

    c2psa.eval()
    with tempfile.TemporaryDirectory() as tmp:
        for name, mod in [("c3k2", c3k2), ("sppf", sppf), ("c2psa", c2psa)]:
            out_path = Path(tmp) / f"{name}.onnx"
            _export_onnx_opset17(mod, torch.randn(1, 64, 20, 20), out_path)
            onnx.checker.check_model(str(out_path))


@pytest.mark.parametrize("scale", ["n", "s", "m", "l"])
def test_backbone_neck_all_scales(scale: str) -> None:
    cfg_path = REPO_ROOT / "configs" / "models" / f"b2net_{scale}.yaml"
    backbone = B2Backbone(cfg_path).eval()
    neck = B2PanFpnNeck(backbone.out_channels, cfg_path).eval()
    x = torch.randn(1, 3, 320 if scale == "n" else 640, 320 if scale == "n" else 640)
    with torch.no_grad():
        p3, p4, p5 = backbone(x)
        n3, n4, n5 = neck((p3, p4, p5))
    h, w = x.shape[-2:]
    assert p3.shape[-2:] == (h // 8, w // 8)
    assert p4.shape[-2:] == (h // 16, w // 16)
    assert p5.shape[-2:] == (h // 32, w // 32)
    assert (n3.shape[1], n4.shape[1], n5.shape[1]) == neck.out_channels


@pytest.mark.parametrize("img_size,expected_anchors", [(320, 2100), (640, 8400)])
def test_detector_export_shapes_and_ort_parity(img_size: int, expected_anchors: int) -> None:
    cfg_path = REPO_ROOT / "configs" / "models" / "b2net_n.yaml"
    num_classes = 3
    model = B2Detector(cfg_path, num_classes=num_classes).eval().fuse().set_export_mode(True)
    x = torch.randn(1, 3, img_size, img_size)
    with torch.no_grad():
        pt_out = model(x)
    assert pt_out.shape == (1, 4 + num_classes, expected_anchors)

    with tempfile.TemporaryDirectory() as tmp:
        onnx_path = Path(tmp) / f"b2net_n_{img_size}.onnx"
        _export_onnx_opset17(model, x, onnx_path)
        onnx.checker.check_model(str(onnx_path))
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        ort_out = sess.run(None, {"x": x.numpy()})[0]
        assert ort_out.shape == (1, 4 + num_classes, expected_anchors)
        max_diff = float(np.max(np.abs(pt_out.numpy() - ort_out)))
        assert max_diff < 1e-4, f"Parity mismatch: {max_diff}"


def test_assigner_and_loss_negative_only_and_overfit() -> None:
    cfg_path = REPO_ROOT / "configs" / "models" / "b2net_n.yaml"
    num_classes = 2
    model = B2Detector(cfg_path, num_classes=num_classes).train()
    loss_fn = B2DetectionLoss(num_classes=num_classes, reg_max=model.reg_max, strides=model.strides)

    # 1. Assigner on negative-only batch (0 GT)
    assigner = TaskAlignedAssigner(topk=10, num_classes=num_classes)
    _, _, t_scores, fg_mask, _ = assigner(
        pd_scores=torch.rand(2, 2100, num_classes),
        pd_bboxes=torch.rand(2, 2100, 4) * 320.0,
        anc_points=torch.rand(2100, 2) * 320.0,
        gt_labels=torch.zeros(2, 0, 1, dtype=torch.long),
        gt_bboxes=torch.zeros(2, 0, 4),
        mask_gt=torch.zeros(2, 0, 1, dtype=torch.bool),
    )
    assert t_scores.shape == (2, 2100, num_classes)
    assert fg_mask.sum().item() == 0

    # 2. Loss on negative-only batch with hard-negative flag
    imgs_neg = torch.randn(2, 3, 160, 160)
    feats_neg = model(imgs_neg)
    loss_neg, parts_neg = loss_fn(
        feats_neg,
        gt_labels=torch.zeros(2, 0, 1, dtype=torch.long),
        gt_bboxes=torch.zeros(2, 0, 4),
        mask_gt=torch.zeros(2, 0, 1, dtype=torch.bool),
        is_hard_negative=torch.tensor([True, False]),
    )
    assert torch.isfinite(loss_neg)
    assert parts_neg["box"].item() == 0.0

    # 3. Overfit 2 synthetic images for 30 steps -> loss drops > 70%
    torch.manual_seed(42)
    model_of = B2Detector(cfg_path, num_classes=num_classes).train()
    opt = torch.optim.AdamW(model_of.parameters(), lr=3e-3)
    imgs = torch.zeros(2, 3, 160, 160)
    imgs[0, 0, 40:100, 40:100] = 1.0  # red square
    imgs[1, 2, 50:120, 60:130] = 1.0  # blue rectangle
    gt_labels = torch.tensor([[[0]], [[1]]], dtype=torch.long)
    gt_bboxes = torch.tensor(
        [[[40.0, 40.0, 100.0, 100.0]], [[60.0, 50.0, 130.0, 120.0]]],
        dtype=torch.float32,
    )
    mask_gt = torch.ones(2, 1, 1, dtype=torch.bool)

    losses: list[float] = []
    for _ in range(30):
        opt.zero_grad()
        feats = model_of(imgs)
        total, _ = loss_fn(feats, gt_labels, gt_bboxes, mask_gt)
        total.backward()
        torch.nn.utils.clip_grad_norm_(model_of.parameters(), 10.0)
        opt.step()
        losses.append(float(total.item()))

    assert losses[-1] < losses[0] * 0.30, f"Expected >70% drop, got {losses[0]:.4f} -> {losses[-1]:.4f}"

"""End-to-end B2 RT-DETR detector (Backbone + HybridEncoder + RTDETRDecoder) and calibration helper."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import torch
import torch.nn as nn

from .backbone import B2Backbone, load_model_config
from .blocks import ConvBNAct
from .rtdetr_decoder import RTDETRDecoder, RTDETRSimpleLoss
from .rtdetr_encoder import HybridEncoder

__all__ = [
    "DEFAULT_RTDETR_TABLETOP_CLASSES",
    "B2RTDETRDetector",
    "generate_synthetic_tabletop_batch",
    "calibrate_and_export_rtdetr",
]

DEFAULT_RTDETR_TABLETOP_CLASSES: list[str] = [
    "red_cube",
    "blue_box",
    "green_cylinder",
    "yellow_cup",
]


class B2RTDETRDetector(nn.Module):
    """End-to-end NMS-free RT-DETR object detector built on B2Backbone."""

    def __init__(
        self,
        config: dict[str, Any] | str | Path,
        num_classes: int,
        in_channels: int = 3,
    ) -> None:
        super().__init__()
        cfg = load_model_config(config)
        self.config: dict[str, Any] = cfg

        scales_cfg = cfg["scales"]
        enc_cfg = cfg.get("encoder", {})
        dec_cfg = cfg.get("decoder", {})

        self.num_classes: int = int(num_classes)
        self.model_name: str = f"b2_rtdetr_{scales_cfg['name']}"
        self.nms_enabled: bool = False
        self.output_format: str = "xywh_scores_transposed"
        self.strides: tuple[int, ...] = tuple(
            int(s) for s in dec_cfg.get("strides", (8, 16, 32))
        )

        raw_input_size = scales_cfg.get("default_input_size", (640, 640))
        self.default_input_size: tuple[int, int] = (
            int(raw_input_size[0]),
            int(raw_input_size[1]),
        )

        self.backbone = B2Backbone(cfg, in_channels=in_channels)
        if len(self.backbone.out_channels) != 3:
            raise ValueError(
                f"Expected 3 backbone output feature levels, got {len(self.backbone.out_channels)}."
            )
        backbone_channels: tuple[int, int, int] = (
            self.backbone.out_channels[0],
            self.backbone.out_channels[1],
            self.backbone.out_channels[2],
        )

        hidden_dim = int(enc_cfg.get("hidden_dim", 256))
        self.encoder = HybridEncoder(
            in_channels=backbone_channels,
            hidden_dim=hidden_dim,
            num_heads=int(enc_cfg.get("num_heads", 8)),
            dim_feedforward=int(enc_cfg.get("dim_feedforward", 512)),
            num_encoder_layers=int(enc_cfg.get("num_encoder_layers", 1)),
            depth_multiple=float(scales_cfg.get("depth_multiple", 0.5)),
        )
        self.decoder = RTDETRDecoder(
            num_classes=self.num_classes,
            hidden_dim=hidden_dim,
            num_queries=int(dec_cfg.get("num_queries", 300)),
            num_heads=int(dec_cfg.get("num_heads", 8)),
            num_decoder_layers=int(dec_cfg.get("num_decoder_layers", 3)),
            dim_feedforward=int(dec_cfg.get("dim_feedforward", 512)),
            strides=self.strides,
        )

    def forward(self, x: torch.Tensor) -> dict[str, Any] | torch.Tensor:
        """Run forward pass through backbone, HybridEncoder, and RTDETRDecoder."""
        feats = self.backbone(x)
        enc_feats = self.encoder(feats)
        return self.decoder(enc_feats)

    def set_export_mode(self, enabled: bool = True) -> "B2RTDETRDetector":
        """Toggle ONNX export mode on the RT-DETR decoder."""
        self.decoder.export_mode = bool(enabled)
        return self

    def fuse(self) -> "B2RTDETRDetector":
        """Fuse Conv2d and BatchNorm2d layers in-place across all ConvBNAct blocks."""
        for m in self.modules():
            if isinstance(m, ConvBNAct):
                m.fuse_conv_bn()
        return self


def _letterbox_bgr_to_nchw(
    image_bgr: np.ndarray,
    target_h: int = 640,
    target_w: int = 640,
) -> tuple[np.ndarray, float, int, int]:
    """Letterbox a BGR uint8 image to ``(3, H, W)`` float32 RGB ``[0, 1]``."""
    orig_h, orig_w = image_bgr.shape[:2]
    scale = min(target_w / float(orig_w), target_h / float(orig_h))
    new_w = max(1, min(target_w, int(round(orig_w * scale))))
    new_h = max(1, min(target_h, int(round(orig_h * scale))))
    pad_x = (target_w - new_w) // 2
    pad_y = (target_h - new_h) // 2

    resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((target_h, target_w, 3), 114, dtype=np.uint8)
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized

    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    chw = np.transpose(rgb, (2, 0, 1))
    return chw, scale, pad_x, pad_y


def _draw_tabletop_sample(
    rng: np.random.Generator,
    orig_w: int = 640,
    orig_h: int = 480,
    num_objects: int | None = None,
) -> tuple[np.ndarray, list[int], list[list[float]]]:
    """Synthesize a tabletop RGB-D style BGR scene with labeled colored objects."""
    img = np.zeros((orig_h, orig_w, 3), dtype=np.uint8)
    dark_mode = bool(rng.random() < 0.45)

    if dark_mode:
        bg_val = int(rng.integers(25, 58))
        img[:, :] = (bg_val, bg_val, bg_val)
        horizon_y = int(rng.integers(int(orig_h * 0.12), int(orig_h * 0.22)))
        # Optional neutral gray distractor stripe
        if rng.random() < 0.85:
            gx1 = int(rng.integers(15, max(20, orig_w // 4)))
            gy1 = int(rng.integers(10, max(15, horizon_y)))
            gw = int(rng.integers(45, 110))
            gh = int(rng.integers(16, 36))
            gray_v = int(rng.integers(80, 125))
            cv2.rectangle(img, (gx1, gy1), (min(orig_w - 1, gx1 + gw), min(orig_h - 1, gy1 + gh)), (gray_v, gray_v, gray_v), -1)
    else:
        # Wall + tabletop background
        horizon_y = int(rng.integers(int(orig_h * 0.14), int(orig_h * 0.28)))
        wall_bgr = rng.integers(170, 225, size=3, dtype=np.int32)
        table_bgr = rng.integers(110, 195, size=3, dtype=np.int32)
        img[:horizon_y, :] = np.clip(wall_bgr, 0, 255).astype(np.uint8)

        # Subtle vertical shading on tabletop
        yy = np.linspace(0.92, 1.08, orig_h - horizon_y, dtype=np.float32)[:, None, None]
        table_patch = np.clip(table_bgr[None, None, :] * yy, 0, 255).astype(np.uint8)
        img[horizon_y:, :] = table_patch
        cv2.line(img, (0, horizon_y), (orig_w, horizon_y), (90, 90, 90), 2)

        # Light background noise
        noise = rng.normal(0.0, 2.5, size=img.shape)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # Class color prototypes in BGR:
    # 0: red_cube, 1: blue_box, 2: green_cylinder, 3: yellow_cup
    class_bgr_ranges = [
        ((15, 55), (15, 65), (175, 245)),   # red_cube
        ((175, 245), (35, 110), (15, 65)),  # blue_box
        ((20, 80), (155, 230), (20, 80)),   # green_cylinder
        ((15, 65), (180, 240), (185, 245)), # yellow_cup
    ]

    if num_objects is None:
        num_objects = int(rng.integers(2, 5))

    labels: list[int] = []
    boxes_xyxy: list[list[float]] = []

    chosen_classes = rng.choice(4, size=min(num_objects, 4), replace=False)
    for cls_id in chosen_classes:
        cls_int = int(cls_id)
        bw = int(rng.integers(68, 138))
        bh = int(rng.integers(64, 132))
        for _ in range(25):
            x1 = int(rng.integers(32, max(33, orig_w - bw - 32)))
            y1 = int(rng.integers(max(horizon_y + 16, 90), max(horizon_y + 17, orig_h - bh - 24)))
            x2 = x1 + bw
            y2 = y1 + bh
            overlaps = False
            for bx1, by1, bx2, by2 in boxes_xyxy:
                ix1 = max(x1 - 12, bx1)
                iy1 = max(y1 - 12, by1)
                ix2 = min(x2 + 12, bx2)
                iy2 = min(y2 + 12, by2)
                if ix2 > ix1 and iy2 > iy1:
                    overlaps = True
                    break
            if not overlaps:
                break
        else:
            continue

        b_rng, g_rng, r_rng = class_bgr_ranges[cls_int]
        color = (
            int(rng.integers(b_rng[0], b_rng[1] + 1)),
            int(rng.integers(g_rng[0], g_rng[1] + 1)),
            int(rng.integers(r_rng[0], r_rng[1] + 1)),
        )
        dark_edge = tuple(max(0, c - 45) for c in color)
        light_face = tuple(min(255, c + 30) for c in color)

        # Shadow underneath object
        cv2.ellipse(
            img,
            ((x1 + x2) // 2 + 4, y2 + 3),
            (max(8, bw // 2), max(4, bh // 8)),
            0.0,
            0.0,
            360.0,
            (65, 65, 65),
            -1,
        )

        if cls_int in (0, 1):
            # 3D-ish cube/box face + top highlight
            cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
            cv2.rectangle(img, (x1, y1), (x2, y1 + max(8, bh // 5)), light_face, -1)
            cv2.rectangle(img, (x1, y1), (x2, y2), dark_edge, 2)
        elif cls_int == 2:
            # Cylinder / bottle silhouette
            cv2.rectangle(img, (x1, y1 + bh // 6), (x2, y2 - bh // 8), color, -1)
            cv2.ellipse(
                img,
                ((x1 + x2) // 2, y1 + bh // 6),
                (bw // 2, max(6, bh // 7)),
                0.0,
                0.0,
                360.0,
                light_face,
                -1,
            )
            cv2.ellipse(
                img,
                ((x1 + x2) // 2, y2 - bh // 8),
                (bw // 2, max(6, bh // 7)),
                0.0,
                0.0,
                180.0,
                dark_edge,
                2,
            )
        else:
            # Cup / tapered block
            pts = np.array(
                [
                    [x1, y1],
                    [x2, y1],
                    [x2 - max(4, bw // 10), y2],
                    [x1 + max(4, bw // 10), y2],
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(img, [pts], color)
            cv2.ellipse(
                img,
                ((x1 + x2) // 2, y1 + 4),
                (bw // 2, max(5, bh // 8)),
                0.0,
                0.0,
                360.0,
                light_face,
                -1,
            )
            cv2.polylines(img, [pts], True, dark_edge, 2)

        labels.append(cls_int)
        boxes_xyxy.append([float(x1), float(y1), float(x2), float(y2)])

    return img, labels, boxes_xyxy


def generate_synthetic_tabletop_batch(
    batch_size: int = 4,
    input_size: tuple[int, int] = (640, 640),
    seed: int = 2026,
    max_boxes: int = 6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate deterministic letterboxed tabletop training batch for RT-DETR calibration."""
    rng = np.random.default_rng(seed)
    target_h, target_w = int(input_size[0]), int(input_size[1])

    imgs_nchw = np.zeros((batch_size, 3, target_h, target_w), dtype=np.float32)
    gt_labels = torch.zeros((batch_size, max_boxes), dtype=torch.long)
    gt_boxes = torch.zeros((batch_size, max_boxes, 4), dtype=torch.float32)
    mask_gt = torch.zeros((batch_size, max_boxes), dtype=torch.bool)

    for b in range(batch_size):
        # Mix 640x480 tabletop scenes (matching sample_assets) and 640x640 scenes
        src_h = 480 if (b % 2 == 0) else 640
        src_w = 640
        bgr, labels, boxes = _draw_tabletop_sample(rng, orig_w=src_w, orig_h=src_h)
        chw, scale, pad_x, pad_y = _letterbox_bgr_to_nchw(bgr, target_h, target_w)
        imgs_nchw[b] = chw

        for j, (lbl, (x1, y1, x2, y2)) in enumerate(zip(labels, boxes)):
            if j >= max_boxes:
                break
            cx = ((x1 + x2) * 0.5 * scale + pad_x) / float(target_w)
            cy = ((y1 + y2) * 0.5 * scale + pad_y) / float(target_h)
            bw = ((x2 - x1) * scale) / float(target_w)
            bh = ((y2 - y1) * scale) / float(target_h)
            gt_labels[b, j] = int(lbl)
            gt_boxes[b, j] = torch.tensor([cx, cy, bw, bh], dtype=torch.float32)
            mask_gt[b, j] = True

    return torch.from_numpy(imgs_nchw), gt_labels, gt_boxes, mask_gt


def calibrate_and_export_rtdetr(
    config_path: str | Path = "configs/models/b2_rtdetr_s.yaml",
    output_onnx_path: str | Path = "models/rtdetr/rtdetr_s.onnx",
    output_meta_path: str | Path = "models/rtdetr/rtdetr_s_meta.json",
    output_ckpt_path: str | Path | None = "models/rtdetr/rtdetr_s.pt",
    class_names: Sequence[str] | None = None,
    steps: int = 42,
    batch_size: int = 4,
    lr: float = 5e-4,
    seed: int = 2026,
    input_size: tuple[int, int] = (640, 640),
) -> dict[str, Any]:
    """Deterministically calibrate a demo RT-DETR model on tabletop scenes and export ONNX."""
    from python_trainer.training.exporter import B2OnnxExporter

    torch.manual_seed(seed)
    classes = list(class_names) if class_names is not None else list(DEFAULT_RTDETR_TABLETOP_CLASSES)
    num_classes = len(classes)

    model = B2RTDETRDetector(config_path, num_classes=num_classes).train()
    for mod in model.modules():
        if isinstance(mod, nn.BatchNorm2d):
            mod.momentum = 0.25

    loss_fn = RTDETRSimpleLoss(
        num_classes=num_classes,
        cls_weight=2.5,
        focal_alpha=0.5,
        focal_gamma=1.0,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    loss_history: list[float] = []
    total_steps = max(1, int(steps))
    warmup_steps = max(1, (total_steps * 3) // 4)
    for step in range(total_steps):
        if step < warmup_steps:
            step_size = (320, 320)
            step_bs = int(batch_size)
        else:
            step_size = input_size
            step_bs = max(1, int(batch_size) // 2)

        imgs, gt_labels, gt_boxes, mask_gt = generate_synthetic_tabletop_batch(
            batch_size=step_bs,
            input_size=step_size,
            seed=seed + (step % 12),
        )
        optimizer.zero_grad()
        outputs = model(imgs)
        assert isinstance(outputs, dict)
        loss, _ = loss_fn(outputs, gt_labels, gt_boxes, mask_gt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        loss_history.append(float(loss.item()))

    model.eval()
    if output_ckpt_path is not None:
        ckpt_path = Path(output_ckpt_path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model": model.state_dict(),
                "class_names": classes,
                "config_path": str(config_path),
                "input_size": list(input_size),
                "nms_enabled": False,
                "output_format": "xywh_scores_transposed",
                "seed": int(seed),
            },
            str(ckpt_path),
        )

    exporter = B2OnnxExporter()
    classes_meta = [
        {
            "id": idx,
            "name": name,
            "conf_threshold": 0.25,
            "min_box_area_ratio": 0.0001,
            "max_box_area_ratio": 0.95,
        }
        for idx, name in enumerate(classes)
    ]
    export_info = exporter.export(
        model=model,
        output_onnx_path=output_onnx_path,
        output_meta_path=output_meta_path,
        class_names=classes,
        input_size=input_size,
        precision="fp32",
        opset=17,
        classes_meta=classes_meta,
        nms_enabled=False,
        output_format="xywh_scores_transposed",
        parity_atol=5e-4,
    )
    export_info["initial_loss"] = loss_history[0]
    export_info["final_loss"] = loss_history[-1]
    if output_ckpt_path is not None:
        export_info["checkpoint_path"] = str(output_ckpt_path)
    return export_info

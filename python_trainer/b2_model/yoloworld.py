"""YOLO-World open-vocabulary detector with RepVL-PAN and offline vocabulary baking."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from python_trainer.training.exporter import B2OnnxExporter, load_checkpoint_safely

from .backbone import B2Backbone, load_model_config
from .blocks import ConvBNAct, DWConv
from .head import DFL, _make_anchors_and_strides
from .repvl_pan import RepVLPAN
from .yoloworld_text import OfflineClipTextEncoder

__all__ = [
    "DEFAULT_SHOWCASE_PROMPTS",
    "RepContrastiveHead",
    "BakedRepContrastiveHead",
    "B2YoloWorld",
    "B2YoloWorldBaked",
    "export_baked_yoloworld",
    "build_showcase_tabletop_image",
    "train_yoloworld_showcase",
    "load_yoloworld_checkpoint",
]

DEFAULT_SHOWCASE_PROMPTS: list[str] = [
    "red cube",
    "blue bottle",
    "green cup",
    "yellow box",
]


class RepContrastiveHead(nn.Module):
    """Decoupled DFL box head + L2-normalized visual-text contrastive classification head."""

    strides: torch.Tensor

    def __init__(
        self,
        in_channels: tuple[int, int, int],
        embed_dim: int = 512,
        reg_max: int = 16,
        strides: Sequence[int] = (8, 16, 32),
        logit_scale_init: float = math.log(10.0),
        logit_bias_init: float = -4.0,
    ) -> None:
        super().__init__()
        if len(in_channels) != len(strides):
            raise ValueError(
                f"Length mismatch between in_channels ({len(in_channels)}) "
                f"and strides ({len(strides)})."
            )

        self.nl = len(in_channels)
        self.embed_dim = int(embed_dim)
        self.reg_max = int(reg_max)
        self.register_buffer("strides", torch.tensor(list(strides), dtype=torch.float32))
        self.export_mode: bool = False

        c2 = max(16, in_channels[0] // 4, self.reg_max * 4)
        c3 = max(in_channels[0], 128)

        self.cv_box = nn.ModuleList(
            nn.Sequential(
                ConvBNAct(x, c2, 3),
                ConvBNAct(c2, c2, 3),
                nn.Conv2d(c2, 4 * self.reg_max, 1),
            )
            for x in in_channels
        )
        self.cv_embed = nn.ModuleList(
            nn.Sequential(
                DWConv(x, x, 3),
                ConvBNAct(x, c3, 1),
                DWConv(c3, c3, 3),
                ConvBNAct(c3, c3, 1),
                nn.Conv2d(c3, self.embed_dim, 1),
            )
            for x in in_channels
        )
        self.dfl: nn.Module = DFL(self.reg_max) if self.reg_max > 1 else nn.Identity()
        self.logit_scale = nn.Parameter(torch.tensor(float(logit_scale_init), dtype=torch.float32))
        self.logit_bias = nn.Parameter(torch.tensor(float(logit_bias_init), dtype=torch.float32))

        for box_branch in self.cv_box:
            last_conv = box_branch[-1]
            assert isinstance(last_conv, nn.Conv2d) and last_conv.bias is not None
            last_conv.bias.data[:] = 2.0

    def forward(
        self,
        features: Sequence[torch.Tensor],
        text_embeddings: torch.Tensor,
    ) -> list[torch.Tensor] | torch.Tensor:
        """Compute training feature maps or decoded ``(B, 4 + K, N_anchors)`` predictions."""
        text_norm = F.normalize(text_embeddings, p=2.0, dim=-1, eps=1e-6)
        scale = self.logit_scale.exp()

        outputs: list[torch.Tensor] = []
        for i in range(self.nl):
            feat = features[i]
            b, _, h, w = feat.shape
            box_i = self.cv_box[i](feat)
            embed_i = self.cv_embed[i](feat)
            embed_norm = F.normalize(embed_i, p=2.0, dim=1, eps=1e-6)

            if text_norm.ndim == 2:
                k_classes = int(text_norm.shape[0])
                sim = torch.matmul(
                    text_norm, embed_norm.view(b, self.embed_dim, h * w)
                ).view(b, k_classes, h, w)
            elif text_norm.ndim == 3:
                k_classes = int(text_norm.shape[1])
                t_b = text_norm.expand(b, -1, -1) if text_norm.shape[0] == 1 and b > 1 else text_norm
                sim = torch.matmul(
                    t_b, embed_norm.view(b, self.embed_dim, h * w)
                ).view(b, k_classes, h, w)
            else:
                raise ValueError(
                    f"text_embeddings must be 2D or 3D, got {tuple(text_embeddings.shape)}."
                )

            cls_i = sim * scale + self.logit_bias
            outputs.append(torch.cat((box_i, cls_i), dim=1))

        if self.training and not self.export_mode:
            return outputs

        anchors, stride_tensor = _make_anchors_and_strides(outputs, self.strides)
        num_classes = int(text_norm.shape[-2])
        no = 4 * self.reg_max + num_classes
        x_cat = torch.cat([o.view(o.shape[0], no, -1) for o in outputs], dim=2)
        box, cls = x_cat.split((self.reg_max * 4, num_classes), dim=1)

        dbox = self.dfl(box)
        lt, rb = dbox.chunk(2, dim=1)
        x1y1 = anchors - lt
        x2y2 = anchors + rb
        cxcy = (x1y1 + x2y2) * 0.5
        wh = x2y2 - x1y1
        decoded_box = torch.cat((cxcy, wh), dim=1) * stride_tensor
        return torch.cat((decoded_box, cls.sigmoid()), dim=1)


class BakedRepContrastiveHead(nn.Module):
    """Pure vision detection head with baked 1x1 Conv2d class weights and per-pixel L2 norm."""

    strides: torch.Tensor

    def __init__(
        self,
        cv_box: nn.ModuleList,
        cv_embed: nn.ModuleList,
        baked_cls: nn.ModuleList,
        dfl: nn.Module,
        strides: torch.Tensor,
        reg_max: int,
        embed_dim: int,
        num_classes: int,
    ) -> None:
        super().__init__()
        self.cv_box = cv_box
        self.cv_embed = cv_embed
        self.baked_cls = baked_cls
        self.dfl = dfl
        self.register_buffer("strides", strides.detach().clone())
        self.reg_max = int(reg_max)
        self.embed_dim = int(embed_dim)
        self.nc = int(num_classes)
        self.nl = len(cv_box)
        self.no = 4 * self.reg_max + self.nc
        self.export_mode: bool = True

    @classmethod
    @torch.no_grad()
    def from_head(
        cls,
        head: RepContrastiveHead,
        text_embeddings: torch.Tensor,
    ) -> "BakedRepContrastiveHead":
        """Create a baked vision-only head preserving exact per-pixel L2 normalization."""
        import copy

        if text_embeddings.ndim == 3:
            if text_embeddings.shape[0] != 1:
                raise ValueError(
                    f"Expected (K, D) or (1, K, D) text_embeddings, got {tuple(text_embeddings.shape)}."
                )
            text_2d = text_embeddings[0]
        elif text_embeddings.ndim == 2:
            text_2d = text_embeddings
        else:
            raise ValueError(
                f"text_embeddings must be 2D or 3D, got {tuple(text_embeddings.shape)}."
            )

        num_classes = int(text_2d.shape[0])
        if num_classes <= 0 or int(text_2d.shape[1]) != head.embed_dim:
            raise ValueError(
                f"Expected text_embeddings shape (K>0, {head.embed_dim}), got {tuple(text_2d.shape)}."
            )

        cv_box = copy.deepcopy(head.cv_box)
        cv_embed = copy.deepcopy(head.cv_embed)
        dfl = copy.deepcopy(head.dfl)

        device = head.strides.device
        dtype = head.logit_scale.dtype
        text_norm = F.normalize(text_2d.detach().to(device=device, dtype=dtype), p=2.0, dim=-1, eps=1e-6)
        scale = head.logit_scale.detach().exp()
        bias_val = head.logit_bias.detach()

        weight_tensor = (text_norm * scale).view(num_classes, head.embed_dim, 1, 1)
        bias_tensor = torch.full((num_classes,), float(bias_val.item()), device=device, dtype=dtype)

        baked_cls = nn.ModuleList()
        for _ in range(head.nl):
            conv = (
                nn.Conv2d(head.embed_dim, num_classes, kernel_size=1, bias=True)
                .to(device=device, dtype=dtype)
                .requires_grad_(False)
            )
            conv.weight.copy_(weight_tensor)
            assert conv.bias is not None
            conv.bias.copy_(bias_tensor)
            baked_cls.append(conv)

        return cls(
            cv_box=cv_box,
            cv_embed=cv_embed,
            baked_cls=baked_cls,
            dfl=dfl,
            strides=head.strides,
            reg_max=head.reg_max,
            embed_dim=head.embed_dim,
            num_classes=num_classes,
        )

    def forward(
        self,
        features: Sequence[torch.Tensor],
    ) -> list[torch.Tensor] | torch.Tensor:
        """Compute baked vision-only predictions with per-pixel L2-normalized embeddings."""
        outputs: list[torch.Tensor] = []
        for i in range(self.nl):
            feat = features[i]
            box_i = self.cv_box[i](feat)
            embed_i = self.cv_embed[i](feat)
            embed_norm = F.normalize(embed_i, p=2.0, dim=1, eps=1e-6)
            cls_i = self.baked_cls[i](embed_norm)
            outputs.append(torch.cat((box_i, cls_i), dim=1))

        if self.training and not self.export_mode:
            return outputs

        anchors, stride_tensor = _make_anchors_and_strides(outputs, self.strides)
        x_cat = torch.cat([o.view(o.shape[0], self.no, -1) for o in outputs], dim=2)
        box, cls = x_cat.split((self.reg_max * 4, self.nc), dim=1)

        dbox = self.dfl(box)
        lt, rb = dbox.chunk(2, dim=1)
        x1y1 = anchors - lt
        x2y2 = anchors + rb
        cxcy = (x1y1 + x2y2) * 0.5
        wh = x2y2 - x1y1
        decoded_box = torch.cat((cxcy, wh), dim=1) * stride_tensor
        return torch.cat((decoded_box, cls.sigmoid()), dim=1)


class B2YoloWorldBaked(nn.Module):
    """Pure vision-only YOLO-World detector with static baked vocabulary weights."""

    def __init__(
        self,
        backbone: B2Backbone,
        neck: RepVLPAN,
        head: BakedRepContrastiveHead,
        class_names: Sequence[str],
        default_input_size: tuple[int, int] = (640, 640),
        strides: Sequence[int] = (8, 16, 32),
        reg_max: int = 16,
        model_name: str = "b2_yoloworld_s_baked",
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.neck = neck
        self.head = head
        self.class_names: list[str] = [str(c) for c in class_names]
        self.num_classes: int = len(self.class_names)
        self.default_input_size: tuple[int, int] = (
            int(default_input_size[0]),
            int(default_input_size[1]),
        )
        self.strides: tuple[int, ...] = tuple(int(s) for s in strides)
        self.reg_max: int = int(reg_max)
        self.model_name: str = str(model_name)
        self.nms_enabled: bool = True
        self.output_format: str = "xywh_scores_transposed"

    def forward(self, x: torch.Tensor) -> torch.Tensor | list[torch.Tensor]:
        """Run vision-only forward pass requiring no text tensor."""
        feats = self.backbone(x)
        neck_out = self.neck(feats)
        return self.head(neck_out)

    def set_export_mode(self, enabled: bool = True) -> "B2YoloWorldBaked":
        """Toggle ONNX export mode on the baked detection head."""
        self.head.export_mode = bool(enabled)
        return self

    def fuse(self) -> "B2YoloWorldBaked":
        """Fuse Conv2d and BatchNorm2d layers in-place across all ConvBNAct blocks."""
        for m in self.modules():
            if isinstance(m, ConvBNAct):
                m.fuse_conv_bn()
        return self


class B2YoloWorld(nn.Module):
    """Open-vocabulary YOLO-World detector with RepVL-PAN and RepContrastiveHead."""

    def __init__(
        self,
        config: dict[str, Any] | str | Path = Path(__file__).resolve().parents[2]
        / "configs"
        / "models"
        / "b2_yoloworld_s.yaml",
        embed_dim: int = 512,
        max_classes: int = 80,
        in_channels: int = 3,
        text_encoder: nn.Module | None = None,
    ) -> None:
        super().__init__()
        cfg = load_model_config(config)
        self.config: dict[str, Any] = cfg

        scales_cfg = cfg["scales"]
        neck_cfg = cfg.get("neck", {})
        head_cfg = cfg.get("head", {})

        self.embed_dim: int = int(head_cfg.get("embed_dim", embed_dim))
        self.max_classes: int = int(head_cfg.get("max_classes", max_classes))
        self.reg_max: int = int(head_cfg.get("reg_max", 16))
        self.strides: tuple[int, ...] = tuple(
            int(s) for s in head_cfg.get("strides", (8, 16, 32))
        )
        raw_input_size = scales_cfg.get("default_input_size", (640, 640))
        self.default_input_size: tuple[int, int] = (
            int(raw_input_size[0]),
            int(raw_input_size[1]),
        )
        self.model_name: str = f"b2_yoloworld_{scales_cfg['name']}"
        self.nms_enabled: bool = True
        self.output_format: str = "xywh_scores_transposed"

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

        num_heads = int(neck_cfg.get("num_heads", 4))
        self.neck = RepVLPAN(
            backbone_channels,
            cfg,
            embed_dim=self.embed_dim,
            num_heads=num_heads,
        )
        self.head = RepContrastiveHead(
            in_channels=self.neck.out_channels,
            embed_dim=self.embed_dim,
            reg_max=self.reg_max,
            strides=self.strides,
        )
        self.text_encoder: nn.Module = (
            text_encoder
            if text_encoder is not None
            else OfflineClipTextEncoder(embed_dim=self.embed_dim)
        )

    @torch.no_grad()
    def encode_text(
        self,
        class_names: Sequence[str],
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        """Encode class names into L2-normalized CLIP-space embeddings ``(K, embed_dim)``."""
        target_device = device if device is not None else self.head.strides.device
        if hasattr(self.text_encoder, "encode"):
            return self.text_encoder.encode(list(class_names), device=target_device)  # type: ignore[no-any-return]
        return self.text_encoder(list(class_names), device=target_device)

    def forward(
        self,
        x: torch.Tensor,
        text_embeddings: torch.Tensor | None = None,
        class_names: Sequence[str] | None = None,
        use_image_pooling: bool = True,
    ) -> list[torch.Tensor] | torch.Tensor:
        """Run open-vocabulary forward pass using ``text_embeddings`` or ``class_names``."""
        if text_embeddings is None:
            if class_names is None or len(class_names) == 0:
                raise ValueError(
                    "Either text_embeddings or non-empty class_names must be provided."
                )
            text_embeddings = self.encode_text(class_names, device=x.device)

        feats = self.backbone(x)
        neck_out, guide_text = self.neck.forward_with_text(
            feats,
            text_embeds=text_embeddings,
            use_image_pooling=use_image_pooling,
        )
        head_text = guide_text if guide_text is not None else text_embeddings
        return self.head(neck_out, head_text)

    def set_export_mode(self, enabled: bool = True) -> "B2YoloWorld":
        """Toggle ONNX export mode on the contrastive detection head."""
        self.head.export_mode = bool(enabled)
        return self

    def fuse(self) -> "B2YoloWorld":
        """Fuse Conv2d and BatchNorm2d layers in-place across all ConvBNAct blocks."""
        for m in self.modules():
            if isinstance(m, ConvBNAct):
                m.fuse_conv_bn()
        return self

    @torch.no_grad()
    def bake_vocabulary(
        self,
        class_names: Sequence[str],
        text_embeddings: torch.Tensor | None = None,
    ) -> B2YoloWorldBaked:
        """Bake a target vocabulary into a static vision-only :class:`B2YoloWorldBaked`."""
        import copy

        names = [str(c).strip() for c in class_names if str(c).strip()]
        if not names:
            raise ValueError("class_names must contain at least one non-empty class prompt.")

        if text_embeddings is None:
            text_2d = self.encode_text(names, device=self.head.strides.device)
        else:
            t_in = text_embeddings.detach().to(device=self.head.strides.device, dtype=torch.float32)
            if t_in.ndim == 3 and t_in.shape[0] == 1:
                t_in = t_in[0]
            if t_in.ndim != 2 or int(t_in.shape[0]) != len(names) or int(t_in.shape[1]) != self.embed_dim:
                raise ValueError(
                    f"text_embeddings shape {tuple(text_embeddings.shape)} does not match "
                    f"({len(names)}, {self.embed_dim})."
                )
            text_2d = F.normalize(t_in, p=2.0, dim=-1, eps=1e-6)

        baked_backbone = copy.deepcopy(self.backbone).eval()
        baked_neck = copy.deepcopy(self.neck).eval()
        baked_head_src = copy.deepcopy(self.head).eval()

        baked_neck.bake_vocabulary(text_2d)
        baked_head = BakedRepContrastiveHead.from_head(baked_head_src, text_2d)

        baked = B2YoloWorldBaked(
            backbone=baked_backbone,
            neck=baked_neck,
            head=baked_head,
            class_names=names,
            default_input_size=self.default_input_size,
            strides=self.strides,
            reg_max=self.reg_max,
            model_name=f"{self.model_name}_baked",
        ).eval()
        return baked


def export_baked_yoloworld(
    model: B2YoloWorld,
    class_names: Sequence[str],
    output_onnx_path: str | Path,
    output_meta_path: str | Path,
    text_embeddings: torch.Tensor | None = None,
    input_size: tuple[int, int] | None = None,
    precision: str = "fp32",
    opset: int = 17,
    classes_meta: list[dict[str, Any]] | None = None,
    nms_iou_threshold: float = 0.45,
    agnostic_nms_iou_threshold: float = 0.80,
    parity_atol: float = 5e-4,
    conf_threshold: float = 0.25,
) -> dict[str, Any]:
    """Bake vocabulary into ``model`` and export a vision-only ONNX + validated metadata."""
    names = [str(c).strip() for c in class_names if str(c).strip()]
    if not names:
        raise ValueError("class_names must contain at least one non-empty prompt.")

    baked_model = model.bake_vocabulary(names, text_embeddings=text_embeddings)
    resolved_size = input_size if input_size is not None else model.default_input_size

    if classes_meta is None:
        resolved_classes_meta = [
            {
                "id": idx,
                "name": name,
                "conf_threshold": float(conf_threshold),
                "min_box_area_ratio": 0.0002,
                "max_box_area_ratio": 0.95,
            }
            for idx, name in enumerate(names)
        ]
    else:
        resolved_classes_meta = list(classes_meta)

    exporter = B2OnnxExporter()
    report = exporter.export(
        model=baked_model,
        output_onnx_path=output_onnx_path,
        output_meta_path=output_meta_path,
        class_names=names,
        input_size=resolved_size,
        precision=precision,
        opset=opset,
        classes_meta=resolved_classes_meta,
        nms_iou_threshold=nms_iou_threshold,
        agnostic_nms_iou_threshold=agnostic_nms_iou_threshold,
        parity_atol=parity_atol,
    )
    report["baked_classes"] = names
    return report


def build_showcase_tabletop_image(
    width: int = 640,
    height: int = 480,
    seed: int = 2026,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Render a deterministic tabletop BGR image with ground-truth boxes for showcase/calibration."""
    rng = np.random.default_rng(seed)

    # Subtle textured warm tabletop surface
    y_grad = np.linspace(155, 205, height, dtype=np.float32)[:, None, None]
    base_rgb = np.broadcast_to(y_grad, (height, width, 3)).copy()
    base_bgr = np.empty((height, width, 3), dtype=np.float32)
    base_bgr[..., 0] = base_rgb[..., 2] * 0.80  # B
    base_bgr[..., 1] = base_rgb[..., 1] * 0.92  # G
    base_bgr[..., 2] = base_rgb[..., 0] * 1.02  # R
    noise = rng.normal(0.0, 2.5, size=(height, width, 3)).astype(np.float32)
    img = np.clip(base_bgr + noise, 0, 255).astype(np.uint8)

    # Draw subtle tabletop edge/horizon line
    cv2.line(img, (0, int(height * 0.20)), (width, int(height * 0.20)), (120, 130, 140), 2)

    gts: list[dict[str, Any]] = []

    # 1. Red cube (class 0)
    rc_x1, rc_y1, rc_x2, rc_y2 = int(width * 0.14), int(height * 0.42), int(width * 0.30), int(height * 0.64)
    cv2.rectangle(img, (rc_x1 + 6, rc_y1 + 8), (rc_x2 + 6, rc_y2 + 8), (65, 70, 75), -1)
    cv2.rectangle(img, (rc_x1, rc_y1), (rc_x2, rc_y2), (32, 34, 215), -1)
    cv2.rectangle(img, (rc_x1, rc_y1), (rc_x2, rc_y1 + 18), (65, 70, 242), -1)
    cv2.rectangle(img, (rc_x1, rc_y1), (rc_x2, rc_y2), (20, 20, 145), 2)
    gts.append({"class_id": 0, "label": "red cube", "bbox": [float(rc_x1), float(rc_y1), float(rc_x2), float(rc_y2)]})

    # 2. Blue bottle (class 1)
    bb_x1, bb_y1, bb_x2, bb_y2 = int(width * 0.44), int(height * 0.28), int(width * 0.56), int(height * 0.66)
    cx_b = (bb_x1 + bb_x2) // 2
    neck_w = max(10, (bb_x2 - bb_x1) // 4)
    cv2.rectangle(img, (bb_x1 + 6, bb_y1 + 8), (bb_x2 + 6, bb_y2 + 8), (65, 70, 75), -1)
    cv2.rectangle(img, (cx_b - neck_w, bb_y1), (cx_b + neck_w, bb_y1 + 32), (235, 195, 80), -1)
    cv2.rectangle(img, (bb_x1, bb_y1 + 26), (bb_x2, bb_y2), (210, 110, 30), -1)
    cv2.rectangle(img, (bb_x1 + 6, bb_y1 + 34), (bb_x1 + 16, bb_y2 - 12), (245, 170, 95), -1)
    cv2.rectangle(img, (bb_x1, bb_y1 + 26), (bb_x2, bb_y2), (140, 70, 15), 2)
    gts.append({"class_id": 1, "label": "blue bottle", "bbox": [float(bb_x1), float(bb_y1), float(bb_x2), float(bb_y2)]})

    # 3. Green cup (class 2)
    gc_x1, gc_y1, gc_x2, gc_y2 = int(width * 0.70), int(height * 0.45), int(width * 0.86), int(height * 0.68)
    cv2.rectangle(img, (gc_x1 + 5, gc_y1 + 7), (gc_x2 + 5, gc_y2 + 7), (65, 70, 75), -1)
    cv2.rectangle(img, (gc_x1, gc_y1), (gc_x2, gc_y2), (48, 175, 55), -1)
    cv2.ellipse(
        img,
        ((gc_x1 + gc_x2) // 2, gc_y1 + 8),
        ((gc_x2 - gc_x1) // 2, 10),
        0,
        0,
        360,
        (95, 220, 105),
        -1,
    )
    cv2.rectangle(img, (gc_x1, gc_y1), (gc_x2, gc_y2), (25, 110, 30), 2)
    gts.append({"class_id": 2, "label": "green cup", "bbox": [float(gc_x1), float(gc_y1), float(gc_x2), float(gc_y2)]})

    return img, gts


def _render_random_tabletop_sample(
    rng: np.random.Generator,
    img_size: int = 320,
    prompts: Sequence[str] = DEFAULT_SHOWCASE_PROMPTS,
    empty: bool = False,
    forced_classes: Sequence[int] | None = None,
) -> tuple[np.ndarray, list[int], list[list[float]]]:
    """Generate a randomized synthetic tabletop sample for fast YOLO-World calibration."""
    bg_b = float(rng.integers(110, 185))
    bg_g = float(rng.integers(130, 200))
    bg_r = float(rng.integers(140, 215))
    img = np.empty((img_size, img_size, 3), dtype=np.float32)
    grad = np.linspace(-15.0, 18.0, img_size, dtype=np.float32)[:, None]
    img[..., 0] = bg_b + grad
    img[..., 1] = bg_g + grad
    img[..., 2] = bg_r + grad
    img += rng.normal(0.0, 4.0, size=(img_size, img_size, 3)).astype(np.float32)
    canvas = np.clip(img, 0, 255).astype(np.uint8)

    horizon = int(img_size * rng.uniform(0.12, 0.25))
    cv2.line(canvas, (0, horizon), (img_size, horizon), (110, 115, 125), 2)

    if empty:
        return canvas, [], []

    palette = {
        0: (int(rng.integers(15, 55)), int(rng.integers(15, 55)), int(rng.integers(185, 245))),    # red cube
        1: (int(rng.integers(185, 245)), int(rng.integers(80, 145)), int(rng.integers(15, 55))),    # blue bottle
        2: (int(rng.integers(20, 65)), int(rng.integers(155, 225)), int(rng.integers(25, 75))),    # green cup
        3: (int(rng.integers(20, 65)), int(rng.integers(185, 240)), int(rng.integers(190, 248))),   # yellow box
    }

    if forced_classes is not None:
        chosen_classes = np.asarray(list(forced_classes), dtype=np.int64)
        num_objs = len(chosen_classes)
    else:
        num_objs = int(rng.integers(2, min(4, len(prompts)) + 1))
        chosen_classes = rng.choice(len(prompts), size=num_objs, replace=False)

    # Place objects in non-overlapping horizontal slots
    slot_w = img_size // num_objs
    labels: list[int] = []
    boxes: list[list[float]] = []

    for idx, cls_id in enumerate(chosen_classes):
        cls_int = int(cls_id)
        margin = max(8, slot_w // 8)
        cx_min = idx * slot_w + margin + 18
        cx_max = (idx + 1) * slot_w - margin - 18
        cx = int(rng.integers(min(cx_min, cx_max), max(cx_min, cx_max) + 1))
        cy = int(rng.integers(int(img_size * 0.35), int(img_size * 0.78)))

        if cls_int == 1:  # tall bottle
            bw = int(rng.integers(int(img_size * 0.09), int(img_size * 0.14)))
            bh = int(rng.integers(int(img_size * 0.24), int(img_size * 0.38)))
        elif cls_int == 3:  # wider box
            bw = int(rng.integers(int(img_size * 0.15), int(img_size * 0.23)))
            bh = int(rng.integers(int(img_size * 0.14), int(img_size * 0.22)))
        else:  # cube / cup
            bw = int(rng.integers(int(img_size * 0.12), int(img_size * 0.20)))
            bh = int(rng.integers(int(img_size * 0.14), int(img_size * 0.24)))

        x1 = max(4, cx - bw // 2)
        y1 = max(horizon + 4, cy - bh // 2)
        x2 = min(img_size - 4, cx + bw // 2)
        y2 = min(img_size - 4, cy + bh // 2)
        if x2 - x1 < 16 or y2 - y1 < 16:
            continue

        color = palette.get(cls_int, (180, 180, 180))
        cv2.rectangle(canvas, (x1 + 3, y1 + 4), (x2 + 3, y2 + 4), (70, 72, 76), -1)
        if cls_int == 1:
            neck = max(5, (x2 - x1) // 4)
            mid_x = (x1 + x2) // 2
            cv2.rectangle(canvas, (mid_x - neck, y1), (mid_x + neck, y1 + max(8, bh // 5)), (225, 195, 85), -1)
            cv2.rectangle(canvas, (x1, y1 + max(6, bh // 6)), (x2, y2), color, -1)
        else:
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, -1)
        border = tuple(max(0, c - 60) for c in color)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), border, 2)

        labels.append(cls_int)
        boxes.append([float(x1), float(y1), float(x2), float(y2)])

    return canvas, labels, boxes


def _make_letterboxed_tensor(
    bgr: np.ndarray,
    boxes: Sequence[Sequence[float]],
    target_h: int,
    target_w: int,
) -> tuple[torch.Tensor, list[list[float]]]:
    """Letterbox BGR image and xyxy boxes into a normalized CHW float32 tensor."""
    orig_h, orig_w = bgr.shape[:2]
    scale = min(float(target_w) / float(orig_w), float(target_h) / float(orig_h))
    new_w, new_h = int(round(orig_w * scale)), int(round(orig_h * scale))
    pad_x = (target_w - new_w) // 2
    pad_y = (target_h - new_h) // 2

    resized = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    lb = np.full((target_h, target_w, 3), 114, dtype=np.uint8)
    lb[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
    rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    chw = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))
    scaled_boxes = [
        [
            float(b[0] * scale + pad_x),
            float(b[1] * scale + pad_y),
            float(b[2] * scale + pad_x),
            float(b[3] * scale + pad_y),
        ]
        for b in boxes
    ]
    return chw, scaled_boxes


def train_yoloworld_showcase(
    output_dir: str | Path = Path(__file__).resolve().parents[2] / "models" / "yoloworld",
    config_path: str | Path = Path(__file__).resolve().parents[2]
    / "configs"
    / "models"
    / "b2_yoloworld_s.yaml",
    class_names: Sequence[str] = DEFAULT_SHOWCASE_PROMPTS,
    steps: int = 55,
    batch_size: int = 2,
    train_img_size: int = 480,
    export_input_size: tuple[int, int] = (640, 640),
    lr: float = 3.5e-3,
    seed: int = 2026,
) -> dict[str, Any]:
    """Deterministically calibrate/train B2YoloWorld on tabletop scenes and export artifacts."""
    from python_trainer.b2_model.loss import B2DetectionLoss

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    names = [str(c).strip() for c in class_names if str(c).strip()]
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = B2YoloWorld(config=config_path, embed_dim=512, max_classes=max(80, len(names)))
    model.train()

    loss_fn = B2DetectionLoss(
        num_classes=len(names),
        reg_max=model.reg_max,
        strides=model.strides,
        box_gain=7.5,
        cls_gain=1.0,
        dfl_gain=1.5,
    )
    scale_bias_params = [model.head.logit_scale, model.head.logit_bias]
    scale_bias_ids = {id(p) for p in scale_bias_params}
    main_params = [p for p in model.parameters() if id(p) not in scale_bias_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": main_params, "lr": lr, "weight_decay": 1e-4},
            {"params": scale_bias_params, "lr": lr * 0.02, "weight_decay": 0.0},
        ]
    )

    text_embeds = model.encode_text(names, device="cpu")
    exp_h, exp_w = int(export_input_size[0]), int(export_input_size[1])

    dataset: list[tuple[torch.Tensor, list[int], list[list[float]]]] = []
    # Balanced randomized tabletop scenes covering all classes
    class_groups: list[list[int]] = [[0, 3], [1, 2], [0, 1, 2]]
    for grp in class_groups:
        valid_grp = [c for c in grp if c < len(names)]
        bgr_s, lbls_s, bxs_s = _render_random_tabletop_sample(
            rng,
            img_size=train_img_size,
            prompts=names,
            empty=False,
            forced_classes=valid_grp if valid_grp else None,
        )
        chw_s, scaled_s = _make_letterboxed_tensor(bgr_s, bxs_s, train_img_size, train_img_size)
        dataset.append((chw_s, lbls_s, scaled_s))

    canon_bgr, canon_gts = build_showcase_tabletop_image(width=640, height=480, seed=seed)
    canon_lbls = [int(g["class_id"]) for g in canon_gts]
    canon_raw_bxs = [g["bbox"] for g in canon_gts]

    chw_cs, bxs_cs = _make_letterboxed_tensor(canon_bgr, canon_raw_bxs, train_img_size, train_img_size)
    dataset.append((chw_cs, canon_lbls, bxs_cs))

    def _run_step(
        ds: list[tuple[torch.Tensor, list[int], list[list[float]]]],
        batch_indices: list[int],
    ) -> float:
        max_gt = max((len(ds[i][1]) for i in batch_indices), default=0)
        imgs_b = torch.stack([ds[i][0] for i in batch_indices], dim=0)
        gt_labels = torch.zeros((len(batch_indices), max_gt, 1), dtype=torch.long)
        gt_bboxes = torch.zeros((len(batch_indices), max_gt, 4), dtype=torch.float32)
        mask_gt = torch.zeros((len(batch_indices), max_gt, 1), dtype=torch.bool)

        for b_idx, ds_idx in enumerate(batch_indices):
            _, lbls, bxs = ds[ds_idx]
            for j, (lbl, box) in enumerate(zip(lbls, bxs)):
                gt_labels[b_idx, j, 0] = int(lbl)
                gt_bboxes[b_idx, j] = torch.tensor(box, dtype=torch.float32)
                mask_gt[b_idx, j, 0] = True

        optimizer.zero_grad()
        preds = model(imgs_b, text_embeddings=text_embeds, use_image_pooling=False)
        loss, _ = loss_fn(preds, gt_labels, gt_bboxes, mask_gt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        optimizer.step()
        with torch.no_grad():
            model.head.logit_bias.clamp_(-4.2, -3.2)
            model.head.logit_scale.clamp_(math.log(10.0), math.log(16.0))
        return float(loss.item())

    loss_history: list[float] = []
    canon_idx = len(dataset) - 1
    for step in range(steps):
        other_idx = int(rng.integers(0, len(dataset)))
        batch_idx = [canon_idx, other_idx]
        loss_history.append(_run_step(dataset, batch_idx))

    # Exact population BatchNorm statistics calibration at export_input_size
    saved_momentums: list[tuple[nn.BatchNorm2d, float | None]] = []
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            saved_momentums.append((m, m.momentum))
            m.reset_running_stats()
            m.momentum = None

    model.train()
    calib_imgs: list[torch.Tensor] = []
    chw_cf, _ = _make_letterboxed_tensor(canon_bgr, canon_raw_bxs, exp_h, exp_w)
    calib_imgs.append(chw_cf)
    for _ in range(3):
        bgr_f, _, bxs_f = _render_random_tabletop_sample(
            rng, img_size=min(exp_h, exp_w), prompts=names, empty=False
        )
        chw_f, _ = _make_letterboxed_tensor(bgr_f, bxs_f, exp_h, exp_w)
        calib_imgs.append(chw_f)
    calib_batch = torch.stack(calib_imgs, dim=0)
    with torch.no_grad():
        model(calib_batch, text_embeddings=text_embeds, use_image_pooling=False)
    for m, orig_mom in saved_momentums:
        m.momentum = orig_mom

    model.eval()
    ckpt_path = out_dir / "yoloworld_s.pt"
    onnx_path = out_dir / "yoloworld_baked.onnx"
    meta_path = out_dir / "yoloworld_baked_meta.json"

    torch.save(
        {
            "model": model.state_dict(),
            "class_names": names,
            "embed_dim": model.embed_dim,
            "max_classes": model.max_classes,
            "config": model.config,
            "seed": seed,
            "steps": steps,
            "final_loss": loss_history[-1] if loss_history else 0.0,
        },
        ckpt_path,
    )

    export_report = export_baked_yoloworld(
        model=model,
        class_names=names,
        output_onnx_path=onnx_path,
        output_meta_path=meta_path,
        text_embeddings=text_embeds,
        input_size=export_input_size,
        precision="fp32",
        opset=17,
        conf_threshold=0.25,
    )
    export_report["checkpoint_path"] = str(ckpt_path)
    export_report["initial_loss"] = loss_history[0] if loss_history else 0.0
    export_report["final_loss"] = loss_history[-1] if loss_history else 0.0
    return export_report


def load_yoloworld_checkpoint(
    checkpoint_path: str | Path = Path(__file__).resolve().parents[2]
    / "models"
    / "yoloworld"
    / "yoloworld_s.pt",
    config_path: str | Path = Path(__file__).resolve().parents[2]
    / "configs"
    / "models"
    / "b2_yoloworld_s.yaml",
    device: str = "cpu",
) -> tuple[B2YoloWorld, list[str]]:
    """Load a saved ``B2YoloWorld`` checkpoint safely."""
    ckpt = load_checkpoint_safely(checkpoint_path, map_location=device)
    cfg = ckpt.get("config", config_path)
    embed_dim = int(ckpt.get("embed_dim", 512))
    max_classes = int(ckpt.get("max_classes", 80))
    class_names = [str(c) for c in ckpt.get("class_names", DEFAULT_SHOWCASE_PROMPTS)]

    model = B2YoloWorld(config=cfg, embed_dim=embed_dim, max_classes=max_classes)
    state = ckpt["model"] if "model" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model, class_names

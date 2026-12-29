"""Complete end-to-end B2-Net object detector (Backbone + PAN-FPN Neck + Decoupled DFL Head)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from .backbone import B2Backbone, load_model_config
from .blocks import ConvBNAct
from .head import DecoupledDFLHead
from .neck import B2PanFpnNeck

__all__ = ["B2Detector"]


class B2Detector(nn.Module):
    """Configurable anchor-free B2-Net object detector supporting Conv-BN fusion and ONNX export."""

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
        head_cfg = cfg.get("head", {})

        self.num_classes: int = int(num_classes)
        self.model_name: str = f"b2net_{scales_cfg['name']}"
        self.reg_max: int = int(head_cfg.get("reg_max", 16))
        self.strides: tuple[int, ...] = tuple(
            int(s) for s in head_cfg.get("strides", (8, 16, 32))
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

        self.neck = B2PanFpnNeck(backbone_channels, cfg)
        self.head = DecoupledDFLHead(
            in_channels=self.neck.out_channels,
            num_classes=self.num_classes,
            reg_max=self.reg_max,
            strides=self.strides,
        )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor] | torch.Tensor:
        """Run forward pass through backbone, PAN-FPN neck, and decoupled DFL head."""
        feats = self.backbone(x)
        neck_out = self.neck(feats)
        return self.head(neck_out)

    def set_export_mode(self, enabled: bool = True) -> "B2Detector":
        """Toggle ONNX export mode on the detection head."""
        self.head.export_mode = bool(enabled)
        return self

    def fuse(self) -> "B2Detector":
        """Fuse Conv2d and BatchNorm2d layers in-place across all ConvBNAct/DWConv blocks."""
        for m in self.modules():
            if isinstance(m, ConvBNAct):
                m.fuse_conv_bn()
        return self

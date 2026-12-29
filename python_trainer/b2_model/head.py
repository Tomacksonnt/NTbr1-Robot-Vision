"""Anchor-free decoupled DFL detection head for B2-Net."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn as nn

from .blocks import ConvBNAct, DWConv

__all__ = ["DFL", "DecoupledDFLHead"]


def _make_anchors_and_strides(
    feats: list[torch.Tensor],
    strides: torch.Tensor,
    offset: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate anchor center points and stride tensors compatible with ONNX opset 17.

    Returns:
        anchor_points: Tensor of shape ``(1, 2, N_anchors)`` in ``(x, y)`` grid coordinates.
        stride_tensor: Tensor of shape ``(1, 1, N_anchors)``.
    """
    anchor_points: list[torch.Tensor] = []
    stride_tensor: list[torch.Tensor] = []

    for i, feat in enumerate(feats):
        _, _, h, w = feat.shape
        dtype = feat.dtype
        device = feat.device

        sx = torch.arange(end=w, device=device, dtype=dtype) + offset
        sy = torch.arange(end=h, device=device, dtype=dtype) + offset
        gy, gx = torch.meshgrid(sy, sx, indexing="ij")

        anchor_points.append(torch.stack((gx, gy), dim=0).reshape(2, -1))
        stride_val = strides[i].to(device=device, dtype=dtype)
        stride_tensor.append(torch.ones_like(gx).reshape(1, -1) * stride_val)

    return (
        torch.cat(anchor_points, dim=1).unsqueeze(0),
        torch.cat(stride_tensor, dim=1).unsqueeze(0),
    )


class DFL(nn.Module):
    """Distribution Focal Loss integral projection layer."""

    def __init__(self, c1: int = 16) -> None:
        super().__init__()
        self.c1 = int(c1)
        self.conv = nn.Conv2d(self.c1, 1, 1, bias=False).requires_grad_(False)
        proj = torch.arange(self.c1, dtype=torch.float).view(1, self.c1, 1, 1)
        with torch.no_grad():
            self.conv.weight.copy_(proj)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project discrete distance logits ``(B, 4 * c1, A)`` to ``(B, 4, A)``."""
        b, _, a = x.shape
        return (
            self.conv(x.view(b, 4, self.c1, a).transpose(2, 1).softmax(1))
            .view(b, 4, a)
        )


class DecoupledDFLHead(nn.Module):
    """Decoupled anchor-free detection head with Distribution Focal Loss decoding."""

    strides: torch.Tensor

    def __init__(
        self,
        in_channels: tuple[int, int, int],
        num_classes: int,
        reg_max: int = 16,
        strides: Sequence[int] = (8, 16, 32),
    ) -> None:
        super().__init__()
        if num_classes <= 0:
            raise ValueError(f"num_classes must be positive, got {num_classes}.")
        if len(in_channels) != len(strides):
            raise ValueError(
                f"Length mismatch between in_channels ({len(in_channels)}) "
                f"and strides ({len(strides)})."
            )

        self.nc = int(num_classes)
        self.nl = len(in_channels)
        self.reg_max = int(reg_max)
        self.no = self.nc + 4 * self.reg_max
        self.register_buffer("strides", torch.tensor(list(strides), dtype=torch.float32))
        self.export_mode: bool = False

        c2 = max(16, in_channels[0] // 4, self.reg_max * 4)
        c3 = max(in_channels[0], min(self.nc, 100))

        self.cv_box = nn.ModuleList(
            nn.Sequential(
                ConvBNAct(x, c2, 3),
                ConvBNAct(c2, c2, 3),
                nn.Conv2d(c2, 4 * self.reg_max, 1),
            )
            for x in in_channels
        )
        self.cv_cls = nn.ModuleList(
            nn.Sequential(
                DWConv(x, x, 3),
                ConvBNAct(x, c3, 1),
                DWConv(c3, c3, 3),
                ConvBNAct(c3, c3, 1),
                nn.Conv2d(c3, self.nc, 1),
            )
            for x in in_channels
        )
        self.dfl: nn.Module = DFL(self.reg_max) if self.reg_max > 1 else nn.Identity()
        self._initialize_biases(strides)

    def _initialize_biases(self, strides: Sequence[int]) -> None:
        """Initialize final box and classification conv biases for stable epoch-1 convergence."""
        for box_branch, cls_branch, s in zip(self.cv_box, self.cv_cls, strides):
            b = box_branch[-1]
            c = cls_branch[-1]
            assert isinstance(b, nn.Conv2d) and b.bias is not None
            assert isinstance(c, nn.Conv2d) and c.bias is not None
            b.bias.data[:] = 2.0
            c.bias.data[:] = math.log(5.0 / self.nc / ((640.0 / float(s)) ** 2))

    def forward(
        self,
        features: Sequence[torch.Tensor],
    ) -> list[torch.Tensor] | torch.Tensor:
        """Compute raw per-level predictions in training or decoded single tensor in eval/export."""
        outputs: list[torch.Tensor] = [
            torch.cat((self.cv_box[i](features[i]), self.cv_cls[i](features[i])), dim=1)
            for i in range(self.nl)
        ]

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

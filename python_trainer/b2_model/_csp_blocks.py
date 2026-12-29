"""CSP and spatial pyramid pooling blocks compatible with ONNX opset 17."""

from __future__ import annotations

import torch
import torch.nn as nn

from ._base_blocks import Bottleneck, ConvBNAct


class C2f(nn.Module):
    """Faster implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(
        self,
        c_in: int,
        c_out: int,
        n: int = 1,
        shortcut: bool = False,
        g: int = 1,
        e: float = 0.5,
    ) -> None:
        super().__init__()
        self.c = int(c_out * e)
        self.cv1 = ConvBNAct(c_in, 2 * self.c, 1, 1)
        self.cv2 = ConvBNAct((2 + n) * self.c, c_out, 1, 1)
        self.m = nn.ModuleList(
            Bottleneck(self.c, self.c, shortcut, g, k=(3, 3), e=1.0) for _ in range(n)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = list(torch.chunk(self.cv1(x), 2, dim=1))
        for module in self.m:
            y.append(module(y[-1]))
        return self.cv2(torch.cat(y, dim=1))


class C3k(nn.Module):
    """CSP Bottleneck with 3 convolutions and customizable kernel size."""

    def __init__(
        self,
        c_in: int,
        c_out: int,
        n: int = 1,
        shortcut: bool = True,
        g: int = 1,
        e: float = 0.5,
        k: int = 3,
    ) -> None:
        super().__init__()
        c_ = int(c_out * e)
        self.cv1 = ConvBNAct(c_in, c_, 1, 1)
        self.cv2 = ConvBNAct(c_in, c_, 1, 1)
        self.cv3 = ConvBNAct(2 * c_, c_out, 1, 1)
        self.m = nn.Sequential(
            *(Bottleneck(c_, c_, shortcut, g, k=(k, k), e=1.0) for _ in range(n))
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), dim=1))


class C3k2(C2f):
    """Faster CSP Bottleneck with 2 convolutions and optional C3k inner blocks."""

    def __init__(
        self,
        c_in: int,
        c_out: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        g: int = 1,
        shortcut: bool = True,
    ) -> None:
        super().__init__(c_in, c_out, n, shortcut, g, e)
        self.m = nn.ModuleList(
            C3k(self.c, self.c, 2, shortcut, g) if c3k else Bottleneck(self.c, self.c, shortcut, g)
            for _ in range(n)
        )


class SPPF(nn.Module):
    """Spatial Pyramid Pooling - Fast (SPPF) layer."""

    def __init__(self, c_in: int, c_out: int, k: int = 5) -> None:
        super().__init__()
        c_ = c_in // 2
        self.cv1 = ConvBNAct(c_in, c_, 1, 1)
        self.cv2 = ConvBNAct(c_ * 4, c_out, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y0 = self.cv1(x)
        y1 = self.m(y0)
        y2 = self.m(y1)
        y3 = self.m(y2)
        return self.cv2(torch.cat((y0, y1, y2, y3), dim=1))


__all__ = ["C2f", "C3k", "C3k2", "SPPF"]

"""Core convolutional building blocks for the B2 detection model."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

__all__ = ["autopad", "make_divisible", "ConvBNAct", "DWConv", "Bottleneck"]


def autopad(
    k: int | tuple[int, int],
    p: int | tuple[int, int] | None = None,
    d: int = 1,
) -> int | tuple[int, int]:
    """Compute 'same' spatial padding for kernel size `k` and dilation `d`."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else tuple(d * (x - 1) + 1 for x in k)
    if p is None:
        p = k // 2 if isinstance(k, int) else tuple(x // 2 for x in k)
    return p


def make_divisible(x: float, divisor: int = 8) -> int:
    """Round channel count up to the nearest multiple of `divisor`."""
    return max(divisor, int(math.ceil(x / divisor) * divisor))


class ConvBNAct(nn.Module):
    """Standard Conv2d + BatchNorm2d + Activation block with in-place Conv-BN fusion."""

    def __init__(
        self,
        c_in: int,
        c_out: int,
        k: int | tuple[int, int] = 1,
        s: int = 1,
        p: int | tuple[int, int] | None = None,
        g: int = 1,
        d: int = 1,
        act: bool | nn.Module = True,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            c_in,
            c_out,
            k,
            s,
            autopad(k, p, d),
            groups=g,
            dilation=d,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(c_out, eps=1e-3, momentum=0.03)
        self.act: nn.Module = (
            nn.SiLU(inplace=True)
            if act is True
            else (act if isinstance(act, nn.Module) else nn.Identity())
        )
        self._fused: bool = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply conv -> (bn if unfused) -> activation."""
        if getattr(self, "_fused", False):
            return self.forward_fuse(x)
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x: torch.Tensor) -> torch.Tensor:
        """Apply fused conv -> activation without BatchNorm."""
        return self.act(self.conv(x))

    def fuse_conv_bn(self) -> "ConvBNAct":
        """Fuse Conv2d and BatchNorm2d weights in-place for inference/ONNX export."""
        if getattr(self, "_fused", False) or not hasattr(self, "bn"):
            return self

        device = self.conv.weight.device
        dtype = self.conv.weight.dtype
        out_channels = self.conv.out_channels

        fusedconv = (
            nn.Conv2d(
                self.conv.in_channels,
                out_channels,
                kernel_size=self.conv.kernel_size,
                stride=self.conv.stride,
                padding=self.conv.padding,
                dilation=self.conv.dilation,
                groups=self.conv.groups,
                bias=True,
            )
            .requires_grad_(False)
            .to(device=device, dtype=dtype)
        )

        with torch.no_grad():
            w_conv = self.conv.weight.clone().view(out_channels, -1)
            w_bn = torch.diag(
                self.bn.weight.div(torch.sqrt(self.bn.eps + self.bn.running_var))
            )
            fusedconv.weight.copy_(torch.mm(w_bn, w_conv).view(fusedconv.weight.shape))

            b_conv = (
                torch.zeros(out_channels, device=device, dtype=dtype)
                if self.conv.bias is None
                else self.conv.bias
            )
            b_bn = self.bn.bias - self.bn.weight.mul(self.bn.running_mean).div(
                torch.sqrt(self.bn.running_var + self.bn.eps)
            )
            assert fusedconv.bias is not None
            fusedconv.bias.copy_(
                torch.mm(w_bn, b_conv.reshape(-1, 1)).reshape(-1) + b_bn
            )

        self.conv = fusedconv
        delattr(self, "bn")
        self._fused = True
        return self


class DWConv(ConvBNAct):
    """Depthwise convolution block with groups = gcd(c_in, c_out)."""

    def __init__(
        self,
        c_in: int,
        c_out: int,
        k: int | tuple[int, int] = 1,
        s: int = 1,
        d: int = 1,
        act: bool | nn.Module = True,
    ) -> None:
        super().__init__(c_in, c_out, k, s, g=math.gcd(c_in, c_out), d=d, act=act)


class Bottleneck(nn.Module):
    """Standard residual bottleneck block with two ConvBNAct layers."""

    def __init__(
        self,
        c_in: int,
        c_out: int,
        shortcut: bool = True,
        g: int = 1,
        k: tuple[int, int] = (3, 3),
        e: float = 0.5,
    ) -> None:
        super().__init__()
        c_ = int(c_out * e)
        self.cv1 = ConvBNAct(c_in, c_, k[0], 1)
        self.cv2 = ConvBNAct(c_, c_out, k[1], 1, g=g)
        self.add = shortcut and c_in == c_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply bottleneck transform with optional residual shortcut."""
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))

"""ONNX-friendly attention blocks (Attention, PSABlock, C2PSA) for YOLO11/YOLO26."""

from __future__ import annotations

import torch
import torch.nn as nn

from ._base_blocks import ConvBNAct

__all__ = ["Attention", "PSABlock", "C2PSA"]


class Attention(nn.Module):
    """Multi-head self-attention with 1x1 Conv2d, explicit matmul, and depthwise positional encoding."""

    def __init__(self, dim: int, num_heads: int = 8, attn_ratio: float = 0.5) -> None:
        super().__init__()
        if num_heads <= 0 or dim % num_heads != 0 or dim // num_heads == 0:
            num_heads = max(1, dim // 32)
            while num_heads > 1 and dim % num_heads != 0:
                num_heads -= 1

        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.key_dim = max(1, int(self.head_dim * attn_ratio))
        self.scale = self.key_dim**-0.5

        nh_kd = self.key_dim * num_heads
        h = dim + nh_kd * 2
        self.qkv = ConvBNAct(dim, h, 1, act=False)
        self.proj = ConvBNAct(dim, dim, 1, act=False)
        self.pe = ConvBNAct(dim, dim, 3, 1, g=dim, act=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        n = h * w
        qkv = self.qkv(x).view(b, self.num_heads, self.key_dim * 2 + self.head_dim, n)
        q, k, v = qkv.split([self.key_dim, self.key_dim, self.head_dim], dim=2)

        attn = torch.matmul(q.transpose(-2, -1), k) * self.scale
        attn = attn.softmax(dim=-1)

        x_out = torch.matmul(v, attn.transpose(-2, -1)).view(b, c, h, w) + self.pe(v.reshape(b, c, h, w))
        return self.proj(x_out)


class PSABlock(nn.Module):
    """Position-Sensitive Attention block with feed-forward network and optional residual shortcut."""

    def __init__(
        self,
        c: int,
        attn_ratio: float = 0.5,
        num_heads: int | None = None,
        shortcut: bool = True,
    ) -> None:
        super().__init__()
        resolved_heads = num_heads if num_heads is not None else max(1, c // 64)
        self.attn = Attention(c, num_heads=resolved_heads, attn_ratio=attn_ratio)
        self.ffn = nn.Sequential(
            ConvBNAct(c, c * 2, 1),
            ConvBNAct(c * 2, c, 1, act=False),
        )
        self.add = shortcut

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(x) if self.add else self.attn(x)
        x = x + self.ffn(x) if self.add else self.ffn(x)
        return x


class C2PSA(nn.Module):
    """Cross-Stage Partial block with Position-Sensitive Attention (C2PSA)."""

    def __init__(self, c_in: int, c_out: int, n: int = 1, e: float = 0.5) -> None:
        super().__init__()
        self.c = max(1, int(c_out * e))
        self.cv1 = ConvBNAct(c_in, 2 * self.c, 1, 1)
        self.cv2 = ConvBNAct(2 * self.c, c_out, 1, 1)
        self.m = nn.Sequential(
            *(PSABlock(self.c, attn_ratio=0.5, num_heads=max(1, self.c // 64)) for _ in range(n))
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = torch.chunk(self.cv1(x), 2, dim=1)
        b = self.m(b)
        return self.cv2(torch.cat((a, b), dim=1))

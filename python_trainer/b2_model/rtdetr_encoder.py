"""RT-DETR HybridEncoder (AIFI + CCFM) compatible with ONNX opset 17."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from .blocks import C3k2, ConvBNAct

__all__ = [
    "build_2d_sincos_pos_embed",
    "MultiHeadSelfAttention",
    "TransformerEncoderLayer",
    "AIFI",
    "HybridEncoder",
]


def build_2d_sincos_pos_embed(
    height: torch.Tensor | int,
    width: torch.Tensor | int,
    embed_dim: int,
    temperature: float = 10000.0,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build ONNX opset-17 compatible 2D sinusoidal positional embeddings ``(1, H*W, D)``."""
    if embed_dim % 4 != 0:
        raise ValueError(f"embed_dim must be divisible by 4, got {embed_dim}.")
    pos_dim = embed_dim // 4

    h_idx = torch.arange(height, device=device, dtype=dtype)
    w_idx = torch.arange(width, device=device, dtype=dtype)

    omega = torch.arange(pos_dim, device=device, dtype=dtype) / float(pos_dim)
    omega = 1.0 / (float(temperature) ** omega)

    out_h = h_idx.unsqueeze(1) * omega.unsqueeze(0)  # (H, pos_dim)
    out_w = w_idx.unsqueeze(1) * omega.unsqueeze(0)  # (W, pos_dim)

    sin_h = torch.sin(out_h).unsqueeze(1).expand(-1, out_w.shape[0], -1)
    cos_h = torch.cos(out_h).unsqueeze(1).expand(-1, out_w.shape[0], -1)
    sin_w = torch.sin(out_w).unsqueeze(0).expand(out_h.shape[0], -1, -1)
    cos_w = torch.cos(out_w).unsqueeze(0).expand(out_h.shape[0], -1, -1)

    pos = torch.cat((sin_h, cos_h, sin_w, cos_w), dim=-1)  # (H, W, embed_dim)
    return pos.reshape(1, -1, embed_dim)


class MultiHeadSelfAttention(nn.Module):
    """Pure PyTorch opset-17 multi-head attention (matmul + softmax)."""

    def __init__(self, embed_dim: int, num_heads: int = 8) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})."
            )
        self.embed_dim = int(embed_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.embed_dim // self.num_heads
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        self.q_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.v_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> torch.Tensor:
        bsz, q_len, _ = query.shape
        _, k_len, _ = key.shape

        q = (
            self.q_proj(query)
            .view(bsz, q_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            self.k_proj(key)
            .view(bsz, k_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(value)
            .view(bsz, k_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn_probs = torch.softmax(attn_scores, dim=-1)
        attn_out = torch.matmul(attn_probs, v)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, q_len, self.embed_dim)
        return self.out_proj(attn_out)


class TransformerEncoderLayer(nn.Module):
    """Post-norm Transformer encoder layer with 2D positional addition on Q/K."""

    def __init__(
        self,
        d_model: int = 256,
        nhead: int = 8,
        dim_feedforward: int = 512,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.self_attn = MultiHeadSelfAttention(d_model, num_heads=nhead)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, src: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        qk = src + pos
        attn_out = self.self_attn(qk, qk, src)
        src = self.norm1(src + self.dropout(attn_out))
        ffn_out = self.linear2(self.dropout(self.act(self.linear1(src))))
        return self.norm2(src + self.dropout(ffn_out))


class AIFI(nn.Module):
    """Attention-based Intra-scale Feature Interaction on the highest-level feature map (P5)."""

    def __init__(
        self,
        c_in: int,
        hidden_dim: int = 256,
        num_heads: int = 8,
        dim_feedforward: int = 512,
        num_layers: int = 1,
    ) -> None:
        super().__init__()
        self.input_proj = ConvBNAct(c_in, hidden_dim, k=1, s=1)
        self.layers = nn.ModuleList(
            TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=num_heads,
                dim_feedforward=dim_feedforward,
            )
            for _ in range(max(1, int(num_layers)))
        )
        self.hidden_dim = int(hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj = self.input_proj(x)
        bsz, ch, h, w = proj.shape
        pos = build_2d_sincos_pos_embed(
            h, w, self.hidden_dim, device=proj.device, dtype=proj.dtype
        )
        tokens = proj.flatten(2).transpose(1, 2)  # (B, H*W, C)
        for layer in self.layers:
            tokens = layer(tokens, pos)
        return tokens.transpose(1, 2).reshape(bsz, ch, h, w)


class HybridEncoder(nn.Module):
    """RT-DETR HybridEncoder combining AIFI on P5 and CCFM top-down + bottom-up fusion."""

    def __init__(
        self,
        in_channels: tuple[int, int, int],
        hidden_dim: int = 256,
        num_heads: int = 8,
        dim_feedforward: int = 512,
        num_encoder_layers: int = 1,
        depth_multiple: float = 0.5,
    ) -> None:
        super().__init__()
        if len(in_channels) != 3:
            raise ValueError(
                f"in_channels must have 3 levels (P3, P4, P5), got {len(in_channels)}."
            )

        self.hidden_dim = int(hidden_dim)
        self.out_channels: tuple[int, int, int] = (
            self.hidden_dim,
            self.hidden_dim,
            self.hidden_dim,
        )

        # AIFI on P5
        self.aifi = AIFI(
            c_in=in_channels[2],
            hidden_dim=self.hidden_dim,
            num_heads=num_heads,
            dim_feedforward=dim_feedforward,
            num_layers=num_encoder_layers,
        )

        # Input projections for P3 and P4 (P5 projected inside AIFI)
        self.proj_p3 = ConvBNAct(in_channels[0], self.hidden_dim, k=1, s=1)
        self.proj_p4 = ConvBNAct(in_channels[1], self.hidden_dim, k=1, s=1)

        n = max(round(2 * float(depth_multiple)), 1)

        # CCFM Top-down FPN
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")
        self.lat_p5 = ConvBNAct(self.hidden_dim, self.hidden_dim, k=1, s=1)
        self.fpn_p4 = C3k2(self.hidden_dim * 2, self.hidden_dim, n=n, c3k=False)
        self.lat_p4 = ConvBNAct(self.hidden_dim, self.hidden_dim, k=1, s=1)
        self.fpn_p3 = C3k2(self.hidden_dim * 2, self.hidden_dim, n=n, c3k=False)

        # CCFM Bottom-up PAN
        self.down_s3 = ConvBNAct(self.hidden_dim, self.hidden_dim, k=3, s=2)
        self.pan_p4 = C3k2(self.hidden_dim * 2, self.hidden_dim, n=n, c3k=False)
        self.down_s4 = ConvBNAct(self.hidden_dim, self.hidden_dim, k=3, s=2)
        self.pan_p5 = C3k2(self.hidden_dim * 2, self.hidden_dim, n=n, c3k=False)

    def forward(
        self,
        features: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode (P3, P4, P5) into multi-scale features (S3, S4, S5)."""
        p3, p4, p5 = features

        f3 = self.proj_p3(p3)
        f4 = self.proj_p4(p4)
        f5 = self.aifi(p5)

        # Top-down FPN
        l5 = self.lat_p5(f5)
        h4 = self.fpn_p4(torch.cat((self.upsample(l5), f4), dim=1))
        l4 = self.lat_p4(h4)
        s3 = self.fpn_p3(torch.cat((self.upsample(l4), f3), dim=1))

        # Bottom-up PAN
        s4 = self.pan_p4(torch.cat((self.down_s3(s3), l4), dim=1))
        s5 = self.pan_p5(torch.cat((self.down_s4(s4), l5), dim=1))

        return (s3, s4, s5)

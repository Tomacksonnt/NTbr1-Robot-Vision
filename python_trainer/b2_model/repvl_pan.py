"""RepVL-PAN (Re-parameterizable Vision-Language Path Aggregation Network) for YOLO-World."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import load_model_config
from .blocks import C3k2, ConvBNAct, make_divisible

__all__ = [
    "MaxSigmoidAttnBlock",
    "TextGuidedC3k2",
    "ImagePoolingAttn",
    "RepVLPAN",
]


def _resolve_num_heads(channels: int, requested_heads: int) -> int:
    """Resolve a valid head count dividing ``channels`` evenly."""
    nh = max(1, min(int(requested_heads), int(channels)))
    while nh > 1 and channels % nh != 0:
        nh -= 1
    return nh


def _effective_conv_weight_bias(block: ConvBNAct) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract effective ``(weight, bias)`` from a fused or unfused 1x1 ``ConvBNAct``."""
    w = block.conv.weight
    device = w.device
    dtype = w.dtype
    out_ch = block.conv.out_channels

    if getattr(block, "_fused", False) or not hasattr(block, "bn"):
        b = (
            block.conv.bias
            if block.conv.bias is not None
            else torch.zeros(out_ch, device=device, dtype=dtype)
        )
        return w, b

    bn = block.bn
    scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    w_eff = w * scale.view(-1, 1, 1, 1)
    b_conv = (
        block.conv.bias
        if block.conv.bias is not None
        else torch.zeros(out_ch, device=device, dtype=dtype)
    )
    b_eff = (b_conv - bn.running_mean) * scale + bn.bias
    return w_eff, b_eff


class MaxSigmoidAttnBlock(nn.Module):
    """Max-Sigmoid Vision-Language spatial attention with static 1x1 Conv2d text baking."""

    def __init__(
        self,
        channels: int,
        embed_dim: int = 512,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.channels = int(channels)
        self.embed_dim = int(embed_dim)
        self.num_heads = _resolve_num_heads(self.channels, num_heads)
        self.head_dim = self.channels // self.num_heads
        self.scale = float(self.head_dim) ** -0.5

        self.guide_conv = ConvBNAct(self.channels, self.channels, k=1, act=False)
        self.value_conv = ConvBNAct(self.channels, self.channels, k=3, act=True)
        self.proj_conv = ConvBNAct(self.channels, self.channels, k=1, act=False)
        self.text_proj = nn.Linear(self.embed_dim, self.channels, bias=False)
        self.attn_bias = nn.Parameter(torch.zeros(self.num_heads, dtype=torch.float32))

        self.baked_proj: nn.Conv2d | None = None
        self._baked: bool = False
        self.num_baked_classes: int = 0

    @property
    def is_baked(self) -> bool:
        return self._baked and self.baked_proj is not None

    def _compute_text_conv_params(
        self, text_2d: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Compute equivalent 1x1 Conv2d ``(weight, bias, num_classes)`` for ``(K, D)`` text."""
        num_classes = int(text_2d.shape[0])
        if num_classes <= 0 or int(text_2d.shape[1]) != self.embed_dim:
            raise ValueError(
                f"Expected text_embeds shape (K>0, {self.embed_dim}), got {tuple(text_2d.shape)}."
            )

        device = self.guide_conv.conv.weight.device
        dtype = self.guide_conv.conv.weight.dtype
        text_in = text_2d.to(device=device, dtype=dtype)

        w_g, b_g = _effective_conv_weight_bias(self.guide_conv)
        w_g_heads = w_g.view(self.num_heads, self.head_dim, self.channels)
        b_g_heads = b_g.view(self.num_heads, self.head_dim)

        t_proj = self.text_proj(text_in).view(num_classes, self.num_heads, self.head_dim)
        out_channels = self.num_heads * num_classes

        w_baked = (torch.einsum("khd,hdc->hkc", t_proj, w_g_heads) * self.scale).reshape(
            out_channels, self.channels, 1, 1
        )
        b_baked = (
            torch.einsum("khd,hd->hk", t_proj, b_g_heads) * self.scale
            + self.attn_bias.to(device=device, dtype=dtype).view(self.num_heads, 1)
        ).reshape(out_channels)
        return w_baked, b_baked, num_classes

    @torch.no_grad()
    def bake_text_proj(self, text_embeds: torch.Tensor) -> nn.Conv2d:
        """Fold ``guide_conv`` and ``text_proj(text_embeds)`` into a static ``1x1 Conv2d``."""
        if text_embeds.ndim == 3:
            if text_embeds.shape[0] != 1:
                raise ValueError(
                    f"bake_text_proj expects batch size 1 or 2D (K, D), got {tuple(text_embeds.shape)}."
                )
            text_2d = text_embeds[0]
        elif text_embeds.ndim == 2:
            text_2d = text_embeds
        else:
            raise ValueError(
                f"text_embeds must have shape (K, D) or (1, K, D), got {tuple(text_embeds.shape)}."
            )

        w_baked, b_baked, num_classes = self._compute_text_conv_params(text_2d.detach())
        out_channels = self.num_heads * num_classes
        baked_conv = (
            nn.Conv2d(
                self.channels,
                out_channels,
                kernel_size=1,
                bias=True,
                device=w_baked.device,
                dtype=w_baked.dtype,
            )
            .requires_grad_(False)
        )
        baked_conv.weight.copy_(w_baked)
        assert baked_conv.bias is not None
        baked_conv.bias.copy_(b_baked)

        self.baked_proj = baked_conv
        self._baked = True
        self.num_baked_classes = num_classes
        return baked_conv

    def forward(
        self,
        x: torch.Tensor,
        text_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply Max-Sigmoid text-guided spatial attention residual."""
        b, c, h, w = x.shape

        if self.is_baked:
            assert self.baked_proj is not None
            sim = self.baked_proj(x).view(b, self.num_heads, self.num_baked_classes, h, w)
        else:
            if text_embeds is None:
                raise ValueError(
                    "text_embeds must be provided when MaxSigmoidAttnBlock is not baked."
                )
            if not self.training and (
                text_embeds.ndim == 2 or (text_embeds.ndim == 3 and text_embeds.shape[0] == 1)
            ):
                t_2d = text_embeds[0] if text_embeds.ndim == 3 else text_embeds
                w_dyn, b_dyn, k_classes = self._compute_text_conv_params(t_2d)
                sim = F.conv2d(x, w_dyn, b_dyn).view(b, self.num_heads, k_classes, h, w)
            else:
                if text_embeds.ndim == 2:
                    t_in = text_embeds.unsqueeze(0).expand(b, -1, -1)
                elif text_embeds.ndim == 3:
                    t_in = (
                        text_embeds.expand(b, -1, -1)
                        if text_embeds.shape[0] == 1 and b > 1
                        else text_embeds
                    )
                else:
                    raise ValueError(
                        f"text_embeds must be 2D or 3D, got {tuple(text_embeds.shape)}."
                    )

                k_classes = int(t_in.shape[1])
                x_g = self.guide_conv(x).view(b, self.num_heads, self.head_dim, h, w)
                t_g = self.text_proj(t_in).view(b, k_classes, self.num_heads, self.head_dim)
                sim = (
                    torch.einsum("bhdyx,bkhd->bhkyx", x_g, t_g) * self.scale
                    + self.attn_bias.view(1, self.num_heads, 1, 1, 1)
                )

        attn = torch.amax(sim, dim=2, keepdim=False).sigmoid().unsqueeze(2)
        val = self.value_conv(x).view(b, self.num_heads, self.head_dim, h, w)
        out = (val * attn).reshape(b, c, h, w)
        return x + self.proj_conv(out)


class TextGuidedC3k2(nn.Module):
    """C3k2 block augmented with a MaxSigmoidAttnBlock (T-CSPLayer)."""

    def __init__(
        self,
        c_in: int,
        c_out: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        embed_dim: int = 512,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.c3k2 = C3k2(c_in, c_out, n=n, c3k=c3k, e=e)
        self.attn = MaxSigmoidAttnBlock(c_out, embed_dim=embed_dim, num_heads=num_heads)

    def bake_text_proj(self, text_embeds: torch.Tensor) -> nn.Conv2d:
        """Bake text projection inside the inner MaxSigmoidAttnBlock."""
        return self.attn.bake_text_proj(text_embeds)

    def forward(
        self,
        x: torch.Tensor,
        text_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.attn(self.c3k2(x), text_embeds)


class ImagePoolingAttn(nn.Module):
    """Multi-scale visual-to-text cross-attention updating text embeddings dynamically."""

    def __init__(
        self,
        in_channels: tuple[int, int, int],
        embed_dim: int = 512,
        num_heads: int = 4,
        pool_size: int = 3,
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.num_heads = _resolve_num_heads(self.embed_dim, num_heads)
        self.head_dim = self.embed_dim // self.num_heads
        self.scale = float(self.head_dim) ** -0.5
        self.pool_size = int(pool_size)

        self.pool = nn.AdaptiveMaxPool2d(self.pool_size)
        self.vis_projs = nn.ModuleList(
            nn.Conv2d(int(c), self.embed_dim, kernel_size=1) for c in in_channels
        )
        self.norm_vis = nn.LayerNorm(self.embed_dim)
        self.norm_txt = nn.LayerNorm(self.embed_dim)
        self.q_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.v_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.gate = nn.Parameter(torch.zeros(1, dtype=torch.float32))

    def forward(
        self,
        features: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        text_embeds: torch.Tensor,
    ) -> torch.Tensor:
        """Update text embeddings ``(K, D)`` or ``(B, K, D)`` using pooled multi-scale features."""
        batch_size = int(features[0].shape[0])
        if text_embeds.ndim == 2:
            txt = text_embeds.unsqueeze(0).expand(batch_size, -1, -1)
        elif text_embeds.ndim == 3:
            txt = (
                text_embeds.expand(batch_size, -1, -1)
                if text_embeds.shape[0] == 1 and batch_size > 1
                else text_embeds
            )
        else:
            raise ValueError(
                f"text_embeds must have shape (K, D) or (B, K, D), got {tuple(text_embeds.shape)}."
            )

        vis_tokens = [
            proj(self.pool(feat)).flatten(2).transpose(1, 2)
            for proj, feat in zip(self.vis_projs, features)
        ]
        vis = self.norm_vis(torch.cat(vis_tokens, dim=1))
        txt_norm = self.norm_txt(txt)

        b, k, d = txt.shape
        m = vis.shape[1]
        q = self.q_proj(txt_norm).view(b, k, self.num_heads, self.head_dim).transpose(1, 2)
        k_t = self.k_proj(vis).view(b, m, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(vis).view(b, m, self.num_heads, self.head_dim).transpose(1, 2)

        attn = torch.matmul(q, k_t.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, k, d)

        updated = txt + torch.tanh(self.gate) * self.out_proj(ctx)
        return F.normalize(updated, p=2.0, dim=-1, eps=1e-6)


class RepVLPAN(nn.Module):
    """RepVL-PAN neck fusing multi-scale visual features with text guidance."""

    def __init__(
        self,
        in_channels: tuple[int, int, int],
        config: dict[str, Any] | str | Path,
        embed_dim: int | None = None,
        num_heads: int | None = None,
    ) -> None:
        super().__init__()
        if len(in_channels) != 3:
            raise ValueError(
                f"in_channels must contain 3 elements (P3, P4, P5), got {len(in_channels)}."
            )

        cfg = load_model_config(config)
        scales_cfg = cfg.get("scales", {})
        neck_cfg = cfg.get("neck", {})

        depth_multiple = float(scales_cfg.get("depth_multiple", 1.0))
        width_multiple = float(scales_cfg.get("width_multiple", 1.0))
        max_channels = int(scales_cfg.get("max_channels", 1024))

        raw_out_channels = neck_cfg.get("out_channels", [256, 512, 1024])
        c3, c4, c5 = [
            make_divisible(min(int(c), max_channels) * width_multiple, 8)
            for c in raw_out_channels
        ]
        n = max(round(2 * depth_multiple), 1)
        c3k_flags = [bool(f) for f in neck_cfg.get("c3k_flags", [False, False, True])]
        upsample_mode = str(neck_cfg.get("upsample_mode", "nearest"))

        self.embed_dim = int(embed_dim if embed_dim is not None else neck_cfg.get("embed_dim", 512))
        self.num_heads = int(num_heads if num_heads is not None else neck_cfg.get("num_heads", 4))

        self.upsample = nn.Upsample(scale_factor=2, mode=upsample_mode)
        self.td_p4 = TextGuidedC3k2(
            in_channels[2] + in_channels[1],
            c4,
            n=n,
            c3k=c3k_flags[0],
            embed_dim=self.embed_dim,
            num_heads=self.num_heads,
        )
        self.td_p3 = TextGuidedC3k2(
            c4 + in_channels[0],
            c3,
            n=n,
            c3k=c3k_flags[0],
            embed_dim=self.embed_dim,
            num_heads=self.num_heads,
        )

        self.down_p3 = ConvBNAct(c3, c3, k=3, s=2)
        self.bu_p4 = TextGuidedC3k2(
            c3 + c4,
            c4,
            n=n,
            c3k=c3k_flags[1],
            embed_dim=self.embed_dim,
            num_heads=self.num_heads,
        )
        self.down_p4 = ConvBNAct(c4, c4, k=3, s=2)
        self.bu_p5 = TextGuidedC3k2(
            c4 + in_channels[2],
            c5,
            n=n,
            c3k=c3k_flags[2],
            embed_dim=self.embed_dim,
            num_heads=self.num_heads,
        )

        self.image_pool_attn = ImagePoolingAttn(
            in_channels=in_channels,
            embed_dim=self.embed_dim,
            num_heads=self.num_heads,
        )
        self.out_channels: tuple[int, int, int] = (c3, c4, c5)
        self.is_baked: bool = False

    @torch.no_grad()
    def bake_vocabulary(self, text_embeds: torch.Tensor) -> None:
        """Bake static text embeddings into every MaxSigmoidAttnBlock in the neck."""
        for block in (self.td_p4, self.td_p3, self.bu_p4, self.bu_p5):
            block.bake_text_proj(text_embeds)
        self.is_baked = True

    def forward_with_text(
        self,
        features: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        text_embeds: torch.Tensor | None = None,
        use_image_pooling: bool = True,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor | None]:
        """Run RepVL-PAN and return ``((N3, N4, N5), updated_text_embeds)``."""
        p3, p4, p5 = features

        if self.is_baked:
            guide_text: torch.Tensor | None = None
        else:
            if text_embeds is None:
                raise ValueError("text_embeds is required when RepVLPAN is not baked.")
            guide_text = (
                self.image_pool_attn(features, text_embeds)
                if use_image_pooling
                else text_embeds
            )

        h4 = self.td_p4(torch.cat((self.upsample(p5), p4), dim=1), guide_text)
        n3 = self.td_p3(torch.cat((self.upsample(h4), p3), dim=1), guide_text)
        n4 = self.bu_p4(torch.cat((self.down_p3(n3), h4), dim=1), guide_text)
        n5 = self.bu_p5(torch.cat((self.down_p4(n4), p5), dim=1), guide_text)
        return (n3, n4, n5), guide_text

    def forward(
        self,
        features: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        text_embeds: torch.Tensor | None = None,
        use_image_pooling: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run RepVL-PAN and return fused multi-scale features ``(N3, N4, N5)``."""
        feats, _ = self.forward_with_text(
            features,
            text_embeds=text_embeds,
            use_image_pooling=use_image_pooling,
        )
        return feats

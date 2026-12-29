"""PAN-FPN feature fusion neck for the B2 detection model."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import yaml

from .blocks import C3k2, ConvBNAct, make_divisible


def _load_config(config: dict[str, Any] | str | Path) -> dict[str, Any]:
    """Load YAML configuration from path or return a mapping directly."""
    if isinstance(config, (str, Path)):
        with Path(config).open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle)
        if not isinstance(loaded, dict):
            raise ValueError("Neck YAML configuration must deserialize to a mapping.")
        return loaded
    if not isinstance(config, dict):
        raise TypeError("config must be a dict, str, or Path.")
    return config


class B2PanFpnNeck(nn.Module):
    """Path Aggregation Feature Pyramid Network (PAN-FPN) neck for P3/P4/P5 fusion."""

    def __init__(
        self,
        in_channels: tuple[int, int, int],
        config: dict[str, Any] | str | Path,
    ) -> None:
        super().__init__()
        if len(in_channels) != 3:
            raise ValueError(
                f"in_channels must contain exactly 3 elements (P3, P4, P5), got {len(in_channels)}."
            )

        cfg = _load_config(config)
        scales_cfg = cfg.get("scales", {})
        neck_cfg = cfg.get("neck", {})

        depth_multiple = float(scales_cfg.get("depth_multiple", 1.0))
        width_multiple = float(scales_cfg.get("width_multiple", 1.0))
        max_channels = int(scales_cfg.get("max_channels", 1024))

        raw_out_channels = neck_cfg.get("out_channels", [256, 512, 1024])
        if len(raw_out_channels) != 3:
            raise ValueError(
                f"neck.out_channels must contain exactly 3 elements, got {len(raw_out_channels)}."
            )

        c3, c4, c5 = [
            make_divisible(min(int(c), max_channels) * width_multiple, 8)
            for c in raw_out_channels
        ]
        n = max(round(2 * depth_multiple), 1)

        c3k_flags = [bool(f) for f in neck_cfg.get("c3k_flags", [False, False, True])]
        if len(c3k_flags) != 3:
            raise ValueError(
                f"neck.c3k_flags must contain exactly 3 elements, got {len(c3k_flags)}."
            )

        upsample_mode = str(neck_cfg.get("upsample_mode", "nearest"))

        # Top-down pathway
        self.upsample = nn.Upsample(scale_factor=2, mode=upsample_mode)
        self.td_p4 = C3k2(in_channels[2] + in_channels[1], c4, n=n, c3k=c3k_flags[0])
        self.td_p3 = C3k2(c4 + in_channels[0], c3, n=n, c3k=c3k_flags[0])

        # Bottom-up pathway
        self.down_p3 = ConvBNAct(c3, c3, k=3, s=2)
        self.bu_p4 = C3k2(c3 + c4, c4, n=n, c3k=c3k_flags[1])
        self.down_p4 = ConvBNAct(c4, c4, k=3, s=2)
        self.bu_p5 = C3k2(c4 + in_channels[2], c5, n=n, c3k=c3k_flags[2])

        self.out_channels: tuple[int, int, int] = (c3, c4, c5)

    def forward(
        self,
        features: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fuse backbone multi-scale features (P3, P4, P5) into (N3, N4, N5)."""
        p3, p4, p5 = features
        h4 = self.td_p4(torch.cat((self.upsample(p5), p4), dim=1))
        n3 = self.td_p3(torch.cat((self.upsample(h4), p3), dim=1))
        n4 = self.bu_p4(torch.cat((self.down_p3(n3), h4), dim=1))
        n5 = self.bu_p5(torch.cat((self.down_p4(n4), p5), dim=1))
        return (n3, n4, n5)


__all__ = ["B2PanFpnNeck"]

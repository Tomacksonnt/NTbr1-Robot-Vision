"""Configurable B2-Net backbone built from YAML model definitions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import yaml

from .blocks import C2PSA, C3k2, SPPF, ConvBNAct, make_divisible

__all__ = ["load_model_config", "B2Backbone"]


def load_model_config(config: dict[str, Any] | str | Path) -> dict[str, Any]:
    """Load a B2-Net model configuration from a dict or YAML file path."""
    if isinstance(config, (str, Path)):
        path = Path(config)
        with path.open("r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f)
        if not isinstance(loaded, dict):
            raise ValueError(f"Expected a YAML mapping in {path}, got {type(loaded).__name__}")
        return loaded
    if isinstance(config, dict):
        return config
    raise TypeError(
        f"config must be a dict, str, or Path, got {type(config).__name__}"
    )


class B2Backbone(nn.Module):
    """Multi-scale feature extraction backbone (P3, P4, P5) for B2-Net."""

    def __init__(
        self,
        config: dict[str, Any] | str | Path,
        in_channels: int = 3,
    ) -> None:
        super().__init__()
        cfg = load_model_config(config)
        self.config: dict[str, Any] = cfg
        self.output_layers: list[int] = [int(i) for i in cfg["backbone"]["output_layers"]]
        self._output_layer_set: set[int] = set(self.output_layers)

        scales = cfg["scales"]
        depth_multiple = float(scales["depth_multiple"])
        width_multiple = float(scales["width_multiple"])
        max_channels = int(scales["max_channels"])

        stages: list[nn.Module] = []
        ch_history: list[int] = []

        for stage_spec in cfg["backbone"]["stages"]:
            from_idx, repeats, module_name, args = stage_spec
            repeats = int(repeats)
            c_prev = in_channels if not ch_history else ch_history[int(from_idx)]

            raw_c = int(args[0])
            c_out = make_divisible(min(raw_c, max_channels) * width_multiple, 8)
            n = max(round(repeats * depth_multiple), 1) if repeats > 1 else 1

            module: nn.Module
            if module_name == "ConvBNAct":
                module = ConvBNAct(c_prev, c_out, *args[1:])
            elif module_name == "C3k2":
                c3k = bool(args[1]) if len(args) > 1 else False
                e = float(args[2]) if len(args) > 2 else 0.5
                module = C3k2(c_prev, c_out, n=n, c3k=c3k, e=e)
            elif module_name == "SPPF":
                k = int(args[1]) if len(args) > 1 else 5
                module = SPPF(c_prev, c_out, k=k)
            elif module_name == "C2PSA":
                module = C2PSA(c_prev, c_out, n=n)
            else:
                raise ValueError(f"Unsupported backbone module: {module_name!r}")

            stages.append(module)
            ch_history.append(c_out)

        self.stages = nn.ModuleList(stages)
        self.out_channels: tuple[int, ...] = tuple(ch_history[i] for i in self.output_layers)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract multi-scale feature maps (P3, P4, P5) at `self.output_layers`."""
        outputs: dict[int, torch.Tensor] = {}
        for idx, stage in enumerate(self.stages):
            x = stage(x)
            if idx in self._output_layer_set:
                outputs[idx] = x
        return tuple(outputs[idx] for idx in self.output_layers)  # type: ignore[return-value]

"""Gradio web application showcase for B2 Robot Vision Part 4 capabilities."""

from .gradio_showcase import build_demo, main
from .sample_assets import (
    build_ntbr1_sample_scene,
    build_tabletop_sample_scene,
    build_yoloworld_sample_scene,
)

__all__ = [
    "build_demo",
    "main",
    "build_ntbr1_sample_scene",
    "build_tabletop_sample_scene",
    "build_yoloworld_sample_scene",
]

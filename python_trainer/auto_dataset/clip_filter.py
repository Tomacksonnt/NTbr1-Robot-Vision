"""Perceptual hashing deduplication and CLIP-based ROI verification filters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .auto_labeler import DetectedBox

DEFAULT_NEGATIVE_PROMPTS: tuple[str, ...] = (
    "background",
    "empty scene",
    "blurry texture",
    "noise",
)


def _build_dct_matrix(size: int) -> np.ndarray:
    """Build an orthonormal 1D DCT-II transform matrix of shape `(size, size)`."""
    n = np.arange(size, dtype=np.float64)[None, :]
    k = np.arange(size, dtype=np.float64)[:, None]
    matrix = np.cos((np.pi / float(size)) * (n + 0.5) * k)
    matrix[0, :] *= math.sqrt(1.0 / float(size))
    matrix[1:, :] *= math.sqrt(2.0 / float(size))
    return matrix


_DCT_MATRIX_32: np.ndarray = _build_dct_matrix(32)


def compute_phash_64(image: Image.Image) -> int:
    """Compute a 64-bit perceptual hash (pHash) via pure-NumPy 2D DCT-II."""
    gray_32 = image.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    arr = np.asarray(gray_32, dtype=np.float64)

    dct_2d = _DCT_MATRIX_32 @ arr @ _DCT_MATRIX_32.T
    low_freq = dct_2d[:8, :8]

    flat = low_freq.ravel()
    # Exclude DC component (0, 0) when computing median for brightness invariance.
    median = float(np.median(flat[1:]))

    phash = 0
    for val in flat:
        phash = (phash << 1) | (1 if float(val) > median else 0)
    return phash


def hamming_distance(h1: int, h2: int) -> int:
    """Return the Hamming distance between two integer bit hashes."""
    return (h1 ^ h2).bit_count()


class PerceptualDeduplicator:
    """Deduplicate images using 64-bit pHash and a maximum Hamming distance."""

    def __init__(self, max_hamming_dist: int = 4) -> None:
        if max_hamming_dist < 0:
            raise ValueError(f"max_hamming_dist must be >= 0, got {max_hamming_dist}")
        self.max_hamming_dist = int(max_hamming_dist)
        self._seen_hashes: list[int] = []

    def is_duplicate(self, image: Image.Image) -> tuple[bool, int]:
        """Check whether `image` duplicates a previously seen image.

        If not a duplicate, records its hash and returns `(False, phash)`.
        """
        phash = compute_phash_64(image)
        for seen in self._seen_hashes:
            if hamming_distance(phash, seen) <= self.max_hamming_dist:
                return (True, phash)

        self._seen_hashes.append(phash)
        return (False, phash)

    def filter_paths(self, image_paths: list[Path]) -> tuple[list[Path], list[Path]]:
        """Partition `image_paths` into `(kept, removed)` based on perceptual duplicates."""
        kept: list[Path] = []
        removed: list[Path] = []

        for path in image_paths:
            with Image.open(path) as img:
                is_dup, _ = self.is_duplicate(img)
            if is_dup:
                removed.append(path)
            else:
                kept.append(path)

        return (kept, removed)


class BaseRoiVerifier(ABC):
    """Abstract base class for verifying candidate detection ROIs against prompts."""

    @abstractmethod
    def score_roi(
        self,
        crop: Image.Image,
        class_name: str,
        negative_prompts: list[str],
    ) -> tuple[float, float]:
        """Score an ROI crop and return `(target_sim, max_negative_sim)`."""

    def filter_boxes(
        self,
        image: Image.Image,
        boxes: list[DetectedBox],
        min_target_sim: float = 0.22,
        margin: float = 0.02,
        pad_ratio: float = 0.10,
        negative_prompts: list[str] | None = None,
    ) -> list[DetectedBox]:
        """Crop each box with padding and retain boxes passing similarity thresholds."""
        if not boxes or image.width <= 0 or image.height <= 0:
            return []

        rgb_image = image.convert("RGB")
        img_w, img_h = rgb_image.size
        pad = max(0.0, float(pad_ratio))
        neg_prompts = (
            list(DEFAULT_NEGATIVE_PROMPTS)
            if negative_prompts is None
            else list(negative_prompts)
        )

        kept: list[DetectedBox] = []
        for box in boxes:
            bw = box.w * img_w
            bh = box.h * img_h
            cx = box.cx * img_w
            cy = box.cy * img_h

            pad_x = bw * pad
            pad_y = bh * pad

            x1 = max(0, min(img_w, math.floor(cx - (bw * 0.5) - pad_x)))
            y1 = max(0, min(img_h, math.floor(cy - (bh * 0.5) - pad_y)))
            x2 = max(0, min(img_w, math.ceil(cx + (bw * 0.5) + pad_x)))
            y2 = max(0, min(img_h, math.ceil(cy + (bh * 0.5) + pad_y)))

            if x2 <= x1 or y2 <= y1:
                continue

            crop = rgb_image.crop((x1, y1, x2, y2))
            if crop.width <= 0 or crop.height <= 0:
                continue

            target_sim, max_neg_sim = self.score_roi(crop, box.label, neg_prompts)
            if target_sim >= min_target_sim and target_sim > max_neg_sim + margin:
                kept.append(box)

        return kept


class ClipRoiVerifier(BaseRoiVerifier):
    """ROI verifier backed by HuggingFace CLIP with lazy model loading or a custom scorer."""

    def __init__(
        self,
        model_name: str = "openai/clip-vit-base-patch32",
        device: str | None = None,
        scorer_fn: Callable[[Image.Image, str, list[str]], tuple[float, float]] | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self._scorer_fn = scorer_fn
        self._processor: Any = None
        self._model: Any = None
        self._resolved_device: str | None = None

    def _ensure_model(self) -> tuple[Any, Any, str]:
        """Lazily import `transformers`/`torch` and load CLIP weights on first inference."""
        if (
            self._processor is not None
            and self._model is not None
            and self._resolved_device is not None
        ):
            return (self._processor, self._model, self._resolved_device)

        import torch
        from transformers import CLIPModel, CLIPProcessor

        resolved_device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        processor = CLIPProcessor.from_pretrained(self.model_name)
        model = CLIPModel.from_pretrained(self.model_name)
        model = model.to(resolved_device)
        model.eval()

        self._processor = processor
        self._model = model
        self._resolved_device = resolved_device
        return (processor, model, resolved_device)

    def score_roi(
        self,
        crop: Image.Image,
        class_name: str,
        negative_prompts: list[str],
    ) -> tuple[float, float]:
        if self._scorer_fn is not None:
            target_sim, max_neg_sim = self._scorer_fn(
                crop,
                class_name,
                list(negative_prompts),
            )
            return (float(target_sim), float(max_neg_sim))

        processor, model, device = self._ensure_model()
        import torch

        target_prompt = f"a photo of a {class_name.replace('_', ' ')}"
        neg_texts = [prompt for prompt in negative_prompts if prompt]
        prompts = [target_prompt, *neg_texts]

        inputs = processor(
            text=prompts,
            images=crop.convert("RGB"),
            return_tensors="pt",
            padding=True,
        )
        inputs = {
            key: value.to(device) if hasattr(value, "to") else value
            for key, value in inputs.items()
        }

        with torch.no_grad():
            outputs = model(**inputs)
            image_embeds = outputs.image_embeds
            text_embeds = outputs.text_embeds

            image_embeds = image_embeds / image_embeds.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            text_embeds = text_embeds / text_embeds.norm(dim=-1, keepdim=True).clamp(min=1e-12)

            similarities = (image_embeds @ text_embeds.T).squeeze(0)

        target_sim = float(similarities[0].item())
        max_neg_sim = (
            float(similarities[1:].max().item()) if len(neg_texts) > 0 else -1.0
        )
        return (target_sim, max_neg_sim)


__all__ = [
    "BaseRoiVerifier",
    "ClipRoiVerifier",
    "DEFAULT_NEGATIVE_PROMPTS",
    "PerceptualDeduplicator",
    "compute_phash_64",
    "hamming_distance",
]

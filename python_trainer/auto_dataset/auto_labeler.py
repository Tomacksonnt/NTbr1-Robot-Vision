"""Zero-shot and heuristic offline auto-labelers producing YOLO-format detections."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image


@dataclass(frozen=True)
class DetectedBox:
    """Normalized YOLO-format bounding box detection."""

    class_id: int
    label: str
    confidence: float
    cx: float
    cy: float
    w: float
    h: float

    def to_yolo_tuple(self) -> tuple[int, float, float, float, float]:
        """Return `(class_id, cx, cy, w, h)` tuple."""
        return (self.class_id, self.cx, self.cy, self.w, self.h)

    def to_yolo_line(self) -> str:
        """Return standard YOLO label line with 6 decimal places."""
        return f"{self.class_id} {self.cx:.6f} {self.cy:.6f} {self.w:.6f} {self.h:.6f}"


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def xyxy_pixels_to_yolo(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    img_w: int,
    img_h: int,
    min_area_ratio: float = 0.0005,
) -> tuple[float, float, float, float] | None:
    """Clamp pixel `(x1, y1, x2, y2)` to image bounds and convert to normalized `(cx, cy, w, h)`.

    Returns `None` if image dimensions are invalid, the clamped box is degenerate
    (`x2 <= x1` or `y2 <= y1`), or normalized box area is below `min_area_ratio`.
    """
    if img_w <= 0 or img_h <= 0:
        return None

    width_f = float(img_w)
    height_f = float(img_h)

    cx1 = max(0.0, min(width_f, float(x1)))
    cy1 = max(0.0, min(height_f, float(y1)))
    cx2 = max(0.0, min(width_f, float(x2)))
    cy2 = max(0.0, min(height_f, float(y2)))

    if cx2 <= cx1 or cy2 <= cy1:
        return None

    w = _clamp01((cx2 - cx1) / width_f)
    h = _clamp01((cy2 - cy1) / height_f)
    if (w * h) < min_area_ratio:
        return None

    cx = _clamp01(((cx1 + cx2) * 0.5) / width_f)
    cy = _clamp01(((cy1 + cy2) * 0.5) / height_f)
    return (cx, cy, w, h)


class BaseZeroShotLabeler(ABC):
    """Abstract base class for zero-shot and offline bounding-box labelers."""

    @abstractmethod
    def label_batch(
        self,
        images: list[Image.Image],
        class_names: list[str],
        score_threshold: float = 0.25,
    ) -> list[list[DetectedBox]]:
        """Label a batch of PIL images against `class_names`."""

    def label_directory(
        self,
        image_paths: list[Path],
        class_names: list[str],
        batch_size: int = 4,
        score_threshold: float = 0.25,
    ) -> dict[Path, list[DetectedBox]]:
        """Load image files in batches and map each path to its detected boxes."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if not image_paths:
            return {}

        results: dict[Path, list[DetectedBox]] = {}
        for start in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[start : start + batch_size]
            batch_images: list[Image.Image] = []
            for path in batch_paths:
                with Image.open(path) as img:
                    batch_images.append(img.convert("RGB"))

            batch_boxes = self.label_batch(
                batch_images,
                class_names,
                score_threshold=score_threshold,
            )
            for path, boxes in zip(batch_paths, batch_boxes):
                results[path] = boxes

        return results


class OwlV2ZeroShotLabeler(BaseZeroShotLabeler):
    """Zero-shot object detector backed by HuggingFace OWLv2 with lazy model loading."""

    def __init__(
        self,
        model_name: str = "google/owlv2-base-patch16-ensemble",
        device: str | None = None,
        min_area_ratio: float = 0.0005,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.min_area_ratio = float(min_area_ratio)
        self._processor: Any = None
        self._model: Any = None
        self._resolved_device: str | None = None

    def _ensure_model(self) -> tuple[Any, Any, str]:
        """Lazily import `transformers`/`torch` and load OWLv2 weights on first inference."""
        if (
            self._processor is not None
            and self._model is not None
            and self._resolved_device is not None
        ):
            return self._processor, self._model, self._resolved_device

        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        resolved_device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        processor = Owlv2Processor.from_pretrained(self.model_name)
        model = Owlv2ForObjectDetection.from_pretrained(self.model_name)
        model = model.to(resolved_device)
        model.eval()

        self._processor = processor
        self._model = model
        self._resolved_device = resolved_device
        return processor, model, resolved_device

    def label_batch(
        self,
        images: list[Image.Image],
        class_names: list[str],
        score_threshold: float = 0.25,
    ) -> list[list[DetectedBox]]:
        if not images:
            return []
        if not class_names:
            return [[] for _ in images]

        processor, model, device = self._ensure_model()
        import torch

        prompts = [f"a photo of a {name.replace('_', ' ')}" for name in class_names]
        rgb_images = [img.convert("RGB") for img in images]
        texts = [prompts for _ in rgb_images]

        inputs = processor(text=texts, images=rgb_images, return_tensors="pt")
        inputs = {
            key: value.to(device) if hasattr(value, "to") else value
            for key, value in inputs.items()
        }

        with torch.no_grad():
            outputs = model(**inputs)

        target_sizes = torch.tensor(
            [(img.height, img.width) for img in rgb_images],
            device=device,
        )
        processed = processor.post_process_object_detection(
            outputs=outputs,
            threshold=score_threshold,
            target_sizes=target_sizes,
        )

        batch_detections: list[list[DetectedBox]] = []
        for img, result in zip(rgb_images, processed):
            detections: list[DetectedBox] = []
            boxes = result.get("boxes", [])
            scores = result.get("scores", [])
            labels = result.get("labels", [])

            for box_tensor, score_tensor, label_tensor in zip(boxes, scores, labels):
                score = float(score_tensor.item())
                label_idx = int(label_tensor.item())
                if score < score_threshold or not (0 <= label_idx < len(class_names)):
                    continue

                x1, y1, x2, y2 = [float(coord) for coord in box_tensor.tolist()]
                yolo_coords = xyxy_pixels_to_yolo(
                    x1,
                    y1,
                    x2,
                    y2,
                    img.width,
                    img.height,
                    min_area_ratio=self.min_area_ratio,
                )
                if yolo_coords is None:
                    continue

                cx, cy, w, h = yolo_coords
                if (w * h) < self.min_area_ratio:
                    continue

                detections.append(
                    DetectedBox(
                        class_id=label_idx,
                        label=class_names[label_idx],
                        confidence=_clamp01(score),
                        cx=cx,
                        cy=cy,
                        w=w,
                        h=h,
                    )
                )

            detections.sort(key=lambda item: item.confidence, reverse=True)
            batch_detections.append(detections)

        return batch_detections


class HeuristicColorContourLabeler(BaseZeroShotLabeler):
    """Lightweight offline labeler using color/saturation contrast and contour boxes.

    Intended for offline tests and synthetic single-object scenes without downloading
    HuggingFace model weights.
    """

    def __init__(
        self,
        min_area_ratio: float = 0.0005,
        max_area_ratio: float = 0.95,
        bg_diff_threshold: float = 28.0,
        saturation_threshold: int = 45,
        max_boxes_per_image: int = 10,
    ) -> None:
        self.min_area_ratio = float(min_area_ratio)
        self.max_area_ratio = float(max_area_ratio)
        self.bg_diff_threshold = float(bg_diff_threshold)
        self.saturation_threshold = int(saturation_threshold)
        self.max_boxes_per_image = max(1, int(max_boxes_per_image))

    def _detect_single(
        self,
        image: Image.Image,
        class_names: list[str],
        score_threshold: float,
    ) -> list[DetectedBox]:
        import numpy as np

        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        if rgb.ndim != 3 or rgb.shape[0] <= 0 or rgb.shape[1] <= 0:
            return []

        img_h, img_w = rgb.shape[0], rgb.shape[1]
        border_pixels = np.concatenate(
            [
                rgb[0, :, :],
                rgb[-1, :, :],
                rgb[:, 0, :],
                rgb[:, -1, :],
            ],
            axis=0,
        )
        bg_color = np.median(border_pixels.astype(np.float32), axis=0)
        color_diff = np.linalg.norm(rgb.astype(np.float32) - bg_color, axis=2)

        try:
            import cv2  # type: ignore[import-not-found]
        except ImportError:
            cv2 = None

        if cv2 is not None:
            hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
            sat = hsv[:, :, 1].astype(np.float32)
        else:
            rgb_f = rgb.astype(np.float32)
            max_c = np.max(rgb_f, axis=2)
            min_c = np.min(rgb_f, axis=2)
            sat = np.where(max_c > 0.0, ((max_c - min_c) / np.maximum(max_c, 1.0)) * 255.0, 0.0)

        border_sat = np.concatenate([sat[0, :], sat[-1, :], sat[:, 0], sat[:, -1]], axis=0)
        bg_sat = float(np.median(border_sat))
        sat_diff = np.abs(sat - bg_sat)

        fg_mask = (color_diff >= self.bg_diff_threshold) | (
            sat_diff >= float(self.saturation_threshold)
        )
        mask_u8 = fg_mask.astype(np.uint8) * 255

        candidate_rects: list[tuple[int, int, int, int]] = []
        if cv2 is not None:
            kernel = np.ones((3, 3), dtype=np.uint8)
            cleaned = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel)
            cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)
            contours, _ = cv2.findContours(
                cleaned,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE,
            )
            for contour in contours:
                x, y, bw, bh = cv2.boundingRect(contour)
                candidate_rects.append((x, y, x + bw, y + bh))
        else:
            coords = np.argwhere(fg_mask)
            if coords.size > 0:
                y1, x1 = coords.min(axis=0)
                y2, x2 = coords.max(axis=0) + 1
                candidate_rects.append((int(x1), int(y1), int(x2), int(y2)))

        detections: list[DetectedBox] = []
        primary_class_id = 0
        primary_label = class_names[primary_class_id]

        for x1, y1, x2, y2 in candidate_rects:
            yolo_coords = xyxy_pixels_to_yolo(
                float(x1),
                float(y1),
                float(x2),
                float(y2),
                img_w,
                img_h,
                min_area_ratio=self.min_area_ratio,
            )
            if yolo_coords is None:
                continue

            cx, cy, w, h = yolo_coords
            area_ratio = w * h
            if area_ratio < self.min_area_ratio or area_ratio > self.max_area_ratio:
                continue

            roi_diff = color_diff[max(0, y1) : min(img_h, y2), max(0, x1) : min(img_w, x2)]
            roi_mask = fg_mask[max(0, y1) : min(img_h, y2), max(0, x1) : min(img_w, x2)]
            if roi_diff.size == 0:
                continue

            contrast_score = float(np.mean(roi_diff)) / 128.0
            fill_score = float(np.mean(roi_mask))
            confidence = _clamp01(0.65 * min(1.0, contrast_score) + 0.35 * fill_score)
            if confidence < score_threshold:
                continue

            detections.append(
                DetectedBox(
                    class_id=primary_class_id,
                    label=primary_label,
                    confidence=confidence,
                    cx=cx,
                    cy=cy,
                    w=w,
                    h=h,
                )
            )

        detections.sort(key=lambda item: item.confidence, reverse=True)
        return detections[: self.max_boxes_per_image]

    def label_batch(
        self,
        images: list[Image.Image],
        class_names: list[str],
        score_threshold: float = 0.25,
    ) -> list[list[DetectedBox]]:
        if not images:
            return []
        if not class_names:
            return [[] for _ in images]

        return [
            self._detect_single(image, class_names, score_threshold=score_threshold)
            for image in images
        ]


__all__ = [
    "BaseZeroShotLabeler",
    "DetectedBox",
    "HeuristicColorContourLabeler",
    "OwlV2ZeroShotLabeler",
    "xyxy_pixels_to_yolo",
]

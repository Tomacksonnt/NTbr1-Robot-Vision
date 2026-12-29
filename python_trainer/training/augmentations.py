"""Data augmentations, dataset, and collation utilities for B2 object detection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
import yaml

__all__ = [
    "letterbox_image_and_boxes",
    "random_hsv",
    "random_horizontal_flip",
    "mosaic_4",
    "B2DetectionDataset",
    "b2_collate_fn",
]

_IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}


def _empty_boxes() -> np.ndarray:
    """Return an empty (0, 5) float32 bounding box array."""
    return np.empty((0, 5), dtype=np.float32)


def _as_boxes_array(boxes_xyxy: np.ndarray) -> np.ndarray:
    """Normalize input boxes to a contiguous (M, 5) float32 array."""
    arr = np.asarray(boxes_xyxy, dtype=np.float32)
    if arr.size == 0:
        return _empty_boxes()
    if arr.ndim != 2 or arr.shape[1] != 5:
        raise ValueError(
            f"Expected boxes_xyxy with shape (M, 5), got {arr.shape}."
        )
    return arr.copy()


def _read_image_bgr(image_path: Path) -> np.ndarray:
    """Read an image in BGR format safely on Windows (including Unicode paths)."""
    data = np.fromfile(str(image_path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Failed to read image: {image_path}")
    return img


def letterbox_image_and_boxes(
    img_bgr: np.ndarray,
    boxes_xyxy: np.ndarray,
    target_size: tuple[int, int] = (640, 640),
    pad_value: int = 114,
) -> tuple[np.ndarray, np.ndarray, tuple[float, int, int]]:
    """Resize an image with aspect-ratio preservation and pad to target_size.

    Args:
        img_bgr: Input BGR image of shape (H, W, 3).
        boxes_xyxy: Array of shape (M, 5) with [cls, x1, y1, x2, y2] in pixel
            coordinates (may be (0, 5) for negative samples).
        target_size: Target (target_h, target_w).
        pad_value: Constant border fill value for all channels.

    Returns:
        Tuple of (padded_img, new_boxes, (scale, pad_x, pad_y)).
    """
    orig_h, orig_w = img_bgr.shape[:2]
    if orig_h <= 0 or orig_w <= 0:
        raise ValueError(f"Invalid image shape: {img_bgr.shape}")

    target_h, target_w = int(target_size[0]), int(target_size[1])
    scale = float(min(target_h / orig_h, target_w / orig_w))

    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))

    if (new_w, new_h) != (orig_w, orig_h):
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(img_bgr, (new_w, new_h), interpolation=interp)
    else:
        resized = img_bgr.copy()

    pad_w = target_w - new_w
    pad_h = target_h - new_h
    pad_x = int(pad_w // 2)
    pad_y = int(pad_h // 2)
    pad_right = int(pad_w - pad_x)
    pad_bottom = int(pad_h - pad_y)

    padded_img = cv2.copyMakeBorder(
        resized,
        pad_y,
        pad_bottom,
        pad_x,
        pad_right,
        borderType=cv2.BORDER_CONSTANT,
        value=(pad_value, pad_value, pad_value),
    )

    new_boxes = _as_boxes_array(boxes_xyxy)
    if new_boxes.shape[0] > 0:
        new_boxes[:, [1, 3]] = np.clip(
            new_boxes[:, [1, 3]] * scale + pad_x, 0.0, float(target_w)
        )
        new_boxes[:, [2, 4]] = np.clip(
            new_boxes[:, [2, 4]] * scale + pad_y, 0.0, float(target_h)
        )

    return padded_img, new_boxes, (scale, pad_x, pad_y)


def random_hsv(
    img_bgr: np.ndarray,
    h_gain: float = 0.015,
    s_gain: float = 0.5,
    v_gain: float = 0.4,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply random Hue, Saturation, and Value jitter to a BGR uint8 image."""
    if h_gain == 0.0 and s_gain == 0.0 and v_gain == 0.0:
        return img_bgr.copy()

    gen = rng if rng is not None else np.random.default_rng()
    gains = gen.uniform(-1.0, 1.0, size=3) * np.array(
        [h_gain, s_gain, v_gain], dtype=np.float64
    ) + 1.0

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    hue, sat, val = cv2.split(hsv)

    x = np.arange(0, 256, dtype=np.float64)
    lut_hue = ((x * gains[0]) % 180.0).astype(np.uint8)
    lut_sat = np.clip(x * gains[1], 0.0, 255.0).astype(np.uint8)
    lut_val = np.clip(x * gains[2], 0.0, 255.0).astype(np.uint8)

    img_hsv = cv2.merge(
        (cv2.LUT(hue, lut_hue), cv2.LUT(sat, lut_sat), cv2.LUT(val, lut_val))
    )
    return cv2.cvtColor(img_hsv, cv2.COLOR_HSV2BGR)


def random_horizontal_flip(
    img_bgr: np.ndarray,
    boxes_xyxy: np.ndarray,
    p: float = 0.5,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Randomly flip a BGR image and its pixel-space boxes horizontally."""
    gen = rng if rng is not None else np.random.default_rng()
    out_boxes = _as_boxes_array(boxes_xyxy)

    if gen.random() >= p:
        return img_bgr, out_boxes

    width = float(img_bgr.shape[1])
    flipped_img = np.ascontiguousarray(img_bgr[:, ::-1])

    if out_boxes.shape[0] > 0:
        old_x1 = out_boxes[:, 1].copy()
        old_x2 = out_boxes[:, 3].copy()
        out_boxes[:, 1] = np.clip(width - old_x2, 0.0, width)
        out_boxes[:, 3] = np.clip(width - old_x1, 0.0, width)

    return flipped_img, out_boxes


def mosaic_4(
    samples: list[tuple[np.ndarray, np.ndarray]],
    target_size: tuple[int, int] = (640, 640),
    pad_value: int = 114,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Combine 4 (img_bgr, boxes_xyxy) samples into a 2x2 mosaic image.

    The split center (xc, yc) is sampled uniformly from
    [0.25 * W, 0.75 * W] x [0.25 * H, 0.75 * H]. Boxes are clipped to their
    visible tile and canvas bounds [0, W] x [0, H], and boxes with width or
    height < 2.0 px are discarded. Safe when any or all samples are negative.
    """
    if len(samples) != 4:
        raise ValueError(f"mosaic_4 requires exactly 4 samples, got {len(samples)}.")

    gen = rng if rng is not None else np.random.default_rng()
    target_h, target_w = int(target_size[0]), int(target_size[1])

    xc_low = max(1, int(round(0.25 * target_w)))
    xc_high = max(xc_low + 1, int(round(0.75 * target_w)) + 1)
    yc_low = max(1, int(round(0.25 * target_h)))
    yc_high = max(yc_low + 1, int(round(0.75 * target_h)) + 1)

    xc = int(gen.integers(xc_low, xc_high))
    yc = int(gen.integers(yc_low, yc_high))

    canvas = np.full((target_h, target_w, 3), pad_value, dtype=np.uint8)
    merged_boxes: list[np.ndarray] = []

    for idx, (img_bgr, raw_boxes) in enumerate(samples):
        orig_h, orig_w = img_bgr.shape[:2]
        if orig_h <= 0 or orig_w <= 0:
            raise ValueError(f"Invalid image shape in mosaic sample {idx}: {img_bgr.shape}")

        scale = float(min(target_h / orig_h, target_w / orig_w))
        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))

        if (new_w, new_h) != (orig_w, orig_h):
            interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
            img_r = cv2.resize(img_bgr, (new_w, new_h), interpolation=interp)
        else:
            img_r = img_bgr

        if idx == 0:  # top-left
            x1a, y1a, x2a, y2a = max(xc - new_w, 0), max(yc - new_h, 0), xc, yc
            x1b, y1b, x2b, y2b = (
                new_w - (x2a - x1a),
                new_h - (y2a - y1a),
                new_w,
                new_h,
            )
        elif idx == 1:  # top-right
            x1a, y1a, x2a, y2a = xc, max(yc - new_h, 0), min(xc + new_w, target_w), yc
            x1b, y1b, x2b, y2b = 0, new_h - (y2a - y1a), min(new_w, x2a - x1a), new_h
        elif idx == 2:  # bottom-left
            x1a, y1a, x2a, y2a = max(xc - new_w, 0), yc, xc, min(target_h, yc + new_h)
            x1b, y1b, x2b, y2b = new_w - (x2a - x1a), 0, new_w, min(y2a - y1a, new_h)
        else:  # bottom-right
            x1a, y1a, x2a, y2a = (
                xc,
                yc,
                min(xc + new_w, target_w),
                min(target_h, yc + new_h),
            )
            x1b, y1b, x2b, y2b = 0, 0, min(new_w, x2a - x1a), min(y2a - y1a, new_h)

        canvas[y1a:y2a, x1a:x2a] = img_r[y1b:y2b, x1b:x2b]
        pad_w = float(x1a - x1b)
        pad_h = float(y1a - y1b)

        boxes = _as_boxes_array(raw_boxes)
        if boxes.shape[0] > 0:
            boxes[:, [1, 3]] = np.clip(
                boxes[:, [1, 3]] * scale + pad_w, float(x1a), float(x2a)
            )
            boxes[:, [2, 4]] = np.clip(
                boxes[:, [2, 4]] * scale + pad_h, float(y1a), float(y2a)
            )
            merged_boxes.append(boxes)

    if not merged_boxes:
        return canvas, _empty_boxes()

    all_boxes = np.concatenate(merged_boxes, axis=0)
    all_boxes[:, [1, 3]] = np.clip(all_boxes[:, [1, 3]], 0.0, float(target_w))
    all_boxes[:, [2, 4]] = np.clip(all_boxes[:, [2, 4]], 0.0, float(target_h))

    widths = all_boxes[:, 3] - all_boxes[:, 1]
    heights = all_boxes[:, 4] - all_boxes[:, 2]
    keep = (widths >= 2.0) & (heights >= 2.0)
    filtered_boxes = all_boxes[keep]

    if filtered_boxes.shape[0] == 0:
        return canvas, _empty_boxes()

    return canvas, np.ascontiguousarray(filtered_boxes, dtype=np.float32)


def _resolve_label_path(image_path: Path) -> Path:
    """Resolve the YOLO .txt label path corresponding to an image path."""
    parts = list(image_path.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].lower() == "images":
            parts[i] = "labels"
            candidate = Path(*parts).with_suffix(".txt")
            if candidate.exists():
                return candidate
            return candidate
    return image_path.with_suffix(".txt")


def _load_yolo_boxes(label_path: Path, img_w: int, img_h: int) -> np.ndarray:
    """Load YOLO normalized labels and convert to pixel [cls, x1, y1, x2, y2]."""
    if not label_path.exists():
        return _empty_boxes()

    text = label_path.read_text(encoding="utf-8").strip()
    if not text:
        return _empty_boxes()

    rows: list[list[float]] = []
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = float(parts[0])
        cx = float(parts[1]) * img_w
        cy = float(parts[2]) * img_h
        bw = float(parts[3]) * img_w
        bh = float(parts[4]) * img_h

        x1 = float(np.clip(cx - bw * 0.5, 0.0, float(img_w)))
        y1 = float(np.clip(cy - bh * 0.5, 0.0, float(img_h)))
        x2 = float(np.clip(cx + bw * 0.5, 0.0, float(img_w)))
        y2 = float(np.clip(cy + bh * 0.5, 0.0, float(img_h)))

        if x2 > x1 and y2 > y1:
            rows.append([cls_id, x1, y1, x2, y2])

    if not rows:
        return _empty_boxes()
    return np.asarray(rows, dtype=np.float32)


def _collect_image_paths(split_spec: Any, base_path: Path) -> list[Path]:
    """Collect image paths from a directory, .txt file list, or list of entries."""
    entries = split_spec if isinstance(split_spec, list) else [split_spec]
    collected: list[Path] = []

    for entry in entries:
        entry_path = Path(entry)
        if not entry_path.is_absolute():
            entry_path = base_path / entry_path

        if entry_path.is_dir():
            for p in sorted(entry_path.rglob("*")):
                if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS:
                    collected.append(p)
        elif entry_path.is_file() and entry_path.suffix.lower() == ".txt":
            base_resolved = base_path.resolve()
            for line in entry_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                img_p = Path(line)
                if not img_p.is_absolute():
                    img_p = (entry_path.parent / img_p).resolve()
                else:
                    img_p = img_p.resolve()
                if not img_p.is_relative_to(base_resolved) or img_p.is_symlink():
                    continue
                if img_p.suffix.lower() in _IMAGE_EXTENSIONS:
                    collected.append(img_p)
        elif entry_path.is_file() and entry_path.suffix.lower() in _IMAGE_EXTENSIONS:
            collected.append(entry_path)

    return collected


class B2DetectionDataset(Dataset):
    """PyTorch Dataset for YOLO-format B2 object detection with Mosaic and HSV."""

    def __init__(
        self,
        data_yaml: str | Path,
        split: str = "train",
        img_size: tuple[int, int] = (640, 640),
        augment: bool = True,
        mosaic_prob: float = 0.5,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.data_yaml = Path(data_yaml)
        self.split = split
        self.img_size = (int(img_size[0]), int(img_size[1]))
        self.augment = bool(augment)
        self.mosaic_prob = float(mosaic_prob) if self.augment else 0.0
        self._mosaic_enabled = bool(self.augment and self.mosaic_prob > 0.0)
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

        with self.data_yaml.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

        if split not in cfg:
            raise KeyError(f"Split '{split}' not found in {self.data_yaml}.")

        raw_base = cfg.get("path", "")
        if raw_base:
            base_path = Path(raw_base)
            if not base_path.is_absolute():
                base_path = (self.data_yaml.parent / base_path).resolve()
        else:
            base_path = self.data_yaml.parent.resolve()

        self.image_paths: list[Path] = _collect_image_paths(cfg[split], base_path)
        self.label_paths: list[Path] = [
            _resolve_label_path(p) for p in self.image_paths
        ]

    def close_mosaic(self) -> None:
        """Disable mosaic augmentation (typically for final training epochs)."""
        self.mosaic_prob = 0.0
        self._mosaic_enabled = False

    def __len__(self) -> int:
        return len(self.image_paths)

    def _load_sample(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        img_path = self.image_paths[idx]
        lbl_path = self.label_paths[idx]
        img_bgr = _read_image_bgr(img_path)
        h, w = img_bgr.shape[:2]
        boxes = _load_yolo_boxes(lbl_path, w, h)
        return img_bgr, boxes

    def __getitem__(self, idx: int) -> dict[str, Any]:
        num_samples = len(self.image_paths)
        use_mosaic = (
            self.augment
            and self._mosaic_enabled
            and self.mosaic_prob > 0.0
            and num_samples >= 4
            and float(self.rng.random()) < self.mosaic_prob
        )

        if use_mosaic:
            extra_indices = self.rng.integers(0, num_samples, size=3).tolist()
            indices = [idx, *extra_indices]
            samples = [self._load_sample(i) for i in indices]
            img_bgr, boxes = mosaic_4(
                samples, target_size=self.img_size, pad_value=114, rng=self.rng
            )
        else:
            raw_img, raw_boxes = self._load_sample(idx)
            img_bgr, boxes, _ = letterbox_image_and_boxes(
                raw_img, raw_boxes, target_size=self.img_size, pad_value=114
            )

        if self.augment:
            img_bgr = random_hsv(img_bgr, rng=self.rng)
            img_bgr, boxes = random_horizontal_flip(
                img_bgr, boxes, p=0.5, rng=self.rng
            )

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_chw = np.ascontiguousarray(img_rgb.transpose(2, 0, 1), dtype=np.float32)
        image_tensor = torch.from_numpy(img_chw) / 255.0

        labels_tensor = torch.from_numpy(
            np.ascontiguousarray(boxes, dtype=np.float32)
        )
        is_negative = bool(labels_tensor.shape[0] == 0)

        return {
            "image": image_tensor,
            "labels": labels_tensor,
            "is_negative": is_negative,
            "image_path": str(self.image_paths[idx]),
        }


def b2_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate variable-length B2 detection samples into padded batch tensors."""
    batch_size = len(batch)
    images = torch.stack([item["image"] for item in batch], dim=0)
    m_max = max((int(item["labels"].shape[0]) for item in batch), default=0)

    gt_labels = torch.zeros((batch_size, m_max, 1), dtype=torch.long)
    gt_bboxes = torch.zeros((batch_size, m_max, 4), dtype=torch.float32)
    mask_gt = torch.zeros((batch_size, m_max, 1), dtype=torch.bool)

    for i, item in enumerate(batch):
        lbl = item["labels"]
        n = int(lbl.shape[0])
        if n > 0:
            gt_labels[i, :n, 0] = lbl[:, 0].to(dtype=torch.long)
            gt_bboxes[i, :n, :] = lbl[:, 1:5].to(dtype=torch.float32)
            mask_gt[i, :n, 0] = True

    is_negative = torch.tensor(
        [bool(item["is_negative"]) for item in batch], dtype=torch.bool
    )
    image_paths = [str(item["image_path"]) for item in batch]

    return {
        "images": images,
        "gt_labels": gt_labels,
        "gt_bboxes": gt_bboxes,
        "mask_gt": mask_gt,
        "is_negative": is_negative,
        "image_paths": image_paths,
    }

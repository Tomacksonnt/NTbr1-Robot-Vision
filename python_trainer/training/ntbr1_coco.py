"""NTbr1 80-class MS COCO balanced sampling, cross-resume training, and ONNX export."""

from __future__ import annotations

import argparse
import copy
import ctypes
import gc
import hashlib
import json
import math
import os
import random
import shutil
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import cv2
import jsonschema
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset
import yaml

from python_trainer.b2_model import B2DetectionLoss, B2Detector

from .augmentations import (
    b2_collate_fn,
    letterbox_image_and_boxes,
    mosaic_4,
    random_horizontal_flip,
    random_hsv,
)
from .calibrator import ThresholdCalibrator
from .engine import ModelEMA
from .evaluator import evaluate_predictions, nms_postprocess
from .exporter import B2OnnxExporter

__all__ = [
    "COCO80_NAMES",
    "COCO91_SKIPPED_IDS",
    "COCO91_TO_COCO80",
    "CocoImageRecord",
    "select_balanced_coco_half",
    "NTbr1CocoDataset",
    "unwrap_model",
    "strip_module_prefix",
    "discover_resume_checkpoint",
    "run_ntbr1_session",
    "build_parser",
    "main",
]

_REPO_ROOT = Path(__file__).resolve().parents[2]

COCO80_NAMES: list[str] = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
]

COCO91_SKIPPED_IDS: frozenset[int] = frozenset(
    {12, 26, 29, 30, 45, 66, 68, 69, 71, 83}
)

COCO91_TO_COCO80: dict[int, int] = {
    cat_id: idx
    for idx, cat_id in enumerate(
        cid for cid in range(1, 91) if cid not in COCO91_SKIPPED_IDS
    )
}

_VALID_SCALES: frozenset[str] = frozenset({"n", "s", "m", "l"})


@dataclass(frozen=True)
class CocoImageRecord:
    """Normalized MS COCO image record with 80-class pixel-space bounding boxes."""

    image_id: int
    file_name: str
    width: int
    height: int
    boxes_xyxy: np.ndarray  # shape (M, 5), float32: [cls_80, x1, y1, x2, y2]


def _empty_boxes() -> np.ndarray:
    return np.empty((0, 5), dtype=np.float32)


def _compute_subset_sha256(records: Sequence[CocoImageRecord]) -> str:
    payload = "\n".join(f"{rec.image_id}:{rec.file_name}" for rec in records)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _validate_relative_image_name(file_name: str) -> PurePosixPath:
    if not file_name or "\x00" in file_name:
        raise ValueError(f"Invalid image file_name: {file_name!r}")
    if file_name.startswith(("/", "\\")) or ":" in file_name or "\\\\" in file_name:
        raise ValueError(f"Unsafe absolute/drive image file_name: {file_name!r}")
    normalized = file_name.replace("\\", "/")
    posix = PurePosixPath(normalized)
    if posix.is_absolute() or ".." in posix.parts or "." in posix.parts:
        raise ValueError(f"Path traversal detected in image file_name: {file_name!r}")
    return posix


def _resolve_contained_image_path(images_dir: Path, file_name: str) -> Path:
    posix = _validate_relative_image_name(file_name)
    root_resolved = images_dir.resolve()
    candidate = images_dir.joinpath(*posix.parts)
    # Check each component from images_dir downward for symlinks before resolving.
    probe = images_dir
    for part in posix.parts:
        probe = probe / part
        if probe.is_symlink():
            raise ValueError(f"Symlink image path is not allowed: {probe}")
    resolved = candidate.resolve()
    if not resolved.is_relative_to(root_resolved):
        raise ValueError(
            f"Image path escapes images_dir: {resolved} not in {root_resolved}"
        )
    if resolved.is_symlink():
        raise ValueError(f"Symlink image path is not allowed: {resolved}")
    return resolved


def _read_image_bgr(image_path: Path) -> np.ndarray:
    data = np.fromfile(str(image_path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Failed to decode image: {image_path}")
    return img


def select_balanced_coco_half(
    annotations_json_path: str | Path,
    sample_fraction: float = 0.50,
    seed: int = 20261228,
    max_empty_ratio: float = 0.05,
) -> tuple[list[CocoImageRecord], str, dict[str, Any]]:
    """Select a deterministic, rarest-class-first balanced subset of MS COCO 2017."""
    if not (0.0 < float(sample_fraction) <= 1.0):
        raise ValueError(
            f"sample_fraction must be in (0.0, 1.0], got {sample_fraction}"
        )
    if not (0.0 <= float(max_empty_ratio) <= 1.0):
        raise ValueError(
            f"max_empty_ratio must be in [0.0, 1.0], got {max_empty_ratio}"
        )

    json_path = Path(annotations_json_path)
    if not json_path.is_file():
        raise FileNotFoundError(f"COCO annotations JSON not found: {json_path}")

    with json_path.open("r", encoding="utf-8") as fh:
        coco = json.load(fh)

    if not isinstance(coco, dict):
        raise ValueError(f"Expected COCO JSON dict in {json_path}")

    raw_images = coco.get("images", [])
    raw_annotations = coco.get("annotations", [])

    images_by_id: dict[int, tuple[str, int, int]] = {}
    for img in raw_images:
        if not isinstance(img, dict):
            continue
        img_id_raw = img.get("id")
        file_name_raw = img.get("file_name")
        width_raw = img.get("width", 0)
        height_raw = img.get("height", 0)
        if img_id_raw is None or not file_name_raw:
            continue
        width = int(width_raw)
        height = int(height_raw)
        if width <= 0 or height <= 0:
            continue
        images_by_id[int(img_id_raw)] = (str(file_name_raw), width, height)

    boxes_by_image: dict[int, list[list[float]]] = defaultdict(list)
    for ann in raw_annotations:
        if not isinstance(ann, dict):
            continue
        if int(ann.get("iscrowd", 0) or 0) != 0:
            continue
        img_id_raw = ann.get("image_id")
        cat_id_raw = ann.get("category_id")
        bbox = ann.get("bbox")
        if img_id_raw is None or cat_id_raw is None or not isinstance(bbox, (list, tuple)):
            continue
        if len(bbox) != 4:
            continue
        img_id = int(img_id_raw)
        if img_id not in images_by_id:
            continue
        cat_id = int(cat_id_raw)
        if cat_id not in COCO91_TO_COCO80:
            continue

        x, y, bw, bh = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
        if bw <= 0.0 or bh <= 0.0:
            continue

        _, img_w, img_h = images_by_id[img_id]
        x1 = float(np.clip(x, 0.0, float(img_w)))
        y1 = float(np.clip(y, 0.0, float(img_h)))
        x2 = float(np.clip(x + bw, 0.0, float(img_w)))
        y2 = float(np.clip(y + bh, 0.0, float(img_h)))
        if x2 <= x1 or y2 <= y1:
            continue

        cls_80 = float(COCO91_TO_COCO80[cat_id])
        boxes_by_image[img_id].append([cls_80, x1, y1, x2, y2])

    positive_records: list[CocoImageRecord] = []
    empty_records: list[CocoImageRecord] = []

    for img_id in sorted(images_by_id.keys()):
        file_name, width, height = images_by_id[img_id]
        img_boxes = boxes_by_image.get(img_id)
        if img_boxes:
            arr = np.asarray(img_boxes, dtype=np.float32)
            positive_records.append(
                CocoImageRecord(
                    image_id=img_id,
                    file_name=file_name,
                    width=width,
                    height=height,
                    boxes_xyxy=arr,
                )
            )
        else:
            empty_records.append(
                CocoImageRecord(
                    image_id=img_id,
                    file_name=file_name,
                    width=width,
                    height=height,
                    boxes_xyxy=_empty_boxes(),
                )
            )

    positive_records.sort(key=lambda r: (r.image_id, r.file_name))
    empty_records.sort(key=lambda r: (r.image_id, r.file_name))

    total_available = len(positive_records) + len(empty_records)
    if total_available == 0:
        empty_sha = _compute_subset_sha256([])
        stats: dict[str, Any] = {
            "total_images": 0,
            "selected_images": 0,
            "positive_images": 0,
            "empty_images": 0,
            "empty_ratio": 0.0,
            "sample_fraction": float(sample_fraction),
            "seed": int(seed),
            "max_empty_ratio": float(max_empty_ratio),
            "subset_sha256": empty_sha,
            "per_class_image_counts": {},
            "rare_classes_preserved": 0,
        }
        return [], empty_sha, stats

    target_total = min(
        total_available, max(1, int(round(total_available * float(sample_fraction))))
    )

    class_to_img_indices: dict[int, list[int]] = defaultdict(list)
    for pos_idx, rec in enumerate(positive_records):
        unique_classes = sorted({int(c) for c in rec.boxes_xyxy[:, 0]})
        for cls_id in unique_classes:
            class_to_img_indices[cls_id].append(pos_idx)

    max_empty_allowed = (
        0
        if max_empty_ratio <= 0.0
        else int(math.floor(target_total * float(max_empty_ratio)))
    )
    reserved_empty = min(len(empty_records), max_empty_allowed)
    n_pos_cap = min(len(positive_records), max(0, target_total - reserved_empty))
    if n_pos_cap == 0 and len(positive_records) > 0 and max_empty_ratio < 1.0:
        n_pos_cap = min(len(positive_records), target_total)

    rng = np.random.default_rng(int(seed))
    selected_pos_indices: set[int] = set()

    sorted_classes = sorted(
        class_to_img_indices.items(), key=lambda kv: (len(kv[1]), kv[0])
    )
    for _cls_id, img_indices in sorted_classes:
        if len(selected_pos_indices) >= n_pos_cap:
            break
        cls_target = max(1, int(round(len(img_indices) * float(sample_fraction))))
        already_selected = sum(1 for i in img_indices if i in selected_pos_indices)
        needed = cls_target - already_selected
        if needed <= 0:
            continue
        candidates = [i for i in img_indices if i not in selected_pos_indices]
        if not candidates:
            continue
        perm = rng.permutation(len(candidates))
        budget_left = n_pos_cap - len(selected_pos_indices)
        take = min(needed, len(candidates), budget_left)
        for p_idx in perm[:take]:
            selected_pos_indices.add(candidates[int(p_idx)])

    if len(selected_pos_indices) < n_pos_cap:
        remaining_pos = [
            i for i in range(len(positive_records)) if i not in selected_pos_indices
        ]
        perm = rng.permutation(len(remaining_pos))
        take = min(len(remaining_pos), n_pos_cap - len(selected_pos_indices))
        for p_idx in perm[:take]:
            selected_pos_indices.add(remaining_pos[int(p_idx)])

    n_pos_selected = len(selected_pos_indices)

    if float(max_empty_ratio) >= 1.0:
        n_empty = min(len(empty_records), max(0, target_total - n_pos_selected))
    elif n_pos_selected == 0:
        n_empty = 0
    else:
        ratio_cap = int(
            math.floor(
                (float(max_empty_ratio) / (1.0 - float(max_empty_ratio))) * n_pos_selected
            )
        )
        n_empty = min(
            len(empty_records),
            max(0, target_total - n_pos_selected),
            ratio_cap,
        )
        while (
            n_empty > 0
            and (n_empty / float(n_pos_selected + n_empty)) > float(max_empty_ratio) + 1e-12
        ):
            n_empty -= 1

    selected_records: list[CocoImageRecord] = [
        positive_records[i] for i in sorted(selected_pos_indices)
    ]
    if n_empty > 0:
        empty_perm = rng.permutation(len(empty_records))[:n_empty]
        for e_idx in empty_perm:
            selected_records.append(empty_records[int(e_idx)])

    selected_records.sort(key=lambda r: (r.image_id, r.file_name))
    subset_sha256 = _compute_subset_sha256(selected_records)

    per_class_image_counts: dict[int, int] = defaultdict(int)
    for rec in selected_records:
        if rec.boxes_xyxy.shape[0] > 0:
            for cls_id in sorted({int(c) for c in rec.boxes_xyxy[:, 0]}):
                per_class_image_counts[cls_id] += 1

    selected_total = len(selected_records)
    empty_ratio = float(n_empty / selected_total) if selected_total > 0 else 0.0
    rare_classes_preserved = sum(
        1 for cls_id in class_to_img_indices if per_class_image_counts.get(cls_id, 0) > 0
    )

    stats = {
        "total_images": int(total_available),
        "selected_images": int(selected_total),
        "positive_images": int(n_pos_selected),
        "empty_images": int(n_empty),
        "empty_ratio": empty_ratio,
        "sample_fraction": float(sample_fraction),
        "seed": int(seed),
        "max_empty_ratio": float(max_empty_ratio),
        "subset_sha256": subset_sha256,
        "per_class_image_counts": dict(sorted(per_class_image_counts.items())),
        "rare_classes_preserved": int(rare_classes_preserved),
    }
    return selected_records, subset_sha256, stats


class NTbr1CocoDataset(Dataset):
    """PyTorch Dataset for MS COCO records using NTbr1 augmentations."""

    def __init__(
        self,
        records: Sequence[CocoImageRecord],
        images_dir: str | Path,
        img_size: tuple[int, int] = (640, 640),
        augment: bool = True,
        mosaic_prob: float = 0.5,
        split_prefix: str = "train2017",
        seed: int = 20261228,
    ) -> None:
        super().__init__()
        self.records = list(records)
        self.images_dir = Path(images_dir)
        self.img_size = (int(img_size[0]), int(img_size[1]))
        self.augment = bool(augment)
        self.mosaic_prob = float(mosaic_prob) if self.augment else 0.0
        self._mosaic_enabled = bool(self.augment and self.mosaic_prob > 0.0)
        self.split_prefix = str(split_prefix).strip("/\\")
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

        self._root_resolved = self.images_dir.resolve()
        self._validated_rel_parts: list[tuple[str, ...]] = [
            _validate_relative_image_name(rec.file_name).parts
            for rec in self.records
        ]

    def close_mosaic(self) -> None:
        """Disable mosaic augmentation for final fine-tuning epochs."""
        self.mosaic_prob = 0.0
        self._mosaic_enabled = False

    def __len__(self) -> int:
        return len(self.records)

    def _relative_image_key(self, file_name: str) -> str:
        normalized = file_name.replace("\\", "/").lstrip("/")
        if not self.split_prefix:
            return normalized
        prefix_slash = f"{self.split_prefix}/"
        if normalized.startswith(prefix_slash):
            return normalized
        return f"{self.split_prefix}/{normalized}"

    def _load_sample(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        parts = self._validated_rel_parts[idx]
        probe = self.images_dir
        for part in parts:
            probe = probe / part
            if probe.is_symlink():
                raise ValueError(f"Symlink image path is not allowed: {probe}")
        img_path = self.images_dir.joinpath(*parts).resolve()
        if not img_path.is_relative_to(self._root_resolved):
            raise ValueError(
                f"Image path escapes images_dir: {img_path} not in {self._root_resolved}"
            )
        if img_path.is_symlink():
            raise ValueError(f"Symlink image path is not allowed: {img_path}")
        img_bgr = _read_image_bgr(img_path)
        boxes = self.records[idx].boxes_xyxy.copy()
        return img_bgr, boxes

    def __getitem__(self, idx: int) -> dict[str, Any]:
        num_samples = len(self.records)
        use_mosaic = (
            self.augment
            and self._mosaic_enabled
            and self.mosaic_prob > 0.0
            and num_samples >= 4
            and float(self.rng.random()) < self.mosaic_prob
        )

        if use_mosaic:
            extra_indices = self.rng.integers(0, num_samples, size=3).tolist()
            samples = [self._load_sample(i) for i in (idx, *extra_indices)]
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
            "image_path": self._relative_image_key(self.records[idx].file_name),
        }


def unwrap_model(model: nn.Module) -> nn.Module:
    """Return the underlying module if wrapped in DataParallel or similar wrapper."""
    if isinstance(model, nn.DataParallel) or hasattr(model, "module"):
        inner = getattr(model, "module")
        if isinstance(inner, nn.Module):
            return inner
    return model


def strip_module_prefix(state_dict: Mapping[str, Any]) -> dict[str, Any]:
    """Strip leading 'module.' prefix from state dict keys for cross-device resume."""
    return {
        (k[7:] if isinstance(k, str) and k.startswith("module.") else k): v
        for k, v in state_dict.items()
    }


_PRUNE_WALK_DIRS: frozenset[str] = frozenset(
    {"train2017", "val2017", "test2017", "unlabeled2017", "__pycache__", ".git"}
)


def _walk_named_files(
    root: Path, target_name: str, *, max_depth: int = 6
) -> list[Path]:
    """Bounded os.walk search pruning massive COCO image directories."""
    if not root.exists() or not root.is_dir():
        return []
    matches: list[Path] = []
    visited_realpaths: set[str] = set()
    root_real = os.path.realpath(str(root))
    base_depth = root.parts
    visited_realpaths.add(root_real)

    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        cur_path = Path(dirpath)
        depth = len(cur_path.parts) - len(base_depth)
        if depth >= max_depth:
            dirnames[:] = []
        else:
            next_dirs: list[str] = []
            for d in sorted(dirnames):
                if d in _PRUNE_WALK_DIRS:
                    continue
                sub_real = os.path.realpath(os.path.join(dirpath, d))
                if sub_real in visited_realpaths:
                    continue
                visited_realpaths.add(sub_real)
                next_dirs.append(d)
            dirnames[:] = next_dirs

        if target_name in filenames:
            candidate = cur_path / target_name
            if not candidate.is_symlink() and candidate.is_file():
                matches.append(candidate)

    return matches


def discover_resume_checkpoint(
    explicit_resume: str | Path | None,
    checkpoints_dir: str | Path,
    extra_search_roots: Sequence[str | Path] = (),
) -> Path | None:
    """Discover the latest valid NTbr1_last.pt checkpoint safely with weights_only=True."""
    if explicit_resume is not None:
        raw_str = str(explicit_resume).strip()
        if raw_str == "" or raw_str.lower() == "none":
            return None
        if raw_str.lower() != "auto":
            explicit_path = Path(explicit_resume)
            if explicit_path.is_symlink() or not explicit_path.is_file():
                raise FileNotFoundError(
                    f"Explicit resume checkpoint not found: {explicit_path}"
                )
            return explicit_path

    search_roots: list[Path] = [Path(checkpoints_dir), *(Path(r) for r in extra_search_roots)]
    seen_resolved: set[Path] = set()
    best_candidate: tuple[int, float, Path] | None = None

    for root in search_roots:
        if not root.exists() or not root.is_dir():
            continue
        for candidate in _walk_named_files(root, "NTbr1_last.pt", max_depth=6):
            if candidate.is_symlink() or not candidate.is_file():
                continue
            resolved = candidate.resolve()
            if resolved in seen_resolved:
                continue
            seen_resolved.add(resolved)
            try:
                ckpt = torch.load(str(candidate), map_location="cpu", weights_only=True)
            except Exception:
                continue
            if not isinstance(ckpt, dict):
                continue
            epoch_val = int(ckpt.get("epoch", -1))
            mtime = float(candidate.stat().st_mtime)
            score = (epoch_val, mtime, candidate)
            if best_candidate is None or (score[0], score[1]) > (
                best_candidate[0],
                best_candidate[1],
            ):
                best_candidate = score

    return best_candidate[2] if best_candidate is not None else None


def _resolve_config_path(path_like: str | Path) -> Path:
    candidate = Path(path_like)
    if candidate.is_file():
        return candidate
    if not candidate.is_absolute():
        repo_candidate = _REPO_ROOT / candidate
        if repo_candidate.is_file():
            return repo_candidate
    raise FileNotFoundError(f"Configuration file not found: {path_like}")


def _resolve_class_names(preset: Mapping[str, Any]) -> list[str]:
    raw_classes = preset.get("classes")
    if isinstance(raw_classes, Mapping) and len(raw_classes) == 80:
        ordered = []
        for idx in range(80):
            name = raw_classes.get(idx, raw_classes.get(str(idx)))
            if name is None:
                return list(COCO80_NAMES)
            ordered.append(str(name))
        return ordered
    if isinstance(raw_classes, Sequence) and not isinstance(raw_classes, (str, bytes)):
        if len(raw_classes) == 80:
            return [str(x) for x in raw_classes]
    return list(COCO80_NAMES)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    total_epochs: int,
    warmup_epochs: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    epochs = max(1, int(total_epochs))
    warmup = max(0, min(int(warmup_epochs), epochs - 1))

    def lr_lambda(epoch: int) -> float:
        if warmup > 0 and epoch < warmup:
            return float(epoch + 1) / float(warmup + 1)
        denom = max(1, epochs - warmup)
        progress = float(epoch - warmup) / float(denom)
        progress = min(max(progress, 0.0), 1.0)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _move_optimizer_state_to_device(
    optimizer: torch.optim.Optimizer, device: torch.device
) -> None:
    for state in optimizer.state.values():
        for k, v in state.items():
            if isinstance(v, torch.Tensor):
                state[k] = v.to(device=device)


def _atomic_torch_save(payload: dict[str, Any], target_path: Path) -> Path:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    torch.save(payload, str(tmp_path))
    os.replace(str(tmp_path), str(target_path))
    return target_path


def _atomic_json_write(payload: dict[str, Any], target_path: Path) -> Path:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    os.replace(str(tmp_path), str(target_path))
    return target_path


def _release_host_memory() -> None:
    """Force Python GC and Linux glibc malloc_trim to prevent multi-epoch RAM creep."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def _atomic_file_mirror(src: Path, dst: Path) -> None:
    """Atomically copy a local checkpoint/artifact to a persistent mirror directory (e.g. Drive)."""
    if not src.is_file() or src.is_symlink():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst.with_name(f".{dst.name}.tmp")
    shutil.copy2(src, tmp_path)
    os.replace(str(tmp_path), str(dst))


@torch.no_grad()
def _mine_hard_negatives(
    model: nn.Module,
    dataset: NTbr1CocoDataset,
    hard_negative_keys: set[str],
    device: torch.device,
    batch_size: int,
    num_workers: int,
    conf_thresh: float = 0.30,
) -> int:
    neg_indices = [
        i for i, rec in enumerate(dataset.records) if rec.boxes_xyxy.shape[0] == 0
    ]
    if not neg_indices:
        return 0

    base_model = unwrap_model(model)
    prev_training = model.training
    prev_export = False
    if hasattr(base_model, "head") and hasattr(base_model.head, "export_mode"):
        prev_export = bool(base_model.head.export_mode)
        base_model.set_export_mode(True)

    model.eval()
    newly_added = 0
    try:
        subset = Subset(dataset, neg_indices)
        loader = DataLoader(
            subset,
            batch_size=max(1, int(batch_size)),
            shuffle=False,
            num_workers=max(0, int(num_workers)),
            collate_fn=b2_collate_fn,
        )
        for batch in loader:
            neg_flags = batch["is_negative"]
            if not bool(neg_flags.any().item()):
                continue
            images = batch["images"].to(device, non_blocking=True)
            preds = model(images)
            if not isinstance(preds, torch.Tensor) or preds.shape[1] <= 4:
                continue
            cls_scores = preds[:, 4:, :]
            max_scores = cls_scores.amax(dim=(1, 2))
            for idx, is_neg in enumerate(neg_flags.tolist()):
                if is_neg and float(max_scores[idx].item()) > float(conf_thresh):
                    key = str(batch["image_paths"][idx])
                    if key not in hard_negative_keys:
                        hard_negative_keys.add(key)
                        newly_added += 1
    finally:
        if hasattr(base_model, "head") and hasattr(base_model.head, "export_mode"):
            base_model.set_export_mode(prev_export)
        model.train(prev_training)

    return newly_added


@torch.no_grad()
def _evaluate_val_map50(
    ema_model: nn.Module,
    val_dataset: NTbr1CocoDataset,
    num_classes: int,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    img_size_hw: tuple[int, int],
    nms_iou_threshold: float,
    agnostic_nms_iou_threshold: float,
    use_amp: bool = False,
) -> float:
    base_eval = unwrap_model(ema_model)
    prev_training = base_eval.training
    prev_export = False
    if hasattr(base_eval, "head") and hasattr(base_eval.head, "export_mode"):
        prev_export = bool(base_eval.head.export_mode)
        base_eval.set_export_mode(True)
    base_eval.eval()

    img_size_wh = (int(img_size_hw[1]), int(img_size_hw[0]))
    predictions_by_image: list[list[dict[str, Any]]] = []
    ground_truths_by_image: list[list[dict[str, Any]]] = []

    try:
        workers = max(0, int(num_workers))
        loader_kwargs: dict[str, Any] = {
            "batch_size": max(1, int(batch_size)),
            "shuffle": False,
            "num_workers": workers,
            "pin_memory": device.type == "cuda",
            "collate_fn": b2_collate_fn,
        }
        if workers > 0:
            loader_kwargs["prefetch_factor"] = 2
        loader = DataLoader(val_dataset, **loader_kwargs)
        for batch in loader:
            images = batch["images"].to(device, non_blocking=True)
            if use_amp and device.type == "cuda":
                with torch.amp.autocast("cuda", enabled=True):
                    preds = base_eval(images)
            else:
                preds = base_eval(images)
            if not isinstance(preds, torch.Tensor):
                continue
            preds_cpu = preds.detach().float().cpu().numpy()

            gt_labels = batch["gt_labels"]
            gt_bboxes = batch["gt_bboxes"]
            mask_gt = batch["mask_gt"]

            for i in range(preds_cpu.shape[0]):
                dets = nms_postprocess(
                    preds_cpu[i],
                    conf_thresholds=0.05,
                    iou_threshold=float(nms_iou_threshold),
                    agnostic_iou_threshold=float(agnostic_nms_iou_threshold),
                    image_size=img_size_wh,
                )
                if len(dets) > 300:
                    dets = dets[:300]
                predictions_by_image.append(dets)

                valid_mask = mask_gt[i, :, 0].bool()
                lbls = gt_labels[i, valid_mask, 0].tolist()
                boxes = gt_bboxes[i, valid_mask, :].tolist()
                gts = [
                    {"class_id": int(c), "bbox": [float(v) for v in b]}
                    for c, b in zip(lbls, boxes)
                ]
                ground_truths_by_image.append(gts)
    finally:
        if hasattr(base_eval, "head") and hasattr(base_eval.head, "export_mode"):
            base_eval.set_export_mode(prev_export)
        base_eval.train(prev_training)

    if not ground_truths_by_image:
        _release_host_memory()
        return 0.0
    metrics = evaluate_predictions(
        predictions_by_image=predictions_by_image,
        ground_truths_by_image=ground_truths_by_image,
        num_classes=num_classes,
        iou_thresholds=(0.50,),
    )
    map50_val = float(metrics["mAP50"])
    del predictions_by_image, ground_truths_by_image, metrics
    _release_host_memory()
    return map50_val


@torch.no_grad()
def _collect_calibration_data(
    eval_model: nn.Module,
    dataset: NTbr1CocoDataset,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    max_calibration_images: int,
) -> tuple[list[np.ndarray], list[list[dict[str, Any]]]]:
    total_len = len(dataset)
    if total_len == 0 or max_calibration_images <= 0:
        return [], []

    if total_len > max_calibration_images:
        indices = np.linspace(
            0, total_len - 1, int(max_calibration_images), dtype=int
        ).tolist()
        cal_source: Dataset = Subset(dataset, indices)
    else:
        cal_source = dataset

    base_model = unwrap_model(eval_model).to(device)
    prev_training = base_model.training
    prev_export = False
    if hasattr(base_model, "head") and hasattr(base_model.head, "export_mode"):
        prev_export = bool(base_model.head.export_mode)
        base_model.set_export_mode(True)
    base_model.eval()

    raw_preds_by_image: list[np.ndarray] = []
    ground_truths_by_image: list[list[dict[str, Any]]] = []

    try:
        loader = DataLoader(
            cal_source,
            batch_size=max(1, int(batch_size)),
            shuffle=False,
            num_workers=max(0, int(num_workers)),
            collate_fn=b2_collate_fn,
        )
        for batch in loader:
            images = batch["images"].to(device, non_blocking=True)
            preds = base_model(images)
            if not isinstance(preds, torch.Tensor):
                continue
            preds_cpu = preds.detach().cpu().numpy().astype(np.float32, copy=False)

            gt_labels = batch["gt_labels"]
            gt_bboxes = batch["gt_bboxes"]
            mask_gt = batch["mask_gt"]

            for i in range(preds_cpu.shape[0]):
                raw_preds_by_image.append(preds_cpu[i])
                valid_mask = mask_gt[i, :, 0].bool()
                lbls = gt_labels[i, valid_mask, 0].tolist()
                boxes = gt_bboxes[i, valid_mask, :].tolist()
                ground_truths_by_image.append(
                    [
                        {"class_id": int(c), "bbox": [float(v) for v in b]}
                        for c, b in zip(lbls, boxes)
                    ]
                )
    finally:
        if hasattr(base_model, "head") and hasattr(base_model.head, "export_mode"):
            base_model.set_export_mode(prev_export)
        base_model.train(prev_training)

    return raw_preds_by_image, ground_truths_by_image


def _validate_meta_schema(meta_path: Path) -> dict[str, Any]:
    schema_path = _REPO_ROOT / "schemas" / "model_meta.schema.json"
    with meta_path.open("r", encoding="utf-8") as fh:
        meta = json.load(fh)
    if schema_path.is_file():
        with schema_path.open("r", encoding="utf-8") as sfh:
            schema = json.load(sfh)
        jsonschema.Draft202012Validator(schema).validate(meta)
    return meta


def run_ntbr1_session(
    *,
    preset_path: str | Path = "configs/presets/ntbr1_coco80.yaml",
    train_annotations: str | Path,
    train_images_dir: str | Path,
    val_annotations: str | Path | None = None,
    val_images_dir: str | Path | None = None,
    output_dir: str | Path = "runs/ntbr1",
    checkpoints_dir: str | Path | None = None,
    mirror_checkpoints_dir: str | Path | None = None,
    mirror_output_dir: str | Path | None = None,
    scale: str | None = None,
    epochs: int | None = None,
    batch_size_per_gpu: int | None = None,
    lr: float | None = None,
    img_size: tuple[int, int] | None = None,
    sample_fraction: float | None = None,
    seed: int | None = None,
    max_empty_ratio: float | None = None,
    val_every_epochs: int | None = None,
    max_session_hours: float | None = None,
    resume: str | Path | None = "auto",
    extra_resume_roots: Sequence[str | Path] = (),
    device: str | None = None,
    num_workers: int = 0,
    amp: bool | None = None,
    max_calibration_images: int = 500,
    export_on_finish: bool = True,
    export_on_timeout: bool = True,
    strict_subset_sha256: bool = True,
) -> dict[str, Any]:
    """Run an NTbr1 MS COCO training, resume, evaluation, calibration, and export session."""
    start_time = time.monotonic()

    resolved_preset_path = _resolve_config_path(preset_path)
    with resolved_preset_path.open("r", encoding="utf-8") as fh:
        preset = yaml.safe_load(fh) or {}
    if not isinstance(preset, dict):
        raise ValueError(f"Expected YAML mapping in {resolved_preset_path}")

    model_name = str(preset.get("model_name", "NTbr1"))
    class_names = _resolve_class_names(preset)

    if scale is not None:
        normalized_scale = str(scale).strip().lower()
        if normalized_scale not in _VALID_SCALES:
            raise ValueError(
                f"Unsupported scale {scale!r}; expected one of {sorted(_VALID_SCALES)}"
            )
        arch_rel: str | Path = f"configs/models/b2net_{normalized_scale}.yaml"
    else:
        arch_rel = preset.get("architecture_config", "configs/models/b2net_s.yaml")
    model_cfg_path = _resolve_config_path(arch_rel)

    dataset_cfg = preset.get("dataset", {}) or {}
    training_cfg = preset.get("training", {}) or {}
    export_cfg = preset.get("export", {}) or {}

    raw_img_size = (
        img_size if img_size is not None else preset.get("input_size", [640, 640])
    )
    resolved_img_size = (int(raw_img_size[0]), int(raw_img_size[1]))

    resolved_sample_fraction = float(
        sample_fraction
        if sample_fraction is not None
        else dataset_cfg.get("sample_fraction", 0.50)
    )
    resolved_seed = int(seed if seed is not None else dataset_cfg.get("seed", 20261228))
    resolved_max_empty_ratio = float(
        max_empty_ratio
        if max_empty_ratio is not None
        else dataset_cfg.get("max_empty_background_ratio", 0.05)
    )

    resolved_epochs = int(
        epochs if epochs is not None else training_cfg.get("epochs", 100)
    )
    resolved_batch_per_gpu = max(
        1,
        int(
            batch_size_per_gpu
            if batch_size_per_gpu is not None
            else training_cfg.get("batch_size_per_gpu", 32)
        ),
    )
    resolved_lr = float(lr if lr is not None else training_cfg.get("lr", 0.002))
    weight_decay = float(training_cfg.get("weight_decay", 0.0005))
    warmup_epochs = int(training_cfg.get("warmup_epochs", 3))
    close_mosaic_ratio = float(training_cfg.get("close_mosaic_ratio", 0.20))
    hard_neg_interval = int(training_cfg.get("hard_neg_interval", 5))
    hard_neg_conf_thresh = float(training_cfg.get("hard_neg_conf_thresh", 0.30))
    grad_clip_norm = float(training_cfg.get("grad_clip_norm", 10.0))
    resolved_val_every = max(
        1,
        int(
            val_every_epochs
            if val_every_epochs is not None
            else training_cfg.get("val_every_epochs", 2)
        ),
    )
    amp_flag = bool(amp if amp is not None else training_cfg.get("amp", True))

    export_opset = int(export_cfg.get("opset", 17))
    export_precision = str(export_cfg.get("precision", "fp32"))
    export_parity_atol = float(export_cfg.get("parity_atol", 0.0005))
    export_nms_iou = float(export_cfg.get("nms_iou_threshold", 0.45))
    export_agnostic_iou = float(export_cfg.get("agnostic_nms_iou_threshold", 0.80))
    export_temporal_filter = export_cfg.get("temporal_filter")

    _set_seed(resolved_seed)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = (
        Path(checkpoints_dir)
        if checkpoints_dir is not None
        else out_dir / "checkpoints"
    )
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    mirror_ckpt_path = (
        Path(mirror_checkpoints_dir) if mirror_checkpoints_dir is not None else None
    )
    mirror_out_path = (
        Path(mirror_output_dir) if mirror_output_dir is not None else None
    )

    resolved_device = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    if resolved_device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")
    gpu_count = (
        int(torch.cuda.device_count()) if resolved_device.type == "cuda" else 0
    )
    effective_batch_size = (
        resolved_batch_per_gpu * max(1, gpu_count)
        if gpu_count > 1
        else resolved_batch_per_gpu
    )
    use_amp = bool(amp_flag and resolved_device.type == "cuda")

    train_records, subset_sha256, _subset_stats = select_balanced_coco_half(
        train_annotations,
        sample_fraction=resolved_sample_fraction,
        seed=resolved_seed,
        max_empty_ratio=resolved_max_empty_ratio,
    )
    train_dataset = NTbr1CocoDataset(
        records=train_records,
        images_dir=train_images_dir,
        img_size=resolved_img_size,
        augment=True,
        mosaic_prob=0.5,
        split_prefix="train2017",
        seed=resolved_seed,
    )

    val_dataset: NTbr1CocoDataset | None = None
    if val_annotations is not None and val_images_dir is not None:
        val_records, _, _ = select_balanced_coco_half(
            val_annotations,
            sample_fraction=1.0,
            seed=resolved_seed,
            max_empty_ratio=1.0,
        )
        val_dataset = NTbr1CocoDataset(
            records=val_records,
            images_dir=val_images_dir,
            img_size=resolved_img_size,
            augment=False,
            mosaic_prob=0.0,
            split_prefix="val2017",
            seed=resolved_seed,
        )

    base_model = B2Detector(model_cfg_path, num_classes=len(class_names)).to(
        resolved_device
    )
    loss_fn = B2DetectionLoss(
        num_classes=len(class_names),
        reg_max=base_model.reg_max,
        strides=base_model.strides,
    ).to(resolved_device)

    model: nn.Module = (
        nn.DataParallel(base_model) if gpu_count > 1 else base_model
    )
    ema = ModelEMA(unwrap_model(model))

    optimizer = torch.optim.AdamW(
        unwrap_model(model).parameters(),
        lr=resolved_lr,
        weight_decay=weight_decay,
    )
    scheduler = _build_scheduler(optimizer, resolved_epochs, warmup_epochs)
    scaler = (
        torch.amp.GradScaler("cuda", enabled=use_amp)
        if hasattr(torch, "amp")
        else None
    )

    start_epoch = 0
    best_map50 = 0.0
    best_loss = float("inf")
    hard_negative_keys: set[str] = set()

    resume_path = discover_resume_checkpoint(
        resume, ckpt_dir, extra_search_roots=extra_resume_roots
    )
    if resume_path is not None:
        ckpt = torch.load(str(resume_path), map_location="cpu", weights_only=True)
        if not isinstance(ckpt, dict):
            raise TypeError(f"Expected checkpoint dict in {resume_path}")
        if strict_subset_sha256 and ckpt.get("subset_sha256") != subset_sha256:
            raise ValueError(
                f"Resume checkpoint subset_sha256 mismatch: "
                f"expected {subset_sha256}, got {ckpt.get('subset_sha256')}"
            )
        unwrap_model(model).load_state_dict(strip_module_prefix(ckpt["model"]))
        if "ema" in ckpt and isinstance(ckpt["ema"], dict) and "ema_state" in ckpt["ema"]:
            ema_state = {
                "ema_state": strip_module_prefix(ckpt["ema"]["ema_state"]),
                "updates": int(ckpt["ema"].get("updates", 0)),
            }
            ema.load_state_dict(ema_state)
        if "optimizer" in ckpt and isinstance(ckpt["optimizer"], dict):
            optimizer.load_state_dict(ckpt["optimizer"])
            if resolved_device.type == "cuda":
                _move_optimizer_state_to_device(optimizer, resolved_device)
        if "scheduler" in ckpt and isinstance(ckpt["scheduler"], dict):
            scheduler.load_state_dict(ckpt["scheduler"])
        if (
            scaler is not None
            and use_amp
            and "scaler" in ckpt
            and isinstance(ckpt["scaler"], dict)
            and ckpt["scaler"]
        ):
            scaler.load_state_dict(ckpt["scaler"])
        best_map50 = float(ckpt.get("best_map50", 0.0))
        best_loss = float(ckpt.get("best_loss", float("inf")))
        hard_negative_keys = {
            str(k) for k in ckpt.get("hard_negative_keys", [])
        }
        start_epoch = int(ckpt.get("epoch", -1)) + 1

    last_ckpt_path = ckpt_dir / "NTbr1_last.pt"
    best_ckpt_path = ckpt_dir / "NTbr1_best.pt"
    progress_path = out_dir / "NTbr1_progress.json"

    def _build_ckpt_payload(epoch_idx: int) -> dict[str, Any]:
        ema_raw = ema.state_dict()
        return {
            "model": strip_module_prefix(unwrap_model(model).state_dict()),
            "ema": {
                "ema_state": strip_module_prefix(ema_raw["ema_state"]),
                "updates": int(ema_raw["updates"]),
            },
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict() if (scaler is not None and use_amp) else {},
            "epoch": int(epoch_idx),
            "best_map50": float(best_map50),
            "best_loss": float(best_loss),
            "subset_sha256": str(subset_sha256),
            "hard_negative_keys": sorted(hard_negative_keys),
        }

    def _write_progress(
        *,
        status_str: str,
        epoch_idx: int,
        train_loss_val: float | None,
        val_map50_val: float | None,
        stopped: bool,
    ) -> None:
        elapsed_h = (time.monotonic() - start_time) / 3600.0
        payload: dict[str, Any] = {
            "status": status_str,
            "epoch": int(epoch_idx),
            "total_epochs": int(resolved_epochs),
            "train_loss": train_loss_val,
            "best_loss": None if math.isinf(best_loss) else float(best_loss),
            "val_map50": val_map50_val,
            "best_map50": float(best_map50),
            "subset_sha256": str(subset_sha256),
            "elapsed_hours": float(elapsed_h),
            "stopped_early": bool(stopped),
            "last_checkpoint": str(last_ckpt_path) if last_ckpt_path.is_file() else None,
            "best_checkpoint": str(best_ckpt_path) if best_ckpt_path.is_file() else None,
            "hard_negative_count": int(len(hard_negative_keys)),
            "device": str(resolved_device),
            "gpu_count": int(gpu_count),
        }
        _atomic_json_write(payload, progress_path)
        if mirror_out_path is not None:
            _atomic_file_mirror(progress_path, mirror_out_path / progress_path.name)

    last_epoch = start_epoch - 1
    last_loss: float | None = None
    last_val_map50: float | None = None
    stopped_early = False
    status = "completed"
    loop_wrote_progress = False

    close_mosaic_epoch = int(math.floor(resolved_epochs * (1.0 - close_mosaic_ratio)))
    mosaic_closed = False

    print(
        f"[NTbr1] start model={model_name} device={resolved_device} "
        f"gpus={gpu_count} batch={effective_batch_size} "
        f"train_images={len(train_dataset)} "
        f"val_images={len(val_dataset) if val_dataset is not None else 0} "
        f"epochs={start_epoch}..{resolved_epochs} subset_sha256={subset_sha256[:12]}",
        flush=True,
    )

    resolved_workers = max(0, int(num_workers))
    train_loader_kwargs: dict[str, Any] = {
        "batch_size": effective_batch_size,
        "shuffle": True,
        "num_workers": resolved_workers,
        "pin_memory": resolved_device.type == "cuda",
        "collate_fn": b2_collate_fn,
    }
    if resolved_workers > 0:
        train_loader_kwargs["persistent_workers"] = True
        train_loader_kwargs["prefetch_factor"] = 2
    train_loader = DataLoader(train_dataset, **train_loader_kwargs)

    for epoch in range(start_epoch, resolved_epochs):
        elapsed_hours = (time.monotonic() - start_time) / 3600.0
        if max_session_hours is not None and elapsed_hours >= float(max_session_hours):
            stopped_early = True
            status = "time_limit_snapshot"
            _atomic_torch_save(_build_ckpt_payload(last_epoch), last_ckpt_path)
            _write_progress(
                status_str=status,
                epoch_idx=last_epoch,
                train_loss_val=last_loss,
                val_map50_val=last_val_map50,
                stopped=True,
            )
            loop_wrote_progress = True
            break

        if not mosaic_closed and epoch >= close_mosaic_epoch:
            train_dataset.close_mosaic()
            mosaic_closed = True

        if (
            epoch >= close_mosaic_epoch
            and hard_neg_interval > 0
            and (epoch - close_mosaic_epoch) % hard_neg_interval == 0
        ):
            _mine_hard_negatives(
                model=model,
                dataset=train_dataset,
                hard_negative_keys=hard_negative_keys,
                device=resolved_device,
                batch_size=effective_batch_size,
                num_workers=num_workers,
                conf_thresh=hard_neg_conf_thresh,
            )

        model.train()
        unwrap_model(model).set_export_mode(False)

        epoch_loss_sum = 0.0
        steps = 0

        for batch in train_loader:
            images = batch["images"].to(resolved_device, non_blocking=True)
            gt_labels = batch["gt_labels"].to(resolved_device, non_blocking=True)
            gt_bboxes = batch["gt_bboxes"].to(resolved_device, non_blocking=True)
            mask_gt = batch["mask_gt"].to(resolved_device, non_blocking=True)
            neg_flags = batch["is_negative"]
            image_paths = batch["image_paths"]

            hard_neg_tensor = torch.tensor(
                [
                    bool(neg_flags[i].item())
                    and str(image_paths[i]) in hard_negative_keys
                    for i in range(len(image_paths))
                ],
                dtype=torch.bool,
                device=resolved_device,
            )
            is_hard_neg = (
                hard_neg_tensor if bool(hard_neg_tensor.any().item()) else None
            )

            optimizer.zero_grad(set_to_none=True)

            if use_amp:
                with torch.amp.autocast("cuda", enabled=True):
                    feats = model(images)
                    loss, _ = loss_fn(
                        feats,
                        gt_labels,
                        gt_bboxes,
                        mask_gt,
                        is_hard_negative=is_hard_neg,
                    )
                assert scaler is not None
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    unwrap_model(model).parameters(), grad_clip_norm
                )
                scaler.step(optimizer)
                scaler.update()
            else:
                feats = model(images)
                loss, _ = loss_fn(
                    feats,
                    gt_labels,
                    gt_bboxes,
                    mask_gt,
                    is_hard_negative=is_hard_neg,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    unwrap_model(model).parameters(), grad_clip_norm
                )
                optimizer.step()

            ema.update(unwrap_model(model))
            epoch_loss_sum += float(loss.detach().item())
            steps += 1
            if steps % 200 == 0:
                avg_so_far = epoch_loss_sum / steps
                elapsed_so_far = (time.monotonic() - start_time) / 3600.0
                print(
                    f"[NTbr1] Epoch {epoch + 1}/{resolved_epochs} step {steps}/{len(train_loader)} "
                    f"| loss={avg_so_far:.4f} | elapsed={elapsed_so_far:.2f}h",
                    flush=True,
                )

        scheduler.step()
        last_epoch = epoch
        last_loss = float(epoch_loss_sum / steps) if steps > 0 else 0.0
        if last_loss < best_loss:
            best_loss = last_loss

        should_eval = val_dataset is not None and len(val_dataset) > 0 and (
            ((epoch + 1) % resolved_val_every == 0)
            or (epoch == resolved_epochs - 1)
        )
        if should_eval:
            assert val_dataset is not None
            last_val_map50 = _evaluate_val_map50(
                ema_model=ema.ema,
                val_dataset=val_dataset,
                num_classes=len(class_names),
                device=resolved_device,
                batch_size=resolved_batch_per_gpu,
                num_workers=num_workers,
                img_size_hw=resolved_img_size,
                nms_iou_threshold=export_nms_iou,
                agnostic_nms_iou_threshold=export_agnostic_iou,
                use_amp=use_amp,
            )
            if last_val_map50 >= best_map50:
                best_map50 = last_val_map50
                _atomic_torch_save(_build_ckpt_payload(epoch), best_ckpt_path)
                if mirror_ckpt_path is not None:
                    _atomic_file_mirror(best_ckpt_path, mirror_ckpt_path / best_ckpt_path.name)
        elif val_dataset is None and last_loss <= best_loss:
            _atomic_torch_save(_build_ckpt_payload(epoch), best_ckpt_path)
            if mirror_ckpt_path is not None:
                _atomic_file_mirror(best_ckpt_path, mirror_ckpt_path / best_ckpt_path.name)

        _atomic_torch_save(_build_ckpt_payload(epoch), last_ckpt_path)
        if mirror_ckpt_path is not None:
            _atomic_file_mirror(last_ckpt_path, mirror_ckpt_path / last_ckpt_path.name)
        _release_host_memory()

        elapsed_epoch = (time.monotonic() - start_time) / 3600.0
        val_str = f"{last_val_map50:.4f}" if last_val_map50 is not None else "n/a"
        print(
            f"[NTbr1] Epoch {epoch + 1}/{resolved_epochs} | loss={last_loss:.4f} "
            f"| val_map50={val_str} | best_map50={best_map50:.4f} | elapsed={elapsed_epoch:.2f}h",
            flush=True,
        )

        is_final_epoch = epoch >= resolved_epochs - 1
        elapsed_after = (time.monotonic() - start_time) / 3600.0
        hit_timeout_after = (
            not is_final_epoch
            and max_session_hours is not None
            and elapsed_after >= float(max_session_hours)
        )
        if hit_timeout_after:
            stopped_early = True
            status = "time_limit_snapshot"
            _write_progress(
                status_str=status,
                epoch_idx=epoch,
                train_loss_val=last_loss,
                val_map50_val=last_val_map50,
                stopped=True,
            )
            loop_wrote_progress = True
            break

        _write_progress(
            status_str="completed" if is_final_epoch else "running",
            epoch_idx=epoch,
            train_loss_val=last_loss,
            val_map50_val=last_val_map50,
            stopped=False,
        )
        loop_wrote_progress = True

    if not loop_wrote_progress:
        _write_progress(
            status_str=status,
            epoch_idx=last_epoch,
            train_loss_val=last_loss,
            val_map50_val=last_val_map50,
            stopped=stopped_early,
        )

    onnx_path_out: str | None = None
    meta_path_out: str | None = None

    should_export = (not stopped_early and export_on_finish) or (
        stopped_early and export_on_timeout
    )
    if should_export:
        export_model = copy.deepcopy(ema.ema).cpu()
        if best_ckpt_path.is_file():
            best_ckpt = torch.load(
                str(best_ckpt_path), map_location="cpu", weights_only=True
            )
            if isinstance(best_ckpt, dict):
                if (
                    "ema" in best_ckpt
                    and isinstance(best_ckpt["ema"], dict)
                    and "ema_state" in best_ckpt["ema"]
                ):
                    export_model.load_state_dict(
                        strip_module_prefix(best_ckpt["ema"]["ema_state"])
                    )
                elif "model" in best_ckpt:
                    export_model.load_state_dict(
                        strip_module_prefix(best_ckpt["model"])
                    )

        cal_dataset = (
            val_dataset
            if (val_dataset is not None and len(val_dataset) > 0)
            else train_dataset
        )
        raw_preds_cal, gts_cal = _collect_calibration_data(
            eval_model=export_model,
            dataset=cal_dataset,
            device=resolved_device,
            batch_size=resolved_batch_per_gpu,
            num_workers=num_workers,
            max_calibration_images=int(max_calibration_images),
        )
        classes_meta: list[dict[str, Any]] | None = None
        if raw_preds_cal:
            calibrator = ThresholdCalibrator()
            cal_result = calibrator.calibrate(
                raw_preds_by_image=raw_preds_cal,
                ground_truths_by_image=gts_cal,
                class_names=class_names,
                image_size=(resolved_img_size[1], resolved_img_size[0]),
            )
            classes_meta = cal_result["classes_meta"]

        target_onnx = out_dir / f"{model_name}.onnx"
        target_meta = out_dir / f"{model_name}_meta.json"

        exporter = B2OnnxExporter()
        export_summary = exporter.export(
            model=export_model.cpu(),
            output_onnx_path=target_onnx,
            output_meta_path=target_meta,
            class_names=class_names,
            input_size=resolved_img_size,
            precision=export_precision,
            opset=export_opset,
            classes_meta=classes_meta,
            nms_iou_threshold=export_nms_iou,
            agnostic_nms_iou_threshold=export_agnostic_iou,
            temporal_filter=export_temporal_filter,
            parity_atol=export_parity_atol,
        )
        meta_obj = _validate_meta_schema(Path(export_summary["meta_path"]))
        if meta_obj.get("model_name") != model_name:
            meta_obj["model_name"] = model_name
            _atomic_json_write(meta_obj, Path(export_summary["meta_path"]))
            _validate_meta_schema(Path(export_summary["meta_path"]))

        onnx_path_out = str(export_summary["onnx_path"])
        meta_path_out = str(export_summary["meta_path"])

    return {
        "onnx_path": onnx_path_out,
        "meta_path": meta_path_out,
        "last_checkpoint": str(last_ckpt_path) if last_ckpt_path.is_file() else None,
        "best_checkpoint": str(best_ckpt_path) if best_ckpt_path.is_file() else None,
        "progress_path": str(progress_path),
        "subset_sha256": str(subset_sha256),
        "epochs_completed": max(0, last_epoch - start_epoch + 1),
        "best_map50": float(best_map50),
        "best_loss": None if math.isinf(best_loss) else float(best_loss),
        "stopped_early": bool(stopped_early),
    }


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for NTbr1 MS COCO training and export."""
    parser = argparse.ArgumentParser(
        description="NTbr1 80-class MS COCO balanced training, resume, and ONNX export"
    )
    parser.add_argument(
        "--preset",
        default="configs/presets/ntbr1_coco80.yaml",
        help="Path to NTbr1 preset YAML.",
    )
    parser.add_argument(
        "--scale",
        choices=["n", "s", "m", "l"],
        default=None,
        help="Optional B2-Net scale override (n, s, m, l).",
    )
    parser.add_argument(
        "--train-annotations",
        required=True,
        help="Path to COCO train2017 instances JSON.",
    )
    parser.add_argument(
        "--train-images-dir",
        required=True,
        help="Directory containing train2017 images.",
    )
    parser.add_argument(
        "--val-annotations",
        default=None,
        help="Optional path to COCO val2017 instances JSON.",
    )
    parser.add_argument(
        "--val-images-dir",
        default=None,
        help="Optional directory containing val2017 images.",
    )
    parser.add_argument(
        "--output-dir",
        default="runs/ntbr1",
        help="Directory for progress JSON, ONNX, and metadata outputs.",
    )
    parser.add_argument(
        "--checkpoints-dir",
        default=None,
        help="Directory for NTbr1_last.pt and NTbr1_best.pt.",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size-per-gpu", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--img-size", type=int, nargs=2, default=None)
    parser.add_argument("--sample-fraction", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-empty-ratio", type=float, default=None)
    parser.add_argument("--val-every-epochs", type=int, default=None)
    parser.add_argument("--max-session-hours", type=float, default=None)
    parser.add_argument("--resume", default="auto")
    parser.add_argument(
        "--extra-resume-root",
        action="append",
        default=[],
        help="Additional root directory to scan for NTbr1_last.pt.",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--no-amp",
        action="store_true",
        help="Disable automatic mixed precision even on CUDA.",
    )
    parser.add_argument("--max-calibration-images", type=int, default=500)
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    """CLI entrypoint for NTbr1 MS COCO training."""
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    return run_ntbr1_session(
        preset_path=args.preset,
        train_annotations=args.train_annotations,
        train_images_dir=args.train_images_dir,
        val_annotations=args.val_annotations,
        val_images_dir=args.val_images_dir,
        output_dir=args.output_dir,
        checkpoints_dir=args.checkpoints_dir,
        scale=args.scale,
        epochs=args.epochs,
        batch_size_per_gpu=args.batch_size_per_gpu,
        lr=args.lr,
        img_size=tuple(args.img_size) if args.img_size is not None else None,
        sample_fraction=args.sample_fraction,
        seed=args.seed,
        max_empty_ratio=args.max_empty_ratio,
        val_every_epochs=args.val_every_epochs,
        max_session_hours=args.max_session_hours,
        resume=args.resume,
        extra_resume_roots=args.extra_resume_root,
        device=args.device,
        num_workers=args.num_workers,
        amp=False if args.no_amp else None,
        max_calibration_images=args.max_calibration_images,
    )


if __name__ == "__main__":
    main()

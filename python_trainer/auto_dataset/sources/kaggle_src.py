"""Kaggle dataset source with strict slug validation, safe extraction, and label mapping."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import subprocess
from typing import Any

import yaml

from ..safety import (
    SafetyError,
    safe_extract_archive,
    sanitize_class_name,
    validate_image_bytes,
)

__all__ = [
    "KAGGLE_SLUG_RE",
    "DatasetSample",
    "KaggleDatasetSource",
    "validate_kaggle_slug",
]

KAGGLE_SLUG_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}/[A-Za-z0-9._-]{1,100}$")
_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp"})
_ARCHIVE_SUFFIXES = (".zip", ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2")


@dataclass(slots=True)
class DatasetSample:
    """Single validated image and its normalized YOLO bounding box labels."""

    image_path: Path
    class_labels: list[tuple[int, float, float, float, float]]
    source: str


def validate_kaggle_slug(dataset_slug: str) -> str:
    """Validate a Kaggle dataset slug against command injection and path traversal."""
    if not isinstance(dataset_slug, str):
        raise SafetyError("Kaggle dataset slug must be a string.")
    if ".." in dataset_slug or not KAGGLE_SLUG_RE.fullmatch(dataset_slug):
        raise SafetyError(
            f"Invalid Kaggle dataset slug {dataset_slug!r}: must match "
            "'^[A-Za-z0-9_-]{1,64}/[A-Za-z0-9._-]{1,100}$' without '..'."
        )
    _owner, name = dataset_slug.split("/", 1)
    if name in {".", ".."}:
        raise SafetyError(f"Invalid Kaggle dataset slug segment: {dataset_slug!r}")
    return dataset_slug


def _clamp01(value: float) -> float:
    """Clamp a floating-point coordinate to [0.0, 1.0]."""
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value


def _clamp_yolo_box(
    cls_id: int,
    cx: float,
    cy: float,
    w: float,
    h: float,
) -> tuple[int, float, float, float, float] | None:
    """Validate finiteness and clamp YOLO box coordinates to [0.0, 1.0]."""
    if not (
        math.isfinite(cx)
        and math.isfinite(cy)
        and math.isfinite(w)
        and math.isfinite(h)
    ):
        return None
    cx_c = _clamp01(cx)
    cy_c = _clamp01(cy)
    w_c = _clamp01(w)
    h_c = _clamp01(h)
    if w_c <= 0.0 or h_c <= 0.0:
        return None
    return (int(cls_id), cx_c, cy_c, w_c, h_c)


def _build_class_lookup(
    target_classes: dict[str, int],
    synonyms: dict[str, str] | None = None,
) -> tuple[dict[str, int], dict[str, int]]:
    """Sanitize target classes and build a case-insensitive lookup including synonyms."""
    sanitized_targets: dict[str, int] = {}
    lookup: dict[str, int] = {}

    for raw_name, cls_id in target_classes.items():
        clean_name = sanitize_class_name(raw_name)
        int_id = int(cls_id)
        sanitized_targets[clean_name] = int_id
        lookup[clean_name.lower()] = int_id

    if synonyms:
        for raw_alias, raw_canonical in synonyms.items():
            clean_alias = sanitize_class_name(raw_alias)
            clean_canonical = sanitize_class_name(raw_canonical)
            canonical_id = lookup.get(clean_canonical.lower())
            if canonical_id is not None:
                lookup[clean_alias.lower()] = canonical_id

    return sanitized_targets, lookup


def _resolve_target_class(raw_name: str, lookup: dict[str, int]) -> int | None:
    """Map an external class label to a target class ID, returning None if unmatched/unsafe."""
    if not isinstance(raw_name, str):
        return None
    try:
        clean_name = sanitize_class_name(raw_name)
    except SafetyError:
        return None
    return lookup.get(clean_name.lower())


def _validate_image_file(
    image_path: Path,
    max_image_bytes: int,
) -> tuple[str, int, int] | None:
    """Read and validate an image file on disk; return (format, width, height) or None."""
    try:
        if image_path.is_symlink() or not image_path.is_file():
            return None
        if image_path.stat().st_size > max_image_bytes:
            return None
        data = image_path.read_bytes()
        return validate_image_bytes(data, max_bytes=max_image_bytes)
    except (SafetyError, OSError):
        return None


def _is_archive_file(path: Path) -> bool:
    """Return True if `path` has a supported archive extension."""
    return path.is_file() and path.name.lower().endswith(_ARCHIVE_SUFFIXES)


def _extract_names_map(names_obj: Any) -> dict[int, str]:
    """Normalize YOLO `data.yaml` `names` field (list or dict) into `{int_id: name}`."""
    result: dict[int, str] = {}
    if isinstance(names_obj, list):
        for idx, name in enumerate(names_obj):
            if isinstance(name, str):
                result[idx] = name
    elif isinstance(names_obj, dict):
        for key, name in names_obj.items():
            if not isinstance(name, str):
                continue
            try:
                result[int(key)] = name
            except (TypeError, ValueError):
                continue
    return result


def _find_yolo_label_path(image_path: Path, root_dir: Path) -> Path | None:
    """Locate the matching YOLO `.txt` label file for an image inside `root_dir`."""
    candidates: list[Path] = []

    try:
        rel_parts = list(image_path.relative_to(root_dir).parts)
    except ValueError:
        rel_parts = []

    for idx in range(len(rel_parts) - 1, -1, -1):
        if rel_parts[idx].lower() == "images":
            label_parts = rel_parts.copy()
            label_parts[idx] = "labels"
            candidates.append(root_dir.joinpath(*label_parts).with_suffix(".txt"))
            break

    candidates.append(image_path.with_suffix(".txt"))

    for cand in candidates:
        if cand.is_file() and not cand.is_symlink():
            resolved = cand.resolve()
            if resolved.is_relative_to(root_dir):
                return resolved
    return None


def _parse_yolo_label_file(
    label_path: Path,
    src_to_target: dict[int, int],
) -> list[tuple[int, float, float, float, float]]:
    """Parse a YOLO `.txt` annotation file, remapping class IDs and clamping boxes."""
    boxes: list[tuple[int, float, float, float, float]] = []
    try:
        content = label_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return boxes

    for raw_line in content.splitlines():
        parts = raw_line.strip().split()
        if len(parts) < 5:
            continue
        try:
            src_cls = int(float(parts[0]))
            cx = float(parts[1])
            cy = float(parts[2])
            w = float(parts[3])
            h = float(parts[4])
        except ValueError:
            continue

        target_cls = src_to_target.get(src_cls)
        if target_cls is None:
            continue

        clamped = _clamp_yolo_box(target_cls, cx, cy, w, h)
        if clamped is not None:
            boxes.append(clamped)

    return boxes


def _scan_yolo_dir(
    dataset_root: Path,
    lookup: dict[str, int],
    source: str,
    max_image_bytes: int,
) -> list[DatasetSample]:
    """Scan a directory containing `data.yaml` and YOLO `.txt` labels."""
    root_resolved = dataset_root.resolve()
    yaml_files = sorted(root_resolved.rglob("data.yaml"))
    if not yaml_files:
        yaml_files = sorted(root_resolved.rglob("dataset.yaml"))
    if not yaml_files:
        return []

    samples: list[DatasetSample] = []
    seen_images: set[Path] = set()

    for yaml_path in yaml_files:
        if yaml_path.is_symlink():
            continue
        try:
            cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            continue
        if not isinstance(cfg, dict):
            continue

        names_map = _extract_names_map(cfg.get("names"))
        if not names_map:
            continue

        src_to_target: dict[int, int] = {}
        for src_id, raw_name in names_map.items():
            target_id = _resolve_target_class(raw_name, lookup)
            if target_id is not None:
                src_to_target[src_id] = target_id
        if not src_to_target:
            continue

        base_dir = yaml_path.parent.resolve()
        for img_path in sorted(base_dir.rglob("*")):
            if img_path.suffix.lower() not in _IMAGE_EXTENSIONS:
                continue
            if img_path.is_symlink() or not img_path.is_file():
                continue
            resolved_img = img_path.resolve()
            if not resolved_img.is_relative_to(root_resolved) or resolved_img in seen_images:
                continue

            label_path = _find_yolo_label_path(resolved_img, base_dir)
            if label_path is None:
                continue

            boxes = _parse_yolo_label_file(label_path, src_to_target)
            if not boxes:
                continue

            if _validate_image_file(resolved_img, max_image_bytes=max_image_bytes) is None:
                continue

            seen_images.add(resolved_img)
            samples.append(
                DatasetSample(
                    image_path=resolved_img,
                    class_labels=boxes,
                    source=source,
                )
            )

    return samples


def _resolve_safe_image_in_dir(
    file_name: str,
    images_root: Path,
) -> Path | None:
    """Resolve an image filename safely within `images_root`, preventing path traversal."""
    if not isinstance(file_name, str) or not file_name or "\x00" in file_name:
        return None
    if file_name.startswith(("/", "\\")) or ":" in file_name:
        return None

    candidates = [images_root / file_name]
    base_name = Path(file_name).name
    if base_name and base_name != file_name:
        candidates.append(images_root / base_name)

    for cand in candidates:
        try:
            resolved = cand.resolve()
        except OSError:
            continue
        if (
            resolved.is_relative_to(images_root)
            and resolved.is_file()
            and not cand.is_symlink()
        ):
            return resolved
    return None


def _scan_coco_json(
    annotations_json: Path,
    images_dir: Path,
    lookup: dict[str, int],
    source: str,
    max_image_bytes: int,
) -> list[DatasetSample]:
    """Parse a COCO JSON annotation file and convert matched boxes to YOLO format."""
    try:
        payload = json.loads(annotations_json.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(payload, dict):
        return []

    categories = payload.get("categories")
    images = payload.get("images")
    annotations = payload.get("annotations")
    if not (
        isinstance(categories, list)
        and isinstance(images, list)
        and isinstance(annotations, list)
    ):
        return []

    cat_to_target: dict[int, int] = {}
    for cat in categories:
        if not isinstance(cat, dict):
            continue
        cat_id = cat.get("id")
        cat_name = cat.get("name")
        if cat_id is None or not isinstance(cat_name, str):
            continue
        target_id = _resolve_target_class(cat_name, lookup)
        if target_id is not None:
            try:
                cat_to_target[int(cat_id)] = target_id
            except (TypeError, ValueError):
                continue

    if not cat_to_target:
        return []

    img_meta_by_id: dict[int, dict[str, Any]] = {}
    for img in images:
        if not isinstance(img, dict) or img.get("id") is None:
            continue
        try:
            img_meta_by_id[int(img["id"])] = img
        except (TypeError, ValueError):
            continue

    anns_by_image: dict[int, list[dict[str, Any]]] = {}
    for ann in annotations:
        if not isinstance(ann, dict):
            continue
        if ann.get("image_id") is None or ann.get("category_id") is None:
            continue
        try:
            image_id = int(ann["image_id"])
            category_id = int(ann["category_id"])
        except (TypeError, ValueError):
            continue
        if category_id not in cat_to_target:
            continue
        anns_by_image.setdefault(image_id, []).append(ann)

    images_root = images_dir.resolve()
    samples: list[DatasetSample] = []

    for image_id, img_anns in anns_by_image.items():
        meta = img_meta_by_id.get(image_id)
        if meta is None:
            continue
        file_name = meta.get("file_name")
        if not isinstance(file_name, str):
            continue

        img_path = _resolve_safe_image_in_dir(file_name, images_root)
        if img_path is None:
            continue

        validated = _validate_image_file(img_path, max_image_bytes=max_image_bytes)
        if validated is None:
            continue
        _fmt, img_w, img_h = validated

        boxes: list[tuple[int, float, float, float, float]] = []
        for ann in img_anns:
            bbox = ann.get("bbox")
            if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                continue
            try:
                x, y, w, h = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
                target_cls = cat_to_target[int(ann["category_id"])]
            except (TypeError, ValueError, KeyError):
                continue
            if w <= 0.0 or h <= 0.0:
                continue

            cx = (x + w / 2.0) / float(img_w)
            cy = (y + h / 2.0) / float(img_h)
            nw = w / float(img_w)
            nh = h / float(img_h)
            clamped = _clamp_yolo_box(target_cls, cx, cy, nw, nh)
            if clamped is not None:
                boxes.append(clamped)

        if boxes:
            samples.append(
                DatasetSample(
                    image_path=img_path,
                    class_labels=boxes,
                    source=source,
                )
            )

    return samples


class KaggleDatasetSource:
    """Download, safely extract, validate, and map Kaggle object detection datasets."""

    def __init__(
        self,
        target_classes: dict[str, int],
        synonyms: dict[str, str] | None = None,
        api_client: Any = None,
        max_image_bytes: int = 15 * 1024 * 1024,
    ) -> None:
        if max_image_bytes <= 0:
            raise SafetyError("max_image_bytes must be positive.")
        sanitized_targets, lookup = _build_class_lookup(target_classes, synonyms)
        self.target_classes: dict[str, int] = sanitized_targets
        self._class_lookup: dict[str, int] = lookup
        self.api_client: Any = api_client
        self.max_image_bytes: int = max_image_bytes

    def fetch_dataset(self, dataset_slug: str, work_dir: Path) -> list[DatasetSample]:
        """Download a Kaggle dataset archive, safely extract it, and return mapped samples."""
        slug = validate_kaggle_slug(dataset_slug)
        base_work = Path(work_dir)
        slug_dir_name = slug.replace("/", "__")
        dl_dir = base_work / "downloads" / slug_dir_name
        extract_dir = base_work / "extracted" / slug_dir_name
        dl_dir.mkdir(parents=True, exist_ok=True)
        extract_dir.mkdir(parents=True, exist_ok=True)

        if self.api_client is not None:
            self.api_client.dataset_download_files(
                slug,
                path=str(dl_dir),
                unzip=False,
                quiet=True,
            )
        else:
            subprocess.run(
                ["kaggle", "datasets", "download", "-d", slug, "-p", str(dl_dir)],
                shell=False,
                check=True,
                timeout=300,
            )

        for archive_path in sorted(dl_dir.iterdir()):
            if _is_archive_file(archive_path):
                safe_extract_archive(archive_path, extract_dir)

        source_tag = f"kaggle:{slug}"
        samples = _scan_yolo_dir(
            extract_dir,
            lookup=self._class_lookup,
            source=source_tag,
            max_image_bytes=self.max_image_bytes,
        )

        seen_paths = {sample.image_path for sample in samples}
        for json_path in sorted(extract_dir.rglob("*.json")):
            if json_path.is_symlink() or not json_path.is_file():
                continue
            coco_samples = _scan_coco_json(
                annotations_json=json_path,
                images_dir=json_path.parent,
                lookup=self._class_lookup,
                source=source_tag,
                max_image_bytes=self.max_image_bytes,
            )
            if not coco_samples and json_path.parent != extract_dir:
                coco_samples = _scan_coco_json(
                    annotations_json=json_path,
                    images_dir=extract_dir,
                    lookup=self._class_lookup,
                    source=source_tag,
                    max_image_bytes=self.max_image_bytes,
                )
            for sample in coco_samples:
                if sample.image_path not in seen_paths:
                    seen_paths.add(sample.image_path)
                    samples.append(sample)

        return samples

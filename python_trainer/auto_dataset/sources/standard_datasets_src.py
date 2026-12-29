"""Loaders for standard object detection dataset formats (COCO, Open Images, Roboflow YOLO)."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from ..safety import (
    SafetyError,
    safe_download,
    safe_extract_archive,
    sanitize_class_name,
    validate_image_bytes,
)
from .kaggle_src import (
    DatasetSample,
    _IMAGE_EXTENSIONS,
    _build_class_lookup,
    _clamp01,
    _clamp_yolo_box,
    _resolve_target_class,
    _scan_coco_json,
    _scan_yolo_dir,
    _validate_image_file,
)

__all__ = [
    "load_coco_subset",
    "load_openimages_subset",
    "load_roboflow_yolo_dir",
    "download_and_load_roboflow_zip",
]

_DEFAULT_MAX_IMAGE_BYTES = 15 * 1024 * 1024
_DEFAULT_MAX_ARCHIVE_BYTES = 512 * 1024 * 1024


def load_coco_subset(
    annotations_json: Path,
    images_dir: Path,
    target_classes: dict[str, int],
    synonyms: dict[str, str] | None = None,
) -> list[DatasetSample]:
    """Load a COCO JSON subset, converting pixel `[x, y, w, h]` boxes to YOLO format."""
    ann_path = Path(annotations_json)
    img_root = Path(images_dir)
    if not ann_path.is_file():
        raise SafetyError(f"COCO annotations file does not exist: {ann_path}")
    if not img_root.is_dir():
        raise SafetyError(f"COCO images directory does not exist: {img_root}")

    _sanitized, lookup = _build_class_lookup(target_classes, synonyms)
    return _scan_coco_json(
        annotations_json=ann_path,
        images_dir=img_root,
        lookup=lookup,
        source="coco",
        max_image_bytes=_DEFAULT_MAX_IMAGE_BYTES,
    )


def _resolve_openimages_image(image_id: str, images_root: Path) -> Path | None:
    """Safely locate an Open Images image file by `ImageID` within `images_root`."""
    if (
        not isinstance(image_id, str)
        or not image_id
        or "/" in image_id
        or "\\" in image_id
        or ".." in image_id
        or "\x00" in image_id
    ):
        return None

    candidates: list[Path] = []
    direct = images_root / image_id
    if direct.suffix.lower() in _IMAGE_EXTENSIONS:
        candidates.append(direct)
    for ext in (".jpg", ".jpeg", ".png", ".webp"):
        candidates.append(images_root / f"{image_id}{ext}")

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


def load_openimages_subset(
    annotations_csv: Path,
    images_dir: Path,
    class_descriptions: dict[str, str],
    target_classes: dict[str, int],
    synonyms: dict[str, str] | None = None,
) -> list[DatasetSample]:
    """Load an Open Images CSV subset, converting `[XMin, XMax, YMin, YMax]` to YOLO format."""
    csv_path = Path(annotations_csv)
    img_root = Path(images_dir)
    if not csv_path.is_file():
        raise SafetyError(f"Open Images annotations CSV does not exist: {csv_path}")
    if not img_root.is_dir():
        raise SafetyError(f"Open Images images directory does not exist: {img_root}")

    _sanitized, lookup = _build_class_lookup(target_classes, synonyms)

    # Precompute label_code -> target_class_id
    label_to_target: dict[str, int] = {}
    for code, raw_desc in class_descriptions.items():
        if not isinstance(code, str) or not isinstance(raw_desc, str):
            continue
        target_id = _resolve_target_class(raw_desc, lookup)
        if target_id is not None:
            label_to_target[code] = target_id

    boxes_by_image_id: dict[str, list[tuple[int, float, float, float, float]]] = {}

    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if not row:
                continue
            image_id = (row.get("ImageID") or "").strip()
            label_code = (row.get("LabelName") or "").strip()
            if not image_id or not label_code:
                continue

            target_cls = label_to_target.get(label_code)
            if target_cls is None:
                target_cls = _resolve_target_class(label_code, lookup)
            if target_cls is None:
                continue

            try:
                xmin = float(row["XMin"])
                xmax = float(row["XMax"])
                ymin = float(row["YMin"])
                ymax = float(row["YMax"])
            except (KeyError, TypeError, ValueError):
                continue

            xmin_c = _clamp01(xmin)
            xmax_c = _clamp01(xmax)
            ymin_c = _clamp01(ymin)
            ymax_c = _clamp01(ymax)
            if xmax_c <= xmin_c or ymax_c <= ymin_c:
                continue

            w = xmax_c - xmin_c
            h = ymax_c - ymin_c
            cx = (xmin_c + xmax_c) / 2.0
            cy = (ymin_c + ymax_c) / 2.0
            clamped = _clamp_yolo_box(target_cls, cx, cy, w, h)
            if clamped is not None:
                boxes_by_image_id.setdefault(image_id, []).append(clamped)

    resolved_root = img_root.resolve()
    samples: list[DatasetSample] = []

    for image_id, boxes in boxes_by_image_id.items():
        img_path = _resolve_openimages_image(image_id, resolved_root)
        if img_path is None:
            continue
        if _validate_image_file(img_path, max_image_bytes=_DEFAULT_MAX_IMAGE_BYTES) is None:
            continue
        samples.append(
            DatasetSample(
                image_path=img_path,
                class_labels=boxes,
                source="openimages",
            )
        )

    return samples


def load_roboflow_yolo_dir(
    dataset_dir: Path,
    target_classes: dict[str, int],
    synonyms: dict[str, str] | None = None,
) -> list[DatasetSample]:
    """Load a Roboflow YOLO export directory using `yaml.safe_load` on `data.yaml`."""
    root = Path(dataset_dir)
    if not root.is_dir():
        raise SafetyError(f"Roboflow dataset directory does not exist: {root}")

    _sanitized, lookup = _build_class_lookup(target_classes, synonyms)
    return _scan_yolo_dir(
        dataset_root=root,
        lookup=lookup,
        source="roboflow",
        max_image_bytes=_DEFAULT_MAX_IMAGE_BYTES,
    )


def download_and_load_roboflow_zip(
    zip_url: str,
    work_dir: Path,
    target_classes: dict[str, int],
    synonyms: dict[str, str] | None = None,
    session: Any = None,
) -> list[DatasetSample]:
    """Safely download and extract a Roboflow YOLO zip archive, then load its samples."""
    # Validate target classes eagerly before any network activity
    for raw_name in target_classes:
        sanitize_class_name(raw_name)
    if synonyms:
        for raw_alias, raw_canonical in synonyms.items():
            sanitize_class_name(raw_alias)
            sanitize_class_name(raw_canonical)

    base_work = Path(work_dir)
    dl_dir = base_work / "downloads"
    extract_dir = base_work / "extracted"
    dl_dir.mkdir(parents=True, exist_ok=True)
    extract_dir.mkdir(parents=True, exist_ok=True)

    zip_path = dl_dir / "roboflow_dataset.zip"
    safe_download(
        zip_url,
        dest_path=zip_path,
        allowed_dir=base_work,
        max_bytes=_DEFAULT_MAX_ARCHIVE_BYTES,
        session=session,
        verify_image=False,
    )
    safe_extract_archive(zip_path, extract_dir)

    return load_roboflow_yolo_dir(
        dataset_dir=extract_dir,
        target_classes=target_classes,
        synonyms=synonyms,
    )


# Reference validate_image_bytes explicitly to document direct safety dependency.
_ = validate_image_bytes

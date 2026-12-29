"""Evaluation and NMS post-processing utilities for object detection models."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def _normalize_boxes(boxes: np.ndarray) -> np.ndarray:
    arr = np.asarray(boxes, dtype=np.float64)
    if arr.size == 0:
        return np.zeros((0, 4), dtype=np.float64)
    if arr.ndim == 1:
        if arr.shape[0] != 4:
            raise ValueError(f"Expected box of length 4, got shape {arr.shape}")
        return arr.reshape(1, 4)
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError(f"Expected boxes with shape (N, 4), got {arr.shape}")
    return arr


def compute_iou_matrix(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix between two sets of boxes in xyxy format.

    Args:
        boxes1: Array of shape (N, 4) in [x1, y1, x2, y2] format.
        boxes2: Array of shape (M, 4) in [x1, y1, x2, y2] format.

    Returns:
        Array of shape (N, M) containing pairwise IoU values in [0.0, 1.0].
    """
    b1 = _normalize_boxes(boxes1)
    b2 = _normalize_boxes(boxes2)
    n, m = b1.shape[0], b2.shape[0]
    if n == 0 or m == 0:
        return np.zeros((n, m), dtype=np.float64)

    inter_x1 = np.maximum(b1[:, None, 0], b2[None, :, 0])
    inter_y1 = np.maximum(b1[:, None, 1], b2[None, :, 1])
    inter_x2 = np.minimum(b1[:, None, 2], b2[None, :, 2])
    inter_y2 = np.minimum(b1[:, None, 3], b2[None, :, 3])

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area1 = np.maximum(0.0, b1[:, 2] - b1[:, 0]) * np.maximum(0.0, b1[:, 3] - b1[:, 1])
    area2 = np.maximum(0.0, b2[:, 2] - b2[:, 0]) * np.maximum(0.0, b2[:, 3] - b2[:, 1])
    union_area = area1[:, None] + area2[None, :] - inter_area

    return np.where(union_area > 0.0, inter_area / np.maximum(union_area, 1e-12), 0.0)


def _greedy_nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    """Run greedy NMS on xyxy boxes and return kept indices sorted by score descending."""
    if boxes.shape[0] == 0:
        return np.empty((0,), dtype=np.int64)

    order = np.argsort(-scores, kind="mergesort")
    kept: list[int] = []

    while order.size > 0:
        current = int(order[0])
        kept.append(current)
        if order.size == 1:
            break
        remaining = order[1:]
        ious = compute_iou_matrix(boxes[current : current + 1], boxes[remaining])[0]
        order = remaining[ious <= iou_threshold]

    return np.asarray(kept, dtype=np.int64)


def nms_postprocess(
    raw_preds: np.ndarray,
    conf_thresholds: dict[int, float] | float = 0.25,
    iou_threshold: float = 0.45,
    agnostic_iou_threshold: float = 0.80,
    aspect_ratio_bounds: tuple[float, float] = (0.08, 12.0),
    area_ratio_bounds: tuple[float, float] = (0.0, 1.0),
    image_size: tuple[int, int] = (640, 640),
) -> list[dict[str, Any]]:
    """Decode raw transposed YOLO predictions and apply two-stage NMS.

    Args:
        raw_preds: Array of shape (4 + C, N_anchors) in xywh_scores_transposed
            format where rows 0..3 are pixel-space (cx, cy, w, h) and rows 4..
            are sigmoid-activated class scores.
        conf_thresholds: Scalar confidence threshold or per-class mapping.
        iou_threshold: IoU threshold for class-aware NMS.
        agnostic_iou_threshold: IoU threshold for second-stage class-agnostic NMS.
        aspect_ratio_bounds: Inclusive (min_w_over_h, max_w_over_h) filter.
        area_ratio_bounds: Inclusive (min_area_ratio, max_area_ratio) relative
            to image area.
        image_size: (width, height) in pixels.

    Returns:
        List of detections sorted by confidence descending, each with keys:
        ``class_id``, ``confidence``, ``bbox``, and ``center``.
    """
    preds = np.asarray(raw_preds, dtype=np.float64)
    if preds.ndim == 3 and preds.shape[0] == 1:
        preds = preds[0]
    if preds.ndim != 2 or preds.shape[0] <= 4:
        raise ValueError(
            f"Expected raw_preds with shape (4 + C, N_anchors), got {preds.shape}"
        )
    if preds.shape[1] == 0:
        return []

    img_w, img_h = int(image_size[0]), int(image_size[1])
    if img_w <= 0 or img_h <= 0:
        raise ValueError(f"image_size dimensions must be positive, got {image_size}")
    img_area = float(img_w * img_h)

    num_classes = preds.shape[0] - 4
    cx, cy, w, h = preds[0], preds[1], preds[2], preds[3]
    class_scores = preds[4:]

    if isinstance(conf_thresholds, dict):
        thr_vec = np.asarray(
            [float(conf_thresholds.get(c, 0.25)) for c in range(num_classes)],
            dtype=np.float64,
        )[:, None]
    else:
        thr_vec = np.full((num_classes, 1), float(conf_thresholds), dtype=np.float64)

    cls_indices, anchor_indices = np.where(class_scores >= thr_vec)
    if cls_indices.size == 0:
        return []

    max_x = float(max(img_w - 1, 0))
    max_y = float(max(img_h - 1, 0))

    x1 = np.clip(cx[anchor_indices] - 0.5 * w[anchor_indices], 0.0, max_x)
    y1 = np.clip(cy[anchor_indices] - 0.5 * h[anchor_indices], 0.0, max_y)
    x2 = np.clip(cx[anchor_indices] + 0.5 * w[anchor_indices], 0.0, max_x)
    y2 = np.clip(cy[anchor_indices] + 0.5 * h[anchor_indices], 0.0, max_y)

    bw = x2 - x1
    bh = y2 - y1
    valid_dims = (bw > 0.0) & (bh > 0.0)
    if not np.any(valid_dims):
        return []

    min_ar, max_ar = float(aspect_ratio_bounds[0]), float(aspect_ratio_bounds[1])
    min_area_r, max_area_r = float(area_ratio_bounds[0]), float(area_ratio_bounds[1])

    safe_bh = np.where(valid_dims, bh, 1.0)
    aspect_ratio = bw / safe_bh
    area_ratio = (bw * bh) / img_area

    keep_mask = (
        valid_dims
        & (aspect_ratio >= min_ar)
        & (aspect_ratio <= max_ar)
        & (area_ratio >= min_area_r)
        & (area_ratio <= max_area_r)
    )
    if not np.any(keep_mask):
        return []

    boxes = np.stack([x1[keep_mask], y1[keep_mask], x2[keep_mask], y2[keep_mask]], axis=1)
    scores = class_scores[cls_indices[keep_mask], anchor_indices[keep_mask]]
    classes = cls_indices[keep_mask]

    # Stage 1: Class-aware NMS
    stage1_indices: list[int] = []
    for class_id in np.unique(classes):
        cls_mask = np.flatnonzero(classes == class_id)
        local_kept = _greedy_nms(boxes[cls_mask], scores[cls_mask], float(iou_threshold))
        stage1_indices.extend(int(cls_mask[i]) for i in local_kept)

    if not stage1_indices:
        return []

    stage1_idx = np.asarray(stage1_indices, dtype=np.int64)
    stage1_boxes = boxes[stage1_idx]
    stage1_scores = scores[stage1_idx]
    stage1_classes = classes[stage1_idx]

    # Stage 2: Class-agnostic NMS
    stage2_kept = _greedy_nms(stage1_boxes, stage1_scores, float(agnostic_iou_threshold))

    detections: list[dict[str, Any]] = []
    for idx in stage2_kept:
        bx1, by1, bx2, by2 = stage1_boxes[idx]
        detections.append(
            {
                "class_id": int(stage1_classes[idx]),
                "confidence": float(stage1_scores[idx]),
                "bbox": [float(bx1), float(by1), float(bx2), float(by2)],
                "center": [float(0.5 * (bx1 + bx2)), float(0.5 * (by1 + by2))],
            }
        )

    return detections


def compute_ap_coco101(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Compute Average Precision using COCO 101-point recall interpolation."""
    rec = np.asarray(recalls, dtype=np.float64).ravel()
    prec = np.asarray(precisions, dtype=np.float64).ravel()
    if rec.size == 0 or prec.size == 0:
        return 0.0
    if rec.size != prec.size:
        raise ValueError(
            f"recalls and precisions must have the same length, got {rec.size} and {prec.size}"
        )

    order = np.argsort(rec, kind="mergesort")
    rec = rec[order]
    prec = prec[order]

    # Monotonically non-increasing precision envelope
    prec_env = np.maximum.accumulate(prec[::-1])[::-1]

    recall_thresholds = np.linspace(0.0, 1.0, 101, dtype=np.float64)
    inds = np.searchsorted(rec, recall_thresholds, side="left")

    interp_prec = np.zeros_like(recall_thresholds)
    valid = inds < prec_env.size
    interp_prec[valid] = prec_env[inds[valid]]

    return float(np.mean(interp_prec))


def evaluate_predictions(
    predictions_by_image: list[list[dict[str, Any]]],
    ground_truths_by_image: list[list[dict[str, Any]]],
    num_classes: int,
    iou_thresholds: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Evaluate object detection predictions against ground truths across images.

    Args:
        predictions_by_image: List of per-image prediction dicts containing
            ``class_id``, ``confidence``, and ``bbox`` ([x1, y1, x2, y2]).
        ground_truths_by_image: List of per-image GT dicts containing
            ``class_id`` and ``bbox``. Negative frames have an empty list ``[]``.
        num_classes: Total number of classes indexed ``0 .. num_classes - 1``.
        iou_thresholds: Optional IoU thresholds for mAP computation. Defaults to
            COCO thresholds ``0.50, 0.55, ..., 0.95``.

    Returns:
        Dictionary with ``precision``, ``recall``, ``mAP50``, ``mAP50_95``,
        ``per_class_ap50``, ``empty_frame_count``, ``empty_frame_fp_count``,
        and ``empty_frame_fp_rate``.
    """
    if len(predictions_by_image) != len(ground_truths_by_image):
        raise ValueError(
            "predictions_by_image and ground_truths_by_image must have the same length"
        )
    if num_classes <= 0:
        raise ValueError(f"num_classes must be positive, got {num_classes}")

    if iou_thresholds is None:
        thresholds = [round(0.50 + 0.05 * i, 2) for i in range(10)]
    else:
        thresholds = [float(t) for t in iou_thresholds]
        if not thresholds:
            raise ValueError("iou_thresholds must not be empty")

    # Identify index closest to 0.50 for Precision/Recall/mAP50 reporting
    iou50_idx = min(range(len(thresholds)), key=lambda i: abs(thresholds[i] - 0.50))

    empty_frame_count = 0
    empty_frame_fp_count = 0
    for preds, gts in zip(predictions_by_image, ground_truths_by_image):
        if len(gts) == 0:
            empty_frame_count += 1
            if len(preds) > 0:
                empty_frame_fp_count += 1

    empty_frame_fp_rate = (
        float(empty_frame_fp_count / empty_frame_count) if empty_frame_count > 0 else 0.0
    )

    per_class_ap50: dict[int, float] = {}
    ap50_values: list[float] = []
    ap50_95_values: list[float] = []

    total_tp_50 = 0
    total_fp_50 = 0
    total_gt_all = 0

    for class_id in range(num_classes):
        class_preds: list[tuple[int, float, list[float]]] = []
        gt_by_img: dict[int, np.ndarray] = {}
        class_gt_count = 0

        for img_idx, (preds, gts) in enumerate(
            zip(predictions_by_image, ground_truths_by_image)
        ):
            for pred in preds:
                if int(pred["class_id"]) == class_id:
                    class_preds.append(
                        (img_idx, float(pred["confidence"]), list(pred["bbox"]))
                    )
            gt_boxes = [list(gt["bbox"]) for gt in gts if int(gt["class_id"]) == class_id]
            if gt_boxes:
                gt_by_img[img_idx] = np.asarray(gt_boxes, dtype=np.float64)
                class_gt_count += len(gt_boxes)

        total_gt_all += class_gt_count
        class_preds.sort(key=lambda item: item[1], reverse=True)

        class_aps: list[float] = []
        for thr_idx, iou_thr in enumerate(thresholds):
            matched_flags: dict[int, np.ndarray] = {
                img_idx: np.zeros(boxes.shape[0], dtype=bool)
                for img_idx, boxes in gt_by_img.items()
            }

            tp = np.zeros(len(class_preds), dtype=np.float64)
            fp = np.zeros(len(class_preds), dtype=np.float64)

            for pred_idx, (img_idx, _conf, bbox) in enumerate(class_preds):
                gt_boxes = gt_by_img.get(img_idx)
                if gt_boxes is None:
                    fp[pred_idx] = 1.0
                    continue

                ious = compute_iou_matrix(np.asarray(bbox, dtype=np.float64), gt_boxes)[0]
                unmatched_mask = ~matched_flags[img_idx]
                if not np.any(unmatched_mask):
                    fp[pred_idx] = 1.0
                    continue

                masked_ious = np.where(unmatched_mask, ious, -1.0)
                best_gt_idx = int(np.argmax(masked_ious))
                if masked_ious[best_gt_idx] >= iou_thr:
                    tp[pred_idx] = 1.0
                    matched_flags[img_idx][best_gt_idx] = True
                else:
                    fp[pred_idx] = 1.0

            if thr_idx == iou50_idx:
                total_tp_50 += int(np.sum(tp))
                total_fp_50 += int(np.sum(fp))

            if class_gt_count > 0 and len(class_preds) > 0:
                tp_cum = np.cumsum(tp)
                fp_cum = np.cumsum(fp)
                recalls = tp_cum / float(class_gt_count)
                precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
                ap = compute_ap_coco101(recalls, precisions)
            else:
                ap = 0.0

            class_aps.append(ap)

        ap50 = float(class_aps[iou50_idx])
        per_class_ap50[class_id] = ap50
        if class_gt_count > 0:
            ap50_values.append(ap50)
            ap50_95_values.append(float(np.mean(class_aps)))

    precision = (
        float(total_tp_50 / (total_tp_50 + total_fp_50))
        if (total_tp_50 + total_fp_50) > 0
        else 0.0
    )
    recall = float(total_tp_50 / total_gt_all) if total_gt_all > 0 else 0.0
    map50 = float(np.mean(ap50_values)) if ap50_values else 0.0
    map50_95 = float(np.mean(ap50_95_values)) if ap50_95_values else 0.0

    return {
        "precision": precision,
        "recall": recall,
        "mAP50": map50,
        "mAP50_95": map50_95,
        "per_class_ap50": per_class_ap50,
        "empty_frame_count": int(empty_frame_count),
        "empty_frame_fp_count": int(empty_frame_fp_count),
        "empty_frame_fp_rate": empty_frame_fp_rate,
    }


def check_quality_gates(
    metrics: dict[str, Any],
    min_map50: float = 0.90,
    min_precision: float = 0.90,
    max_empty_fp_rate: float = 0.01,
) -> tuple[bool, list[str]]:
    """Verify whether evaluation metrics satisfy release quality gates.

    Returns:
        Tuple ``(passed, reasons)`` where ``reasons`` lists all failed checks.
    """
    reasons: list[str] = []

    map50 = float(metrics.get("mAP50", 0.0))
    precision = float(metrics.get("precision", 0.0))
    empty_fp_rate = float(metrics.get("empty_frame_fp_rate", 0.0))

    if map50 < min_map50:
        reasons.append(f"mAP50 {map50:.4f} < required {min_map50:.4f}")
    if precision < min_precision:
        reasons.append(f"precision {precision:.4f} < required {min_precision:.4f}")
    if empty_fp_rate > max_empty_fp_rate:
        reasons.append(
            f"empty_frame_fp_rate {empty_fp_rate:.4f} > allowed {max_empty_fp_rate:.4f}"
        )

    return len(reasons) == 0, reasons


__all__ = [
    "compute_iou_matrix",
    "nms_postprocess",
    "compute_ap_coco101",
    "evaluate_predictions",
    "check_quality_gates",
]

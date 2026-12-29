"""Per-class confidence threshold and box-area ratio calibrator."""

from __future__ import annotations

from typing import Any

import numpy as np

from .evaluator import compute_iou_matrix, evaluate_predictions, nms_postprocess


class ThresholdCalibrator:
    """Calibrates per-class confidence thresholds and box-area bounds from validation predictions."""

    SAFE_FALLBACK_MIN_CONF: float = 0.50

    def __init__(
        self,
        target_precision: float = 0.92,
        max_empty_fp_rate: float = 0.01,
        iou_match_threshold: float = 0.50,
        grid_min: float = 0.15,
        grid_max: float = 0.95,
        grid_steps: int = 33,
    ) -> None:
        if not (0.0 <= target_precision <= 1.0):
            raise ValueError(f"target_precision must be in [0, 1], got {target_precision}")
        if not (0.0 <= max_empty_fp_rate <= 1.0):
            raise ValueError(f"max_empty_fp_rate must be in [0, 1], got {max_empty_fp_rate}")
        if not (0.0 < iou_match_threshold <= 1.0):
            raise ValueError(
                f"iou_match_threshold must be in (0, 1], got {iou_match_threshold}"
            )
        if not (0.0 <= grid_min <= grid_max <= 1.0):
            raise ValueError(
                f"Invalid grid range [{grid_min}, {grid_max}]; must satisfy 0 <= grid_min <= grid_max <= 1"
            )
        if grid_steps < 1:
            raise ValueError(f"grid_steps must be >= 1, got {grid_steps}")

        self.target_precision = float(target_precision)
        self.max_empty_fp_rate = float(max_empty_fp_rate)
        self.iou_match_threshold = float(iou_match_threshold)
        self.grid_min = float(grid_min)
        self.grid_max = float(grid_max)
        self.grid_steps = int(grid_steps)

    def _evaluate_class_at_threshold(
        self,
        class_id: int,
        threshold: float,
        base_preds_by_image: list[list[dict[str, Any]]],
        ground_truths_by_image: list[list[dict[str, Any]]],
    ) -> dict[str, Any]:
        """Compute precision, recall, F1, and empty-frame FP rate for one class at a threshold."""
        tp = 0
        fp = 0
        total_gt = 0
        empty_frame_count = 0
        empty_frame_fp_count = 0

        for preds, gts in zip(base_preds_by_image, ground_truths_by_image):
            cls_preds = [
                p
                for p in preds
                if int(p["class_id"]) == class_id and float(p["confidence"]) >= threshold
            ]
            cls_preds.sort(key=lambda item: float(item["confidence"]), reverse=True)

            if len(gts) == 0:
                empty_frame_count += 1
                if cls_preds:
                    empty_frame_fp_count += 1
                    fp += len(cls_preds)
                continue

            gt_boxes = [list(gt["bbox"]) for gt in gts if int(gt["class_id"]) == class_id]
            total_gt += len(gt_boxes)

            if not gt_boxes:
                fp += len(cls_preds)
                continue

            gt_arr = np.asarray(gt_boxes, dtype=np.float64)
            matched = np.zeros(gt_arr.shape[0], dtype=bool)

            for pred in cls_preds:
                ious = compute_iou_matrix(np.asarray(pred["bbox"], dtype=np.float64), gt_arr)[0]
                unmatched_mask = ~matched
                if not np.any(unmatched_mask):
                    fp += 1
                    continue

                masked_ious = np.where(unmatched_mask, ious, -1.0)
                best_idx = int(np.argmax(masked_ious))
                if masked_ious[best_idx] >= self.iou_match_threshold:
                    tp += 1
                    matched[best_idx] = True
                else:
                    fp += 1

        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = float(tp / total_gt) if total_gt > 0 else 0.0
        f1 = (
            float(2.0 * precision * recall / (precision + recall))
            if (precision + recall) > 0.0
            else 0.0
        )
        empty_fp_rate = (
            float(empty_frame_fp_count / empty_frame_count)
            if empty_frame_count > 0
            else 0.0
        )

        return {
            "threshold": float(threshold),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "tp": int(tp),
            "fp": int(fp),
            "total_gt": int(total_gt),
            "empty_frame_count": int(empty_frame_count),
            "empty_frame_fp_count": int(empty_frame_fp_count),
            "empty_frame_fp_rate": empty_fp_rate,
        }

    def _compute_area_bounds(
        self,
        class_id: int,
        ground_truths_by_image: list[list[dict[str, Any]]],
        image_size: tuple[int, int],
    ) -> tuple[float, float]:
        """Compute safe min/max box area ratios from ground truths for a class."""
        img_area = float(max(int(image_size[0]) * int(image_size[1]), 1))
        ratios: list[float] = []

        for gts in ground_truths_by_image:
            for gt in gts:
                if int(gt["class_id"]) != class_id:
                    continue
                x1, y1, x2, y2 = gt["bbox"]
                area = max(0.0, float(x2) - float(x1)) * max(0.0, float(y2) - float(y1))
                if area > 0.0:
                    ratios.append(area / img_area)

        if not ratios:
            return 0.0002, 0.98

        min_ratio = min(ratios)
        max_ratio = max(ratios)
        safe_min = max(0.0002, min_ratio * 0.5)
        safe_max = min(0.98, max_ratio * 1.25)
        if safe_max < safe_min:
            safe_max = min(0.98, safe_min)
        return float(safe_min), float(safe_max)

    def calibrate(
        self,
        raw_preds_by_image: list[np.ndarray],
        ground_truths_by_image: list[list[dict[str, Any]]],
        class_names: list[str],
        image_size: tuple[int, int] = (640, 640),
    ) -> dict[str, Any]:
        """Calibrate per-class confidence thresholds and box-area ratios.

        Args:
            raw_preds_by_image: List of raw model output arrays of shape
                ``(4 + C, N_anchors)`` in ``xywh_scores_transposed`` format.
            ground_truths_by_image: List of per-image GT dicts (``class_id``, ``bbox``).
            class_names: Ordered class names matching class indices ``0 .. C - 1``.
            image_size: ``(width, height)`` in pixels.

        Returns:
            Dictionary with:
            - ``classes_meta``: List of class metadata objects strictly matching
              ``schemas/model_meta.schema.json`` (``classes`` items).
            - ``calibration_metrics``: Overall post-calibration evaluation metrics
              and per-class calibration details.
        """
        if len(raw_preds_by_image) != len(ground_truths_by_image):
            raise ValueError(
                "raw_preds_by_image and ground_truths_by_image must have the same length"
            )
        if not class_names:
            raise ValueError("class_names must not be empty")

        # Run NMS once at grid_min; greedy NMS order guarantees filtering at any
        # higher threshold >= grid_min yields identical kept detections.
        base_preds_by_image = [
            nms_postprocess(
                raw_pred,
                conf_thresholds=self.grid_min,
                image_size=image_size,
            )
            for raw_pred in raw_preds_by_image
        ]

        grid = np.linspace(self.grid_min, self.grid_max, self.grid_steps, dtype=np.float64)

        classes_meta: list[dict[str, Any]] = []
        per_class_metrics: dict[int, dict[str, Any]] = {}
        calibrated_thresholds: dict[int, float] = {}

        for class_id, class_name in enumerate(class_names):
            candidates = [
                self._evaluate_class_at_threshold(
                    class_id=class_id,
                    threshold=float(thr),
                    base_preds_by_image=base_preds_by_image,
                    ground_truths_by_image=ground_truths_by_image,
                )
                for thr in grid
            ]

            # Primary target: meet both target_precision and max_empty_fp_rate, maximize F1
            strict_candidates = [
                c
                for c in candidates
                if c["precision"] >= self.target_precision
                and c["empty_frame_fp_rate"] <= self.max_empty_fp_rate
            ]

            met_targets = bool(strict_candidates)
            if strict_candidates:
                best_key = max(
                    (
                        c["f1"],
                        -c["empty_frame_fp_rate"],
                        c["precision"],
                    )
                    for c in strict_candidates
                )
                tied = [
                    c
                    for c in strict_candidates
                    if (
                        abs(c["f1"] - best_key[0]) <= 1e-6
                        and abs(-c["empty_frame_fp_rate"] - best_key[1]) <= 1e-6
                        and abs(c["precision"] - best_key[2]) <= 1e-6
                    )
                ]
                tied_sorted = sorted(tied, key=lambda c: c["threshold"])
                # Pick the lower-middle (median) threshold of the optimal plateau:
                # stays well above background noise while keeping safe recall margin on unseen frames.
                selected = tied_sorted[len(tied_sorted) // 2]
            else:
                # Fallback: pick best F1 in the highest-precision region, enforcing
                # safe minimum confidence floor (0.50).
                safe_floor = min(max(self.SAFE_FALLBACK_MIN_CONF, self.grid_min), 1.0)
                fallback_pool = [c for c in candidates if c["threshold"] >= safe_floor]
                if not fallback_pool:
                    fallback_pool = [
                        self._evaluate_class_at_threshold(
                            class_id=class_id,
                            threshold=safe_floor,
                            base_preds_by_image=base_preds_by_image,
                            ground_truths_by_image=ground_truths_by_image,
                        )
                    ]

                active_pool = [c for c in fallback_pool if (c["tp"] + c["fp"]) > 0]
                if active_pool:
                    max_precision = max(c["precision"] for c in active_pool)
                    top_prec_pool = [
                        c for c in active_pool if c["precision"] >= max_precision - 1e-6
                    ]
                    low_empty_fp_pool = [
                        c
                        for c in top_prec_pool
                        if c["empty_frame_fp_rate"] <= self.max_empty_fp_rate
                    ]
                    choose_from = low_empty_fp_pool or top_prec_pool
                    selected = max(
                        choose_from,
                        key=lambda c: (
                            c["f1"],
                            -c["empty_frame_fp_rate"],
                            c["threshold"],
                        ),
                    )
                else:
                    selected = min(fallback_pool, key=lambda c: c["threshold"])

            min_area_ratio, max_area_ratio = self._compute_area_bounds(
                class_id=class_id,
                ground_truths_by_image=ground_truths_by_image,
                image_size=image_size,
            )

            conf_threshold = round(float(np.clip(selected["threshold"], 0.0, 1.0)), 4)
            calibrated_thresholds[class_id] = conf_threshold

            classes_meta.append(
                {
                    "id": int(class_id),
                    "name": str(class_name),
                    "conf_threshold": conf_threshold,
                    "min_box_area_ratio": round(float(np.clip(min_area_ratio, 0.0, 1.0)), 6),
                    "max_box_area_ratio": round(float(np.clip(max_area_ratio, 0.0, 1.0)), 6),
                }
            )

            per_class_metrics[class_id] = {
                "name": str(class_name),
                "conf_threshold": conf_threshold,
                "precision": selected["precision"],
                "recall": selected["recall"],
                "f1": selected["f1"],
                "empty_frame_fp_rate": selected["empty_frame_fp_rate"],
                "met_targets": met_targets,
                "min_box_area_ratio": classes_meta[-1]["min_box_area_ratio"],
                "max_box_area_ratio": classes_meta[-1]["max_box_area_ratio"],
            }

        calibrated_preds_by_image = [
            nms_postprocess(
                raw_pred,
                conf_thresholds=calibrated_thresholds,
                image_size=image_size,
            )
            for raw_pred in raw_preds_by_image
        ]

        overall_metrics = evaluate_predictions(
            predictions_by_image=calibrated_preds_by_image,
            ground_truths_by_image=ground_truths_by_image,
            num_classes=len(class_names),
        )

        return {
            "classes_meta": classes_meta,
            "calibration_metrics": {
                "overall": overall_metrics,
                "per_class": per_class_metrics,
            },
        }


__all__ = ["ThresholdCalibrator"]

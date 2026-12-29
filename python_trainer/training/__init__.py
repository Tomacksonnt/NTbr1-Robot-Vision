"""Training, evaluation, threshold calibration, and ONNX export modules."""

from .augmentations import (
    B2DetectionDataset,
    b2_collate_fn,
    letterbox_image_and_boxes,
    mosaic_4,
    random_horizontal_flip,
    random_hsv,
)
from .calibrator import ThresholdCalibrator
from .engine import B2Trainer, ModelEMA, TrainConfig
from .evaluator import (
    check_quality_gates,
    compute_ap_coco101,
    compute_iou_matrix,
    evaluate_predictions,
    nms_postprocess,
)
from .exporter import B2OnnxExporter, load_checkpoint_safely

__all__ = [
    "letterbox_image_and_boxes",
    "random_hsv",
    "random_horizontal_flip",
    "mosaic_4",
    "B2DetectionDataset",
    "b2_collate_fn",
    "TrainConfig",
    "ModelEMA",
    "B2Trainer",
    "compute_iou_matrix",
    "nms_postprocess",
    "compute_ap_coco101",
    "evaluate_predictions",
    "check_quality_gates",
    "ThresholdCalibrator",
    "B2OnnxExporter",
    "load_checkpoint_safely",
]

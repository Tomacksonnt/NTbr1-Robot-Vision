"""Auto-dataset collection, safety validation, auto-labeling, and dataset builder."""

from .auto_labeler import (
    BaseZeroShotLabeler,
    DetectedBox,
    HeuristicColorContourLabeler,
    OwlV2ZeroShotLabeler,
    xyxy_pixels_to_yolo,
)
from .builder import DatasetBuilder, LabeledItem
from .clip_filter import (
    BaseRoiVerifier,
    ClipRoiVerifier,
    PerceptualDeduplicator,
    compute_phash_64,
    hamming_distance,
)
from .negative_miner import NegativeMiner
from .safety import (
    SafetyError,
    detect_image_magic,
    safe_download,
    safe_extract_archive,
    sanitize_class_name,
    validate_image_bytes,
    validate_url,
)

__all__ = [
    "SafetyError",
    "sanitize_class_name",
    "validate_url",
    "detect_image_magic",
    "validate_image_bytes",
    "safe_download",
    "safe_extract_archive",
    "DetectedBox",
    "xyxy_pixels_to_yolo",
    "BaseZeroShotLabeler",
    "OwlV2ZeroShotLabeler",
    "HeuristicColorContourLabeler",
    "compute_phash_64",
    "hamming_distance",
    "PerceptualDeduplicator",
    "BaseRoiVerifier",
    "ClipRoiVerifier",
    "NegativeMiner",
    "LabeledItem",
    "DatasetBuilder",
]

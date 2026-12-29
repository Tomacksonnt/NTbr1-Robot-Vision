"""B2-Net modular object detection model components."""

from .backbone import B2Backbone, load_model_config
from .blocks import (
    C2PSA,
    C2f,
    C3k,
    C3k2,
    SPPF,
    Attention,
    Bottleneck,
    ConvBNAct,
    DWConv,
    PSABlock,
    autopad,
    make_divisible,
)
from .detector import B2Detector
from .head import DFL, DecoupledDFLHead
from .loss import (
    B2DetectionLoss,
    DFLoss,
    TaskAlignedAssigner,
    bbox2dist,
    bbox_iou,
    dist2bbox,
    make_anchors,
    select_candidates_in_gts,
)
from .neck import B2PanFpnNeck
from .repvl_pan import (
    ImagePoolingAttn,
    MaxSigmoidAttnBlock,
    RepVLPAN,
    TextGuidedC3k2,
)
from .rtdetr import B2RTDETRDetector, DEFAULT_RTDETR_TABLETOP_CLASSES
from .rtdetr_decoder import RTDETRDecoder, RTDETRSimpleLoss
from .rtdetr_encoder import AIFI, HybridEncoder
from .yoloworld import (
    DEFAULT_SHOWCASE_PROMPTS,
    B2YoloWorld,
    B2YoloWorldBaked,
    BakedRepContrastiveHead,
    RepContrastiveHead,
    build_showcase_tabletop_image,
    export_baked_yoloworld,
    load_yoloworld_checkpoint,
)
from .yoloworld_text import ClipBackendFactory, OfflineClipTextEncoder

__all__ = [
    "autopad",
    "make_divisible",
    "ConvBNAct",
    "DWConv",
    "Bottleneck",
    "C2f",
    "C3k",
    "C3k2",
    "SPPF",
    "Attention",
    "PSABlock",
    "C2PSA",
    "load_model_config",
    "B2Backbone",
    "B2PanFpnNeck",
    "DFL",
    "DecoupledDFLHead",
    "B2Detector",
    "bbox_iou",
    "select_candidates_in_gts",
    "TaskAlignedAssigner",
    "make_anchors",
    "dist2bbox",
    "bbox2dist",
    "DFLoss",
    "B2DetectionLoss",
    "AIFI",
    "HybridEncoder",
    "RTDETRDecoder",
    "RTDETRSimpleLoss",
    "B2RTDETRDetector",
    "DEFAULT_RTDETR_TABLETOP_CLASSES",
    "OfflineClipTextEncoder",
    "ClipBackendFactory",
    "MaxSigmoidAttnBlock",
    "TextGuidedC3k2",
    "ImagePoolingAttn",
    "RepVLPAN",
    "DEFAULT_SHOWCASE_PROMPTS",
    "RepContrastiveHead",
    "BakedRepContrastiveHead",
    "B2YoloWorld",
    "B2YoloWorldBaked",
    "export_baked_yoloworld",
    "load_yoloworld_checkpoint",
    "build_showcase_tabletop_image",
]

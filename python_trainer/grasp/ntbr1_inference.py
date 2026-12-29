"""Epoch 9 NTbr1 2D object detection inference wrapper."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import yaml

from python_trainer.b2_model import B2Detector
from python_trainer.training.augmentations import letterbox_image_and_boxes
from python_trainer.training.evaluator import nms_postprocess
from python_trainer.training.exporter import B2OnnxExporter, load_checkpoint_safely

__all__ = ["NTbr1Detector"]

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve_repo_path(path: str | Path) -> Path:
    p = Path(path)
    if p.exists():
        return p
    candidate = _REPO_ROOT / p
    if candidate.exists():
        return candidate
    return p


def _strip_module_prefix(state_dict: dict[str, Any]) -> dict[str, Any]:
    if not any(k.startswith("module.") for k in state_dict):
        return state_dict
    return {
        (k[7:] if k.startswith("module.") else k): v
        for k, v in state_dict.items()
    }


def _load_preset(preset_path: Path) -> dict[str, Any]:
    if not preset_path.is_file():
        raise FileNotFoundError(f"NTbr1 preset config not found: {preset_path}")
    with preset_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in preset config: {preset_path}")
    return data


def _extract_class_names(preset: dict[str, Any]) -> list[str]:
    raw_classes = preset.get("classes")
    if isinstance(raw_classes, dict) and raw_classes:
        ordered = sorted(raw_classes.items(), key=lambda kv: int(kv[0]))
        return [str(name) for _, name in ordered]
    if isinstance(raw_classes, list) and raw_classes:
        return [str(name) for name in raw_classes]
    return [f"class_{i}" for i in range(80)]


class NTbr1Detector:
    """Loads the saved Epoch 9 NTbr1 checkpoint and runs 2D BGR inference."""

    def __init__(
        self,
        checkpoint_path: str | Path = "runs/kaggle_ntbr1/checkpoints/NTbr1_best.pt",
        preset_path: str | Path = "configs/presets/ntbr1_coco80.yaml",
        model_cfg_path: str | Path = "configs/models/b2net_s.yaml",
        use_ema: bool = True,
        device: str = "cpu",
    ) -> None:
        self.checkpoint_path = _resolve_repo_path(checkpoint_path)
        self.preset_path = _resolve_repo_path(preset_path)
        self.model_cfg_path = _resolve_repo_path(model_cfg_path)
        self.use_ema = bool(use_ema)
        self.device = torch.device(device)

        self.preset: dict[str, Any] = _load_preset(self.preset_path)
        self.class_names: list[str] = _extract_class_names(self.preset)

        raw_input_size = self.preset.get("input_size", [640, 640])
        if len(raw_input_size) != 2:
            raise ValueError(f"Invalid input_size in preset: {raw_input_size}")
        self.input_size: tuple[int, int] = (
            int(raw_input_size[0]),
            int(raw_input_size[1]),
        )

        ckpt = load_checkpoint_safely(self.checkpoint_path, map_location="cpu")
        self.checkpoint_epoch: int | None = (
            int(ckpt["epoch"]) if "epoch" in ckpt else None
        )
        self.checkpoint_best_map50: float | None = (
            float(ckpt["best_map50"]) if "best_map50" in ckpt else None
        )

        if (
            self.use_ema
            and isinstance(ckpt.get("ema"), dict)
            and isinstance(ckpt["ema"].get("ema_state"), dict)
        ):
            raw_state = ckpt["ema"]["ema_state"]
        elif isinstance(ckpt.get("model"), dict):
            raw_state = ckpt["model"]
        else:
            raise KeyError(
                f"Checkpoint {self.checkpoint_path} does not contain 'ema.ema_state' or 'model'."
            )

        clean_state = _strip_module_prefix(raw_state)
        self.model = B2Detector(
            self.model_cfg_path,
            num_classes=len(self.class_names),
        )
        self.model.load_state_dict(clean_state, strict=True)
        self.model.eval().fuse().set_export_mode(True)
        self.model.to(self.device)

    def predict(
        self,
        image_bgr: np.ndarray,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        agnostic_iou_threshold: float = 0.80,
    ) -> list[dict[str, Any]]:
        """Run 2D object detection on a BGR image and return unletterboxed boxes."""
        img = np.asarray(image_bgr)
        if img.ndim != 3 or img.shape[2] != 3 or img.shape[0] <= 0 or img.shape[1] <= 0:
            raise ValueError(
                f"Expected non-empty HxWx3 BGR image, got shape {img.shape}"
            )

        if img.dtype != np.uint8:
            if np.issubdtype(img.dtype, np.floating) and float(np.max(img)) <= 1.0:
                img_u8 = np.clip(img * 255.0, 0.0, 255.0).astype(np.uint8)
            else:
                img_u8 = np.clip(img, 0.0, 255.0).astype(np.uint8)
        else:
            img_u8 = img

        orig_h, orig_w = int(img_u8.shape[0]), int(img_u8.shape[1])
        target_h, target_w = self.input_size

        padded_bgr, _, (scale, pad_x, pad_y) = letterbox_image_and_boxes(
            img_u8,
            np.empty((0, 5), dtype=np.float32),
            target_size=(target_h, target_w),
            pad_value=114,
        )

        padded_rgb = cv2.cvtColor(padded_bgr, cv2.COLOR_BGR2RGB)
        chw = np.ascontiguousarray(padded_rgb.transpose(2, 0, 1), dtype=np.float32) / 255.0
        tensor = torch.from_numpy(chw).unsqueeze(0).to(self.device)

        with torch.no_grad():
            preds = self.model(tensor)

        raw_np = preds[0].detach().cpu().numpy()
        raw_dets = nms_postprocess(
            raw_np,
            conf_thresholds=float(conf_threshold),
            iou_threshold=float(iou_threshold),
            agnostic_iou_threshold=float(agnostic_iou_threshold),
            image_size=(target_w, target_h),
        )

        max_x = float(max(orig_w - 1, 0))
        max_y = float(max(orig_h - 1, 0))
        inv_scale = 1.0 / max(float(scale), 1e-12)

        detections: list[dict[str, Any]] = []
        for det in raw_dets:
            bx1, by1, bx2, by2 = det["bbox"]
            x1 = float(np.clip((bx1 - pad_x) * inv_scale, 0.0, max_x))
            y1 = float(np.clip((by1 - pad_y) * inv_scale, 0.0, max_y))
            x2 = float(np.clip((bx2 - pad_x) * inv_scale, 0.0, max_x))
            y2 = float(np.clip((by2 - pad_y) * inv_scale, 0.0, max_y))

            if x2 <= x1 or y2 <= y1:
                continue

            class_id = int(det["class_id"])
            label = (
                self.class_names[class_id]
                if 0 <= class_id < len(self.class_names)
                else f"class_{class_id}"
            )
            detections.append(
                {
                    "class_id": class_id,
                    "label": label,
                    "confidence": float(det["confidence"]),
                    "bbox": [x1, y1, x2, y2],
                    "center": [0.5 * (x1 + x2), 0.5 * (y1 + y2)],
                }
            )

        detections.sort(key=lambda d: d["confidence"], reverse=True)
        return detections

    def export_onnx(
        self,
        onnx_path: str | Path = "models/ntbr1/ntbr1_ep9.onnx",
        meta_path: str | Path = "models/ntbr1/ntbr1_ep9_meta.json",
    ) -> dict[str, Any]:
        """Export the loaded NTbr1 model to ONNX and generate validated metadata."""
        export_cfg = self.preset.get("export", {})
        exporter = B2OnnxExporter()
        return exporter.export(
            model=self.model,
            output_onnx_path=onnx_path,
            output_meta_path=meta_path,
            class_names=self.class_names,
            input_size=self.input_size,
            precision=str(export_cfg.get("precision", "fp32")),
            opset=int(export_cfg.get("opset", 17)),
            nms_iou_threshold=float(export_cfg.get("nms_iou_threshold", 0.45)),
            agnostic_nms_iou_threshold=float(
                export_cfg.get("agnostic_nms_iou_threshold", 0.80)
            ),
            temporal_filter=export_cfg.get("temporal_filter"),
            parity_atol=float(export_cfg.get("parity_atol", 5e-4)),
        )

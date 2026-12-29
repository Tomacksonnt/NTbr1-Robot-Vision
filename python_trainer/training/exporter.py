"""ONNX export, parity verification, and metadata generation for B2 models."""

from __future__ import annotations

import copy
import inspect
import json
from pathlib import Path
from typing import Any

import jsonschema
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

__all__ = ["B2OnnxExporter", "load_checkpoint_safely"]

_SUPPORTED_PRECISIONS = {"fp32", "fp16", "int8"}


def load_checkpoint_safely(
    checkpoint_path: str | Path,
    map_location: str = "cpu",
) -> dict[str, Any]:
    """Load a PyTorch checkpoint safely with ``weights_only=True``."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {path}")

    checkpoint = torch.load(
        str(path),
        map_location=map_location,
        weights_only=True,
    )
    if not isinstance(checkpoint, dict):
        raise TypeError(
            f"Expected checkpoint to be a dict, got {type(checkpoint).__name__}"
        )
    return checkpoint


def _extract_model_strides(model: nn.Module) -> list[int]:
    """Extract detection strides from the model or its head, defaulting to [8, 16, 32]."""
    raw_strides = getattr(model, "strides", None)
    if raw_strides is None:
        head = getattr(model, "head", None)
        if head is not None:
            raw_strides = getattr(head, "strides", None)

    if raw_strides is None:
        return [8, 16, 32]

    if isinstance(raw_strides, torch.Tensor):
        values = [int(v) for v in raw_strides.detach().cpu().tolist()]
    else:
        values = [int(v) for v in raw_strides]

    return values if values else [8, 16, 32]


def _extract_model_reg_max(model: nn.Module) -> int:
    """Extract DFL reg_max from the model or its head, defaulting to 16."""
    raw_reg_max = getattr(model, "reg_max", None)
    if raw_reg_max is None:
        head = getattr(model, "head", None)
        if head is not None:
            raw_reg_max = getattr(head, "reg_max", None)

    if raw_reg_max is None:
        return 16
    return int(raw_reg_max)


class B2OnnxExporter:
    """Export B2 PyTorch detectors to ONNX with parity check and validated metadata."""

    def __init__(self, schema_path: Path | None = None) -> None:
        if schema_path is None:
            self.schema_path = (
                Path(__file__).resolve().parents[2]
                / "schemas"
                / "model_meta.schema.json"
            )
        else:
            self.schema_path = Path(schema_path)

    def _load_schema(self) -> dict[str, Any]:
        if not self.schema_path.is_file():
            raise FileNotFoundError(
                f"Model metadata JSON schema not found: {self.schema_path}"
            )
        with self.schema_path.open("r", encoding="utf-8") as fh:
            return json.load(fh)

    def _validate_meta(self, model_meta: dict[str, Any]) -> None:
        schema = self._load_schema()
        validator = jsonschema.Draft202012Validator(schema)
        validator.validate(model_meta)

    def _convert_precision(self, onnx_path: Path, precision: str) -> None:
        if precision == "fp32":
            return

        if precision == "fp16":
            try:
                from onnxruntime.transformers import float16 as ort_float16
            except ImportError as exc:
                raise RuntimeError(
                    "FP16 ONNX export requires 'onnxruntime.transformers.float16', "
                    "which is not installed in the current environment."
                ) from exc

            model_proto = onnx.load(str(onnx_path))
            fp16_proto = ort_float16.convert_float_to_float16(
                model_proto,
                keep_io_types=True,
            )
            onnx.save(fp16_proto, str(onnx_path))
            return

        if precision == "int8":
            try:
                from onnxruntime.quantization import QuantType, quantize_dynamic
            except ImportError as exc:
                raise RuntimeError(
                    "INT8 ONNX export requires 'onnxruntime.quantization.quantize_dynamic', "
                    "which is not installed in the current environment."
                ) from exc

            tmp_fp32_path = onnx_path.with_suffix(".fp32.tmp.onnx")
            onnx_path.replace(tmp_fp32_path)
            try:
                quantize_dynamic(
                    model_input=str(tmp_fp32_path),
                    model_output=str(onnx_path),
                    weight_type=QuantType.QUInt8,
                )
            finally:
                if tmp_fp32_path.exists():
                    tmp_fp32_path.unlink()
            return

        raise ValueError(
            f"Unsupported precision '{precision}'. Expected one of {sorted(_SUPPORTED_PRECISIONS)}."
        )

    def export(
        self,
        model: nn.Module,
        output_onnx_path: str | Path,
        output_meta_path: str | Path,
        class_names: list[str],
        input_size: tuple[int, int] = (640, 640),
        precision: str = "fp32",
        opset: int = 17,
        classes_meta: list[dict[str, Any]] | None = None,
        nms_iou_threshold: float = 0.45,
        agnostic_nms_iou_threshold: float = 0.80,
        temporal_filter: dict[str, Any] | None = None,
        parity_atol: float = 1e-4,
        nms_enabled: bool | None = None,
        output_format: str | None = None,
    ) -> dict[str, Any]:
        """Export a PyTorch model to ONNX, verify numerical parity, and write validated metadata."""
        normalized_precision = precision.lower()
        if normalized_precision not in _SUPPORTED_PRECISIONS:
            raise ValueError(
                f"Unsupported precision '{precision}'. "
                f"Expected one of {sorted(_SUPPORTED_PRECISIONS)}."
            )

        if len(input_size) != 2 or input_size[0] <= 0 or input_size[1] <= 0:
            raise ValueError(
                f"input_size must be a tuple of two positive integers, got {input_size}"
            )

        height, width = int(input_size[0]), int(input_size[1])
        onnx_path = Path(output_onnx_path)
        meta_path = Path(output_meta_path)
        onnx_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.parent.mkdir(parents=True, exist_ok=True)

        export_model = copy.deepcopy(model).cpu().eval()
        if hasattr(export_model, "fuse") and callable(export_model.fuse):
            fused = export_model.fuse()
            if isinstance(fused, nn.Module):
                export_model = fused
        if hasattr(export_model, "set_export_mode") and callable(
            export_model.set_export_mode
        ):
            export_model.set_export_mode(True)

        dummy_input = torch.randn(1, 3, height, width, dtype=torch.float32)

        with torch.no_grad():
            pt_output = export_model(dummy_input)
        pt_tensor = pt_output[0] if isinstance(pt_output, (tuple, list)) else pt_output
        pt_np = pt_tensor.detach().cpu().numpy().astype(np.float32, copy=False)

        export_kwargs: dict[str, Any] = {
            "input_names": ["images"],
            "output_names": ["predictions"],
            "opset_version": int(opset),
            "do_constant_folding": True,
        }
        export_sig = inspect.signature(torch.onnx.export)
        if "dynamo" in export_sig.parameters:
            export_kwargs["dynamo"] = False

        with torch.no_grad():
            torch.onnx.export(
                export_model,
                dummy_input,
                str(onnx_path),
                **export_kwargs,
            )

        self._convert_precision(onnx_path, normalized_precision)
        onnx.checker.check_model(str(onnx_path))

        session = ort.InferenceSession(
            str(onnx_path),
            providers=["CPUExecutionProvider"],
        )
        input_info = session.get_inputs()[0]
        ort_input = dummy_input.detach().cpu().numpy()
        if "float16" in input_info.type:
            ort_input = ort_input.astype(np.float16)

        ort_outputs = session.run(None, {input_info.name: ort_input})
        ort_np = np.asarray(ort_outputs[0], dtype=np.float32)

        if ort_np.shape != pt_np.shape:
            raise AssertionError(
                f"ONNX output shape {ort_np.shape} does not match PyTorch output shape {pt_np.shape}"
            )

        max_abs_diff = float(np.max(np.abs(pt_np - ort_np)))
        if normalized_precision == "fp32" and max_abs_diff > parity_atol:
            raise AssertionError(
                f"ONNX FP32 parity check failed: max_abs_diff={max_abs_diff:.6g} > "
                f"parity_atol={parity_atol:.6g}"
            )

        if classes_meta is not None:
            resolved_classes = list(classes_meta)
        else:
            resolved_classes = [
                {
                    "id": idx,
                    "name": str(name),
                    "conf_threshold": 0.25,
                    "min_box_area_ratio": 0.0001,
                    "max_box_area_ratio": 0.95,
                }
                for idx, name in enumerate(class_names)
            ]

        resolved_temporal_filter = (
            dict(temporal_filter)
            if temporal_filter is not None
            else {
                "enabled": True,
                "window_size_m": 5,
                "min_hits_k": 3,
                "ema_alpha": 0.4,
                "max_age": 10,
            }
        )

        resolved_nms_enabled = (
            bool(getattr(export_model, "nms_enabled", True))
            if nms_enabled is None
            else bool(nms_enabled)
        )
        resolved_output_format = (
            str(getattr(export_model, "output_format", "xywh_scores_transposed"))
            if output_format is None
            else str(output_format)
        )

        model_meta: dict[str, Any] = {
            "model_name": onnx_path.stem or "b2_detector",
            "input_shape": [1, 3, height, width],
            "strides": _extract_model_strides(export_model),
            "reg_max": _extract_model_reg_max(export_model),
            "nms_enabled": resolved_nms_enabled,
            "output_format": resolved_output_format,
            "classes": resolved_classes,
            "nms_iou_threshold": float(nms_iou_threshold),
            "agnostic_nms_iou_threshold": float(agnostic_nms_iou_threshold),
            "temporal_filter": resolved_temporal_filter,
        }

        self._validate_meta(model_meta)

        with meta_path.open("w", encoding="utf-8") as fh:
            json.dump(model_meta, fh, indent=2, ensure_ascii=False)
            fh.write("\n")

        return {
            "onnx_path": str(onnx_path),
            "meta_path": str(meta_path),
            "opset": int(opset),
            "precision": normalized_precision,
            "max_abs_diff": max_abs_diff,
            "output_shape": list(ort_np.shape),
        }

"""Gradio web application showcase for NTbr1 Vision Studio & Part 4 prototypes."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Sequence

import cv2
import gradio as gr
import numpy as np
import onnxruntime as ort
import torch

from python_trainer.app.sample_assets import (
    build_ntbr1_sample_scene,
    build_tabletop_sample_scene,
    build_yoloworld_sample_scene,
)
from python_trainer.b2_model.rtdetr import B2RTDETRDetector
from python_trainer.b2_model.yoloworld import (
    DEFAULT_SHOWCASE_PROMPTS,
    B2YoloWorld,
    export_baked_yoloworld,
    load_yoloworld_checkpoint,
)
from python_trainer.grasp import (
    CameraIntrinsics,
    GraspPoseEstimator,
    GraspPoseResult,
    NTbr1Detector,
    default_cam_to_base_matrix,
    draw_grasp_overlay,
    generate_synthetic_depth_and_intrinsics,
)
from python_trainer.training.augmentations import letterbox_image_and_boxes
from python_trainer.training.evaluator import nms_postprocess
from python_trainer.training.exporter import load_checkpoint_safely

__all__ = [
    "decode_depth_file",
    "parse_cam_to_base_json",
    "ShowcaseRuntime",
    "build_demo",
    "main",
]

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve_repo_path(path: str | Path) -> Path:
    p = Path(path)
    if p.exists():
        return p
    candidate = _REPO_ROOT / p
    if candidate.exists():
        return candidate
    return p


def _ensure_rgb_uint8(image: Any) -> np.ndarray:
    """Validate and normalize an input image array to contiguous uint8 HxWx3 RGB."""
    if image is None:
        raise gr.Error("Input RGB image is required.")
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise gr.Error(f"Expected non-empty HxWx3 RGB image, got shape {arr.shape}.")
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating) and float(np.max(arr)) <= 1.0:
            arr = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
        else:
            arr = np.clip(arr, 0.0, 255.0).astype(np.uint8)
    return np.ascontiguousarray(arr)


def _extract_filepath(file_obj: Any) -> Path | None:
    if file_obj is None:
        return None
    if isinstance(file_obj, (str, Path)):
        raw = str(file_obj).strip()
        return Path(raw) if raw else None
    if isinstance(file_obj, dict):
        for key in ("path", "name"):
            val = file_obj.get(key)
            if isinstance(val, str) and val.strip():
                return Path(val)
        return None
    for attr in ("path", "name"):
        val = getattr(file_obj, attr, None)
        if isinstance(val, str) and val.strip():
            return Path(val)
    return None


def _parse_pgm_p5(raw: bytes) -> np.ndarray:
    """Parse a binary Netpbm P5 depth map (>u2 for 16-bit, u1 for 8-bit)."""
    n = len(raw)
    idx = 0
    tokens: list[bytes] = []
    while len(tokens) < 4:
        while idx < n:
            b = raw[idx]
            if b in (9, 10, 11, 12, 13, 32):
                idx += 1
            elif b == 35:  # '#' comment
                nl = raw.find(b"\n", idx)
                idx = n if nl == -1 else nl + 1
            else:
                break
        if idx >= n:
            raise ValueError("Truncated PGM P5 header.")
        start = idx
        while idx < n and raw[idx] not in (9, 10, 11, 12, 13, 32, 35):
            idx += 1
        tokens.append(raw[start:idx])

    magic, w_tok, h_tok, max_tok = tokens
    if magic != b"P5":
        raise ValueError(f"Expected Netpbm P5 magic, got {magic!r}.")
    width = int(w_tok)
    height = int(h_tok)
    maxval = int(max_tok)
    if width <= 0 or height <= 0 or maxval <= 0 or maxval > 65535:
        raise ValueError(
            f"Invalid PGM P5 dimensions/maxval: {width}x{height}, maxval={maxval}."
        )
    if idx >= n or raw[idx] not in (9, 10, 11, 12, 13, 32):
        raise ValueError("Missing single whitespace delimiter after PGM maxval.")
    idx += 1

    expected_pixels = width * height
    if maxval > 255:
        expected_bytes = expected_pixels * 2
        payload = raw[idx : idx + expected_bytes]
        if len(payload) != expected_bytes:
            raise ValueError(
                f"Truncated 16-bit PGM P5 payload: expected {expected_bytes} bytes, got {len(payload)}."
            )
        return (
            np.frombuffer(payload, dtype=">u2")
            .reshape((height, width))
            .astype(np.uint16, copy=True)
        )

    payload = raw[idx : idx + expected_pixels]
    if len(payload) != expected_pixels:
        raise ValueError(
            f"Truncated 8-bit PGM P5 payload: expected {expected_pixels} bytes, got {len(payload)}."
        )
    return np.frombuffer(payload, dtype=np.uint8).reshape((height, width)).astype(np.uint16)


def decode_depth_file(depth_file: Any) -> np.ndarray:
    """Decode a 16-bit depth map from ``.png``, ``.pgm`` (Netpbm P5 ``>u2``), or ``.npy``."""
    path = _extract_filepath(depth_file)
    if path is None or not path.is_file():
        raise ValueError(f"Depth file not found: {depth_file!r}")

    suffix = path.suffix.lower()
    if suffix == ".png":
        depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if depth is None:
            raise ValueError(f"Failed to read PNG depth file: {path}")
        if depth.ndim != 2 or depth.dtype != np.uint16:
            raise ValueError(
                f"PNG depth map must be 2D uint16, got shape={depth.shape}, dtype={depth.dtype}."
            )
        return np.ascontiguousarray(depth)

    if suffix == ".pgm":
        return _parse_pgm_p5(path.read_bytes())

    if suffix == ".npy":
        arr = np.load(str(path), allow_pickle=False)
        if arr.ndim != 2:
            raise ValueError(f"NPY depth map must be 2D, got shape {arr.shape}.")
        if arr.dtype == np.uint16:
            return np.ascontiguousarray(arr)
        if not np.issubdtype(arr.dtype, np.number):
            raise ValueError(f"NPY depth map must be numeric, got dtype {arr.dtype}.")
        arr_f = arr.astype(np.float64, copy=False)
        if not np.all(np.isfinite(arr_f)) or np.any(arr_f < 0.0) or np.any(arr_f > 65535.0):
            raise ValueError("NPY depth values must be finite and within [0, 65535].")
        return np.ascontiguousarray(np.rint(arr_f).astype(np.uint16))

    raise ValueError(
        f"Unsupported depth file extension {suffix!r}; expected '.png', '.pgm', or '.npy'."
    )


def parse_cam_to_base_json(raw_json: str | None) -> np.ndarray:
    """Parse a 4x4 SE(3) T_cam_to_base JSON matrix, defaulting when empty."""
    if raw_json is None or not raw_json.strip():
        return default_cam_to_base_matrix()
    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid T_cam_to_base JSON: {exc}") from exc
    if not isinstance(parsed, list):
        raise ValueError("T_cam_to_base must be a 4x4 numeric JSON array.")
    for row in parsed:
        if not isinstance(row, list) or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) for v in row
        ):
            raise ValueError("T_cam_to_base must be a 4x4 numeric JSON array.")
    try:
        mat = np.asarray(parsed, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"T_cam_to_base must be a 4x4 numeric JSON array: {exc}"
        ) from exc
    if mat.shape != (4, 4) or not np.all(np.isfinite(mat)):
        raise ValueError(
            f"T_cam_to_base must be a finite 4x4 matrix, got shape {mat.shape}."
        )
    return mat


def _draw_detection_boxes(
    image_bgr: np.ndarray,
    detections: Sequence[dict[str, Any]],
) -> np.ndarray:
    """Draw 2D bounding boxes and confidence labels onto a copy of ``image_bgr``."""
    vis = np.asarray(image_bgr).copy()
    h, w = vis.shape[:2]
    palette = [
        (0, 215, 255),
        (50, 220, 90),
        (255, 165, 45),
        (235, 95, 215),
        (85, 125, 255),
    ]
    for det in detections:
        bbox = det.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        x1 = int(np.clip(round(float(bbox[0])), 0, max(w - 1, 0)))
        y1 = int(np.clip(round(float(bbox[1])), 0, max(h - 1, 0)))
        x2 = int(np.clip(round(float(bbox[2])), 0, max(w - 1, 0)))
        y2 = int(np.clip(round(float(bbox[3])), 0, max(h - 1, 0)))
        cls_id = int(det.get("class_id", 0))
        color = palette[cls_id % len(palette)]
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        label = str(det.get("label", f"class_{cls_id}"))
        conf = float(det.get("confidence", 0.0))
        text = f"{label} {conf:.2f}"
        ty = max(18, y1 - 6)
        cv2.putText(
            vis,
            text,
            (x1, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
    return vis


def _letterbox_to_nchw(
    image_bgr: np.ndarray,
    target_h: int,
    target_w: int,
) -> tuple[np.ndarray, float, int, int]:
    padded_bgr, _, (scale, pad_x, pad_y) = letterbox_image_and_boxes(
        image_bgr,
        np.empty((0, 5), dtype=np.float32),
        target_size=(target_h, target_w),
        pad_value=114,
    )
    padded_rgb = cv2.cvtColor(padded_bgr, cv2.COLOR_BGR2RGB)
    chw = np.ascontiguousarray(padded_rgb.transpose(2, 0, 1), dtype=np.float32) / 255.0
    return chw[None, ...], float(scale), int(pad_x), int(pad_y)


def _decode_rtdetr_nms_free(
    raw_preds: np.ndarray,
    class_names: Sequence[str],
    conf_threshold: float,
    scale: float,
    pad_x: int,
    pad_y: int,
    orig_w: int,
    orig_h: int,
) -> list[dict[str, Any]]:
    """Decode `(4 + C, Q)` RT-DETR output directly without NMS."""
    preds = np.asarray(raw_preds, dtype=np.float64)
    if preds.ndim == 3 and preds.shape[0] == 1:
        preds = preds[0]
    if preds.ndim != 2 or preds.shape[0] <= 4:
        raise ValueError(f"Expected RT-DETR output shape (4 + C, Q), got {preds.shape}.")

    cx = preds[0]
    cy = preds[1]
    bw = preds[2]
    bh = preds[3]
    scores = preds[4:]
    if scores.shape[1] == 0:
        return []

    best_classes = np.argmax(scores, axis=0)
    best_scores = scores[best_classes, np.arange(scores.shape[1])]

    inv_scale = 1.0 / max(float(scale), 1e-12)
    max_x = float(max(orig_w - 1, 0))
    max_y = float(max(orig_h - 1, 0))

    detections: list[dict[str, Any]] = []
    for q in range(scores.shape[1]):
        conf = float(best_scores[q])
        if not np.isfinite(conf) or conf < float(conf_threshold):
            continue
        q_cx, q_cy, q_w, q_h = float(cx[q]), float(cy[q]), float(bw[q]), float(bh[q])
        if (
            not (np.isfinite(q_cx) and np.isfinite(q_cy) and np.isfinite(q_w) and np.isfinite(q_h))
            or q_w <= 0.0
            or q_h <= 0.0
        ):
            continue

        x1 = float(np.clip(((q_cx - 0.5 * q_w) - pad_x) * inv_scale, 0.0, max_x))
        y1 = float(np.clip(((q_cy - 0.5 * q_h) - pad_y) * inv_scale, 0.0, max_y))
        x2 = float(np.clip(((q_cx + 0.5 * q_w) - pad_x) * inv_scale, 0.0, max_x))
        y2 = float(np.clip(((q_cy + 0.5 * q_h) - pad_y) * inv_scale, 0.0, max_y))
        if (x2 - x1) < 2.0 or (y2 - y1) < 2.0:
            continue

        cls_id = int(best_classes[q])
        label = (
            str(class_names[cls_id])
            if 0 <= cls_id < len(class_names)
            else f"class_{cls_id}"
        )
        detections.append(
            {
                "class_id": cls_id,
                "label": label,
                "confidence": conf,
                "bbox": [x1, y1, x2, y2],
                "center": [0.5 * (x1 + x2), 0.5 * (y1 + y2)],
            }
        )

    detections.sort(key=lambda d: d["confidence"], reverse=True)
    return detections


class ShowcaseRuntime:
    """Thread-safe lazy model loader and prompt-cached inference engine for the Gradio app."""

    def __init__(
        self,
        ntbr1_ckpt: str | Path = "runs/kaggle_ntbr1/checkpoints/NTbr1_best.pt",
        ntbr1_preset: str | Path = "configs/presets/ntbr1_coco80.yaml",
        ntbr1_cfg: str | Path = "configs/models/b2net_s.yaml",
        rtdetr_onnx: str | Path = "models/rtdetr/rtdetr_s.onnx",
        rtdetr_meta: str | Path = "models/rtdetr/rtdetr_s_meta.json",
        rtdetr_ckpt: str | Path = "models/rtdetr/rtdetr_s.pt",
        yoloworld_ckpt: str | Path = "models/yoloworld/yoloworld_s.pt",
        yoloworld_cfg: str | Path = "configs/models/b2_yoloworld_s.yaml",
        cache_dir: str | Path | None = None,
    ) -> None:
        self.ntbr1_ckpt = _resolve_repo_path(ntbr1_ckpt)
        self.ntbr1_preset = _resolve_repo_path(ntbr1_preset)
        self.ntbr1_cfg = _resolve_repo_path(ntbr1_cfg)

        self.rtdetr_onnx = _resolve_repo_path(rtdetr_onnx)
        self.rtdetr_meta_path = _resolve_repo_path(rtdetr_meta)
        self.rtdetr_ckpt = _resolve_repo_path(rtdetr_ckpt)

        self.yoloworld_ckpt = _resolve_repo_path(yoloworld_ckpt)
        self.yoloworld_cfg = _resolve_repo_path(yoloworld_cfg)
        self.cache_dir = (
            Path(cache_dir)
            if cache_dir is not None
            else Path(tempfile.gettempdir()) / "b2_yoloworld_cache"
        )
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self._ntbr1_lock = threading.RLock()
        self._ntbr1: NTbr1Detector | None = None
        self._ntbr1_rt_ort: dict[int, tuple[ort.InferenceSession, list[str]]] = {}
        self._grasp_estimator = GraspPoseEstimator()

        self._rtdetr_lock = threading.RLock()
        self._rtdetr_meta: dict[str, Any] | None = None
        self._rtdetr_ort: ort.InferenceSession | None = None
        self._rtdetr_pt: B2RTDETRDetector | None = None

        self._yw_lock = threading.RLock()
        self._yw_model: B2YoloWorld | None = None
        self._yw_ort_cache: dict[str, ort.InferenceSession] = {}

    def _get_ntbr1(self) -> NTbr1Detector:
        with self._ntbr1_lock:
            if self._ntbr1 is None:
                self._ntbr1 = NTbr1Detector(
                    checkpoint_path=self.ntbr1_ckpt,
                    preset_path=self.ntbr1_preset,
                    model_cfg_path=self.ntbr1_cfg,
                    use_ema=True,
                    device="cpu",
                )
            return self._ntbr1

    def _get_rtdetr_meta(self) -> dict[str, Any]:
        with self._rtdetr_lock:
            if self._rtdetr_meta is None:
                with self.rtdetr_meta_path.open("r", encoding="utf-8") as fh:
                    self._rtdetr_meta = json.load(fh)
            return self._rtdetr_meta

    def _get_rtdetr_ort(self) -> ort.InferenceSession:
        with self._rtdetr_lock:
            if self._rtdetr_ort is None:
                self._rtdetr_ort = ort.InferenceSession(
                    str(self.rtdetr_onnx), providers=["CPUExecutionProvider"]
                )
            return self._rtdetr_ort

    def _get_rtdetr_pt(self) -> B2RTDETRDetector:
        with self._rtdetr_lock:
            if self._rtdetr_pt is None:
                ckpt = load_checkpoint_safely(self.rtdetr_ckpt, map_location="cpu")
                cfg_path = _resolve_repo_path(
                    ckpt.get("config_path", "configs/models/b2_rtdetr_s.yaml")
                )
                class_names = ckpt.get("class_names") or [
                    c["name"] for c in self._get_rtdetr_meta()["classes"]
                ]
                model = B2RTDETRDetector(cfg_path, num_classes=len(class_names))
                state = ckpt["model"] if "model" in ckpt else ckpt
                model.load_state_dict(state, strict=True)
                model.eval().fuse().set_export_mode(True)
                self._rtdetr_pt = model
            return self._rtdetr_pt

    def _get_yoloworld_model(self) -> B2YoloWorld:
        with self._yw_lock:
            if self._yw_model is None:
                model, _ = load_yoloworld_checkpoint(
                    checkpoint_path=self.yoloworld_ckpt,
                    config_path=self.yoloworld_cfg,
                    device="cpu",
                )
                self._yw_model = model
            return self._yw_model

    def _get_or_bake_yoloworld_onnx(
        self, prompts: list[str]
    ) -> tuple[Path, ort.InferenceSession, float]:
        model_id = self.yoloworld_ckpt.stem
        key_payload = json.dumps(
            {"model": model_id, "prompts": prompts},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        cache_key = hashlib.sha256(key_payload.encode("utf-8")).hexdigest()[:16]
        onnx_path = self.cache_dir / f"yoloworld_{cache_key}.onnx"
        meta_path = self.cache_dir / f"yoloworld_{cache_key}_meta.json"

        with self._yw_lock:
            if onnx_path.is_file() and meta_path.is_file():
                sess = self._yw_ort_cache.get(cache_key)
                if sess is None:
                    sess = ort.InferenceSession(
                        str(onnx_path), providers=["CPUExecutionProvider"]
                    )
                    self._yw_ort_cache[cache_key] = sess
                return onnx_path, sess, 0.0

            model = self._get_yoloworld_model()
            t0 = time.perf_counter()
            unique_tag = f"{os.getpid()}_{threading.get_ident()}_{cache_key}"
            tmp_onnx = self.cache_dir / f".tmp_{unique_tag}.onnx"
            tmp_meta = self.cache_dir / f".tmp_{unique_tag}_meta.json"
            try:
                export_baked_yoloworld(
                    model=model,
                    class_names=prompts,
                    output_onnx_path=tmp_onnx,
                    output_meta_path=tmp_meta,
                    input_size=model.default_input_size,
                    precision="fp32",
                    opset=17,
                    parity_atol=5e-4,
                    conf_threshold=0.25,
                )
                os.replace(str(tmp_onnx), str(onnx_path))
                os.replace(str(tmp_meta), str(meta_path))
            finally:
                if tmp_onnx.exists():
                    tmp_onnx.unlink(missing_ok=True)
                if tmp_meta.exists():
                    tmp_meta.unlink(missing_ok=True)

            baking_ms = (time.perf_counter() - t0) * 1000.0
            sess = ort.InferenceSession(
                str(onnx_path), providers=["CPUExecutionProvider"]
            )
            self._yw_ort_cache[cache_key] = sess
            return onnx_path, sess, float(baking_ms)

    def run_ntbr1_grasp(
        self,
        image_rgb: np.ndarray | None,
        depth_file: Any = None,
        use_synthetic_depth: bool = False,
        fx: float = 520.0,
        fy: float = 520.0,
        cx_0: float = 320.0,
        cy_0: float = 240.0,
        t_cam_to_base_json: str = "",
        conf_threshold: float = 0.25,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Tab 1 handler: NTbr1 Epoch 9 2D detection + 3D RGB-D grasping pose."""
        rgb_u8 = _ensure_rgb_uint8(image_rgb)
        image_bgr = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
        orig_h, orig_w = int(image_bgr.shape[0]), int(image_bgr.shape[1])

        try:
            intr = CameraIntrinsics(
                fx=float(fx if fx is not None else 0.9 * max(orig_w, orig_h)),
                fy=float(fy if fy is not None else 0.9 * max(orig_w, orig_h)),
                cx_0=float(cx_0 if cx_0 is not None else 0.5 * orig_w),
                cy_0=float(cy_0 if cy_0 is not None else 0.5 * orig_h),
                width=orig_w,
                height=orig_h,
            )
            T_mat = parse_cam_to_base_json(t_cam_to_base_json)
        except (TypeError, ValueError) as exc:
            raise gr.Error(str(exc)) from exc

        detector = self._get_ntbr1()
        detections = detector.predict(
            image_bgr, conf_threshold=float(conf_threshold)
        )

        depth_path = _extract_filepath(depth_file)
        if not bool(use_synthetic_depth) and depth_path is not None:
            try:
                depth_mm = decode_depth_file(depth_path)
            except ValueError as exc:
                raise gr.Error(str(exc)) from exc
            if depth_mm.shape != (orig_h, orig_w):
                raise gr.Error(
                    f"Depth shape {depth_mm.shape} does not match RGB size {(orig_h, orig_w)}."
                )
            depth_mode = "real"
        else:
            depth_mm, intr = generate_synthetic_depth_and_intrinsics(
                image_bgr, detections=detections, intrinsics=intr
            )
            depth_mode = "synthetic"

        poses_per_det: list[GraspPoseResult | None] = []
        valid_poses: list[dict[str, Any]] = []
        for det in detections:
            pose = self._grasp_estimator.estimate_for_detection(
                det,
                depth_mm,
                intr,
                T_cam_to_base=T_mat,
                depth_mode=depth_mode,
            )
            poses_per_det.append(pose)
            if pose is not None:
                valid_poses.append(pose.to_dict())

        vis_bgr = _draw_detection_boxes(image_bgr, detections)
        vis_rgb = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB)

        payload: dict[str, Any] = {
            "depth_mode": depth_mode,
            "intrinsics": intr.to_dict(),
            "T_cam_to_base": T_mat.tolist(),
            "num_detections": len(detections),
            "num_grasp_poses": len(valid_poses),
            "detections": detections,
            "grasp_poses": valid_poses,
        }
        return vis_rgb, payload

    def _get_ntbr1_realtime_ort(
        self, input_size: int = 416
    ) -> tuple[ort.InferenceSession, list[str]]:
        """Lazily export and cache a fused ONNX Runtime session for fast CPU realtime inference."""
        sz = int(input_size)
        with self._ntbr1_lock:
            cached = self._ntbr1_rt_ort.get(sz)
            if cached is not None:
                return cached

            detector = self._get_ntbr1()
            class_names = list(detector.class_names)
            ckpt_mtime = int(self.ntbr1_ckpt.stat().st_mtime) if self.ntbr1_ckpt.is_file() else 0
            onnx_path = self.cache_dir / f"ntbr1_rt_{sz}_{ckpt_mtime}.onnx"

            if not onnx_path.is_file():
                import copy
                import inspect

                export_model = copy.deepcopy(detector.model).cpu().eval()
                if hasattr(export_model, "fuse"):
                    export_model.fuse()
                if hasattr(export_model, "set_export_mode"):
                    export_model.set_export_mode(True)

                dummy = torch.zeros(1, 3, sz, sz, dtype=torch.float32)
                tmp_onnx = self.cache_dir / f".tmp_ntbr1_rt_{sz}_{os.getpid()}.onnx"
                export_kwargs: dict[str, Any] = {
                    "input_names": ["images"],
                    "output_names": ["predictions"],
                    "opset_version": 17,
                    "do_constant_folding": True,
                }
                if "dynamo" in inspect.signature(torch.onnx.export).parameters:
                    export_kwargs["dynamo"] = False
                try:
                    with torch.no_grad():
                        torch.onnx.export(export_model, dummy, str(tmp_onnx), **export_kwargs)
                    os.replace(str(tmp_onnx), str(onnx_path))
                finally:
                    if tmp_onnx.exists():
                        tmp_onnx.unlink(missing_ok=True)

            sess_opts = ort.SessionOptions()
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess_opts.intra_op_num_threads = max(1, min(8, os.cpu_count() or 4))
            sess_opts.inter_op_num_threads = 1
            sess = ort.InferenceSession(
                str(onnx_path),
                sess_options=sess_opts,
                providers=["CPUExecutionProvider"],
            )
            self._ntbr1_rt_ort[sz] = (sess, class_names)
            return sess, class_names

    def run_ntbr1_realtime(
        self,
        image_rgb: np.ndarray | None,
        conf_threshold: float = 0.30,
        input_size: int = 416,
    ) -> tuple[np.ndarray | None, dict[str, Any]]:
        """Realtime webcam handler: fused ONNX Runtime CPU inference without 3D arrows."""
        if image_rgb is None:
            return None, {"fps": 0.0, "inference_time_ms": 0.0, "num_detections": 0, "objects": []}
        rgb_u8 = _ensure_rgb_uint8(image_rgb)
        orig_h, orig_w = int(rgb_u8.shape[0]), int(rgb_u8.shape[1])
        image_bgr = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)

        sz = int(input_size)
        sess, class_names = self._get_ntbr1_realtime_ort(sz)
        nchw, scale, pad_x, pad_y = _letterbox_to_nchw(image_bgr, target_h=sz, target_w=sz)

        t0 = time.perf_counter()
        inp_name = sess.get_inputs()[0].name
        raw_out = sess.run(None, {inp_name: nchw})[0][0]
        inference_ms = (time.perf_counter() - t0) * 1000.0

        raw_dets = nms_postprocess(
            raw_out,
            conf_thresholds=float(conf_threshold),
            iou_threshold=0.45,
            agnostic_iou_threshold=0.80,
            image_size=(sz, sz),
        )
        inv_scale = 1.0 / max(float(scale), 1e-12)
        max_x = float(max(orig_w - 1, 0))
        max_y = float(max(orig_h - 1, 0))
        detections: list[dict[str, Any]] = []
        for det in raw_dets:
            bx1, by1, bx2, by2 = det["bbox"]
            x1 = float(np.clip((bx1 - pad_x) * inv_scale, 0.0, max_x))
            y1 = float(np.clip((by1 - pad_y) * inv_scale, 0.0, max_y))
            x2 = float(np.clip((bx2 - pad_x) * inv_scale, 0.0, max_x))
            y2 = float(np.clip((by2 - pad_y) * inv_scale, 0.0, max_y))
            if x2 <= x1 or y2 <= y1:
                continue
            cid = int(det["class_id"])
            label = class_names[cid] if 0 <= cid < len(class_names) else f"class_{cid}"
            detections.append(
                {
                    "class_id": cid,
                    "label": label,
                    "confidence": round(float(det["confidence"]), 3),
                    "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                }
            )
        detections.sort(key=lambda d: d["confidence"], reverse=True)

        vis_bgr = _draw_detection_boxes(image_bgr, detections)
        fps = 1000.0 / max(inference_ms, 1.0)
        cv2.putText(
            vis_bgr,
            f"{fps:.1f} FPS ({inference_ms:.0f} ms)",
            (10, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 120),
            2,
            cv2.LINE_AA,
        )
        vis_rgb = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB)
        return vis_rgb, {
            "fps": round(fps, 1),
            "inference_time_ms": round(float(inference_ms), 1),
            "input_size": sz,
            "num_detections": len(detections),
            "objects": [f"{d['label']} ({d['confidence']:.2f})" for d in detections],
        }

    def run_rtdetr(
        self,
        image_rgb: np.ndarray | None,
        conf_threshold: float = 0.30,
        backend: str = "onnxruntime",
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Tab 2 handler: RT-DETR NMS-free inference via ONNX Runtime or PyTorch."""
        rgb_u8 = _ensure_rgb_uint8(image_rgb)
        image_bgr = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
        orig_h, orig_w = int(image_bgr.shape[0]), int(image_bgr.shape[1])

        meta = self._get_rtdetr_meta()
        in_shape = meta["input_shape"]
        target_h, target_w = int(in_shape[2]), int(in_shape[3])
        class_names = [str(c["name"]) for c in meta["classes"]]

        nchw, scale, pad_x, pad_y = _letterbox_to_nchw(
            image_bgr, target_h=target_h, target_w=target_w
        )

        selected_backend = str(backend).strip().lower()
        t0 = time.perf_counter()
        if selected_backend == "onnxruntime":
            sess = self._get_rtdetr_ort()
            inp_name = sess.get_inputs()[0].name
            raw_out = sess.run(None, {inp_name: nchw})[0]
        elif selected_backend == "pytorch":
            model = self._get_rtdetr_pt()
            with torch.no_grad():
                raw_out = model(torch.from_numpy(nchw)).detach().cpu().numpy()
        else:
            raise gr.Error(
                f"Unsupported RT-DETR backend {backend!r}; choose 'onnxruntime' or 'pytorch'."
            )
        inference_ms = (time.perf_counter() - t0) * 1000.0

        detections = _decode_rtdetr_nms_free(
            raw_preds=raw_out,
            class_names=class_names,
            conf_threshold=float(conf_threshold),
            scale=scale,
            pad_x=pad_x,
            pad_y=pad_y,
            orig_w=orig_w,
            orig_h=orig_h,
        )

        vis_bgr = _draw_detection_boxes(image_bgr, detections)
        vis_rgb = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB)
        payload: dict[str, Any] = {
            "nms_enabled": bool(meta.get("nms_enabled", False)),
            "backend": selected_backend,
            "model_meta": meta,
            "inference_time_ms": round(float(inference_ms), 3),
            "num_detections": len(detections),
            "detections": detections,
        }
        return vis_rgb, payload

    def run_yoloworld(
        self,
        image_rgb: np.ndarray | None,
        text_prompts: str = "red cube, blue bottle, green cup, yellow box",
        conf_threshold: float = 0.30,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Tab 3 handler: YOLO-World open-vocabulary offline baking + cached ORT inference."""
        rgb_u8 = _ensure_rgb_uint8(image_rgb)
        image_bgr = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
        orig_h, orig_w = int(image_bgr.shape[0]), int(image_bgr.shape[1])

        raw_prompts = str(text_prompts or "")
        prompts = [p.strip() for p in raw_prompts.split(",") if p.strip()]
        if not prompts:
            prompts = list(DEFAULT_SHOWCASE_PROMPTS)

        onnx_path, sess, baking_ms = self._get_or_bake_yoloworld_onnx(prompts)
        inp_info = sess.get_inputs()[0]
        target_h = int(inp_info.shape[2]) if isinstance(inp_info.shape[2], int) else 640
        target_w = int(inp_info.shape[3]) if isinstance(inp_info.shape[3], int) else 640

        nchw, scale, pad_x, pad_y = _letterbox_to_nchw(
            image_bgr, target_h=target_h, target_w=target_w
        )

        t0 = time.perf_counter()
        raw_out = sess.run(None, {inp_info.name: nchw})[0][0]
        inference_ms = (time.perf_counter() - t0) * 1000.0

        raw_dets = nms_postprocess(
            raw_out,
            conf_thresholds=float(conf_threshold),
            iou_threshold=0.45,
            agnostic_iou_threshold=0.80,
            image_size=(target_w, target_h),
        )

        inv_scale = 1.0 / max(float(scale), 1e-12)
        max_x = float(max(orig_w - 1, 0))
        max_y = float(max(orig_h - 1, 0))
        detections: list[dict[str, Any]] = []
        for det in raw_dets:
            bx1, by1, bx2, by2 = det["bbox"]
            x1 = float(np.clip((bx1 - pad_x) * inv_scale, 0.0, max_x))
            y1 = float(np.clip((by1 - pad_y) * inv_scale, 0.0, max_y))
            x2 = float(np.clip((bx2 - pad_x) * inv_scale, 0.0, max_x))
            y2 = float(np.clip((by2 - pad_y) * inv_scale, 0.0, max_y))
            if x2 <= x1 or y2 <= y1:
                continue
            cid = int(det["class_id"])
            label = prompts[cid] if 0 <= cid < len(prompts) else f"class_{cid}"
            detections.append(
                {
                    "class_id": cid,
                    "label": label,
                    "confidence": float(det["confidence"]),
                    "bbox": [x1, y1, x2, y2],
                    "center": [0.5 * (x1 + x2), 0.5 * (y1 + y2)],
                }
            )
        detections.sort(key=lambda d: d["confidence"], reverse=True)

        vis_bgr = _draw_detection_boxes(image_bgr, detections)
        vis_rgb = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB)
        payload: dict[str, Any] = {
            "baked_classes": prompts,
            "baking_time_ms": round(float(baking_ms), 3),
            "inference_time_ms": round(float(inference_ms), 3),
            "onnx_model_path": str(onnx_path),
            "num_detections": len(detections),
            "detections": detections,
        }
        return vis_rgb, payload


_CUSTOM_CSS = """
.gradio-container {
    max-width: 1360px !important;
    margin: 0 auto !important;
}
"""


_STOP_WEBCAM_JS = """
() => {
    document.querySelectorAll('video').forEach(v => {
        if (v.srcObject) {
            v.srcObject.getTracks().forEach(t => t.stop());
            v.srcObject = null;
        }
    });
    return [null, null, {"status": "Đã tắt webcam (bấm 'Bật Webcam' để mở lại)"}];
}
"""

_START_WEBCAM_JS = """
async () => {
    try {
        const stream = await navigator.mediaDevices.getUserMedia({ video: true });
        const videos = Array.from(document.querySelectorAll('video'));
        const visible = videos.filter(v => v.offsetParent !== null);
        const targets = visible.length > 0 ? visible : videos;
        for (const v of targets) {
            if (v.srcObject) {
                v.srcObject.getTracks().forEach(t => t.stop());
            }
            v.srcObject = stream;
            v.muted = true;
            await v.play().catch(() => {});
        }
        return {"status": "Đã bật lại webcam — bấm Record để nhận diện"};
    } catch (e) {
        return {"status": "Không bật được webcam: " + String(e)};
    }
}
"""

_STOP_WEBCAM_INPUT_ONLY_JS = """
() => {
    document.querySelectorAll('video').forEach(v => {
        if (v.srcObject) {
            v.srcObject.getTracks().forEach(t => t.stop());
            v.srcObject = null;
        }
    });
    return null;
}
"""

_START_WEBCAM_INPUT_ONLY_JS = """
async () => {
    try {
        const stream = await navigator.mediaDevices.getUserMedia({ video: true });
        const videos = Array.from(document.querySelectorAll('video')).filter(v => v.offsetParent !== null);
        for (const v of videos) {
            v.srcObject = stream;
            v.muted = true;
            await v.play().catch(() => {});
        }
    } catch (e) {}
    return [];
}
"""


def build_demo(runtime: ShowcaseRuntime | None = None) -> gr.Blocks:
    """Build the clean Gradio Blocks application for NTbr1."""
    rt = runtime if runtime is not None else ShowcaseRuntime()

    ntbr1_bgr, ntbr1_depth, ntbr1_intr, ntbr1_T = build_ntbr1_sample_scene()
    ntbr1_rgb = cv2.cvtColor(ntbr1_bgr, cv2.COLOR_BGR2RGB)
    default_T_json = json.dumps(ntbr1_T.tolist(), indent=2)

    tabletop_bgr, _, _, _ = build_tabletop_sample_scene()
    tabletop_rgb = cv2.cvtColor(tabletop_bgr, cv2.COLOR_BGR2RGB)

    yw_bgr, _, _, _ = build_yoloworld_sample_scene()
    yw_rgb = cv2.cvtColor(yw_bgr, cv2.COLOR_BGR2RGB)

    def _load_ntbr1_real_sample() -> tuple[Any, ...]:
        sample_depth_path = rt.cache_dir / "ntbr1_sample_depth.png"
        cv2.imwrite(str(sample_depth_path), ntbr1_depth)
        return (
            ntbr1_rgb,
            str(sample_depth_path),
            False,
            float(ntbr1_intr["fx"]),
            float(ntbr1_intr["fy"]),
            float(ntbr1_intr["cx_0"]),
            float(ntbr1_intr["cy_0"]),
            default_T_json,
            0.25,
        )

    with gr.Blocks(title="NTbr1") as demo:
        gr.Markdown("# NTbr1")

        with gr.Tab("Nhận diện Realtime (Webcam)"):
            with gr.Row():
                with gr.Column(scale=1, min_width=340):
                    rt_cam = gr.Image(
                        sources=["webcam"],
                        streaming=True,
                        type="numpy",
                        label="Webcam trực tiếp",
                    )
                    with gr.Row():
                        rt_conf = gr.Slider(
                            minimum=0.05,
                            maximum=0.95,
                            value=0.30,
                            step=0.05,
                            label="Ngưỡng tin cậy",
                        )
                        rt_size = gr.Radio(
                            choices=[320, 416, 640],
                            value=416,
                            label="Độ phân giải (nhỏ = mượt hơn)",
                        )
                    with gr.Row():
                        rt_start_btn = gr.Button("Bật Webcam", variant="primary")
                        rt_stop_btn = gr.Button("Tắt Webcam", variant="stop")
                with gr.Column(scale=1, min_width=340):
                    rt_out_img = gr.Image(
                        type="numpy",
                        format="jpeg",
                        label="Kết quả NTbr1 Realtime",
                    )
                    rt_out_json = gr.JSON(
                        label="Vật thể phát hiện",
                    )

            rt_cam.stream(
                fn=rt.run_ntbr1_realtime,
                inputs=[rt_cam, rt_conf, rt_size],
                outputs=[rt_out_img, rt_out_json],
                time_limit=None,
                stream_every=0.1,
                concurrency_limit=1,
                api_name="run_ntbr1_realtime",
            )
            rt_start_btn.click(
                fn=lambda: {"status": "Đã bật lại webcam"},
                inputs=[],
                outputs=[rt_out_json],
                js=_START_WEBCAM_JS,
                api_visibility="private",
            )
            rt_stop_btn.click(
                fn=lambda: (None, None, {"status": "Đã tắt webcam"}),
                inputs=[],
                outputs=[rt_cam, rt_out_img, rt_out_json],
                js=_STOP_WEBCAM_JS,
                api_visibility="private",
            )

        with gr.Tab("Nhận diện ảnh & Gắp 3D (NTbr1)"):
            with gr.Row():
                with gr.Column(scale=1, min_width=340):
                    with gr.Group():
                        t1_img = gr.Image(
                            value=ntbr1_rgb,
                            type="numpy",
                            label="Ảnh đầu vào",
                        )
                        t1_depth = gr.File(
                            value=None,
                            file_types=[".png", ".pgm", ".npy"],
                            type="filepath",
                            label="File độ sâu 16-bit (tùy chọn)",
                        )
                        t1_syn = gr.Checkbox(
                            value=False,
                            label="Dùng depth giả lập",
                        )
                        t1_conf = gr.Slider(
                            minimum=0.05,
                            maximum=0.95,
                            value=0.25,
                            step=0.05,
                            label="Ngưỡng tin cậy",
                        )
                    with gr.Accordion("Thông số Camera (4x4)", open=False):
                        with gr.Row():
                            t1_fx = gr.Number(value=float(ntbr1_intr["fx"]), label="fx")
                            t1_fy = gr.Number(value=float(ntbr1_intr["fy"]), label="fy")
                            t1_cx0 = gr.Number(value=float(ntbr1_intr["cx_0"]), label="cx_0")
                            t1_cy0 = gr.Number(value=float(ntbr1_intr["cy_0"]), label="cy_0")
                        t1_tmat = gr.Textbox(
                            value=default_T_json,
                            lines=5,
                            label="T_cam_to_base (4x4 JSON)",
                        )
                    with gr.Row():
                        t1_sample_btn = gr.Button("Nạp ảnh mẫu")
                        t1_start_cam_btn = gr.Button("Bật Webcam")
                        t1_stop_cam_btn = gr.Button("Tắt Webcam", variant="stop")
                        t1_run_btn = gr.Button("Nhận diện", variant="primary")
                with gr.Column(scale=1, min_width=340):
                    t1_out_img = gr.Image(type="numpy", label="Kết quả NTbr1")
                    t1_out_json = gr.JSON(label="Kết quả & Tọa độ 3D")

            t1_sample_btn.click(
                fn=_load_ntbr1_real_sample,
                inputs=[],
                outputs=[
                    t1_img,
                    t1_depth,
                    t1_syn,
                    t1_fx,
                    t1_fy,
                    t1_cx0,
                    t1_cy0,
                    t1_tmat,
                    t1_conf,
                ],
                api_visibility="private",
            )
            t1_start_cam_btn.click(
                fn=None,
                inputs=[],
                outputs=[],
                js=_START_WEBCAM_INPUT_ONLY_JS,
                api_visibility="private",
            )
            t1_stop_cam_btn.click(
                fn=lambda: None,
                inputs=[],
                outputs=[t1_img],
                js=_STOP_WEBCAM_INPUT_ONLY_JS,
                api_visibility="private",
            )
            t1_run_btn.click(
                fn=rt.run_ntbr1_grasp,
                inputs=[
                    t1_img,
                    t1_depth,
                    t1_syn,
                    t1_fx,
                    t1_fy,
                    t1_cx0,
                    t1_cy0,
                    t1_tmat,
                    t1_conf,
                ],
                outputs=[t1_out_img, t1_out_json],
                api_name="run_ntbr1_grasp",
            )

        with gr.Tab("RT-DETR (Thử nghiệm)"):
            with gr.Row():
                with gr.Column(scale=1, min_width=340):
                    with gr.Group():
                        t2_img = gr.Image(
                            value=tabletop_rgb,
                            type="numpy",
                            label="Ảnh đầu vào",
                        )
                        t2_conf = gr.Slider(
                            minimum=0.05,
                            maximum=0.95,
                            value=0.30,
                            step=0.05,
                            label="Ngưỡng tin cậy",
                        )
                        t2_backend = gr.Radio(
                            choices=["onnxruntime", "pytorch"],
                            value="onnxruntime",
                            label="Backend",
                        )
                    with gr.Row():
                        t2_start_cam_btn = gr.Button("Bật Webcam")
                        t2_stop_cam_btn = gr.Button("Tắt Webcam", variant="stop")
                        t2_run_btn = gr.Button("Chạy RT-DETR", variant="primary")
                with gr.Column(scale=1, min_width=340):
                    t2_out_img = gr.Image(type="numpy", label="Kết quả RT-DETR")
                    t2_out_json = gr.JSON(label="Metadata & Kết quả")

            t2_start_cam_btn.click(
                fn=None,
                inputs=[],
                outputs=[],
                js=_START_WEBCAM_INPUT_ONLY_JS,
                api_visibility="private",
            )
            t2_stop_cam_btn.click(
                fn=lambda: None,
                inputs=[],
                outputs=[t2_img],
                js=_STOP_WEBCAM_INPUT_ONLY_JS,
                api_visibility="private",
            )
            t2_run_btn.click(
                fn=rt.run_rtdetr,
                inputs=[t2_img, t2_conf, t2_backend],
                outputs=[t2_out_img, t2_out_json],
                api_name="run_rtdetr",
            )

        with gr.Tab("YOLO-World (Tìm theo từ khóa)"):
            with gr.Row():
                with gr.Column(scale=1, min_width=340):
                    with gr.Group():
                        t3_img = gr.Image(
                            value=yw_rgb,
                            type="numpy",
                            label="Ảnh đầu vào",
                        )
                        t3_prompts = gr.Textbox(
                            value=", ".join(DEFAULT_SHOWCASE_PROMPTS),
                            label="Từ khóa vật thể (cách nhau dấu phẩy)",
                        )
                        t3_conf = gr.Slider(
                            minimum=0.05,
                            maximum=0.95,
                            value=0.30,
                            step=0.05,
                            label="Ngưỡng tin cậy",
                        )
                    with gr.Row():
                        t3_start_cam_btn = gr.Button("Bật Webcam")
                        t3_stop_cam_btn = gr.Button("Tắt Webcam", variant="stop")
                        t3_run_btn = gr.Button("Chạy YOLO-World", variant="primary")
                with gr.Column(scale=1, min_width=340):
                    t3_out_img = gr.Image(type="numpy", label="Kết quả YOLO-World")
                    t3_out_json = gr.JSON(label="Kết quả")

            t3_start_cam_btn.click(
                fn=None,
                inputs=[],
                outputs=[],
                js=_START_WEBCAM_INPUT_ONLY_JS,
                api_visibility="private",
            )
            t3_stop_cam_btn.click(
                fn=lambda: None,
                inputs=[],
                outputs=[t3_img],
                js=_STOP_WEBCAM_INPUT_ONLY_JS,
                api_visibility="private",
            )
            t3_run_btn.click(
                fn=rt.run_yoloworld,
                inputs=[t3_img, t3_prompts, t3_conf],
                outputs=[t3_out_img, t3_out_json],
                api_name="run_yoloworld",
            )

    return demo


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Launch NTbr1 Vision Studio — B2 Robot Vision Gradio Showcase."
    )
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--no-browser", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    demo = build_demo()
    demo.launch(
        server_name=args.host,
        server_port=int(args.port),
        share=bool(args.share),
        inbrowser=not bool(args.no_browser),
        theme=gr.themes.Soft(primary_hue="emerald", secondary_hue="slate"),
        css=_CUSTOM_CSS,
    )


if __name__ == "__main__":
    main()

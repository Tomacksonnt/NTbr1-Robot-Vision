"""Black-box acceptance and regression tests for Milestone 3:
- Offline CLIP-space text encoder (`OfflineClipTextEncoder`)
- `RepVLPAN` + `B2YoloWorld` + offline `bake_vocabulary` -> `B2YoloWorldBaked` parity (< 1e-5)
- `export_baked_yoloworld` with custom unseen prompts (zero LM ops in ONNX, schema compliance, ORT)
- C++20 `b2_detect_cli.exe --source image` end-to-end JSONL verification
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import jsonschema
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from python_trainer.b2_model.repvl_pan import RepVLPAN  # noqa: E402
from python_trainer.b2_model.yoloworld import (  # noqa: E402
    B2YoloWorld,
    B2YoloWorldBaked,
    export_baked_yoloworld,
)
from python_trainer.b2_model.yoloworld_text import OfflineClipTextEncoder  # noqa: E402

YOLOWORLD_CFG = REPO_ROOT / "configs" / "models" / "b2_yoloworld_s.yaml"
PREBUILT_YW_ONNX = REPO_ROOT / "models" / "yoloworld" / "yoloworld_baked.onnx"
PREBUILT_YW_META = REPO_ROOT / "models" / "yoloworld" / "yoloworld_baked_meta.json"
CLI_EXE = REPO_ROOT / "build" / "cpp_runtime" / "b2_detect_cli.exe"
MODEL_META_SCHEMA = REPO_ROOT / "schemas" / "model_meta.schema.json"
DET_OUTPUT_SCHEMA = REPO_ROOT / "schemas" / "detection_output.schema.json"

FORBIDDEN_LM_OP_TYPES = {
    "StringNormalizer",
    "Tokenizer",
    "WordpieceTokenizer",
    "BpeTokenizer",
    "Attention",
    "MultiHeadAttention",
    "LayerNormalization",
    "Gelu",
    "FastGelu",
}


def _make_tabletop_sample_rgb(height: int = 320, width: int = 320) -> np.ndarray:
    """Create a deterministic tabletop RGB scene matching simple robot objects."""
    img = np.full((height, width, 3), 38, dtype=np.uint8)
    img[20:42, 25:90] = (95, 95, 95)
    img[int(height * 0.25) : int(height * 0.55), int(width * 0.18) : int(width * 0.45)] = (235, 35, 35)
    img[int(height * 0.45) : int(height * 0.75), int(width * 0.55) : int(width * 0.82)] = (35, 225, 45)
    return img


def test_offline_clip_text_encoder_determinism_norm_and_similarity() -> None:
    encoder = OfflineClipTextEncoder(embed_dim=512)
    prompts = ["red cube", "cube", "stainless steel wrench", "green block"]

    emb_a = encoder(prompts)
    emb_b = encoder(prompts)
    assert emb_a.dtype == torch.float32
    assert emb_a.shape == (4, 512)
    assert torch.equal(emb_a, emb_b)
    assert torch.isfinite(emb_a).all()

    norms = torch.linalg.norm(emb_a, dim=-1)
    assert torch.allclose(norms, torch.ones(4, dtype=torch.float32), atol=1e-5)

    cos_red_cube = float(F.cosine_similarity(emb_a[0:1], emb_a[1:2]).item())
    cos_red_wrench = float(F.cosine_similarity(emb_a[0:1], emb_a[2:3]).item())
    assert cos_red_cube > 0.30, f"Expected cos('red cube', 'cube') > 0.30, got {cos_red_cube:.4f}"
    assert cos_red_cube > cos_red_wrench


def test_repvl_pan_and_yoloworld_baking_numerical_parity() -> None:
    assert YOLOWORLD_CFG.is_file(), f"Missing YOLO-World config: {YOLOWORLD_CFG}"

    # 1. Direct RepVLPAN forward check
    pan = RepVLPAN(in_channels=(128, 256, 512), config=YOLOWORLD_CFG, embed_dim=512).eval()
    p3 = torch.randn(1, 128, 40, 40)
    p4 = torch.randn(1, 256, 20, 20)
    p5 = torch.randn(1, 512, 10, 10)
    text_emb = F.normalize(torch.randn(1, 3, 512), p=2, dim=-1)
    with torch.no_grad():
        n3, n4, n5 = pan((p3, p4, p5), text_emb)
    assert n3.shape[-2:] == (40, 40)
    assert n4.shape[-2:] == (20, 20)
    assert n5.shape[-2:] == (10, 10)

    # 2. Full B2YoloWorld vs B2YoloWorldBaked parity
    prompts = ["mug", "wrench", "green block"]
    encoder = OfflineClipTextEncoder(embed_dim=512)
    prompt_embeds = encoder(prompts)  # (3, 512)

    model = B2YoloWorld(YOLOWORLD_CFG, embed_dim=512, max_classes=80).eval()
    if hasattr(model, "set_export_mode"):
        model.set_export_mode(True)

    torch.manual_seed(2026)
    x = torch.rand(1, 3, 320, 320)
    with torch.no_grad():
        unbaked_out = model(x, prompt_embeds, use_image_pooling=False)
        baked = model.bake_vocabulary(prompts, text_embeddings=prompt_embeds).eval()
        assert isinstance(baked, B2YoloWorldBaked)
        baked_out = baked(x)

    assert unbaked_out.shape == baked_out.shape
    assert baked_out.shape[0] == 1 and baked_out.shape[1] == 4 + len(prompts)
    assert torch.isfinite(baked_out).all()

    max_abs_diff = float((unbaked_out - baked_out).abs().max().item())
    assert max_abs_diff < 1e-5, f"Baked parity exceeded 1e-5: {max_abs_diff:.6g}"


def test_export_baked_yoloworld_unseen_prompts_and_zero_lm_ops(tmp_path: Path) -> None:
    custom_classes = ["mug", "wrench", "green block"]
    model = B2YoloWorld(YOLOWORLD_CFG, embed_dim=512, max_classes=80).eval()

    onnx_path = tmp_path / "custom_yoloworld_baked.onnx"
    meta_path = tmp_path / "custom_yoloworld_baked_meta.json"

    report = export_baked_yoloworld(
        model,
        class_names=custom_classes,
        output_onnx_path=onnx_path,
        output_meta_path=meta_path,
        input_size=(320, 320),
        parity_atol=1e-4,
    )
    assert onnx_path.is_file() and meta_path.is_file()
    assert report["max_abs_diff"] < 1e-4

    onnx.checker.check_model(str(onnx_path))
    graph = onnx.load(str(onnx_path)).graph

    # Graph must accept ONLY a single image tensor (no text/token inputs)
    assert len(graph.input) == 1
    assert [d.dim_value for d in graph.input[0].type.tensor_type.shape.dim] == [1, 3, 320, 320]

    # Zero language-model / text-encoder ops in exported ONNX graph
    op_types = {node.op_type for node in graph.node}
    assert op_types.isdisjoint(FORBIDDEN_LM_OP_TYPES), f"Unexpected LM ops in ONNX: {op_types & FORBIDDEN_LM_OP_TYPES}"
    for node in graph.node:
        lower_name = node.name.lower()
        assert "tokenizer" not in lower_name and "text_encoder" not in lower_name

    # Validate model_meta.json against schema and custom unseen class names
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    schema = json.loads(MODEL_META_SCHEMA.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator(schema).validate(meta)
    assert meta["nms_enabled"] is True
    assert meta["output_format"] == "xywh_scores_transposed"
    assert [c["name"] for c in meta["classes"]] == custom_classes

    # ORT CPU inference output check
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    ort_out = sess.run(None, {inp.name: np.zeros((1, 3, 320, 320), dtype=np.float32)})[0]
    assert ort_out.ndim == 3
    assert ort_out.shape[0] == 1 and ort_out.shape[1] == 4 + len(custom_classes)
    assert np.all(np.isfinite(ort_out))


def test_yoloworld_prebuilt_cpp_cli_end_to_end(tmp_path: Path) -> None:
    assert CLI_EXE.is_file(), f"Missing compiled C++ CLI: {CLI_EXE}"
    assert PREBUILT_YW_ONNX.is_file(), f"Missing prebuilt YOLO-World ONNX: {PREBUILT_YW_ONNX}"
    assert PREBUILT_YW_META.is_file(), f"Missing prebuilt YOLO-World meta: {PREBUILT_YW_META}"

    meta = json.loads(PREBUILT_YW_META.read_text(encoding="utf-8"))
    meta_schema = json.loads(MODEL_META_SCHEMA.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator(meta_schema).validate(meta)

    in_h, in_w = int(meta["input_shape"][2]), int(meta["input_shape"][3])
    sample_rgb = _make_tabletop_sample_rgb(height=in_h, width=in_w)
    sample_bmp = tmp_path / "yoloworld_sample.bmp"
    Image.fromarray(sample_rgb, mode="RGB").save(sample_bmp, format="BMP")

    out_jsonl = tmp_path / "yoloworld_out.jsonl"
    proc = subprocess.run(
        [
            str(CLI_EXE),
            "--model",
            str(PREBUILT_YW_ONNX),
            "--meta",
            str(PREBUILT_YW_META),
            "--source",
            "image",
            "--input",
            str(sample_bmp),
            "--output-jsonl",
            str(out_jsonl),
            "--quiet",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"b2_detect_cli.exe failed: stdout={proc.stdout!r}, stderr={proc.stderr!r}"
    assert out_jsonl.is_file()

    lines = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 1
    det_schema = json.loads(DET_OUTPUT_SCHEMA.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator(det_schema).validate(lines[0])
    assert lines[0]["source_type"] == "image"
    assert len(lines[0]["detections"]) >= 1, f"Expected non-empty YOLO-World C++ detections, got: {lines[0]}"

"""Phase 1 contract verification tests for schemas, YAML configs, and package layout."""

from __future__ import annotations

import json
import sys
import tomllib
import unittest
from pathlib import Path

import jsonschema
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
PYTHON_ROOT = REPO_ROOT / "python_trainer"


class TestPhase1Contracts(unittest.TestCase):
    """Validate Phase 1 schemas, YAML configurations, and Python package scaffolding."""

    def _load_schema(self, name: str) -> dict:
        schema_path = REPO_ROOT / "schemas" / name
        with schema_path.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    def test_detection_output_schema_valid_and_invalid_cases(self) -> None:
        schema = self._load_schema("detection_output.schema.json")
        validator = jsonschema.Draft202012Validator(schema)

        valid_payload = {
            "schema_version": "1.0",
            "frame_id": 1042,
            "timestamp_ms": 1735384764120,
            "source_type": "rgbd",
            "image_size": [1280, 720],
            "inference_time_ms": 6.84,
            "detections": [
                {
                    "label": "red_cube",
                    "class_id": 0,
                    "confidence": 0.946,
                    "bbox": [312, 240, 468, 398],
                    "center": [390, 319],
                    "track_id": 3,
                    "depth_mm": 645,
                }
            ],
        }
        validator.validate(valid_payload)

        missing_center = json.loads(json.dumps(valid_payload))
        del missing_center["detections"][0]["center"]
        with self.assertRaises(jsonschema.ValidationError):
            validator.validate(missing_center)

        bad_bbox = json.loads(json.dumps(valid_payload))
        bad_bbox["detections"][0]["bbox"] = [10, 20, 30]
        with self.assertRaises(jsonschema.ValidationError):
            validator.validate(bad_bbox)

    def test_model_meta_schema_valid_and_invalid_cases(self) -> None:
        schema = self._load_schema("model_meta.schema.json")
        validator = jsonschema.Draft202012Validator(schema)

        valid_meta = {
            "model_name": "b2net_s",
            "input_shape": [1, 3, 640, 640],
            "strides": [8, 16, 32],
            "reg_max": 16,
            "nms_enabled": True,
            "output_format": "xywh_scores_transposed",
            "classes": [
                {
                    "id": 0,
                    "name": "red_cube",
                    "conf_threshold": 0.62,
                    "min_box_area_ratio": 0.0008,
                    "max_box_area_ratio": 0.85,
                }
            ],
            "nms_iou_threshold": 0.45,
            "agnostic_nms_iou_threshold": 0.80,
            "temporal_filter": {
                "enabled": True,
                "window_size_m": 5,
                "min_hits_k": 3,
                "ema_alpha": 0.65,
                "max_age": 10,
            },
        }
        validator.validate(valid_meta)

        invalid_meta = json.loads(json.dumps(valid_meta))
        invalid_meta["classes"] = []
        with self.assertRaises(jsonschema.ValidationError):
            validator.validate(invalid_meta)

    def test_model_scale_yamls(self) -> None:
        expected_scales = {"n": 0.25, "s": 0.50, "m": 1.00, "l": 1.00}
        for scale, expected_width in expected_scales.items():
            path = REPO_ROOT / "configs" / "models" / f"b2net_{scale}.yaml"
            with path.open("r", encoding="utf-8") as handle:
                cfg = yaml.safe_load(handle)
            self.assertEqual(set(cfg.keys()), {"scales", "backbone", "neck", "head"})
            self.assertEqual(cfg["scales"]["name"], scale)
            self.assertAlmostEqual(cfg["scales"]["width_multiple"], expected_width)
            self.assertEqual(cfg["backbone"]["output_layers"], [4, 6, 10])
            self.assertEqual(len(cfg["backbone"]["stages"]), 11)

    def test_remote_and_runtime_yamls(self) -> None:
        remote_path = REPO_ROOT / "configs" / "remote_profiles.example.yaml"
        runtime_path = REPO_ROOT / "configs" / "runtime_default.yaml"
        with remote_path.open("r", encoding="utf-8") as handle:
            remote_cfg = yaml.safe_load(handle)
        with runtime_path.open("r", encoding="utf-8") as handle:
            runtime_cfg = yaml.safe_load(handle)

        self.assertEqual(set(remote_cfg["profiles"].keys()), {"kaggle_gpu", "colab_drive", "linux_ssh_api"})
        self.assertGreaterEqual(remote_cfg["quality_gates"]["min_map50"], 0.90)
        self.assertGreaterEqual(remote_cfg["quality_gates"]["min_precision"], 0.90)
        self.assertLessEqual(remote_cfg["quality_gates"]["max_empty_fp_rate"], 0.01)

        self.assertIn("tensorrt", runtime_cfg["execution_provider_priority"])
        self.assertIn("cuda", runtime_cfg["execution_provider_priority"])
        self.assertIn("xnnpack", runtime_cfg["execution_provider_priority"])
        self.assertIn("cpu", runtime_cfg["execution_provider_priority"])

    def test_pyproject_and_package_imports(self) -> None:
        pyproject_path = PYTHON_ROOT / "pyproject.toml"
        with pyproject_path.open("rb") as handle:
            data = tomllib.load(handle)
        self.assertEqual(data["project"]["name"], "b2-trainer")
        self.assertEqual(
            set(data["project"]["optional-dependencies"].keys()),
            {"core", "autodata", "remote", "dev"},
        )

        from python_trainer import auto_dataset  # noqa: F401
        from python_trainer.auto_dataset import sources  # noqa: F401
        from python_trainer import b2_model  # noqa: F401
        from python_trainer import remote  # noqa: F401
        from python_trainer import training  # noqa: F401


if __name__ == "__main__":
    unittest.main()

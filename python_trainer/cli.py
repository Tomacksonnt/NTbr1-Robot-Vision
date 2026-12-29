"""Unified CLI for B2 object detection dataset expansion and remote training."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import inspect
import json
from pathlib import Path
import shutil
import sys
from typing import Any
import zipfile

import yaml

from .auto_dataset import safety
from .remote.base import IRemoteTrainer, RemoteJobSpec, sanitize_job_id
from .remote.colab_trainer import ColabRemoteTrainer
from .remote.kaggle_trainer import KaggleRemoteTrainer
from .remote.ssh_api_trainer import SshApiRemoteTrainer

__all__ = [
    "build_parser",
    "build_trainer",
    "check_quality_gates",
    "deploy_artifacts_if_passed",
    "load_profiles_config",
    "main",
]

_DEFAULT_QUALITY_GATES: dict[str, float] = {
    "min_map50": 0.90,
    "min_precision": 0.90,
    "max_empty_fp_rate": 0.01,
}

# Minimal valid 64x64 solid PNG fallback (used only if Pillow is unavailable)
def _write_synthetic_png(path: Path, width: int = 64, height: int = 64, color: tuple[int, int, int] = (96, 144, 192)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from PIL import Image

        img = Image.new("RGB", (width, height), color=color)
        img.save(path, format="PNG")
        return
    except Exception:
        pass

    import struct
    import zlib

    def _chunk(chunk_type: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + chunk_type + data + struct.pack("!I", crc)

    raw_rows = b"".join(b"\x00" + bytes(color) * width for _ in range(height))
    ihdr = struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw_rows))
        + _chunk(b"IEND", b"")
    )
    path.write_bytes(png_bytes)


def load_profiles_config(profiles_file: Path) -> dict[str, Any]:
    """Safely load and validate the YAML remote profiles configuration."""
    path = Path(profiles_file)
    if not path.is_file():
        raise FileNotFoundError(f"Profiles YAML file not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)

    if not isinstance(data, dict):
        raise ValueError(f"Invalid YAML root structure in {path}: expected mapping.")
    profiles = data.get("profiles")
    if not isinstance(profiles, dict) or not profiles:
        raise ValueError(f"YAML configuration {path} must define a non-empty 'profiles' mapping.")
    return data


def build_trainer(profile: dict[str, Any]) -> IRemoteTrainer:
    """Instantiate the appropriate remote trainer backend for the given profile."""
    if not isinstance(profile, dict):
        raise ValueError("Profile must be a dictionary.")

    backend = str(profile.get("backend", "")).strip().lower()
    if backend == "kaggle":
        return KaggleRemoteTrainer(profile)
    if backend == "colab":
        return ColabRemoteTrainer(profile)
    if backend == "ssh_api":
        return SshApiRemoteTrainer(profile)

    raise ValueError(
        f"Unsupported remote trainer backend {backend!r}; expected one of 'kaggle', 'colab', 'ssh_api'."
    )


def check_quality_gates(
    metrics: dict[str, Any],
    quality_gates: dict[str, Any] | None = None,
) -> tuple[bool, list[str]]:
    """Verify evaluation metrics against configured quality gates before active deployment."""
    gates = dict(_DEFAULT_QUALITY_GATES)
    if isinstance(quality_gates, dict):
        gates.update({k: float(v) for k, v in quality_gates.items() if v is not None})

    reasons: list[str] = []
    if not isinstance(metrics, dict):
        return False, ["Evaluation metrics payload is missing or invalid."]

    min_map50 = float(gates.get("min_map50", 0.90))
    min_precision = float(gates.get("min_precision", 0.90))
    max_empty_fp_rate = float(gates.get("max_empty_fp_rate", 0.01))

    map50 = metrics.get("map50", metrics.get("mAP50"))
    precision = metrics.get("precision")
    empty_fp_rate = metrics.get("empty_fp_rate", metrics.get("empty_fp"))

    if map50 is None or float(map50) < min_map50:
        reasons.append(f"map50={map50} < required min_map50={min_map50}")
    if precision is None or float(precision) < min_precision:
        reasons.append(f"precision={precision} < required min_precision={min_precision}")
    if empty_fp_rate is None or float(empty_fp_rate) > max_empty_fp_rate:
        reasons.append(f"empty_fp_rate={empty_fp_rate} > allowed max_empty_fp_rate={max_empty_fp_rate}")

    return (len(reasons) == 0), reasons


def deploy_artifacts_if_passed(
    artifacts_dir: Path,
    metrics: dict[str, Any],
    quality_gates: dict[str, Any] | None = None,
    active_dir: Path = Path("models/active"),
) -> tuple[bool, list[str]]:
    """Deploy exported model artifacts into `models/active/` only if all quality gates pass."""
    passed, reasons = check_quality_gates(metrics, quality_gates)
    if not passed:
        return False, reasons

    src_root = Path(artifacts_dir).resolve()
    dst_root = Path(active_dir)
    dst_root.mkdir(parents=True, exist_ok=True)

    deployable_suffixes = {".onnx", ".pt", ".json", ".yaml", ".yml"}
    for item in sorted(src_root.iterdir()):
        if item.is_file() and not item.is_symlink() and item.suffix.lower() in deployable_suffixes:
            shutil.copy2(item, dst_root / item.name)

    return True, []


def _try_init_b2_detector(num_classes: int, scale: str) -> str:
    """Attempt to import and initialize `B2Detector` to validate model configuration."""
    detector_cls: Any = None
    for module_name in (
        "python_trainer.b2_model",
        "python_trainer.b2_model.detector",
        "python_trainer.b2_model.b2_detector",
    ):
        try:
            mod = __import__(module_name, fromlist=["B2Detector"])
            candidate = getattr(mod, "B2Detector", None)
            if candidate is not None:
                detector_cls = candidate
                break
        except ImportError:
            continue

    if detector_cls is None:
        return "skipped (B2Detector not installed/importable in current environment)"

    sig = inspect.signature(detector_cls)
    kwargs: dict[str, Any] = {}
    if "config" in sig.parameters:
        cfg_path = Path(__file__).resolve().parents[1] / "configs" / "models" / f"b2net_{scale}.yaml"
        kwargs["config"] = cfg_path
    if "num_classes" in sig.parameters:
        kwargs["num_classes"] = num_classes
    if "scale" in sig.parameters:
        kwargs["scale"] = scale
    elif "variant" in sig.parameters:
        kwargs["variant"] = scale

    detector = detector_cls(**kwargs)
    return f"ok ({type(detector).__name__}, scale={scale}, num_classes={num_classes})"


def _create_synthetic_mini_dataset(dataset_dir: Path, classes: list[str]) -> Path:
    """Generate a minimal synthetic YOLO dataset for offline dry-run verification."""
    dataset_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        img_dir = dataset_dir / "images" / split
        lbl_dir = dataset_dir / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for idx, class_name in enumerate(classes):
            stem = f"{split}_{idx:03d}_{class_name}"
            _write_synthetic_png(img_dir / f"{stem}.png", color=((idx * 53) % 255, 120, 200))
            (lbl_dir / f"{stem}.txt").write_text(f"{idx} 0.500000 0.500000 0.400000 0.400000\n", encoding="utf-8")

    dataset_yaml = {
        "path": str(dataset_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": len(classes),
        "names": classes,
    }
    (dataset_dir / "dataset.yaml").write_text(
        yaml.safe_dump(dataset_yaml, sort_keys=False),
        encoding="utf-8",
    )
    return dataset_dir


def _build_dry_run_bundle(
    output_dir: Path,
    dataset_dir: Path,
    job_metadata: dict[str, Any],
) -> Path:
    """Create a sample `job_bundle.zip` without requiring network access or real API credentials."""
    output_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = output_dir / "job_bundle.zip"
    with zipfile.ZipFile(bundle_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        from .remote.base import is_forbidden_secret_file

        zf.writestr("job_spec.json", json.dumps(job_metadata, indent=2, sort_keys=True))
        for file_path in sorted(dataset_dir.rglob("*")):
            if file_path.is_file() and not file_path.is_symlink() and not is_forbidden_secret_file(file_path):
                rel = file_path.relative_to(dataset_dir).as_posix()
                zf.write(file_path, arcname=f"dataset/{rel}")
    return bundle_path


def _construct_job_spec(
    job_id: str,
    classes: list[str],
    scale: str,
    epochs: int,
    batch_size: int,
    dataset_dir: Path,
    output_dir: Path,
    bundle_path: Path | None = None,
) -> RemoteJobSpec:
    model_cfg_path = Path(__file__).resolve().parents[1] / "configs" / "models" / f"b2net_{scale}.yaml"
    values: dict[str, Any] = {
        "job_id": job_id,
        "classes": classes,
        "class_names": classes,
        "scale": scale,
        "epochs": epochs,
        "batch_size": batch_size,
        "dataset_dir": dataset_dir,
        "model_config_path": model_cfg_path,
        "output_dir": output_dir,
        "bundle_path": bundle_path,
    }
    sig = inspect.signature(RemoteJobSpec)
    kwargs = {k: v for k, v in values.items() if k in sig.parameters}
    return RemoteJobSpec(**kwargs)


def _run_expand(args: argparse.Namespace) -> int:
    # 1. Load YAML profiles safely
    config = load_profiles_config(Path(args.profiles_file))
    profiles: dict[str, Any] = config["profiles"]
    if args.profile not in profiles:
        available = ", ".join(sorted(profiles.keys()))
        raise ValueError(f"Unknown profile {args.profile!r}. Available profiles: {available}")
    profile = dict(profiles[args.profile])
    quality_gates = config.get("quality_gates", _DEFAULT_QUALITY_GATES)

    # 2. Sanitize class names
    sanitized_classes: list[str] = []
    seen: set[str] = set()
    for raw_name in args.classes:
        clean = safety.sanitize_class_name(raw_name)
        if clean not in seen:
            seen.add(clean)
            sanitized_classes.append(clean)

    # 3. Validate numeric hyperparameters
    if args.epochs <= 0:
        raise ValueError("--epochs must be a positive integer.")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be a positive integer.")

    # 4. Initialize backend trainer
    trainer = build_trainer(profile)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    job_id = sanitize_job_id(f"b2-expand-{args.scale}-{timestamp}")

    if args.dry_run:
        detector_status = _try_init_b2_detector(num_classes=len(sanitized_classes), scale=args.scale)
        dataset_dir = output_dir / "synthetic_dataset"
        if not (dataset_dir / "dataset.yaml").is_file():
            _create_synthetic_mini_dataset(dataset_dir, sanitized_classes)

        job_metadata = {
            "job_id": job_id,
            "profile": args.profile,
            "backend": profile.get("backend"),
            "classes": sanitized_classes,
            "scale": args.scale,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "quality_gates": quality_gates,
            "dry_run": True,
        }
        bundle_path = _build_dry_run_bundle(output_dir, dataset_dir, job_metadata)

        summary = {
            "mode": "dry_run",
            "job_id": job_id,
            "profile": args.profile,
            "trainer": type(trainer).__name__,
            "detector_check": detector_status,
            "classes": sanitized_classes,
            "bundle_path": str(bundle_path),
            "quality_gates": quality_gates,
        }
        print(json.dumps(summary, indent=2))
        return 0

    # Non-dry-run remote execution flow
    dataset_dir = output_dir / "dataset"
    if not (dataset_dir / "dataset.yaml").is_file():
        _create_synthetic_mini_dataset(dataset_dir, sanitized_classes)

    spec = _construct_job_spec(
        job_id=job_id,
        classes=sanitized_classes,
        scale=args.scale,
        epochs=args.epochs,
        batch_size=args.batch_size,
        dataset_dir=dataset_dir,
        output_dir=output_dir,
    )
    bundle_path = trainer.prepare_bundle(spec, output_dir / "work")
    remote_job_id = trainer.submit_job(bundle_path, spec)
    status = trainer.poll_status(remote_job_id)
    state = str(getattr(status, "value", getattr(status, "state", status))).lower()
    if state not in {"succeeded", "completed", "done"}:
        print(
            json.dumps(
                {
                    "job_id": remote_job_id,
                    "state": state,
                },
                indent=2,
            )
        )
        return 0 if state in {"queued", "running", "pending"} else 1

    artifacts_dir = output_dir / "artifacts"
    artifacts = trainer.fetch_artifacts(remote_job_id, artifacts_dir)
    metrics: dict[str, Any] = {}
    metrics_path = getattr(artifacts, "metrics_path", None)
    if metrics_path is not None and Path(metrics_path).is_file():
        metrics = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
    elif (artifacts_dir / "metrics.json").is_file():
        metrics = json.loads((artifacts_dir / "metrics.json").read_text(encoding="utf-8"))

    deployed, reasons = deploy_artifacts_if_passed(
        artifacts_dir=artifacts_dir,
        metrics=metrics,
        quality_gates=quality_gates,
        active_dir=Path("models/active"),
    )
    result = {
        "job_id": remote_job_id,
        "state": state,
        "deployed_to_active": deployed,
        "quality_gate_failures": reasons,
        "metrics": metrics,
    }
    print(json.dumps(result, indent=2))
    return 0 if deployed else 1


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="python -m python_trainer.cli",
        description="Unified B2 object detection dataset expansion and remote training CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    expand_parser = subparsers.add_parser(
        "expand",
        help="Expand object classes and run or dry-run remote B2 training.",
    )
    expand_parser.add_argument(
        "--classes",
        nargs="+",
        required=True,
        help="List of new object class names to add/train.",
    )
    expand_parser.add_argument(
        "--profile",
        default="kaggle_gpu",
        help="Profile name defined in the remote profiles YAML (default: kaggle_gpu).",
    )
    expand_parser.add_argument(
        "--profiles-file",
        default="configs/remote_profiles.example.yaml",
        help="Path to the remote profiles YAML file.",
    )
    expand_parser.add_argument(
        "--scale",
        choices=["n", "s", "m", "l"],
        default="s",
        help="B2Detector model scale (default: s).",
    )
    expand_parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of training epochs (default: 50).",
    )
    expand_parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Training batch size (default: 16).",
    )
    expand_parser.add_argument(
        "--output-dir",
        default="runs/b2_expand",
        help="Directory for job outputs and bundle artifacts (default: runs/b2_expand).",
    )
    expand_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config, classes, model, backend, and generate a sample job_bundle.zip offline.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point (directly callable in unit tests)."""
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
        return code

    try:
        if args.command == "expand":
            return _run_expand(args)
        raise ValueError(f"Unsupported command: {args.command!r}")
    except (safety.SafetyError, ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"Unexpected error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

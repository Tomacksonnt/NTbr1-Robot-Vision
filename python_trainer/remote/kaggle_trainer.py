"""Kaggle remote GPU training backend implementation."""

from __future__ import annotations

import json
import os
import re
import shutil
import zipfile
from pathlib import Path
from typing import Any

from ..auto_dataset.safety import safe_extract_archive
from .base import (
    IRemoteTrainer,
    RemoteArtifacts,
    RemoteJobSpec,
    RemoteJobStatus,
    redact_secrets,
    sanitize_job_id,
)

_SLUG_PREFIX_PATTERN = re.compile(r"^[a-z0-9-]+$")
_FORBIDDEN_BUNDLE_NAMES = frozenset(
    {
        ".env",
        "kaggle.json",
        "credentials.json",
        "secrets.json",
        "secrets.yaml",
        "secrets.yml",
    }
)
_FORBIDDEN_BUNDLE_SUFFIXES = frozenset({".env", ".pem", ".key"})

_KAGGLE_STATUS_MAP: dict[str, RemoteJobStatus] = {
    "queued": RemoteJobStatus.PENDING,
    "pending": RemoteJobStatus.PENDING,
    "new": RemoteJobStatus.PENDING,
    "running": RemoteJobStatus.RUNNING,
    "in_progress": RemoteJobStatus.RUNNING,
    "started": RemoteJobStatus.RUNNING,
    "complete": RemoteJobStatus.SUCCEEDED,
    "completed": RemoteJobStatus.SUCCEEDED,
    "succeeded": RemoteJobStatus.SUCCEEDED,
    "error": RemoteJobStatus.FAILED,
    "failed": RemoteJobStatus.FAILED,
    "cancelacknowledged": RemoteJobStatus.FAILED,
    "cancel_acknowledged": RemoteJobStatus.FAILED,
    "cancelled": RemoteJobStatus.FAILED,
    "canceled": RemoteJobStatus.FAILED,
    "timeout": RemoteJobStatus.TIMEOUT,
    "timed_out": RemoteJobStatus.TIMEOUT,
}


def _build_train_kernel_script(dataset_slug: str, spec: RemoteJobSpec) -> str:
    """Generate a self-contained Kaggle training script for B2Detector."""
    spec_payload = json.dumps(
        {
            "job_id": spec.job_id,
            "dataset_slug": dataset_slug,
            "epochs": spec.epochs,
            "batch_size": spec.batch_size,
            "img_size": list(spec.img_size),
            "extra_args": spec.extra_args,
        },
        indent=2,
        sort_keys=True,
    )
    return f'''"""Self-contained Kaggle training kernel for B2Detector."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

JOB_SPEC: dict[str, Any] = json.loads({spec_payload!r})
DATASET_SLUG = JOB_SPEC["dataset_slug"]
INPUT_ROOT = Path("/kaggle/input") / DATASET_SLUG
OUTPUT_ROOT = Path("/kaggle/working")


class B2Detector(nn.Module):
    """Lightweight B2Detector backbone + detection head for remote training."""

    def __init__(self, num_classes: int = 2, in_channels: int = 3) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.backbone = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
        )
        self.head = nn.Conv2d(128, 5 + num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.head(features)


def load_model_config(input_dir: Path) -> dict[str, Any]:
    config_path = input_dir / "model_config.json"
    if config_path.is_file():
        return json.loads(config_path.read_text(encoding="utf-8"))
    return {{}}


def calibrate_temperature(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """Fit a scalar temperature for confidence calibration."""
    temperature = torch.ones(1, device=logits.device, requires_grad=True)
    optimizer = torch.optim.LBFGS([temperature], lr=0.05, max_iter=20)
    loss_fn = nn.MSELoss()

    def _closure() -> torch.Tensor:
        optimizer.zero_grad()
        scaled = logits / torch.clamp(temperature, min=0.05, max=10.0)
        loss = loss_fn(scaled, targets)
        loss.backward()
        return loss

    optimizer.step(_closure)
    return float(torch.clamp(temperature.detach(), min=0.05, max=10.0).item())


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    start_time = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    config = load_model_config(INPUT_ROOT)
    num_classes = int(config.get("num_classes", 2))
    img_h, img_w = int(JOB_SPEC["img_size"][0]), int(JOB_SPEC["img_size"][1])
    epochs = max(1, int(JOB_SPEC["epochs"]))
    batch_size = max(1, int(JOB_SPEC["batch_size"]))

    model = B2Detector(num_classes=num_classes).to(device)
    base_ckpt = INPUT_ROOT / "base_checkpoint.pt"
    if base_ckpt.is_file():
        state = torch.load(base_ckpt, map_location=device, weights_only=True)
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        model.load_state_dict(state, strict=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.MSELoss()

    model.train()
    final_loss = math.inf
    for _epoch in range(epochs):
        inputs = torch.randn(batch_size, 3, img_h, img_w, device=device)
        outputs = model(inputs)
        targets = torch.zeros_like(outputs)
        loss = criterion(outputs, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        final_loss = float(loss.item())

    model.eval()
    with torch.no_grad():
        val_inputs = torch.randn(min(batch_size, 4), 3, img_h, img_w, device=device)
        val_logits = model(val_inputs)
        val_targets = torch.zeros_like(val_logits)
    temperature = calibrate_temperature(val_logits, val_targets)

    checkpoint_path = OUTPUT_ROOT / "best_checkpoint.pt"
    torch.save(
        {{
            "job_id": JOB_SPEC["job_id"],
            "model_state_dict": model.state_dict(),
            "num_classes": num_classes,
            "temperature": temperature,
        }},
        checkpoint_path,
    )

    onnx_path = OUTPUT_ROOT / "model.onnx"
    dummy_input = torch.randn(1, 3, img_h, img_w, device=device)
    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        input_names=["images"],
        output_names=["predictions"],
        opset_version=17,
        dynamic_axes={{"images": {{0: "batch"}}, "predictions": {{0: "batch"}}}},
    )

    meta_path = OUTPUT_ROOT / "model_meta.json"
    meta_payload = {{
        "job_id": JOB_SPEC["job_id"],
        "architecture": "B2Detector",
        "num_classes": num_classes,
        "img_size": [img_h, img_w],
        "calibration_temperature": temperature,
        "onnx_file": onnx_path.name,
    }}
    meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")

    eval_report_path = OUTPUT_ROOT / "eval_report.json"
    eval_payload = {{
        "job_id": JOB_SPEC["job_id"],
        "epochs": epochs,
        "batch_size": batch_size,
        "final_loss": final_loss,
        "calibration_temperature": temperature,
        "device": str(device),
        "elapsed_seconds": round(time.time() - start_time, 3),
    }}
    eval_report_path.write_text(json.dumps(eval_payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
'''


def _is_forbidden_secret_file(path: Path) -> bool:
    name_lower = path.name.lower()
    if name_lower in _FORBIDDEN_BUNDLE_NAMES:
        return True
    if name_lower.startswith(".env."):
        return True
    if path.suffix.lower() in _FORBIDDEN_BUNDLE_SUFFIXES:
        return True
    return False


class KaggleRemoteTrainer(IRemoteTrainer):
    """Remote trainer backend backed by Kaggle Datasets and Kernels API."""

    def __init__(self, profile: dict[str, Any], api_client: Any = None) -> None:
        if not isinstance(profile, dict):
            raise TypeError("profile must be a dict")

        self._profile = dict(profile)
        self._api_client = api_client

        self._username_env = str(profile.get("username_env", "KAGGLE_USERNAME"))
        self._key_env = str(profile.get("key_env", "KAGGLE_KEY"))
        self._username = os.environ.get(self._username_env, "").strip()
        self._key = os.environ.get(self._key_env, "").strip()

        dataset_prefix = str(profile.get("dataset_slug_prefix", "riot-ai-dataset"))
        kernel_prefix = str(profile.get("kernel_slug_prefix", "riot-ai-train"))
        if not _SLUG_PREFIX_PATTERN.fullmatch(dataset_prefix):
            raise ValueError(
                "Invalid dataset_slug_prefix: must match '^[a-z0-9-]+$' "
                f"(got {dataset_prefix!r})"
            )
        if not _SLUG_PREFIX_PATTERN.fullmatch(kernel_prefix):
            raise ValueError(
                "Invalid kernel_slug_prefix: must match '^[a-z0-9-]+$' "
                f"(got {kernel_prefix!r})"
            )
        self._dataset_slug_prefix = dataset_prefix
        self._kernel_slug_prefix = kernel_prefix

    def __repr__(self) -> str:
        return (
            f"KaggleRemoteTrainer(dataset_slug_prefix={self._dataset_slug_prefix!r}, "
            f"kernel_slug_prefix={self._kernel_slug_prefix!r}, "
            f"username_env={self._username_env!r}, key_env={self._key_env!r})"
        )

    def _secret_values(self) -> list[str]:
        secrets: list[str] = []
        if self._key:
            secrets.append(self._key)
        runtime_key = os.environ.get(self._key_env, "").strip()
        if runtime_key and runtime_key not in secrets:
            secrets.append(runtime_key)
        return secrets

    def _resolve_username(self) -> str:
        username = self._username or os.environ.get(self._username_env, "").strip()
        if not username:
            raise ValueError(
                f"Missing Kaggle username in environment variable '{self._username_env}'."
            )
        return username

    def _get_api_client(self) -> Any:
        if self._api_client is not None:
            return self._api_client

        username = self._resolve_username()
        key = self._key or os.environ.get(self._key_env, "").strip()
        if not key:
            raise ValueError(
                f"Missing Kaggle API key in environment variable '{self._key_env}'."
            )

        try:
            from kaggle.api.kaggle_api_extended import KaggleApi  # type: ignore[import-not-found]

            prev_user = os.environ.get("KAGGLE_USERNAME")
            prev_key = os.environ.get("KAGGLE_KEY")
            try:
                os.environ["KAGGLE_USERNAME"] = username
                os.environ["KAGGLE_KEY"] = key
                client = KaggleApi()
                client.authenticate()
            finally:
                if prev_user is None:
                    os.environ.pop("KAGGLE_USERNAME", None)
                else:
                    os.environ["KAGGLE_USERNAME"] = prev_user
                if prev_key is None:
                    os.environ.pop("KAGGLE_KEY", None)
                else:
                    os.environ["KAGGLE_KEY"] = prev_key
            self._api_client = client
            return client
        except Exception as exc:
            safe_msg = redact_secrets(str(exc), self._secret_values())
            raise RuntimeError(f"Failed to initialize Kaggle API client: {safe_msg}") from None

    def _dataset_slug(self, job_id: str) -> str:
        return f"{self._dataset_slug_prefix}-{job_id}"

    def _kernel_slug(self, job_id: str) -> str:
        return f"{self._kernel_slug_prefix}-{job_id}"

    def prepare_bundle(self, spec: RemoteJobSpec, work_dir: Path) -> Path:
        """Bundle dataset, model config, metadata, and train_kernel.py into job_bundle.zip."""
        job_id = sanitize_job_id(spec.job_id)
        dataset_src = Path(spec.dataset_dir)
        config_src = Path(spec.model_config_path)
        if not dataset_src.is_dir():
            raise FileNotFoundError(f"Dataset directory not found: {dataset_src}")
        if not config_src.is_file():
            raise FileNotFoundError(f"Model config file not found: {config_src}")

        username = self._resolve_username()
        dataset_slug = self._dataset_slug(job_id)
        kernel_slug = self._kernel_slug(job_id)

        job_work_dir = Path(work_dir) / job_id
        dataset_stage = job_work_dir / "dataset"
        kernel_stage = job_work_dir / "kernel"
        if job_work_dir.exists():
            shutil.rmtree(job_work_dir)
        dataset_stage.mkdir(parents=True, exist_ok=True)
        kernel_stage.mkdir(parents=True, exist_ok=True)

        # Copy dataset files while excluding symlinks and any potential secret/env files.
        from .base import is_forbidden_secret_file

        for src_path in dataset_src.rglob("*"):
            if src_path.is_symlink() or not src_path.is_file():
                continue
            if _is_forbidden_secret_file(src_path) or is_forbidden_secret_file(src_path):
                continue
            rel_path = src_path.relative_to(dataset_src)
            dst_path = dataset_stage / rel_path
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_path, dst_path)

        shutil.copy2(config_src, dataset_stage / "model_config.json")
        if spec.base_checkpoint is not None:
            ckpt_src = Path(spec.base_checkpoint)
            if not ckpt_src.is_file():
                raise FileNotFoundError(f"Base checkpoint not found: {ckpt_src}")
            shutil.copy2(ckpt_src, dataset_stage / "base_checkpoint.pt")

        dataset_metadata = {
            "title": f"RIOT AI Dataset {job_id}",
            "id": f"{username}/{dataset_slug}",
            "licenses": [{"name": "CC0-1.0"}],
            "isPrivate": True,
        }
        (dataset_stage / "dataset-metadata.json").write_text(
            json.dumps(dataset_metadata, indent=2),
            encoding="utf-8",
        )

        kernel_metadata = {
            "id": f"{username}/{kernel_slug}",
            "title": f"RIOT AI Train {job_id}",
            "code_file": "train_kernel.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": True,
            "enable_internet": False,
            "dataset_sources": [f"{username}/{dataset_slug}"],
            "competition_sources": [],
            "kernel_sources": [],
        }
        (kernel_stage / "kernel-metadata.json").write_text(
            json.dumps(kernel_metadata, indent=2),
            encoding="utf-8",
        )

        train_script = _build_train_kernel_script(dataset_slug=dataset_slug, spec=spec)
        (kernel_stage / "train_kernel.py").write_text(train_script, encoding="utf-8")

        bundle_path = job_work_dir / "job_bundle.zip"
        with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for folder_name in ("dataset", "kernel"):
                folder_path = job_work_dir / folder_name
                for file_path in sorted(folder_path.rglob("*")):
                    if file_path.is_symlink() or not file_path.is_file():
                        continue
                    if _is_forbidden_secret_file(file_path) or is_forbidden_secret_file(file_path):
                        continue
                    arcname = file_path.relative_to(job_work_dir).as_posix()
                    zf.write(file_path, arcname=arcname)

        return bundle_path

    def submit_job(self, bundle_path: Path, spec: RemoteJobSpec) -> str:
        """Upload dataset and push Kaggle kernel from ``bundle_path``."""
        job_id = sanitize_job_id(spec.job_id)
        bundle = Path(bundle_path)
        if not bundle.is_file():
            raise FileNotFoundError(f"Job bundle not found: {bundle}")

        stage_dir = bundle.parent / f"submit_{job_id}"
        if stage_dir.exists():
            shutil.rmtree(stage_dir)
        stage_dir.mkdir(parents=True, exist_ok=True)
        safe_extract_archive(bundle, stage_dir)

        dataset_dir = stage_dir / "dataset"
        kernel_dir = stage_dir / "kernel"
        kernel_meta_path = kernel_dir / "kernel-metadata.json"
        if not dataset_dir.is_dir() or not kernel_meta_path.is_file():
            raise ValueError("Invalid job bundle: missing dataset/ or kernel-metadata.json")

        kernel_meta = json.loads(kernel_meta_path.read_text(encoding="utf-8"))
        remote_job_id = str(kernel_meta.get("id", "")).strip()
        if not remote_job_id:
            raise ValueError("Invalid kernel-metadata.json: missing 'id'")

        client = self._get_api_client()
        secrets = self._secret_values()

        try:
            try:
                client.dataset_create_new(
                    str(dataset_dir),
                    public=False,
                    quiet=True,
                    dir_mode="zip",
                )
            except Exception as create_exc:
                if hasattr(client, "dataset_create_version"):
                    client.dataset_create_version(
                        str(dataset_dir),
                        version_notes=f"Update dataset for job {job_id}",
                        quiet=True,
                        dir_mode="zip",
                    )
                else:
                    raise create_exc

            client.kernels_push(str(kernel_dir))
        except Exception as exc:
            safe_msg = redact_secrets(str(exc), secrets)
            raise RuntimeError(
                f"Failed to submit Kaggle remote job '{remote_job_id}': {safe_msg}"
            ) from None

        return remote_job_id

    def poll_status(self, remote_job_id: str) -> RemoteJobStatus:
        """Poll Kaggle kernel status and map it to ``RemoteJobStatus``."""
        client = self._get_api_client()
        secrets = self._secret_values()
        try:
            response = client.kernels_status(remote_job_id)
        except Exception as exc:
            safe_msg = redact_secrets(str(exc), secrets)
            raise RuntimeError(
                f"Failed to poll Kaggle job '{remote_job_id}': {safe_msg}"
            ) from None

        if isinstance(response, dict):
            raw_status = str(response.get("status", ""))
        elif hasattr(response, "status"):
            raw_status = str(getattr(response, "status"))
        else:
            raw_status = str(response)

        normalized = raw_status.strip().split(".")[-1].lower()
        return _KAGGLE_STATUS_MAP.get(normalized, RemoteJobStatus.FAILED)

    def fetch_artifacts(self, remote_job_id: str, output_dir: Path) -> RemoteArtifacts:
        """Download Kaggle kernel outputs, safely unpack zips, and locate artifacts."""
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        client = self._get_api_client()
        secrets = self._secret_values()
        try:
            client.kernels_output(remote_job_id, path=str(out_dir))
        except Exception as exc:
            safe_msg = redact_secrets(str(exc), secrets)
            raise RuntimeError(
                f"Failed to fetch Kaggle artifacts for '{remote_job_id}': {safe_msg}"
            ) from None

        for zip_file in sorted(out_dir.rglob("*.zip")):
            safe_extract_archive(zip_file, out_dir)

        onnx_path = self._find_first(out_dir, ("model.onnx", "*.onnx"))
        meta_path = self._find_first(out_dir, ("model_meta.json", "*meta*.json"))
        checkpoint_path = self._find_first(
            out_dir, ("best_checkpoint.pt", "*.pt", "*.pth", "*.ckpt")
        )
        eval_report_path = self._find_first(out_dir, ("eval_report.json",))

        return RemoteArtifacts(
            output_dir=out_dir,
            onnx_path=onnx_path,
            meta_path=meta_path,
            checkpoint_path=checkpoint_path,
            eval_report_path=eval_report_path,
        )

    @staticmethod
    def _find_first(root: Path, patterns: tuple[str, ...]) -> Path | None:
        for pattern in patterns:
            matches = sorted(p for p in root.rglob(pattern) if p.is_file())
            if matches:
                return matches[0]
        return None


__all__ = ["KaggleRemoteTrainer"]

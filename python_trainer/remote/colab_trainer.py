"""Google Colab remote trainer via Google Drive sync and optional HTTPS REST trigger.

Generates a self-contained nbformat v4 Jupyter Notebook with:
1. 1-click GPU T4/A100 setup instructions.
2. GPU availability check and minimal dependency installation.
3. Google Drive mount and job directory binding.
4. Zip-Slip-protected extraction of ``job_bundle.zip``.
5. Checkpoint-resumable training (``checkpoints/last.pt`` with ``weights_only=True``).
6. ``ThresholdCalibrator`` calibration, ONNX/metadata/report export, and atomic
   ``DONE.flag`` / ``ERROR.flag`` signaling.
"""

from __future__ import annotations

from collections.abc import Iterable
import dataclasses
import inspect
import json
import logging
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any
import zipfile

import nbformat
from nbformat import v4 as nbf
import requests

from ..auto_dataset.safety import safe_extract_archive, validate_url
from .base import (
    IRemoteTrainer,
    RemoteArtifacts,
    RemoteJobSpec,
    RemoteJobStatus,
    redact_secrets,
    sanitize_job_id,
)

__all__ = ["ColabRemoteTrainer"]

logger = logging.getLogger(__name__)

_DEFAULT_DRIVE_SYNC_DIR_ENV = "B2_COLAB_DRIVE_DIR"
_DEFAULT_NOTEBOOK_NAME = "b2_colab_train.ipynb"
_DEFAULT_DONE_FLAG_FILE = "DONE.flag"
_DEFAULT_ERROR_FLAG_FILE = "ERROR.flag"
_DEFAULT_REST_ENDPOINT_URL_ENV = "B2_COLAB_REST_URL"
_DEFAULT_API_TOKEN_ENV = "B2_REMOTE_API_TOKEN"
_DEFAULT_COLAB_DRIVE_MOUNT = "/content/drive"
_DEFAULT_COLAB_MYDRIVE_PREFIX = "MyDrive/b2_remote_training"
_DEFAULT_HTTP_TIMEOUT_SECONDS = 30.0

_SKIP_DIR_NAMES = frozenset({"__pycache__", ".git", ".pytest_cache", ".mypy_cache"})
_SKIP_FILE_SUFFIXES = (".pyc", ".pyo")


def _ensure_within_dir(path: Path, root_dir: Path, label: str = "Path") -> Path:
    """Resolve ``path`` and assert it remains strictly within ``root_dir``."""
    resolved_root = root_dir.resolve()
    resolved_target = path.resolve()
    if not resolved_target.is_relative_to(resolved_root):
        raise ValueError(f"{label} {path} escapes allowed root {resolved_root}.")
    return resolved_target


def _atomic_write_bytes(dest: Path, data: bytes) -> Path:
    """Atomically write ``data`` to ``dest`` via a temporary sibling file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (dest.is_dir() or dest.is_symlink()):
        raise ValueError(f"Refusing to overwrite directory or symlink at {dest}.")

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=dest.parent,
            prefix=f".{dest.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        tmp_path.replace(dest)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return dest


def _atomic_copy_file(src: Path, dest: Path, allowed_dest_root: Path) -> Path:
    """Copy a regular file atomically into ``dest``, verifying containment."""
    if not src.is_file() or src.is_symlink():
        raise FileNotFoundError(f"Source artifact must be a regular file: {src}")

    resolved_dest = _ensure_within_dir(dest, allowed_dest_root, label="Destination file")
    if resolved_dest == allowed_dest_root.resolve():
        raise ValueError("Destination file cannot be the output root directory itself.")
    if resolved_dest.exists() and (resolved_dest.is_dir() or resolved_dest.is_symlink()):
        raise ValueError(f"Refusing to overwrite directory or symlink at {resolved_dest}.")

    resolved_dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=resolved_dest.parent,
            prefix=f".{resolved_dest.name}.",
            suffix=".tmp",
            delete=False,
        ) as out_handle:
            tmp_path = Path(out_handle.name)
            with src.open("rb") as in_handle:
                shutil.copyfileobj(in_handle, out_handle, length=1024 * 1024)
            out_handle.flush()
            os.fsync(out_handle.fileno())
        tmp_path.replace(resolved_dest)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return resolved_dest


def _validate_drive_subpath(subpath: str) -> str:
    """Validate and normalize a relative Google Drive subpath for notebook embedding."""
    if not isinstance(subpath, str):
        raise ValueError("job_drive_subpath must be a string.")
    cleaned = subpath.strip().replace("\\", "/")
    if not cleaned:
        raise ValueError("job_drive_subpath must not be empty.")
    if any(ch in cleaned for ch in ("\x00", "\r", "\n")):
        raise ValueError("job_drive_subpath contains forbidden control characters.")
    parts = [part for part in cleaned.split("/") if part]
    if not parts or any(part in (".", "..") for part in parts):
        raise ValueError(f"Invalid job_drive_subpath (traversal not allowed): {subpath!r}")
    return "/".join(parts)


def _add_directory_to_zip(zf: zipfile.ZipFile, src_dir: Path, arc_prefix: str) -> int:
    """Recursively add regular files from ``src_dir`` under ``arc_prefix`` in ``zf``."""
    resolved_src = src_dir.resolve()
    if not resolved_src.is_dir():
        raise FileNotFoundError(f"Directory to bundle does not exist: {src_dir}")

    from .base import is_forbidden_secret_file

    added = 0
    for root, dirs, files in os.walk(resolved_src, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIR_NAMES)
        root_path = Path(root)
        for filename in sorted(files):
            if filename.endswith(_SKIP_FILE_SUFFIXES):
                continue
            file_path = root_path / filename
            if file_path.is_symlink() or not file_path.is_file() or is_forbidden_secret_file(file_path):
                continue
            rel = file_path.relative_to(resolved_src).as_posix()
            arcname = f"{arc_prefix.rstrip('/')}/{rel}" if arc_prefix else rel
            zf.write(file_path, arcname=arcname)
            added += 1
    return added


def _build_remote_artifacts(
    *,
    remote_job_id: str,
    output_dir: Path,
    onnx_path: Path,
    meta_path: Path,
    checkpoint_path: Path | None,
    eval_report_path: Path | None,
) -> RemoteArtifacts:
    """Instantiate ``RemoteArtifacts`` matching the exact field names declared in ``base.py``."""
    candidate_values: dict[str, Any] = {
        "job_id": remote_job_id,
        "remote_job_id": remote_job_id,
        "output_dir": output_dir,
        "onnx_path": onnx_path,
        "model_onnx": onnx_path,
        "model_onnx_path": onnx_path,
        "meta_path": meta_path,
        "model_meta": meta_path,
        "model_meta_path": meta_path,
        "checkpoint_path": checkpoint_path,
        "best_checkpoint": checkpoint_path,
        "best_pt": checkpoint_path,
        "best_pt_path": checkpoint_path,
        "eval_report_path": eval_report_path,
        "eval_report": eval_report_path,
        "report_path": eval_report_path,
    }

    if dataclasses.is_dataclass(RemoteArtifacts):
        kwargs: dict[str, Any] = {}
        for field in dataclasses.fields(RemoteArtifacts):
            if field.name in candidate_values:
                kwargs[field.name] = candidate_values[field.name]
        return RemoteArtifacts(**kwargs)

    sig = inspect.signature(RemoteArtifacts)
    kwargs = {
        name: candidate_values[name]
        for name in sig.parameters
        if name in candidate_values
    }
    return RemoteArtifacts(**kwargs)


class ColabRemoteTrainer(IRemoteTrainer):
    """Remote trainer backend targeting Google Colab with Drive-based artifact sync."""

    def __init__(
        self,
        profile: dict[str, Any],
        drive_sync_dir: Path | None = None,
        http_session: Any = None,
    ) -> None:
        self.profile: dict[str, Any] = dict(profile or {})
        self.drive_sync_dir_env: str = str(
            self.profile.get("drive_sync_dir_env", _DEFAULT_DRIVE_SYNC_DIR_ENV)
        )
        self.notebook_name: str = str(
            self.profile.get("notebook_name", _DEFAULT_NOTEBOOK_NAME)
        )
        self.done_flag_file: str = str(
            self.profile.get("done_flag_file", _DEFAULT_DONE_FLAG_FILE)
        )
        self.error_flag_file: str = str(
            self.profile.get("error_flag_file", _DEFAULT_ERROR_FLAG_FILE)
        )
        self.rest_endpoint_url_env: str = str(
            self.profile.get("rest_endpoint_url_env", _DEFAULT_REST_ENDPOINT_URL_ENV)
        )
        self.api_token_env: str = str(
            self.profile.get("api_token_env", _DEFAULT_API_TOKEN_ENV)
        )
        self.colab_drive_mount: str = str(
            self.profile.get("colab_drive_mount", _DEFAULT_COLAB_DRIVE_MOUNT)
        )
        self.colab_mydrive_prefix: str = _validate_drive_subpath(
            str(self.profile.get("colab_mydrive_prefix", _DEFAULT_COLAB_MYDRIVE_PREFIX))
        )
        self.http_timeout: float = float(
            self.profile.get("http_timeout_seconds", _DEFAULT_HTTP_TIMEOUT_SECONDS)
        )
        self._http_session = http_session

        if drive_sync_dir is not None:
            self.drive_sync_dir: Path | None = Path(drive_sync_dir)
        else:
            env_dir = os.environ.get(self.drive_sync_dir_env, "").strip()
            self.drive_sync_dir = Path(env_dir) if env_dir else None

    def _collect_secrets(self) -> list[str]:
        """Collect sensitive values from environment variables for redaction."""
        secrets: list[str] = []
        token = os.environ.get(self.api_token_env, "").strip()
        if token:
            secrets.append(token)
        return secrets

    def _redact(self, message: str, extra_secrets: Iterable[str] = ()) -> str:
        """Redact configured secrets from any log or exception message."""
        all_secrets = [s for s in (*self._collect_secrets(), *extra_secrets) if s]
        masked = message
        for secret in all_secrets:
            masked = masked.replace(secret, "[REDACTED]")
        try:
            return redact_secrets(masked, all_secrets)
        except TypeError:
            return redact_secrets(masked)

    def _require_drive_sync_dir(self) -> Path:
        """Return the configured local Google Drive sync directory or raise."""
        if self.drive_sync_dir is None:
            raise RuntimeError(
                "Google Drive sync directory is not configured. Pass `drive_sync_dir` "
                f"or set environment variable `{self.drive_sync_dir_env}`."
            )
        return self.drive_sync_dir

    def _resolve_job_dir(self, job_id: str) -> tuple[str, Path]:
        """Sanitize ``job_id`` and return ``(safe_job_id, resolved_job_dir)`` inside Drive sync dir."""
        safe_job_id = sanitize_job_id(job_id)
        drive_root = self._require_drive_sync_dir().resolve()
        job_dir = drive_root / "jobs" / safe_job_id
        resolved_job_dir = _ensure_within_dir(job_dir, drive_root, label="Job directory")
        return safe_job_id, resolved_job_dir

    def _job_drive_subpath(self, safe_job_id: str) -> str:
        """Return the normalized Drive subpath under ``/content/drive`` for a job."""
        return _validate_drive_subpath(f"{self.colab_mydrive_prefix}/jobs/{safe_job_id}")

    def extract_bundle_safely(self, bundle_path: Path, target_dir: Path) -> list[Path]:
        """Extract a bundle archive locally using ``safe_extract_archive``."""
        return safe_extract_archive(Path(bundle_path), Path(target_dir))

    def generate_notebook(
        self,
        spec: RemoteJobSpec,
        job_drive_subpath: str,
    ) -> nbformat.NotebookNode:
        """Generate a validated, self-contained nbformat v4 Google Colab training notebook."""
        safe_job_id = sanitize_job_id(spec.job_id)
        clean_subpath = _validate_drive_subpath(job_drive_subpath)
        done_flag_name = Path(self.done_flag_file).name
        error_flag_name = Path(self.error_flag_file).name
        epochs = getattr(spec, "epochs", None)
        batch_size = getattr(spec, "batch_size", None)

        cell_1_md = (
            f"# B2 Object Detector — Google Colab Remote Training (`{safe_job_id}`)\n\n"
            "## 1-Click GPU Setup (T4 / A100)\n"
            "1. Select **Runtime -> Change runtime type -> Hardware accelerator -> T4 GPU** "
            "(or **A100 GPU** for faster convergence).\n"
            "2. Click **Runtime -> Run all** (or press `Ctrl+F9`).\n"
            "3. Approve Google Drive access when prompted.\n\n"
            "### Job Details\n"
            f"- **Job ID:** `{safe_job_id}`\n"
            f"- **Drive Folder:** `{self.colab_drive_mount}/{clean_subpath}`\n"
            "- **Auto-Resume:** Automatically resumes from `checkpoints/last.pt` on Drive "
            "if Colab disconnects mid-run.\n"
            f"- **Completion Signal:** Writes `output/{done_flag_name}` atomically after "
            "exporting `model.onnx`, `model_meta.json`, and `eval_report.json`.\n"
        )

        cell_2_code = (
            "import subprocess\n"
            "import sys\n"
            "import torch\n"
            "\n"
            "print(f'PyTorch version: {torch.__version__}')\n"
            "if torch.cuda.is_available():\n"
            "    device_name = torch.cuda.get_device_name(0)\n"
            "    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)\n"
            "    print(f'GPU detected: {device_name} ({vram_gb:.1f} GB VRAM)')\n"
            "else:\n"
            "    print('WARNING: CUDA GPU not detected. Switch runtime to T4/A100 GPU for training.')\n"
            "\n"
            "REQUIRED_PACKAGES = ['onnx', 'onnxruntime', 'jsonschema', 'pyyaml']\n"
            "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', *REQUIRED_PACKAGES])\n"
            "print('Minimal dependencies installed:', ', '.join(REQUIRED_PACKAGES))\n"
        )

        cell_3_code = (
            "from pathlib import Path\n"
            "from google.colab import drive\n"
            "\n"
            f"DRIVE_MOUNT = Path({json.dumps(self.colab_drive_mount)})\n"
            "drive.mount(str(DRIVE_MOUNT))\n"
            "\n"
            f"JOB_ID = {json.dumps(safe_job_id)}\n"
            f"JOB_DRIVE_SUBPATH = {json.dumps(clean_subpath)}\n"
            "JOB_DIR = DRIVE_MOUNT / JOB_DRIVE_SUBPATH\n"
            "BUNDLE_PATH = JOB_DIR / 'job_bundle.zip'\n"
            "CHECKPOINTS_DIR = JOB_DIR / 'checkpoints'\n"
            "OUTPUT_DIR = JOB_DIR / 'output'\n"
            "WORK_DIR = Path('/content/b2_work') / JOB_ID\n"
            "\n"
            "CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)\n"
            "OUTPUT_DIR.mkdir(parents=True, exist_ok=True)\n"
            "WORK_DIR.mkdir(parents=True, exist_ok=True)\n"
            "\n"
            "if not BUNDLE_PATH.is_file():\n"
            "    raise FileNotFoundError(f'Missing job bundle on Drive: {BUNDLE_PATH}')\n"
            "\n"
            "print(f'Job directory: {JOB_DIR}')\n"
            "print(f'Work directory: {WORK_DIR}')\n"
        )

        cell_4_code = (
            "import os\n"
            "import re\n"
            "import stat\n"
            "import sys\n"
            "import zipfile\n"
            "from pathlib import Path, PurePosixPath, PureWindowsPath\n"
            "\n"
            "MAX_EXTRACT_BYTES = 4 * 1024 * 1024 * 1024  # 4 GiB\n"
            "MAX_EXTRACT_FILES = 100_000\n"
            "CHUNK_SIZE = 65536\n"
            "\n"
            "def safe_extract_zip(archive_path: Path, target_dir: Path) -> list[Path]:\n"
            "    target_root = target_dir.resolve()\n"
            "    target_root.mkdir(parents=True, exist_ok=True)\n"
            "    extracted: list[Path] = []\n"
            "    total_bytes = 0\n"
            "    with zipfile.ZipFile(archive_path, 'r') as zf:\n"
            "        for info in zf.infolist():\n"
            "            name = info.filename\n"
            "            if not name or '\\x00' in name or ':' in name or '\\\\\\\\' in name or name.startswith(('/', '\\\\')):\n"
            "                raise ValueError(f'Unsafe archive member path: {name!r}')\n"
            "            if PurePosixPath(name).is_absolute() or PureWindowsPath(name).is_absolute():\n"
            "                raise ValueError(f'Absolute archive member path rejected: {name!r}')\n"
            "            parts = [p for p in re.split(r'[\\\\/]+', name) if p]\n"
            "            if any(p == '..' for p in parts):\n"
            "                raise ValueError(f'Zip-Slip traversal rejected: {name!r}')\n"
            "            mode = (info.external_attr >> 16) & 0xFFFF\n"
            "            ftype = stat.S_IFMT(mode)\n"
            "            if ftype not in (0, stat.S_IFREG, stat.S_IFDIR):\n"
            "                raise ValueError(f'Disallowed symlink/special entry rejected: {name!r}')\n"
            "            clean_parts = [p for p in parts if p != '.']\n"
            "            if not clean_parts:\n"
            "                continue\n"
            "            dest = target_root.joinpath(*clean_parts).resolve()\n"
            "            if not dest.is_relative_to(target_root):\n"
            "                raise ValueError(f'Archive entry escapes target_dir: {name!r}')\n"
            "            if info.is_dir() or ftype == stat.S_IFDIR:\n"
            "                dest.mkdir(parents=True, exist_ok=True)\n"
            "                continue\n"
            "            if len(extracted) + 1 > MAX_EXTRACT_FILES:\n"
            "                raise ValueError('Archive exceeds maximum allowed file count.')\n"
            "            dest.parent.mkdir(parents=True, exist_ok=True)\n"
            "            with zf.open(info, 'r') as src, dest.open('wb') as dst:\n"
            "                while True:\n"
            "                    chunk = src.read(CHUNK_SIZE)\n"
            "                    if not chunk:\n"
            "                        break\n"
            "                    total_bytes += len(chunk)\n"
            "                    if total_bytes > MAX_EXTRACT_BYTES:\n"
            "                        raise ValueError('Archive exceeds maximum decompressed size.')\n"
            "                    dst.write(chunk)\n"
            "            extracted.append(dest)\n"
            "    return extracted\n"
            "\n"
            "extracted_files = safe_extract_zip(BUNDLE_PATH, WORK_DIR)\n"
            "if str(WORK_DIR) not in sys.path:\n"
            "    sys.path.insert(0, str(WORK_DIR))\n"
            "print(f'Safely extracted {len(extracted_files)} files into {WORK_DIR}')\n"
        )

        cell_5_code = (
            "import json\n"
            "import os\n"
            "import shutil\n"
            "import traceback\n"
            "from pathlib import Path\n"
            "import torch\n"
            "import yaml\n"
            "\n"
            f"ERROR_FLAG_PATH = OUTPUT_DIR / {json.dumps(error_flag_name)}\n"
            "LAST_CKPT_PATH = CHECKPOINTS_DIR / 'last.pt'\n"
            "BEST_CKPT_PATH = CHECKPOINTS_DIR / 'best.pt'\n"
            f"SPEC_EPOCHS = {json.dumps(epochs)}\n"
            f"SPEC_BATCH_SIZE = {json.dumps(batch_size)}\n"
            "\n"
            "def atomic_write_text(path: Path, text: str) -> None:\n"
            "    path.parent.mkdir(parents=True, exist_ok=True)\n"
            "    tmp = path.with_name(f'.{path.name}.tmp')\n"
            "    with tmp.open('w', encoding='utf-8') as f:\n"
            "        f.write(text)\n"
            "        f.flush()\n"
            "        os.fsync(f.fileno())\n"
            "    os.replace(tmp, path)\n"
            "\n"
            "device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n"
            "job_spec_path = WORK_DIR / 'job_spec.json'\n"
            "job_spec = json.loads(job_spec_path.read_text(encoding='utf-8')) if job_spec_path.is_file() else {}\n"
            "config_rel = job_spec.get('config_relpath', 'config/train_config.yaml')\n"
            "config_path = (WORK_DIR / config_rel).resolve()\n"
            "if not config_path.is_relative_to(WORK_DIR.resolve()):\n"
            "    raise ValueError('config_relpath escapes WORK_DIR')\n"
            "train_cfg = yaml.safe_load(config_path.read_text(encoding='utf-8')) if config_path.is_file() else {}\n"
            "if SPEC_EPOCHS is not None:\n"
            "    train_cfg['epochs'] = SPEC_EPOCHS\n"
            "if SPEC_BATCH_SIZE is not None:\n"
            "    train_cfg['batch_size'] = SPEC_BATCH_SIZE\n"
            "\n"
            "resume_state = None\n"
            "start_epoch = 0\n"
            "if LAST_CKPT_PATH.is_file():\n"
            "    print(f'Found existing checkpoint on Drive: {LAST_CKPT_PATH}. Resuming safely...')\n"
            "    resume_state = torch.load(LAST_CKPT_PATH, map_location=device, weights_only=True)\n"
            "    if isinstance(resume_state, dict):\n"
            "        start_epoch = int(resume_state.get('epoch', 0)) + 1\n"
            "    print(f'Resuming training from epoch {start_epoch}')\n"
            "else:\n"
            "    print('No previous checkpoint found; starting fresh training run.')\n"
            "\n"
            "try:\n"
            "    from python_trainer.training import engine as training_mod\n"
            "    train_result = training_mod.run_training(\n"
            "        dataset_dir=WORK_DIR / 'dataset',\n"
            "        config=train_cfg,\n"
            "        checkpoints_dir=CHECKPOINTS_DIR,\n"
            "        output_dir=OUTPUT_DIR,\n"
            "        resume_checkpoint=LAST_CKPT_PATH if LAST_CKPT_PATH.is_file() else None,\n"
            "        resume_state=resume_state,\n"
            "        device=str(device),\n"
            "    )\n"
            "    if BEST_CKPT_PATH.is_file():\n"
            "        shutil.copy2(BEST_CKPT_PATH, OUTPUT_DIR / 'best.pt')\n"
            "    print('Training completed successfully.')\n"
            "except Exception as exc:\n"
            "    atomic_write_text(ERROR_FLAG_PATH, f'Training failed: {type(exc).__name__}: {exc}')\n"
            "    raise\n"
        )

        cell_6_code = (
            "import json\n"
            "import os\n"
            "import shutil\n"
            "import traceback\n"
            "from pathlib import Path\n"
            "import torch\n"
            "\n"
            f"DONE_FLAG_PATH = OUTPUT_DIR / {json.dumps(done_flag_name)}\n"
            f"ERROR_FLAG_PATH = OUTPUT_DIR / {json.dumps(error_flag_name)}\n"
            "ONNX_OUT_PATH = OUTPUT_DIR / 'model.onnx'\n"
            "META_OUT_PATH = OUTPUT_DIR / 'model_meta.json'\n"
            "EVAL_OUT_PATH = OUTPUT_DIR / 'eval_report.json'\n"
            "\n"
            "try:\n"
            "    from python_trainer.training.calibrator import ThresholdCalibrator\n"
            "    from python_trainer.training.exporter import export_model_bundle\n"
            "\n"
            "    best_ckpt = BEST_CKPT_PATH if BEST_CKPT_PATH.is_file() else LAST_CKPT_PATH\n"
            "    if not best_ckpt.is_file():\n"
            "        raise FileNotFoundError(f'No trained checkpoint found in {CHECKPOINTS_DIR}')\n"
            "\n"
            "    ckpt_state = torch.load(best_ckpt, map_location=device, weights_only=True)\n"
            "    calibrator = ThresholdCalibrator()\n"
            "    calibration_result = calibrator.calibrate(\n"
            "        checkpoint_state=ckpt_state,\n"
            "        dataset_dir=WORK_DIR / 'dataset',\n"
            "        config=train_cfg,\n"
            "        device=str(device),\n"
            "    )\n"
            "\n"
            "    eval_report = export_model_bundle(\n"
            "        checkpoint_path=best_ckpt,\n"
            "        calibration=calibration_result,\n"
            "        onnx_path=ONNX_OUT_PATH,\n"
            "        meta_path=META_OUT_PATH,\n"
            "        eval_report_path=EVAL_OUT_PATH,\n"
            "        config=train_cfg,\n"
            "    )\n"
            "    if best_ckpt.is_file():\n"
            "        shutil.copy2(best_ckpt, OUTPUT_DIR / 'best.pt')\n"
            "\n"
            "    if not ONNX_OUT_PATH.is_file() or not META_OUT_PATH.is_file():\n"
            "        raise RuntimeError('Export finished without producing model.onnx and model_meta.json.')\n"
            "\n"
            "    if not EVAL_OUT_PATH.is_file():\n"
            "        atomic_write_text(EVAL_OUT_PATH, json.dumps(eval_report or {}, indent=2))\n"
            "\n"
            "    done_payload = json.dumps({\n"
            "        'job_id': JOB_ID,\n"
            "        'status': 'SUCCEEDED',\n"
            "        'artifacts': ['model.onnx', 'model_meta.json', 'eval_report.json', 'best.pt'],\n"
            "    }, indent=2)\n"
            "    atomic_write_text(DONE_FLAG_PATH, done_payload)\n"
            "    print(f'Export complete. Atomic flag written: {DONE_FLAG_PATH}')\n"
            "except Exception as exc:\n"
            "    atomic_write_text(ERROR_FLAG_PATH, f'Calibration/Export failed: {exc}\\n{traceback.format_exc()}')\n"
            "    raise\n"
        )

        nb = nbf.new_notebook(
            cells=[
                nbf.new_markdown_cell(cell_1_md),
                nbf.new_code_cell(cell_2_code),
                nbf.new_code_cell(cell_3_code),
                nbf.new_code_cell(cell_4_code),
                nbf.new_code_cell(cell_5_code),
                nbf.new_code_cell(cell_6_code),
            ],
            metadata={
                "colab": {
                    "name": self.notebook_name,
                    "provenance": [],
                    "gpuType": "T4",
                },
                "accelerator": "GPU",
                "kernelspec": {
                    "display_name": "Python 3",
                    "language": "python",
                    "name": "python3",
                },
                "language_info": {
                    "name": "python",
                },
            },
        )
        nbformat.validate(nb)
        return nb

    def prepare_bundle(self, spec: RemoteJobSpec, work_dir: Path) -> Path:
        """Package dataset, ``b2_model`` & ``training`` sources, and config into ``job_bundle.zip``,
        and generate the companion ``b2_colab_train.ipynb`` notebook in ``work_dir``.
        """
        safe_job_id = sanitize_job_id(spec.job_id)
        work_root = Path(work_dir).resolve()
        work_root.mkdir(parents=True, exist_ok=True)

        bundle_path = _ensure_within_dir(
            work_root / "job_bundle.zip",
            work_root,
            label="Bundle path",
        )
        notebook_path = _ensure_within_dir(
            work_root / self.notebook_name,
            work_root,
            label="Notebook path",
        )

        dataset_dir = Path(spec.dataset_dir)
        if not dataset_dir.is_dir():
            raise FileNotFoundError(f"Dataset directory does not exist: {dataset_dir}")

        trainer_pkg_root = Path(__file__).resolve().parents[1]
        b2_model_dir = trainer_pkg_root / "b2_model"
        training_dir = trainer_pkg_root / "training"
        config_path_raw = getattr(spec, "config_path", None)
        config_path = Path(config_path_raw) if config_path_raw is not None else None
        config_relpath = "config/train_config.yaml"

        tmp_zip: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=work_root,
                prefix=".job_bundle.",
                suffix=".zip.tmp",
                delete=False,
            ) as tmp_handle:
                tmp_zip = Path(tmp_handle.name)

            with zipfile.ZipFile(tmp_zip, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
                _add_directory_to_zip(zf, dataset_dir, "dataset")

                init_file = trainer_pkg_root / "__init__.py"
                if init_file.is_file() and not init_file.is_symlink():
                    zf.write(init_file, arcname="python_trainer/__init__.py")
                else:
                    zf.writestr("python_trainer/__init__.py", "")

                if b2_model_dir.is_dir():
                    _add_directory_to_zip(zf, b2_model_dir, "python_trainer/b2_model")
                if training_dir.is_dir():
                    _add_directory_to_zip(zf, training_dir, "python_trainer/training")

                if config_path is not None:
                    if not config_path.is_file() or config_path.is_symlink():
                        raise FileNotFoundError(f"Config file does not exist: {config_path}")
                    config_relpath = f"config/{config_path.name}"
                    zf.write(config_path, arcname=config_relpath)

                manifest = {
                    "job_id": safe_job_id,
                    "config_relpath": config_relpath,
                    "epochs": getattr(spec, "epochs", None),
                    "batch_size": getattr(spec, "batch_size", None),
                }
                zf.writestr("job_spec.json", json.dumps(manifest, indent=2))

            tmp_zip.replace(bundle_path)
        except BaseException:
            if tmp_zip is not None:
                tmp_zip.unlink(missing_ok=True)
            raise

        nb = self.generate_notebook(spec, self._job_drive_subpath(safe_job_id))
        nb_bytes = nbformat.writes(nb).encode("utf-8")
        _atomic_write_bytes(notebook_path, nb_bytes)
        return bundle_path

    def submit_job(self, bundle_path: Path, spec: RemoteJobSpec) -> str:
        """Stage ``job_bundle.zip`` and notebook into Drive sync dir and optionally trigger REST."""
        src_bundle = Path(bundle_path)
        if not src_bundle.is_file() or src_bundle.is_symlink():
            raise FileNotFoundError(f"Bundle file does not exist: {src_bundle}")

        safe_job_id, job_dir = self._resolve_job_dir(spec.job_id)
        output_dir = job_dir / "output"
        checkpoints_dir = job_dir / "checkpoints"
        job_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)
        checkpoints_dir.mkdir(parents=True, exist_ok=True)

        dest_bundle = _atomic_copy_file(src_bundle, job_dir / "job_bundle.zip", job_dir)

        src_notebook = src_bundle.parent / self.notebook_name
        if src_notebook.is_file() and not src_notebook.is_symlink():
            dest_notebook = _atomic_copy_file(src_notebook, job_dir / self.notebook_name, job_dir)
        else:
            nb = self.generate_notebook(spec, self._job_drive_subpath(safe_job_id))
            dest_notebook = _atomic_write_bytes(
                job_dir / self.notebook_name,
                nbformat.writes(nb).encode("utf-8"),
            )

        rest_url = os.environ.get(self.rest_endpoint_url_env, "").strip()
        if rest_url:
            validated_url = validate_url(rest_url, allow_http=False)
            api_token = os.environ.get(self.api_token_env, "").strip()
            headers = {"Content-Type": "application/json"}
            if api_token:
                headers["Authorization"] = f"Bearer {api_token}"

            payload = {
                "job_id": safe_job_id,
                "drive_subpath": self._job_drive_subpath(safe_job_id),
                "bundle_name": dest_bundle.name,
                "notebook_name": dest_notebook.name,
            }
            client = self._http_session if self._http_session is not None else requests
            try:
                with client.post(
                    validated_url,
                    json=payload,
                    headers=headers,
                    timeout=self.http_timeout,
                    allow_redirects=False,
                ) as response:
                    status_code = int(response.status_code)
                    body_preview = getattr(response, "text", "")[:256]
            except Exception as exc:
                safe_msg = self._redact(
                    f"Failed to submit Colab job {safe_job_id!r} to REST endpoint: {exc}",
                    extra_secrets=(api_token,),
                )
                logger.error("%s", safe_msg)
                raise RuntimeError(safe_msg) from None

            if status_code < 200 or status_code >= 300:
                safe_msg = self._redact(
                    f"Colab REST trigger rejected job {safe_job_id!r} "
                    f"(HTTP {status_code}): {body_preview}",
                    extra_secrets=(api_token,),
                )
                logger.error("%s", safe_msg)
                raise RuntimeError(safe_msg)

            logger.info(
                "%s",
                self._redact(
                    f"Triggered Colab job {safe_job_id!r} via HTTPS REST endpoint.",
                    extra_secrets=(api_token,),
                ),
            )
        else:
            notice = self._redact(
                f"[ColabRemoteTrainer] Staged job {safe_job_id!r} at {job_dir}. "
                f"Open {dest_notebook.name} in Google Colab and run all cells."
            )
            logger.info("%s", notice)
            print(notice)

        return safe_job_id

    def poll_status(self, remote_job_id: str) -> RemoteJobStatus:
        """Poll job execution state from Google Drive sync flags and checkpoints."""
        _safe_job_id, job_dir = self._resolve_job_dir(remote_job_id)
        output_dir = job_dir / "output"
        checkpoints_dir = job_dir / "checkpoints"

        if (output_dir / self.error_flag_file).is_file():
            return RemoteJobStatus.FAILED

        if (
            (output_dir / self.done_flag_file).is_file()
            and (output_dir / "model.onnx").is_file()
            and (output_dir / "model_meta.json").is_file()
        ):
            return RemoteJobStatus.SUCCEEDED

        if (checkpoints_dir / "last.pt").is_file():
            return RemoteJobStatus.RUNNING

        return RemoteJobStatus.PENDING

    def fetch_artifacts(self, remote_job_id: str, output_dir: Path) -> RemoteArtifacts:
        """Copy exported artifacts from Drive sync directory into ``output_dir`` safely."""
        safe_job_id, job_dir = self._resolve_job_dir(remote_job_id)
        remote_output_dir = job_dir / "output"
        remote_checkpoints_dir = job_dir / "checkpoints"

        dest_root = Path(output_dir).resolve()
        dest_root.mkdir(parents=True, exist_ok=True)

        onnx_src = remote_output_dir / "model.onnx"
        meta_src = remote_output_dir / "model_meta.json"
        if not onnx_src.is_file() or not meta_src.is_file():
            raise FileNotFoundError(
                f"Required artifacts model.onnx and model_meta.json not found in {remote_output_dir}"
            )

        onnx_dest = _atomic_copy_file(onnx_src, dest_root / "model.onnx", dest_root)
        meta_dest = _atomic_copy_file(meta_src, dest_root / "model_meta.json", dest_root)

        best_dest: Path | None = None
        for candidate in (remote_output_dir / "best.pt", remote_checkpoints_dir / "best.pt"):
            if candidate.is_file() and not candidate.is_symlink():
                best_dest = _atomic_copy_file(candidate, dest_root / "best.pt", dest_root)
                break

        eval_dest: Path | None = None
        eval_src = remote_output_dir / "eval_report.json"
        if eval_src.is_file() and not eval_src.is_symlink():
            eval_dest = _atomic_copy_file(eval_src, dest_root / "eval_report.json", dest_root)

        return _build_remote_artifacts(
            remote_job_id=safe_job_id,
            output_dir=dest_root,
            onnx_path=onnx_dest,
            meta_path=meta_dest,
            checkpoint_path=best_dest,
            eval_report_path=eval_dest,
        )

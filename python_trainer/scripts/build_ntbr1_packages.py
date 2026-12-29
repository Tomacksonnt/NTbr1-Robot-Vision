"""Build cloud training packages and guides for NTbr1 (Colab & Kaggle T4x2)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any
import zipfile

import nbformat
from nbformat import v4 as nbf

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from python_trainer.remote.base import is_forbidden_secret_file

__all__ = ["build_packages", "main"]

_DEFAULT_OUTPUT_DIR = _REPO_ROOT / "dist" / "ntbr1_cloud"

_SKIP_DIR_NAMES = frozenset({"__pycache__", ".pytest_cache", ".git", ".mypy_cache"})
_SKIP_FILE_SUFFIXES = (".pyc", ".pyo")

_SAFE_EXTRACT_ZIP_CODE = '''def safe_extract_zip(
    archive_path: Path,
    target_dir: Path,
    *,
    max_bytes: int = 512 * 1024 * 1024,
    max_files: int = 5000,
) -> list[Path]:
    """Safely extract a zip archive with Zip-Slip, symlink, and size/count guards."""
    target_root = target_dir.resolve()
    target_root.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    total_bytes = 0
    entry_count = 0
    chunk_size = 65536

    with zipfile.ZipFile(archive_path, mode="r") as zf:
        for info in zf.infolist():
            name = info.filename
            if (
                not name
                or "\\x00" in name
                or ":" in name
                or "\\\\\\\\" in name
                or name.startswith(("/", "\\\\"))
            ):
                raise ValueError(f"Unsafe archive member path: {name!r}")
            if PurePosixPath(name).is_absolute() or PureWindowsPath(name).is_absolute():
                raise ValueError(f"Absolute archive member path rejected: {name!r}")

            raw_parts = [p for p in re.split(r"[\\\\/]+", name) if p]
            if any(p == ".." for p in raw_parts):
                raise ValueError(f"Zip-Slip traversal rejected: {name!r}")

            mode = (info.external_attr >> 16) & 0xFFFF
            ftype = stat.S_IFMT(mode)
            if ftype not in (0, stat.S_IFREG, stat.S_IFDIR):
                raise ValueError(f"Disallowed symlink or special entry rejected: {name!r}")

            clean_parts = [p for p in raw_parts if p != "."]
            if not clean_parts:
                continue

            entry_count += 1
            if entry_count > max_files:
                raise ValueError(f"Archive exceeds maximum entry count ({max_files}).")

            probe = target_root
            for part in clean_parts:
                probe = probe / part
                if probe.is_symlink():
                    raise ValueError(f"Refusing to extract through symlink: {probe}")

            dest = target_root.joinpath(*clean_parts).resolve()
            if not dest.is_relative_to(target_root):
                raise ValueError(f"Archive entry escapes target_dir: {name!r}")

            if info.is_dir() or ftype == stat.S_IFDIR:
                dest.mkdir(parents=True, exist_ok=True)
                continue

            if len(extracted) + 1 > max_files:
                raise ValueError(f"Archive exceeds maximum file count ({max_files}).")
            if info.file_size < 0:
                raise ValueError(f"Archive entry has negative size: {name!r}")
            if dest.exists() and (dest.is_dir() or dest.is_symlink()):
                raise ValueError(f"Refusing to overwrite directory or symlink: {dest}")

            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = dest.with_name(f".{dest.name}.part")
            try:
                with zf.open(info, mode="r") as src, tmp_path.open("wb") as dst:
                    while True:
                        chunk = src.read(chunk_size)
                        if not chunk:
                            break
                        total_bytes += len(chunk)
                        if total_bytes > max_bytes:
                            raise ValueError(
                                f"Archive exceeds maximum decompressed bytes ({max_bytes})."
                            )
                        dst.write(chunk)
                    dst.flush()
                os.replace(tmp_path, dest)
            except BaseException:
                if tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)
                raise

            extracted.append(dest)

    return extracted'''


def _atomic_write_bytes(dest: Path, data: bytes) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (dest.is_dir() or dest.is_symlink()):
        raise ValueError(f"Refusing to overwrite directory or symlink at {dest}")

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
        os.replace(tmp_path, dest)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return dest


def _atomic_write_text(dest: Path, text: str) -> Path:
    return _atomic_write_bytes(dest, text.encode("utf-8"))


def _should_skip_file(file_path: Path) -> bool:
    name = file_path.name
    if any(part in _SKIP_DIR_NAMES for part in file_path.parts):
        return True
    if name.endswith(_SKIP_FILE_SUFFIXES):
        return True
    if file_path.is_symlink() or not file_path.is_file():
        return True
    if is_forbidden_secret_file(file_path):
        return True
    return False


def _add_file_to_zip(zf: zipfile.ZipFile, src_file: Path, arcname: str) -> int:
    if _should_skip_file(src_file):
        return 0
    zf.write(src_file, arcname=arcname)
    return 1


def _add_dir_to_zip(zf: zipfile.ZipFile, src_dir: Path, arc_prefix: str) -> int:
    if src_dir.is_symlink() or not src_dir.is_dir():
        raise FileNotFoundError(f"Required package directory not found: {src_dir}")

    added = 0
    for root, dirs, files in os.walk(src_dir, followlinks=False):
        root_path = Path(root)
        dirs[:] = sorted(
            d
            for d in dirs
            if d not in _SKIP_DIR_NAMES and not (root_path / d).is_symlink()
        )
        for filename in sorted(files):
            file_path = root_path / filename
            if _should_skip_file(file_path):
                continue
            rel = file_path.relative_to(src_dir).as_posix()
            arcname = f"{arc_prefix.rstrip('/')}/{rel}" if arc_prefix else rel
            zf.write(file_path, arcname=arcname)
            added += 1
    return added


def _build_code_bundle(repo_root: Path, bundle_path: Path) -> Path:
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=bundle_path.parent,
            prefix=f".{bundle_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_zip = Path(handle.name)

        with zipfile.ZipFile(tmp_zip, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            preset_file = repo_root / "configs" / "presets" / "ntbr1_coco80.yaml"
            if not preset_file.is_file():
                raise FileNotFoundError(f"Missing preset file: {preset_file}")
            _add_file_to_zip(zf, preset_file, "configs/presets/ntbr1_coco80.yaml")

            models_dir = repo_root / "configs" / "models"
            model_yamls = sorted(models_dir.glob("b2net_*.yaml"))
            if not model_yamls:
                raise FileNotFoundError(f"No b2net_*.yaml files found in {models_dir}")
            for model_yaml in model_yamls:
                _add_file_to_zip(
                    zf, model_yaml, f"configs/models/{model_yaml.name}"
                )

            schemas_dir = repo_root / "schemas"
            schema_files = sorted(schemas_dir.glob("*.json"))
            if not schema_files:
                raise FileNotFoundError(f"No schema *.json files found in {schemas_dir}")
            for schema_file in schema_files:
                _add_file_to_zip(zf, schema_file, f"schemas/{schema_file.name}")

            trainer_init = repo_root / "python_trainer" / "__init__.py"
            if not trainer_init.is_file():
                raise FileNotFoundError(f"Missing package init: {trainer_init}")
            _add_file_to_zip(zf, trainer_init, "python_trainer/__init__.py")

            for subpkg in ("b2_model", "training", "remote", "auto_dataset"):
                _add_dir_to_zip(
                    zf,
                    repo_root / "python_trainer" / subpkg,
                    f"python_trainer/{subpkg}",
                )

        os.replace(tmp_zip, bundle_path)
    except BaseException:
        if tmp_zip is not None:
            tmp_zip.unlink(missing_ok=True)
        raise

    return bundle_path


def _build_colab_notebook() -> nbformat.NotebookNode:
    cell_md = (
        "# NTbr1 — 80-Class MS COCO 2017 Training on Google Colab\n\n"
        "Notebook này huấn luyện mô hình **NTbr1** (`B2-Net-S`, `640x640`, 80 lớp MS COCO) "
        "với lấy mẫu cân bằng 1/2 MS COCO 2017 (`seed=20261228`), tự động resume qua Google Drive "
        "và hỗ trợ cross-resume với **Kaggle T4x2**.\n\n"
        "## Hướng dẫn nhanh\n"
        "1. Chọn **Runtime -> Change runtime type -> T4 GPU / L4 GPU / A100 GPU**.\n"
        "2. Tải `NTbr1_code_bundle.zip` lên Google Drive tại "
        "`MyDrive/ntbr1_cloud/NTbr1_code_bundle.zip` (hoặc `/content/NTbr1_code_bundle.zip`).\n"
        "3. Chạy tuần tự các cell (hoặc **Runtime -> Run all**).\n"
        "4. Nếu hết phiên 11h, chỉ cần chạy lại từ đầu — notebook tự tìm `NTbr1_last.pt` trên Drive để resume.\n"
    )

    cell_deps = (
        "import shutil\n"
        "import subprocess\n"
        "import sys\n"
        "import torch\n"
        "\n"
        "print('PyTorch:', torch.__version__, '| CUDA available:', torch.cuda.is_available())\n"
        "if torch.cuda.is_available():\n"
        "    for idx in range(torch.cuda.device_count()):\n"
        "        props = torch.cuda.get_device_properties(idx)\n"
        "        print(f'  GPU {idx}: {props.name} ({props.total_memory / (1024 ** 3):.1f} GiB)')\n"
        "else:\n"
        "    print('WARNING: CUDA GPU not detected. Switch Colab runtime to GPU.')\n"
        "\n"
        "if shutil.which('aria2c') is None:\n"
        "    subprocess.check_call(['apt-get', 'update', '-qq'])\n"
        "    subprocess.check_call(['apt-get', 'install', '-y', '-qq', 'aria2'])\n"
        "else:\n"
        "    print('aria2c already installed.')\n"
        "\n"
        "REQUIRED_PACKAGES = ['onnx', 'onnxruntime', 'jsonschema', 'pyyaml', 'tqdm']\n"
        "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', *REQUIRED_PACKAGES])\n"
        "print('Dependencies ready:', ', '.join(REQUIRED_PACKAGES))\n"
    )

    cell_drive = (
        "from pathlib import Path\n"
        "from google.colab import drive\n"
        "\n"
        "DRIVE_MOUNT = Path('/content/drive')\n"
        "drive.mount(str(DRIVE_MOUNT))\n"
        "\n"
        "DRIVE_ROOT = DRIVE_MOUNT / 'MyDrive' / 'ntbr1_cloud'\n"
        "DRIVE_CKPT_DIR = DRIVE_ROOT / 'checkpoints'\n"
        "DRIVE_OUT_DIR = DRIVE_ROOT / 'output'\n"
        "WORK_DIR = Path('/content/ntbr1_work')\n"
        "CODE_DIR = WORK_DIR / 'code'\n"
        "LOCAL_CKPT_DIR = WORK_DIR / 'checkpoints'\n"
        "LOCAL_OUT_DIR = WORK_DIR / 'output'\n"
        "COCO_DIR = Path('/content/coco2017')\n"
        "\n"
        "for path in (DRIVE_ROOT, DRIVE_CKPT_DIR, DRIVE_OUT_DIR, WORK_DIR, CODE_DIR, LOCAL_CKPT_DIR, LOCAL_OUT_DIR, COCO_DIR):\n"
        "    path.mkdir(parents=True, exist_ok=True)\n"
        "\n"
        "BUNDLE_CANDIDATES = [\n"
        "    DRIVE_ROOT / 'NTbr1_code_bundle.zip',\n"
        "    Path('/content/NTbr1_code_bundle.zip'),\n"
        "]\n"
        "CODE_BUNDLE_PATH = next((p for p in BUNDLE_CANDIDATES if p.is_file()), None)\n"
        "if CODE_BUNDLE_PATH is None:\n"
        "    raise FileNotFoundError(\n"
        "        f'NTbr1_code_bundle.zip not found. Upload it to {DRIVE_ROOT / \"NTbr1_code_bundle.zip\"}'\n"
        "    )\n"
        "\n"
        "print('Using code bundle:', CODE_BUNDLE_PATH)\n"
        "print('Drive checkpoints dir:', DRIVE_CKPT_DIR)\n"
        "print('COCO directory:', COCO_DIR)\n"
    )

    cell_extract_helper = (
        "import os\n"
        "import re\n"
        "import stat\n"
        "import sys\n"
        "import zipfile\n"
        "from pathlib import Path, PurePosixPath, PureWindowsPath\n"
        "\n"
        f"{_SAFE_EXTRACT_ZIP_CODE}\n"
        "\n"
        "extracted_code = safe_extract_zip(\n"
        "    CODE_BUNDLE_PATH,\n"
        "    CODE_DIR,\n"
        "    max_bytes=512 * 1024 * 1024,\n"
        "    max_files=5000,\n"
        ")\n"
        "if str(CODE_DIR) not in sys.path:\n"
        "    sys.path.insert(0, str(CODE_DIR))\n"
        "\n"
        "import python_trainer.remote.base  # noqa: E402\n"
        "import python_trainer.training.ntbr1_coco  # noqa: E402\n"
        "print(f'Extracted {len(extracted_code)} code files into {CODE_DIR}')\n"
    )

    cell_coco = (
        "import subprocess\n"
        "from pathlib import Path\n"
        "\n"
        "COCO_URLS = {\n"
        "    'train2017.zip': 'http://images.cocodataset.org/zips/train2017.zip',\n"
        "    'val2017.zip': 'http://images.cocodataset.org/zips/val2017.zip',\n"
        "    'annotations_trainval2017.zip': 'http://images.cocodataset.org/annotations/annotations_trainval2017.zip',\n"
        "}\n"
        "ZIPS_DIR = COCO_DIR / 'zips'\n"
        "ZIPS_DIR.mkdir(parents=True, exist_ok=True)\n"
        "\n"
        "for zip_name, url in COCO_URLS.items():\n"
        "    dest_zip = ZIPS_DIR / zip_name\n"
        "    if not dest_zip.is_file():\n"
        "        print(f'Downloading {zip_name} via aria2c...')\n"
        "        subprocess.check_call([\n"
        "            'aria2c',\n"
        "            '-x', '16',\n"
        "            '-s', '16',\n"
        "            '-k', '1M',\n"
        "            '-c',\n"
        "            '-d', str(ZIPS_DIR),\n"
        "            '-o', zip_name,\n"
        "            url,\n"
        "        ])\n"
        "    else:\n"
        "        print(f'Found cached zip: {dest_zip}')\n"
        "\n"
        "expected_markers = [\n"
        "    COCO_DIR / 'train2017',\n"
        "    COCO_DIR / 'val2017',\n"
        "    COCO_DIR / 'annotations' / 'instances_train2017.json',\n"
        "    COCO_DIR / 'annotations' / 'instances_val2017.json',\n"
        "]\n"
        "if not all(m.exists() for m in expected_markers):\n"
        "    for zip_name in COCO_URLS:\n"
        "        zip_path = ZIPS_DIR / zip_name\n"
        "        print(f'Safely extracting {zip_name} to {COCO_DIR}...')\n"
        "        safe_extract_zip(\n"
        "            zip_path,\n"
        "            COCO_DIR,\n"
        "            max_bytes=32 * (1024 ** 3),\n"
        "            max_files=250_000,\n"
        "        )\n"
        "else:\n"
        "    print('COCO 2017 already extracted under', COCO_DIR)\n"
    )

    cell_train = (
        "import json\n"
        "import os\n"
        "import shutil\n"
        "from pathlib import Path\n"
        "import yaml\n"
        "from python_trainer.training.ntbr1_coco import discover_resume_checkpoint, run_ntbr1_session\n"
        "\n"
        "PRESET_PATH = CODE_DIR / 'configs' / 'presets' / 'ntbr1_coco80.yaml'\n"
        "preset_cfg = yaml.safe_load(PRESET_PATH.read_text(encoding='utf-8'))\n"
        "print('Loaded preset model_name:', preset_cfg.get('model_name'))\n"
        "\n"
        "resume_ckpt = discover_resume_checkpoint(\n"
        "    'auto',\n"
        "    LOCAL_CKPT_DIR,\n"
        "    extra_search_roots=[DRIVE_CKPT_DIR, DRIVE_ROOT],\n"
        ")\n"
        "print('Discovered resume checkpoint:', resume_ckpt)\n"
        "\n"
        "summary = run_ntbr1_session(\n"
        "    preset_path=PRESET_PATH,\n"
        "    train_annotations=COCO_DIR / 'annotations' / 'instances_train2017.json',\n"
        "    train_images_dir=COCO_DIR / 'train2017',\n"
        "    val_annotations=COCO_DIR / 'annotations' / 'instances_val2017.json',\n"
        "    val_images_dir=COCO_DIR / 'val2017',\n"
        "    output_dir=LOCAL_OUT_DIR,\n"
        "    checkpoints_dir=LOCAL_CKPT_DIR,\n"
        "    mirror_checkpoints_dir=DRIVE_CKPT_DIR,\n"
        "    mirror_output_dir=DRIVE_OUT_DIR,\n"
        "    scale='s',\n"
        "    batch_size_per_gpu=40,\n"
        "    max_session_hours=11.0,\n"
        "    resume=str(resume_ckpt) if resume_ckpt is not None else 'auto',\n"
        "    extra_resume_roots=[DRIVE_CKPT_DIR, DRIVE_ROOT],\n"
        "    num_workers=2,\n"
        ")\n"
        "\n"
        "def atomic_copy(src: Path, dst: Path) -> None:\n"
        "    if not src.is_file() or src.is_symlink():\n"
        "        return\n"
        "    dst.parent.mkdir(parents=True, exist_ok=True)\n"
        "    tmp = dst.with_name(f'.{dst.name}.tmp')\n"
        "    shutil.copy2(src, tmp)\n"
        "    os.replace(tmp, dst)\n"
        "\n"
        "for ckpt_name in ('NTbr1_last.pt', 'NTbr1_best.pt'):\n"
        "    atomic_copy(LOCAL_CKPT_DIR / ckpt_name, DRIVE_CKPT_DIR / ckpt_name)\n"
        "for out_name in ('NTbr1_progress.json', 'NTbr1.onnx', 'NTbr1_meta.json'):\n"
        "    atomic_copy(LOCAL_OUT_DIR / out_name, DRIVE_OUT_DIR / out_name)\n"
        "\n"
        "print('Synced artifacts back to Drive:', DRIVE_ROOT)\n"
        "print(json.dumps(summary, indent=2))\n"
    )

    nb = nbf.new_notebook(
        cells=[
            nbf.new_markdown_cell(cell_md),
            nbf.new_code_cell(cell_deps),
            nbf.new_code_cell(cell_drive),
            nbf.new_code_cell(cell_extract_helper),
            nbf.new_code_cell(cell_coco),
            nbf.new_code_cell(cell_train),
        ],
        metadata={
            "colab": {
                "name": "NTbr1_Colab_Train.ipynb",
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
    nbformat.validate(nb, version=4)
    return nb


def _build_kaggle_kernel_script() -> str:
    return f'''"""Kaggle T4x2 training kernel for NTbr1 80-class MS COCO."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import stat
import subprocess
import sys
import zipfile

import torch
import yaml

WORK_ROOT = Path("/kaggle/working")
CODE_DIR = WORK_ROOT / "code"
CHECKPOINTS_DIR = WORK_ROOT / "checkpoints"
INPUT_ROOT = Path("/kaggle/input")
REQUIRE_RESUME = False
EXPECTED_RESUME_EPOCH = -1

{_SAFE_EXTRACT_ZIP_CODE}


def ensure_dependencies() -> None:
    required = ["onnx", "onnxruntime", "jsonschema", "yaml", "tqdm"]
    pip_names = {{
        "onnx": "onnx",
        "onnxruntime": "onnxruntime",
        "jsonschema": "jsonschema",
        "yaml": "pyyaml",
        "tqdm": "tqdm",
    }}
    missing = [
        pip_names[mod]
        for mod in required
        if importlib.util.find_spec(mod) is None
    ]
    if missing:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


_PRUNE_WALK_DIRS = frozenset(
    {"train2017", "val2017", "test2017", "unlabeled2017", "__pycache__", ".git"}
)


def _walk_named_files(root: Path, target_name: str, max_depth: int = 6) -> list[Path]:
    if not root.exists() or not root.is_dir():
        return []
    matches: list[Path] = []
    visited: set[str] = {{os.path.realpath(str(root))}}
    base_len = len(root.parts)
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        cur = Path(dirpath)
        if len(cur.parts) - base_len >= max_depth:
            dirnames[:] = []
        else:
            kept: list[str] = []
            for d in sorted(dirnames):
                if d in _PRUNE_WALK_DIRS:
                    continue
                real = os.path.realpath(os.path.join(dirpath, d))
                if real in visited:
                    continue
                visited.add(real)
                kept.append(d)
            dirnames[:] = kept
        if target_name in filenames:
            cand = cur / target_name
            if not cand.is_symlink() and cand.is_file():
                matches.append(cand)
    return matches


def _walk_named_dirs(root: Path, target_name: str, max_depth: int = 6) -> list[Path]:
    if not root.exists() or not root.is_dir():
        return []
    matches: list[Path] = []
    visited: set[str] = {{os.path.realpath(str(root))}}
    base_len = len(root.parts)
    for dirpath, dirnames, _filenames in os.walk(root, followlinks=True):
        cur = Path(dirpath)
        if target_name in dirnames:
            cand = cur / target_name
            if cand.is_dir():
                matches.append(cand)
        if len(cur.parts) - base_len >= max_depth:
            dirnames[:] = []
        else:
            kept: list[str] = []
            for d in sorted(dirnames):
                if d in _PRUNE_WALK_DIRS:
                    continue
                real = os.path.realpath(os.path.join(dirpath, d))
                if real in visited:
                    continue
                visited.add(real)
                kept.append(d)
            dirnames[:] = kept
    return matches


def setup_code_bundle() -> Path:
    CODE_DIR.mkdir(parents=True, exist_ok=True)
    bundle_candidates = _walk_named_files(INPUT_ROOT, "NTbr1_code_bundle.zip", max_depth=6)
    local_bundle = WORK_ROOT / "NTbr1_code_bundle.zip"
    if local_bundle.is_file() and not local_bundle.is_symlink():
        bundle_candidates.insert(0, local_bundle)

    if bundle_candidates:
        bundle_path = bundle_candidates[0]
        extracted = safe_extract_zip(
            bundle_path,
            CODE_DIR,
            max_bytes=512 * 1024 * 1024,
            max_files=5000,
        )
        print(f"Extracted {{len(extracted)}} files from {{bundle_path}} into {{CODE_DIR}}", flush=True)
        if str(CODE_DIR) not in sys.path:
            sys.path.insert(0, str(CODE_DIR))
        return CODE_DIR

    for candidate in _walk_named_files(INPUT_ROOT, "ntbr1_coco.py", max_depth=6):
        if candidate.is_symlink():
            continue
        pkg_root = candidate.parents[2]
        if (pkg_root / "configs" / "presets" / "ntbr1_coco80.yaml").is_file():
            if str(pkg_root) not in sys.path:
                sys.path.insert(0, str(pkg_root))
            print(f"Using pre-extracted code directory: {{pkg_root}}", flush=True)
            return pkg_root

    if (WORK_ROOT / "python_trainer" / "training" / "ntbr1_coco.py").is_file():
        if str(WORK_ROOT) not in sys.path:
            sys.path.insert(0, str(WORK_ROOT))
        return WORK_ROOT

    raise FileNotFoundError(
        "NTbr1_code_bundle.zip (or extracted python_trainer/) not found under /kaggle/input or /kaggle/working."
    )


def discover_coco2017_paths(search_root: Path = INPUT_ROOT) -> dict[str, Path]:
    train_json_candidates = _walk_named_files(search_root, "instances_train2017.json", max_depth=6)
    val_json_candidates = _walk_named_files(search_root, "instances_val2017.json", max_depth=6)
    if not train_json_candidates:
        raise FileNotFoundError(f"Could not find instances_train2017.json under {{search_root}}")

    train_json = train_json_candidates[0]
    val_json = val_json_candidates[0] if val_json_candidates else None

    def _find_split_dir(split_name: str, anchor: Path | None) -> Path | None:
        search_bases: list[Path] = []
        if anchor is not None:
            search_bases.extend([anchor.parent.parent, anchor.parent])
        search_bases.append(search_root)
        for base in search_bases:
            direct = base / split_name
            if direct.is_dir():
                nested = direct / split_name
                if nested.is_dir():
                    return nested
                return direct
        for candidate in _walk_named_dirs(search_root, split_name, max_depth=6):
            nested = candidate / split_name
            if nested.is_dir():
                return nested
            return candidate
        return None

    train_images_dir = _find_split_dir("train2017", train_json)
    if train_images_dir is None:
        raise FileNotFoundError(f"Could not find train2017 images directory under {{search_root}}")
    val_images_dir = _find_split_dir("val2017", val_json)

    return {{
        "train_annotations": train_json,
        "train_images_dir": train_images_dir,
        "val_annotations": val_json,
        "val_images_dir": val_images_dir,
    }}


def main() -> dict[str, object]:
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    ensure_dependencies()
    code_root = setup_code_bundle()

    from python_trainer.training.ntbr1_coco import (  # noqa: E402
        discover_resume_checkpoint,
        run_ntbr1_session,
    )

    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    print(f"PyTorch: {{torch.__version__}} | GPUs detected: {{gpu_count}}")
    for idx in range(gpu_count):
        props = torch.cuda.get_device_properties(idx)
        print(f"  GPU {{idx}}: {{props.name}} ({{props.total_memory / (1024 ** 3):.1f}} GiB)")

    preset_path = code_root / "configs" / "presets" / "ntbr1_coco80.yaml"
    preset_cfg = yaml.safe_load(preset_path.read_text(encoding="utf-8"))
    print("Loaded preset model_name:", preset_cfg.get("model_name"))

    coco_paths = discover_coco2017_paths(INPUT_ROOT)
    print("COCO paths:", {{k: str(v) if v is not None else None for k, v in coco_paths.items()}})

    resume_ckpt = discover_resume_checkpoint(
        "auto",
        CHECKPOINTS_DIR,
        extra_search_roots=[INPUT_ROOT, WORK_ROOT],
    )
    if resume_ckpt is not None:
        ckpt_meta = torch.load(str(resume_ckpt), map_location="cpu", weights_only=True)
        found_epoch = int(ckpt_meta.get("epoch", -1))
        if EXPECTED_RESUME_EPOCH >= 0 and found_epoch < EXPECTED_RESUME_EPOCH:
            raise RuntimeError(
                f"Resume checkpoint {{resume_ckpt}} has epoch={{found_epoch}} < "
                f"expected {{EXPECTED_RESUME_EPOCH}}. Aborting to prevent stale resume."
            )
        print(
            f"Resuming from {{resume_ckpt}} (epoch={{found_epoch}}, "
            f"subset_sha256={{ckpt_meta.get('subset_sha256')}})",
            flush=True,
        )
    else:
        if REQUIRE_RESUME:
            raise RuntimeError(
                "REQUIRE_RESUME=True but no NTbr1_last.pt was found under /kaggle/input or /kaggle/working. "
                "Aborting immediately to avoid restarting from epoch 0."
            )
        print("No prior NTbr1_last.pt found; starting fresh training session.", flush=True)

    summary = run_ntbr1_session(
        preset_path=preset_path,
        train_annotations=coco_paths["train_annotations"],
        train_images_dir=coco_paths["train_images_dir"],
        val_annotations=coco_paths["val_annotations"],
        val_images_dir=coco_paths["val_images_dir"],
        output_dir=WORK_ROOT,
        checkpoints_dir=CHECKPOINTS_DIR,
        scale="s",
        batch_size_per_gpu=40,
        max_session_hours=11.0,
        resume=str(resume_ckpt) if resume_ckpt is not None else "auto",
        extra_resume_roots=[INPUT_ROOT, WORK_ROOT],
        num_workers=2,
    )
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
'''


def _build_kaggle_notebook() -> nbformat.NotebookNode:
    cell_md = (
        "# NTbr1 — 80-Class MS COCO 2017 Training on Kaggle T4x2\n\n"
        "Notebook này chạy huấn luyện **NTbr1** (`B2-Net-S`, `640x640`, 80 lớp MS COCO) "
        "tận dụng **2x NVIDIA T4 (`DataParallel`)** trên Kaggle với giới hạn phiên `11.0` giờ.\n\n"
        "## Chuẩn bị Input trên Kaggle\n"
        "1. Bật **Accelerator: GPU T4 x2** trong Settings của Kaggle Notebook.\n"
        "2. Add Data: `awsaf49/coco-2017-dataset`.\n"
        "3. Add Data: Private dataset chứa `NTbr1_code_bundle.zip` "
        "(và tùy chọn dataset chứa `NTbr1_last.pt` nếu resume từ phiên trước hoặc từ Colab).\n"
    )

    cell_setup = (
        "import importlib.util\n"
        "import os\n"
        "import re\n"
        "import stat\n"
        "import subprocess\n"
        "import sys\n"
        "import zipfile\n"
        "from pathlib import Path, PurePosixPath, PureWindowsPath\n"
        "import torch\n"
        "import yaml\n"
        "\n"
        "WORK_ROOT = Path('/kaggle/working')\n"
        "CODE_DIR = WORK_ROOT / 'code'\n"
        "CHECKPOINTS_DIR = WORK_ROOT / 'checkpoints'\n"
        "INPUT_ROOT = Path('/kaggle/input')\n"
        "WORK_ROOT.mkdir(parents=True, exist_ok=True)\n"
        "CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)\n"
        "\n"
        "REQUIRED = {'onnx': 'onnx', 'onnxruntime': 'onnxruntime', 'jsonschema': 'jsonschema', 'yaml': 'pyyaml', 'tqdm': 'tqdm'}\n"
        "missing = [pkg for mod, pkg in REQUIRED.items() if importlib.util.find_spec(mod) is None]\n"
        "if missing:\n"
        "    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', *missing])\n"
        "\n"
        "gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0\n"
        "print(f'PyTorch: {torch.__version__} | GPUs detected: {gpu_count}')\n"
        "for idx in range(gpu_count):\n"
        "    props = torch.cuda.get_device_properties(idx)\n"
        "    print(f'  GPU {idx}: {props.name} ({props.total_memory / (1024 ** 3):.1f} GiB)')\n"
        "\n"
        f"{_SAFE_EXTRACT_ZIP_CODE}\n"
        "\n"
        "_PRUNE_WALK_DIRS = frozenset({'train2017', 'val2017', 'test2017', 'unlabeled2017', '__pycache__', '.git'})\n"
        "def walk_named_files(root: Path, target_name: str, max_depth: int = 6) -> list[Path]:\n"
        "    if not root.exists() or not root.is_dir():\n"
        "        return []\n"
        "    matches = []\n"
        "    visited = {os.path.realpath(str(root))}\n"
        "    base_len = len(root.parts)\n"
        "    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):\n"
        "        cur = Path(dirpath)\n"
        "        if len(cur.parts) - base_len >= max_depth:\n"
        "            dirnames[:] = []\n"
        "        else:\n"
        "            kept = []\n"
        "            for d in sorted(dirnames):\n"
        "                if d in _PRUNE_WALK_DIRS:\n"
        "                    continue\n"
        "                real = os.path.realpath(os.path.join(dirpath, d))\n"
        "                if real in visited:\n"
        "                    continue\n"
        "                visited.add(real)\n"
        "                kept.append(d)\n"
        "            dirnames[:] = kept\n"
        "        if target_name in filenames:\n"
        "            cand = cur / target_name\n"
        "            if not cand.is_symlink() and cand.is_file():\n"
        "                matches.append(cand)\n"
        "    return matches\n"
        "\n"
        "def walk_named_dirs(root: Path, target_name: str, max_depth: int = 6) -> list[Path]:\n"
        "    if not root.exists() or not root.is_dir():\n"
        "        return []\n"
        "    matches = []\n"
        "    visited = {os.path.realpath(str(root))}\n"
        "    base_len = len(root.parts)\n"
        "    for dirpath, dirnames, _filenames in os.walk(root, followlinks=True):\n"
        "        cur = Path(dirpath)\n"
        "        if target_name in dirnames:\n"
        "            cand = cur / target_name\n"
        "            if cand.is_dir():\n"
        "                matches.append(cand)\n"
        "        if len(cur.parts) - base_len >= max_depth:\n"
        "            dirnames[:] = []\n"
        "        else:\n"
        "            kept = []\n"
        "            for d in sorted(dirnames):\n"
        "                if d in _PRUNE_WALK_DIRS:\n"
        "                    continue\n"
        "                real = os.path.realpath(os.path.join(dirpath, d))\n"
        "                if real in visited:\n"
        "                    continue\n"
        "                visited.add(real)\n"
        "                kept.append(d)\n"
        "            dirnames[:] = kept\n"
        "    return matches\n"
        "\n"
        "bundle_candidates = walk_named_files(INPUT_ROOT, 'NTbr1_code_bundle.zip', max_depth=6)\n"
        "local_bundle = WORK_ROOT / 'NTbr1_code_bundle.zip'\n"
        "if local_bundle.is_file() and not local_bundle.is_symlink():\n"
        "    bundle_candidates.insert(0, local_bundle)\n"
        "\n"
        "if bundle_candidates:\n"
        "    CODE_ROOT = CODE_DIR\n"
        "    extracted = safe_extract_zip(\n"
        "        bundle_candidates[0],\n"
        "        CODE_ROOT,\n"
        "        max_bytes=512 * 1024 * 1024,\n"
        "        max_files=5000,\n"
        "    )\n"
        "    print(f'Extracted {len(extracted)} files from {bundle_candidates[0]} into {CODE_ROOT}')\n"
        "else:\n"
        "    pre_extracted = [p.parents[2] for p in walk_named_files(INPUT_ROOT, 'ntbr1_coco.py', max_depth=6) if not p.is_symlink()]\n"
        "    if not pre_extracted:\n"
        "        raise FileNotFoundError('NTbr1_code_bundle.zip not found under /kaggle/input or /kaggle/working.')\n"
        "    CODE_ROOT = pre_extracted[0]\n"
        "\n"
        "if str(CODE_ROOT) not in sys.path:\n"
        "    sys.path.insert(0, str(CODE_ROOT))\n"
        "\n"
        "PRESET_PATH = CODE_ROOT / 'configs' / 'presets' / 'ntbr1_coco80.yaml'\n"
        "preset_cfg = yaml.safe_load(PRESET_PATH.read_text(encoding='utf-8'))\n"
        "print('Loaded preset model_name:', preset_cfg.get('model_name'))\n"
    )

    cell_discover = (
        "from pathlib import Path\n"
        "import torch\n"
        "from python_trainer.training.ntbr1_coco import discover_resume_checkpoint\n"
        "\n"
        "train_jsons = walk_named_files(INPUT_ROOT, 'instances_train2017.json', max_depth=6)\n"
        "val_jsons = walk_named_files(INPUT_ROOT, 'instances_val2017.json', max_depth=6)\n"
        "if not train_jsons:\n"
        "    raise FileNotFoundError('Could not find instances_train2017.json under /kaggle/input')\n"
        "\n"
        "TRAIN_ANNOTATIONS = train_jsons[0]\n"
        "VAL_ANNOTATIONS = val_jsons[0] if val_jsons else None\n"
        "\n"
        "def find_split_dir(split_name: str, anchor: Path | None) -> Path | None:\n"
        "    bases = [anchor.parent.parent, anchor.parent, INPUT_ROOT] if anchor else [INPUT_ROOT]\n"
        "    for base in bases:\n"
        "        direct = base / split_name\n"
        "        if direct.is_dir():\n"
        "            nested = direct / split_name\n"
        "            return nested if nested.is_dir() else direct\n"
        "    for cand in walk_named_dirs(INPUT_ROOT, split_name, max_depth=6):\n"
        "        nested = cand / split_name\n"
        "        return nested if nested.is_dir() else cand\n"
        "    return None\n"
        "\n"
        "TRAIN_IMAGES_DIR = find_split_dir('train2017', TRAIN_ANNOTATIONS)\n"
        "VAL_IMAGES_DIR = find_split_dir('val2017', VAL_ANNOTATIONS)\n"
        "if TRAIN_IMAGES_DIR is None:\n"
        "    raise FileNotFoundError('Could not find train2017 directory under /kaggle/input')\n"
        "\n"
        "RESUME_CKPT = discover_resume_checkpoint(\n"
        "    'auto',\n"
        "    CHECKPOINTS_DIR,\n"
        "    extra_search_roots=[INPUT_ROOT, WORK_ROOT],\n"
        ")\n"
        "if RESUME_CKPT is not None:\n"
        "    ckpt_meta = torch.load(str(RESUME_CKPT), map_location='cpu', weights_only=True)\n"
        "    print('Discovered resume checkpoint:', RESUME_CKPT, '| epoch:', ckpt_meta.get('epoch'))\n"
        "else:\n"
        "    print('No previous NTbr1_last.pt found; starting fresh.')\n"
        "\n"
        "print('Train JSON:', TRAIN_ANNOTATIONS)\n"
        "print('Train images:', TRAIN_IMAGES_DIR)\n"
        "print('Val JSON:', VAL_ANNOTATIONS)\n"
        "print('Val images:', VAL_IMAGES_DIR)\n"
    )

    cell_train = (
        "import json\n"
        "from python_trainer.training.ntbr1_coco import run_ntbr1_session\n"
        "\n"
        "summary = run_ntbr1_session(\n"
        "    preset_path=PRESET_PATH,\n"
        "    train_annotations=TRAIN_ANNOTATIONS,\n"
        "    train_images_dir=TRAIN_IMAGES_DIR,\n"
        "    val_annotations=VAL_ANNOTATIONS,\n"
        "    val_images_dir=VAL_IMAGES_DIR,\n"
        "    output_dir=WORK_ROOT,\n"
        "    checkpoints_dir=CHECKPOINTS_DIR,\n"
        "    scale='s',\n"
        "    batch_size_per_gpu=40,\n"
        "    max_session_hours=11.0,\n"
        "    resume=str(RESUME_CKPT) if RESUME_CKPT is not None else 'auto',\n"
        "    extra_resume_roots=[INPUT_ROOT, WORK_ROOT],\n"
        "    num_workers=2,\n"
        ")\n"
        "print(json.dumps(summary, indent=2))\n"
    )

    nb = nbf.new_notebook(
        cells=[
            nbf.new_markdown_cell(cell_md),
            nbf.new_code_cell(cell_setup),
            nbf.new_code_cell(cell_discover),
            nbf.new_code_cell(cell_train),
        ],
        metadata={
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
    nbformat.validate(nb, version=4)
    return nb


def _build_kernel_metadata() -> dict[str, Any]:
    return {
        "id": "<KAGGLE_USERNAME>/ntbr1-coco80-t4x2",
        "title": "NTbr1 COCO80 B2Net-S T4x2",
        "code_file": "ntbr1_kaggle_kernel.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": ["awsaf49/coco-2017-dataset"],
        "competition_sources": [],
        "kernel_sources": [],
    }


def _build_vietnamese_guide() -> str:
    return """# Hướng dẫn huấn luyện NTbr1 (80 lớp MS COCO 2017) trên Kaggle T4x2 & Google Colab

Tài liệu tóm tắt quy trình huấn luyện **NTbr1** (`B2-Net-S`, `640x640`, lấy mẫu cân bằng 1/2 MS COCO 2017 với `seed=20261228`), tự động chuyển tiếp qua lại (**cross-resume**) giữa **Kaggle T4x2** và **Google Colab**, rồi chạy suy luận bằng C++20 CLI tại máy cục bộ.

---

## 1. Thành phần trong `dist/ntbr1_cloud/`

- `NTbr1_code_bundle.zip`: Mã nguồn `python_trainer` (`b2_model`, `training`, `remote`, `auto_dataset`), preset `configs/presets/ntbr1_coco80.yaml`, các config `configs/models/b2net_*.yaml`, và `schemas/*.json`.
- `kaggle/NTbr1_Kaggle_T4x2.ipynb`: Notebook chạy trên Kaggle 2x T4 (`DataParallel`, `max_session_hours=11.0`).
- `kaggle/ntbr1_kaggle_kernel.py` + `kaggle/kernel-metadata.json`: Script đẩy kernel qua Kaggle CLI (`kaggle kernels push`).
- `colab/NTbr1_Colab_Train.ipynb`: Notebook chạy trên Google Colab (mount Drive, tải COCO 2017 qua `aria2c`, `max_session_hours=11.0`).

---

## 2. Chạy trên Kaggle (GPU T4 x2)

### Cách A: Chạy bằng Notebook trên web Kaggle
1. Tạo một **Private Dataset** trên Kaggle (ví dụ `<KAGGLE_USERNAME>/ntbr1-code-bundle`) và upload file `NTbr1_code_bundle.zip`.
2. Tạo Notebook mới, chọn **File -> Import Notebook** và tải lên `kaggle/NTbr1_Kaggle_T4x2.ipynb`.
3. Trong mục **Settings**:
   - **Accelerator**: chọn **GPU T4 x2** (tự động kích hoạt `DataParallel` trên 2 GPU).
   - **Internet**: bật ON (nếu cần cài gói bổ sung).
4. Trong mục **Add Input**, gắn cả 2 dataset:
   - `awsaf49/coco-2017-dataset`
   - Private dataset chứa `NTbr1_code_bundle.zip`
5. Bấm **Run All** hoặc **Save & Run All (Commit)**. Khi hết 11 giờ, kernel tự lưu `checkpoints/NTbr1_last.pt`, `NTbr1_progress.json`, `NTbr1.onnx` và `NTbr1_meta.json` vào `/kaggle/working/`.

### Cách B: Đẩy kernel qua Kaggle CLI
1. Mở `kaggle/kernel-metadata.json`, thay `<KAGGLE_USERNAME>` bằng username Kaggle thật của bạn và thêm slug dataset chứa `NTbr1_code_bundle.zip` vào `dataset_sources` (ví dụ `["awsaf49/coco-2017-dataset", "<KAGGLE_USERNAME>/ntbr1-code-bundle"]`).
2. Chạy `kaggle kernels push -p dist/ntbr1_cloud/kaggle`.

### Cách C: Đẩy, theo dõi và tải output tự động bằng CLI `kaggle_ntbr1_ctl.py`
Từ thư mục dự án `D:\\NamTrung\\CodeC++\\CLB_RIOT\\B2_ObjectDetection`:
```powershell
# Đẩy bundle & khởi chạy Kaggle GPU T4x2
python python_trainer/scripts/kaggle_ntbr1_ctl.py push --token-file "D:\\NamTrung\\CodeC++\\CLB_RIOT\\Kaggle\\Kaggle_api.txt"

# Xem trạng thái kernel
python python_trainer/scripts/kaggle_ntbr1_ctl.py status --token-file "D:\\NamTrung\\CodeC++\\CLB_RIOT\\Kaggle\\Kaggle_api.txt"

# Tải kết quả (NTbr1.onnx, NTbr1_meta.json, NTbr1_last.pt, NTbr1_best.pt, NTbr1_progress.json, log)
python python_trainer/scripts/kaggle_ntbr1_ctl.py fetch --token-file "D:\\NamTrung\\CodeC++\\CLB_RIOT\\Kaggle\\Kaggle_api.txt"

# Tiếp tục train từ checkpoint mới nhất (từ Colab hoặc phiên trước)
python python_trainer/scripts/kaggle_ntbr1_ctl.py push --token-file "D:\\NamTrung\\CodeC++\\CLB_RIOT\\Kaggle\\Kaggle_api.txt" --resume-ckpt "runs\\kaggle_ntbr1\\checkpoints\\NTbr1_last.pt"
```

---

## 3. Chạy trên Google Colab

1. Tạo thư mục `MyDrive/ntbr1_cloud/` trên Google Drive và upload `NTbr1_code_bundle.zip` vào đó.
2. Mở `colab/NTbr1_Colab_Train.ipynb` trên Google Colab, chọn **Runtime -> Change runtime type -> GPU (T4 / L4 / A100)**.
3. Chạy **Runtime -> Run all**:
   - Tự mount Google Drive và giải nén an toàn `NTbr1_code_bundle.zip`.
   - Tự tải MS COCO 2017 vào `/content/coco2017` bằng `aria2c`.
   - Tự kiểm tra `NTbr1_last.pt` trên Drive để resume, chạy tối đa `11.0` giờ và đồng bộ `NTbr1_last.pt`, `NTbr1_best.pt`, `NTbr1_progress.json`, `NTbr1.onnx`, `NTbr1_meta.json` ngược về Drive.

---

## 4. Cross-Resume giữa Kaggle T4x2 <-> Google Colab

Cả Kaggle và Colab đều dùng chung bộ tham số lấy mẫu (`sample_fraction=0.50`, `seed=20261228`, `max_empty_background_ratio=0.05`) và lưu checkpoint đã bỏ tiền tố `module.` (`strip_module_prefix`, tương thích `weights_only=True`):

- **Kaggle T4x2 -> Colab**:
  1. Tải `NTbr1_last.pt` (trong `/kaggle/working/checkpoints/`) và `NTbr1_progress.json` từ output của Kaggle.
  2. Đặt `NTbr1_last.pt` vào `MyDrive/ntbr1_cloud/checkpoints/NTbr1_last.pt` trên Google Drive.
  3. Chạy `colab/NTbr1_Colab_Train.ipynb` — `discover_resume_checkpoint` tự tìm `NTbr1_last.pt`, đối chiếu `subset_sha256` trong `NTbr1_progress.json` / checkpoint và huấn luyện tiếp từ `epoch + 1`.
- **Colab -> Kaggle T4x2**:
  1. Upload `NTbr1_last.pt` từ Drive (`MyDrive/ntbr1_cloud/checkpoints/NTbr1_last.pt`) thành một Private Dataset trên Kaggle (hoặc cập nhật phiên bản mới cho dataset code/checkpoint).
  2. Gắn dataset đó vào Kaggle Notebook và chạy — notebook tự quét `/kaggle/working/checkpoints` và `/kaggle/input/**`, chọn `NTbr1_last.pt` có `epoch` lớn nhất và đối chiếu `subset_sha256` trước khi tiếp tục.

---

## 5. Kiểm tra model bằng C++20 CLI tại máy cục bộ

Sau khi tải `NTbr1.onnx` và `NTbr1_meta.json` về máy cục bộ:

```powershell
build\\cpp_runtime\\b2_detect_cli.exe --model NTbr1.onnx --meta NTbr1_meta.json --source webcam --input 0
```

> **Lưu ý quan trọng về bản dựng C++ cục bộ:** File `build\\cpp_runtime\\b2_detect_cli.exe` hiện được biên dịch không có OpenCV (`OpenCV_DIR-NOTFOUND`), vì vậy:
> - `--source image --input <tep_hoac_thu_muc>` (hoặc `--source webcam --input <thu_muc_anh>`) chạy trực tiếp ngay với ảnh `.bmp` / `.ppm`.
> - Chế độ camera trực tiếp `--source webcam --input 0` (hoặc video `.mp4`/`.avi`) yêu cầu biên dịch lại `cpp_runtime` có liên kết OpenCV C++ SDK.
"""


def build_packages(
    repo_root: Path | None = None,
    output_dir: Path | None = None,
) -> dict[str, Path]:
    """Generate all NTbr1 cloud packages, notebooks, metadata, and Vietnamese guide."""
    resolved_repo = Path(repo_root).resolve() if repo_root is not None else _REPO_ROOT
    resolved_out = (
        Path(output_dir).resolve()
        if output_dir is not None
        else (resolved_repo / "dist" / "ntbr1_cloud")
    )
    resolved_out.mkdir(parents=True, exist_ok=True)

    code_bundle_path = _build_code_bundle(
        resolved_repo, resolved_out / "NTbr1_code_bundle.zip"
    )

    colab_nb = _build_colab_notebook()
    colab_nb_path = _atomic_write_text(
        resolved_out / "colab" / "NTbr1_Colab_Train.ipynb",
        nbformat.writes(colab_nb),
    )

    kernel_meta_path = _atomic_write_text(
        resolved_out / "kaggle" / "kernel-metadata.json",
        json.dumps(_build_kernel_metadata(), indent=2) + "\n",
    )

    kaggle_nb = _build_kaggle_notebook()
    kaggle_nb_path = _atomic_write_text(
        resolved_out / "kaggle" / "NTbr1_Kaggle_T4x2.ipynb",
        nbformat.writes(kaggle_nb),
    )

    kaggle_script_path = _atomic_write_text(
        resolved_out / "kaggle" / "ntbr1_kaggle_kernel.py",
        _build_kaggle_kernel_script(),
    )

    guide_path = _atomic_write_text(
        resolved_out / "HUONG_DAN_NTbr1_COLAB_KAGGLE.md",
        _build_vietnamese_guide(),
    )

    return {
        "code_bundle": code_bundle_path,
        "colab_notebook": colab_nb_path,
        "kaggle_metadata": kernel_meta_path,
        "kaggle_notebook": kaggle_nb_path,
        "kaggle_script": kaggle_script_path,
        "guide": guide_path,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build NTbr1 Colab and Kaggle T4x2 cloud packages."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Repository root directory (defaults to auto-detected repo root).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (defaults to <repo_root>/dist/ntbr1_cloud).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, Path]:
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    outputs = build_packages(repo_root=args.repo_root, output_dir=args.output_dir)
    for key, path in outputs.items():
        print(f"{key}: {path}")
    return outputs


if __name__ == "__main__":
    main()

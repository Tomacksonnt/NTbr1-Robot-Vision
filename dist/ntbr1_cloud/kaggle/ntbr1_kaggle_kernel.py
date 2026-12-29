"""Kaggle T4x2 training kernel for NTbr1 80-class MS COCO."""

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

def safe_extract_zip(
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
                or "\x00" in name
                or ":" in name
                or "\\\\" in name
                or name.startswith(("/", "\\"))
            ):
                raise ValueError(f"Unsafe archive member path: {name!r}")
            if PurePosixPath(name).is_absolute() or PureWindowsPath(name).is_absolute():
                raise ValueError(f"Absolute archive member path rejected: {name!r}")

            raw_parts = [p for p in re.split(r"[\\/]+", name) if p]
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

    return extracted


def ensure_dependencies() -> None:
    required = ["onnx", "onnxruntime", "jsonschema", "yaml", "tqdm"]
    pip_names = {
        "onnx": "onnx",
        "onnxruntime": "onnxruntime",
        "jsonschema": "jsonschema",
        "yaml": "pyyaml",
        "tqdm": "tqdm",
    }
    missing = [
        pip_names[mod]
        for mod in required
        if importlib.util.find_spec(mod) is None
    ]
    if missing:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


_PRUNE_WALK_DIRS = frozenset(
    ('train2017', 'val2017', 'test2017', 'unlabeled2017', '__pycache__', '.git')
)


def _walk_named_files(root: Path, target_name: str, max_depth: int = 6) -> list[Path]:
    if not root.exists() or not root.is_dir():
        return []
    matches: list[Path] = []
    visited: set[str] = {os.path.realpath(str(root))}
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
    visited: set[str] = {os.path.realpath(str(root))}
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
        print(f"Extracted {len(extracted)} files from {bundle_path} into {CODE_DIR}", flush=True)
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
            print(f"Using pre-extracted code directory: {pkg_root}", flush=True)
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
        raise FileNotFoundError(f"Could not find instances_train2017.json under {search_root}")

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
        raise FileNotFoundError(f"Could not find train2017 images directory under {search_root}")
    val_images_dir = _find_split_dir("val2017", val_json)

    return {
        "train_annotations": train_json,
        "train_images_dir": train_images_dir,
        "val_annotations": val_json,
        "val_images_dir": val_images_dir,
    }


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
    print(f"PyTorch: {torch.__version__} | GPUs detected: {gpu_count}")
    for idx in range(gpu_count):
        props = torch.cuda.get_device_properties(idx)
        print(f"  GPU {idx}: {props.name} ({props.total_memory / (1024 ** 3):.1f} GiB)")

    preset_path = code_root / "configs" / "presets" / "ntbr1_coco80.yaml"
    preset_cfg = yaml.safe_load(preset_path.read_text(encoding="utf-8"))
    print("Loaded preset model_name:", preset_cfg.get("model_name"))

    coco_paths = discover_coco2017_paths(INPUT_ROOT)
    print("COCO paths:", {k: str(v) if v is not None else None for k, v in coco_paths.items()})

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
                f"Resume checkpoint {resume_ckpt} has epoch={found_epoch} < "
                f"expected {EXPECTED_RESUME_EPOCH}. Aborting to prevent stale resume."
            )
        print(
            f"Resuming from {resume_ckpt} (epoch={found_epoch}, "
            f"subset_sha256={ckpt_meta.get('subset_sha256')})",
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

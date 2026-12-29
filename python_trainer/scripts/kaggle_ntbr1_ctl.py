"""Deploy, monitor, and fetch outputs for the NTbr1 Kaggle GPU T4x2 kernel."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
import os
from pathlib import Path
import shutil
import ssl
import sys
import tempfile
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

try:
    import truststore

    truststore.inject_into_ssl()
except ImportError:
    pass

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from python_trainer.remote.base import redact_secrets  # noqa: E402

_KAGGLE_API_BASE = "https://api.kaggle.com/v1"
_DEFAULT_TOKEN_FILE = Path(r"D:\NamTrung\CodeC++\CLB_RIOT\Kaggle\Kaggle_api.txt")
_DATASET_SLUG_NAME = "ntbr1-code-bundle"
_KERNEL_SLUG_NAME = "ntbr1-coco80-b2net-s-t4x2"
_COCO_DATASET_REF = "awsaf49/coco-2017-dataset"


def _read_token(token_file: Path) -> str:
    if not token_file.is_file() or token_file.is_symlink():
        raise FileNotFoundError(f"Kaggle token file not found: {token_file}")
    token = token_file.read_text(encoding="utf-8").strip()
    if not token:
        raise ValueError(f"Kaggle token file is empty: {token_file}")
    return token


def _api_request(
    method: str,
    path: str,
    token: str,
    *,
    payload: dict[str, Any] | None = None,
    timeout_s: float = 30.0,
) -> tuple[int, Any]:
    url = f"{_KAGGLE_API_BASE}/{path.lstrip('/')}"
    headers = {"Authorization": f"Bearer {token}"}
    data: bytes | None = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")

    req = urllib.request.Request(url, data=data, headers=headers, method=method.upper())
    ctx = ssl.create_default_context()
    try:
        with urllib.request.urlopen(req, context=ctx, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            if not raw.strip():
                return int(resp.status), {}
            try:
                return int(resp.status), json.loads(raw)
            except json.JSONDecodeError:
                return int(resp.status), {"raw": redact_secrets(raw[:400], [token])}
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        safe_body = redact_secrets(body[:500], [token])
        try:
            parsed = json.loads(safe_body)
        except json.JSONDecodeError:
            parsed = {"message": safe_body}
        return int(exc.code), parsed
    except Exception as exc:
        safe_msg = redact_secrets(str(exc), [token])
        raise RuntimeError(f"Kaggle API request failed for {path}: {safe_msg}") from None


def _resolve_username(token: str, explicit_username: str | None) -> str:
    if explicit_username and explicit_username.strip():
        return explicit_username.strip()

    status, data = _api_request("GET", "datasets/list?group=my", token)
    if status == 200 and isinstance(data, list):
        for item in data:
            if isinstance(item, dict):
                ref = str(item.get("ref", ""))
                if "/" in ref:
                    return ref.split("/", 1)[0]
                owner_ref = str(item.get("ownerRef", "")).strip()
                if owner_ref:
                    return owner_ref
    return "tomackson"


def _create_kaggle_api(username: str, token: str) -> Any:
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Package 'kaggle' is required. Install with: python -m pip install kaggle"
        ) from exc

    prev_token = os.environ.get("KAGGLE_API_TOKEN")
    prev_user = os.environ.get("KAGGLE_USERNAME")
    prev_key = os.environ.get("KAGGLE_KEY")
    try:
        os.environ["KAGGLE_API_TOKEN"] = token
        os.environ["KAGGLE_USERNAME"] = username
        os.environ.pop("KAGGLE_KEY", None)
        api = KaggleApi()
        api.authenticate()
        return api
    except Exception as exc:
        safe_msg = redact_secrets(str(exc), [token])
        raise RuntimeError(f"Failed to authenticate KaggleApi: {safe_msg}") from None
    finally:
        if prev_token is None:
            os.environ.pop("KAGGLE_API_TOKEN", None)
        else:
            os.environ["KAGGLE_API_TOKEN"] = prev_token
        if prev_user is None:
            os.environ.pop("KAGGLE_USERNAME", None)
        else:
            os.environ["KAGGLE_USERNAME"] = prev_user
        if prev_key is None:
            os.environ.pop("KAGGLE_KEY", None)
        else:
            os.environ["KAGGLE_KEY"] = prev_key


def _with_kaggle_env(username: str, token: str, fn: Any) -> Any:
    prev_token = os.environ.get("KAGGLE_API_TOKEN")
    prev_user = os.environ.get("KAGGLE_USERNAME")
    prev_key = os.environ.get("KAGGLE_KEY")
    try:
        os.environ["KAGGLE_API_TOKEN"] = token
        os.environ["KAGGLE_USERNAME"] = username
        os.environ.pop("KAGGLE_KEY", None)
        return fn()
    except Exception as exc:
        safe_msg = redact_secrets(str(exc), [token])
        raise RuntimeError(safe_msg) from None
    finally:
        if prev_token is None:
            os.environ.pop("KAGGLE_API_TOKEN", None)
        else:
            os.environ["KAGGLE_API_TOKEN"] = prev_token
        if prev_user is None:
            os.environ.pop("KAGGLE_USERNAME", None)
        else:
            os.environ["KAGGLE_USERNAME"] = prev_user
        if prev_key is None:
            os.environ.pop("KAGGLE_KEY", None)
        else:
            os.environ["KAGGLE_KEY"] = prev_key


def _list_dataset_files(username: str, slug: str, token: str) -> dict[str, int]:
    """Return {file_name: totalBytes} across all pages of a Kaggle dataset."""
    files: dict[str, int] = {}
    page_token = ""
    while True:
        query = f"datasets/list/{username}/{slug}"
        if page_token:
            query += f"?pageToken={urllib.parse.quote(page_token)}"
        status, data = _api_request("GET", query, token)
        if status != 200 or not isinstance(data, dict):
            return {}
        for item in data.get("datasetFiles", []) or []:
            if isinstance(item, dict) and item.get("name"):
                files[str(item["name"])] = int(item.get("totalBytes") or 0)
        page_token = str(data.get("nextPageToken") or "")
        if not page_token:
            break
    return files


def _upload_code_bundle_dataset(
    *,
    username: str,
    token: str,
    bundle_zip: Path,
    resume_ckpt: Path | None,
) -> tuple[str, int]:
    dataset_ref = f"{username}/{_DATASET_SLUG_NAME}"
    view_status, view_data = _api_request(
        "GET", f"datasets/view/{username}/{_DATASET_SLUG_NAME}", token
    )
    dataset_exists = view_status == 200
    prev_version = (
        int(view_data.get("currentVersionNumber") or 0)
        if (dataset_exists and isinstance(view_data, dict))
        else 0
    )
    expected_ckpt_size = (
        int(resume_ckpt.stat().st_size) if resume_ckpt is not None else None
    )

    with tempfile.TemporaryDirectory(prefix="ntbr1_kaggle_ds_") as tmp_dir_str:
        stage_dir = Path(tmp_dir_str)
        shutil.copy2(bundle_zip, stage_dir / "NTbr1_code_bundle.zip")
        if resume_ckpt is not None:
            if not resume_ckpt.is_file() or resume_ckpt.is_symlink():
                raise FileNotFoundError(f"Resume checkpoint not found: {resume_ckpt}")
            shutil.copy2(resume_ckpt, stage_dir / "NTbr1_last.pt")

        ds_meta = {
            "title": "NTbr1 Code Bundle",
            "id": dataset_ref,
            "licenses": [{"name": "CC0-1.0"}],
            "isPrivate": True,
        }
        (stage_dir / "dataset-metadata.json").write_text(
            json.dumps(ds_meta, indent=2) + "\n", encoding="utf-8"
        )

        api = _create_kaggle_api(username, token)

        def _do_upload() -> None:
            if dataset_exists:
                print(
                    f"[kaggle_ctl] Updating private dataset {dataset_ref} "
                    f"(prev_version={prev_version})...",
                    flush=True,
                )
                api.dataset_create_version(
                    str(stage_dir),
                    version_notes=f"Update NTbr1 code bundle (v{prev_version + 1})",
                    quiet=False,
                    dir_mode="zip",
                )
            else:
                print(f"[kaggle_ctl] Creating private dataset {dataset_ref}...", flush=True)
                api.dataset_create_new(
                    str(stage_dir),
                    public=False,
                    quiet=False,
                    dir_mode="zip",
                )

        _with_kaggle_env(username, token, _do_upload)

    target_min_version = prev_version + 1 if dataset_exists else 1
    deadline = time.monotonic() + 240.0
    while True:
        status, vdata = _api_request(
            "GET", f"datasets/view/{username}/{_DATASET_SLUG_NAME}", token
        )
        cur_ver = (
            int(vdata.get("currentVersionNumber") or 0)
            if (status == 200 and isinstance(vdata, dict))
            else 0
        )
        if status == 200 and cur_ver >= target_min_version:
            ds_files = _list_dataset_files(username, _DATASET_SLUG_NAME, token)
            ckpt_ok = True
            if expected_ckpt_size is not None:
                remote_size = ds_files.get("NTbr1_last.pt")
                ckpt_ok = remote_size == expected_ckpt_size
            if ckpt_ok and ds_files:
                print(
                    f"[kaggle_ctl] Dataset ready: {dataset_ref} "
                    f"(version={cur_ver}, files={len(ds_files)}, "
                    f"has_resume_ckpt={'NTbr1_last.pt' in ds_files})",
                    flush=True,
                )
                return dataset_ref, cur_ver
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"Timed out waiting for dataset {dataset_ref} version>={target_min_version} "
                f"(last HTTP {status}, cur_ver={cur_ver})."
            )
        time.sleep(5.0)


def _push_kernel(
    *,
    username: str,
    token: str,
    kernel_script_path: Path,
    dataset_ref: str,
    require_resume: bool = False,
    expected_resume_epoch: int = -1,
) -> dict[str, Any]:
    if not kernel_script_path.is_file() or kernel_script_path.is_symlink():
        raise FileNotFoundError(f"Kernel script not found: {kernel_script_path}")

    kernel_ref = f"{username}/{_KERNEL_SLUG_NAME}"
    script_text = kernel_script_path.read_text(encoding="utf-8")
    if require_resume:
        script_text = script_text.replace(
            "REQUIRE_RESUME = False", "REQUIRE_RESUME = True", 1
        )
        script_text = script_text.replace(
            "EXPECTED_RESUME_EPOCH = -1",
            f"EXPECTED_RESUME_EPOCH = {int(expected_resume_epoch)}",
            1,
        )

    push_payload = {
        "slug": kernel_ref,
        "newTitle": "NTbr1 COCO80 B2Net-S T4x2",
        "text": script_text,
        "language": "python",
        "kernelType": "script",
        "isPrivate": True,
        "enableGpu": True,
        "enableTpu": False,
        "enableInternet": True,
        "machineShape": "NvidiaTeslaT4",
        "datasetDataSources": [_COCO_DATASET_REF, dataset_ref],
        "competitionDataSources": [],
        "kernelDataSources": [],
        "categoryIds": [],
    }

    status, resp = _api_request("POST", "kernels/push", token, payload=push_payload, timeout_s=60.0)
    if status not in (200, 201):
        print(
            f"[kaggle_ctl] REST kernels/push returned HTTP {status}: "
            f"{redact_secrets(json.dumps(resp), [token])}; trying KaggleApi fallback...",
            flush=True,
        )
        with tempfile.TemporaryDirectory(prefix="ntbr1_kaggle_kern_") as tmp_dir_str:
            stage_dir = Path(tmp_dir_str)
            shutil.copy2(kernel_script_path, stage_dir / "ntbr1_kaggle_kernel.py")
            kmeta = {
                "id": kernel_ref,
                "title": "NTbr1 COCO80 B2Net-S T4x2",
                "code_file": "ntbr1_kaggle_kernel.py",
                "language": "python",
                "kernel_type": "script",
                "is_private": True,
                "enable_gpu": True,
                "enable_internet": True,
                "dataset_sources": [_COCO_DATASET_REF, dataset_ref],
                "competition_sources": [],
                "kernel_sources": [],
            }
            (stage_dir / "kernel-metadata.json").write_text(
                json.dumps(kmeta, indent=2) + "\n", encoding="utf-8"
            )
            api = _create_kaggle_api(username, token)
            _with_kaggle_env(
                username, token, lambda: api.kernels_push(str(stage_dir))
            )
        resp = {"fallback": "KaggleApi.kernels_push", "ref": kernel_ref}

    # Verify pushed kernel metadata via pull endpoint
    query = urllib.parse.urlencode({"userName": username, "kernelSlug": _KERNEL_SLUG_NAME})
    pull_status, pull_resp = _api_request("GET", f"kernels/pull?{query}", token)
    meta_summary: dict[str, Any] = {}
    if pull_status == 200 and isinstance(pull_resp, dict):
        meta = pull_resp.get("metadata", {}) or {}
        meta_summary = {
            "ref": meta.get("ref"),
            "enableGpu": meta.get("enableGpu"),
            "machineShape": meta.get("machineShape"),
            "datasetDataSources": meta.get("datasetDataSources"),
            "currentVersionNumber": meta.get("currentVersionNumber"),
        }

    result = {
        "kernel_ref": kernel_ref,
        "dataset_ref": dataset_ref,
        "push_response": resp if isinstance(resp, dict) else {"value": str(resp)},
        "verified_metadata": meta_summary,
    }
    return result


def cmd_push(args: argparse.Namespace) -> int:
    token = _read_token(args.token_file)
    username = _resolve_username(token, args.username)
    cloud_dir = _REPO_ROOT / "dist" / "ntbr1_cloud"
    bundle_zip = Path(args.bundle_zip) if args.bundle_zip else (cloud_dir / "NTbr1_code_bundle.zip")
    kernel_script = (
        Path(args.kernel_script)
        if args.kernel_script
        else (cloud_dir / "kaggle" / "ntbr1_kaggle_kernel.py")
    )
    resume_ckpt = Path(args.resume_ckpt) if args.resume_ckpt else None

    if not bundle_zip.is_file() or bundle_zip.is_symlink():
        raise FileNotFoundError(f"Code bundle zip not found: {bundle_zip}")

    expected_resume_epoch = -1
    if resume_ckpt is not None:
        import torch

        ck = torch.load(str(resume_ckpt), map_location="cpu", weights_only=True)
        if not isinstance(ck, dict) or "epoch" not in ck:
            raise ValueError(f"Invalid resume checkpoint: {resume_ckpt}")
        expected_resume_epoch = int(ck["epoch"])

    dataset_ref, dataset_version = _upload_code_bundle_dataset(
        username=username,
        token=token,
        bundle_zip=bundle_zip,
        resume_ckpt=resume_ckpt,
    )
    result = _push_kernel(
        username=username,
        token=token,
        kernel_script_path=kernel_script,
        dataset_ref=dataset_ref,
        require_resume=(resume_ckpt is not None),
        expected_resume_epoch=expected_resume_epoch,
    )
    result["dataset_version"] = dataset_version
    result["require_resume"] = resume_ckpt is not None
    result["expected_resume_epoch"] = expected_resume_epoch
    print(json.dumps(result, indent=2))
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    token = _read_token(args.token_file)
    username = _resolve_username(token, args.username)
    kernel_ref = f"{username}/{_KERNEL_SLUG_NAME}"
    query = urllib.parse.urlencode({"userName": username, "kernelSlug": _KERNEL_SLUG_NAME})
    status, resp = _api_request("GET", f"kernels/status?{query}", token)

    if status == 200 and isinstance(resp, dict):
        out = {
            "kernel_ref": kernel_ref,
            "status": resp.get("status"),
            "failureMessage": resp.get("failureMessage") or resp.get("failureMessageNullable"),
        }
        print(json.dumps(out, indent=2))
        return 0

    # Fallback via KaggleApi
    try:
        api = _create_kaggle_api(username, token)
        k_resp = _with_kaggle_env(
            username, token, lambda: api.kernels_status(kernel_ref)
        )
        if isinstance(k_resp, dict):
            k_status = k_resp.get("status")
            k_fail = k_resp.get("failureMessage")
        else:
            k_status = getattr(k_resp, "status", str(k_resp))
            k_fail = getattr(k_resp, "failure_message", None)
        print(
            json.dumps(
                {
                    "kernel_ref": kernel_ref,
                    "status": str(k_status),
                    "failureMessage": k_fail,
                },
                indent=2,
            )
        )
        return 0
    except Exception as exc:
        safe_msg = redact_secrets(str(exc), [token])
        print(
            json.dumps(
                {
                    "kernel_ref": kernel_ref,
                    "http_status": status,
                    "error": safe_msg,
                },
                indent=2,
            )
        )
        return 1


def cmd_fetch(args: argparse.Namespace) -> int:
    token = _read_token(args.token_file)
    username = _resolve_username(token, args.username)
    kernel_ref = f"{username}/{_KERNEL_SLUG_NAME}"
    output_dir = Path(args.output_dir) if args.output_dir else (_REPO_ROOT / "runs" / "kaggle_ntbr1")
    output_dir.mkdir(parents=True, exist_ok=True)

    api = _create_kaggle_api(username, token)
    _with_kaggle_env(
        username,
        token,
        lambda: api.kernels_output(kernel_ref, path=str(output_dir)),
    )

    files = sorted(str(p.relative_to(output_dir)) for p in output_dir.rglob("*") if p.is_file())
    print(
        json.dumps(
            {
                "kernel_ref": kernel_ref,
                "output_dir": str(output_dir),
                "files": files,
            },
            indent=2,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Control NTbr1 GPU T4x2 kernel on Kaggle (push / status / fetch)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    for name in ("push", "status", "fetch"):
        sp = sub.add_parser(name)
        sp.add_argument(
            "--token-file",
            type=Path,
            default=_DEFAULT_TOKEN_FILE,
            help="Path to Kaggle KGAT API token text file.",
        )
        sp.add_argument(
            "--username",
            default=None,
            help="Optional Kaggle username override (auto-detected if omitted).",
        )
        if name == "push":
            sp.add_argument("--bundle-zip", type=Path, default=None)
            sp.add_argument("--kernel-script", type=Path, default=None)
            sp.add_argument("--resume-ckpt", type=Path, default=None)
        elif name == "fetch":
            sp.add_argument("--output-dir", type=Path, default=None)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "push":
        return cmd_push(args)
    if args.command == "status":
        return cmd_status(args)
    if args.command == "fetch":
        return cmd_fetch(args)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

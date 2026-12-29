"""Remote trainer backend supporting hardened SSH/SFTP and HTTPS REST API modes."""

from __future__ import annotations

import dataclasses
import inspect
import json
import logging
import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile
from typing import Any, Iterable, Sequence
import zipfile

import requests

from ..auto_dataset.safety import SafetyError, safe_extract_archive, validate_url
from .base import (
    IRemoteTrainer,
    RemoteArtifacts,
    RemoteJobSpec,
    RemoteJobStatus,
    redact_secrets,
    sanitize_job_id,
)

__all__ = ["SshApiRemoteTrainer", "validate_remote_path", "validate_host"]

logger = logging.getLogger(__name__)

REMOTE_DIR_RE = re.compile(r"^/[A-Za-z0-9_./-]{1,120}$")
HOST_RE = re.compile(r"^[A-Za-z0-9.-]{1,253}$")
_USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_FORBIDDEN_SHELL_TOKENS = ("..", ";", "|", "&", "$", "`", "\x00", "\r", "\n", " ", "\t")
_DEFAULT_MAX_ARTIFACT_BYTES = 2 * 1024 * 1024 * 1024
_STREAM_CHUNK_SIZE = 65536


def validate_remote_path(path: str) -> str:
    """Validate a POSIX remote directory path against command injection and path traversal."""
    if not isinstance(path, str) or not path:
        raise SafetyError("Remote path must be a non-empty string.")
    for token in _FORBIDDEN_SHELL_TOKENS:
        if token in path:
            raise SafetyError(f"Remote path contains forbidden sequence {token!r}.")
    if not REMOTE_DIR_RE.fullmatch(path):
        raise SafetyError(
            f"Remote path {path!r} does not match required pattern {REMOTE_DIR_RE.pattern!r}."
        )
    if "//" in path:
        raise SafetyError(f"Remote path {path!r} must not contain consecutive slashes.")
    return path


def validate_host(host: str) -> str:
    """Validate a remote SSH hostname or IP literal against shell/option injection."""
    if not isinstance(host, str) or not host:
        raise SafetyError("Host must be a non-empty string.")
    if any(ch.isspace() or ch == "\x00" for ch in host):
        raise SafetyError("Host must not contain whitespace or control characters.")
    if host.startswith("-") or host.startswith(".") or host.endswith(".") or ".." in host:
        raise SafetyError(f"Invalid host format: {host!r}.")
    if not HOST_RE.fullmatch(host):
        raise SafetyError(f"Host {host!r} does not match required pattern {HOST_RE.pattern!r}.")
    return host


def _validate_username(username: str) -> str:
    """Validate an SSH username against shell/argument injection."""
    if not isinstance(username, str) or not username:
        raise SafetyError("SSH username must be a non-empty string.")
    if username.startswith("-") or not _USERNAME_RE.fullmatch(username):
        raise SafetyError(f"Invalid SSH username: {username!r}.")
    return username


def _validate_port(port: Any) -> int:
    """Validate a TCP port number."""
    try:
        port_int = int(port)
    except (TypeError, ValueError) as exc:
        raise SafetyError(f"Invalid SSH port: {port!r}.") from exc
    if not (1 <= port_int <= 65535):
        raise SafetyError(f"SSH port out of valid range (1-65535): {port_int}.")
    return port_int


def _safe_redact(text: str, secrets: Sequence[str] = ()) -> str:
    """Redact credentials using `.base.redact_secrets` plus explicit secret values."""
    cleaned = str(text)
    try:
        sig = inspect.signature(redact_secrets)
        if len(sig.parameters) >= 2:
            cleaned = str(redact_secrets(cleaned, [s for s in secrets if s]))
        else:
            cleaned = str(redact_secrets(cleaned))
    except Exception:
        cleaned = str(text)

    for secret in secrets:
        if secret and secret in cleaned:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    return cleaned


def _construct_dataclass(cls: type[Any], values: dict[str, Any]) -> Any:
    """Instantiate a dataclass or class using only the fields/parameters it declares."""
    if dataclasses.is_dataclass(cls):
        field_names = {f.name for f in dataclasses.fields(cls)}
        kwargs = {k: v for k, v in values.items() if k in field_names}
        return cls(**kwargs)

    sig = inspect.signature(cls)
    kwargs = {k: v for k, v in values.items() if k in sig.parameters}
    return cls(**kwargs)


def _extract_job_id(spec: RemoteJobSpec) -> str:
    raw_id = getattr(spec, "job_id", None) or getattr(spec, "id", None) or "b2-job"
    return sanitize_job_id(str(raw_id))


def _spec_to_metadata(spec: RemoteJobSpec, job_id: str) -> dict[str, Any]:
    if dataclasses.is_dataclass(spec):
        raw = dataclasses.asdict(spec)
    elif isinstance(spec, dict):
        raw = dict(spec)
    else:
        raw = {
            k: v
            for k, v in vars(spec).items()
            if not k.startswith("_")
        }

    def _serialize(obj: Any) -> Any:
        if isinstance(obj, Path):
            return str(obj)
        if isinstance(obj, dict):
            return {str(k): _serialize(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple, set)):
            return [_serialize(item) for item in obj]
        return obj

    meta = _serialize(raw)
    meta["job_id"] = job_id
    return meta


def _find_extracted_file(files: Iterable[Path], candidates: Sequence[str]) -> Path | None:
    lower_candidates = [c.lower() for c in candidates]
    for path in files:
        name = path.name.lower()
        if name in lower_candidates:
            return path
    return None


class SshApiRemoteTrainer(IRemoteTrainer):
    """Remote training backend supporting hardened SSH/SFTP (`mode='ssh'`) and HTTPS REST API (`mode='api'`)."""

    def __init__(self, profile: dict[str, Any]) -> None:
        if not isinstance(profile, dict):
            raise SafetyError("Profile configuration must be a dictionary.")

        self.profile: dict[str, Any] = dict(profile)
        self.mode: str = str(self.profile.get("mode", "ssh")).strip().lower()
        if self.mode not in {"ssh", "api"}:
            raise SafetyError(f"Unsupported SshApiRemoteTrainer mode {self.mode!r}; expected 'ssh' or 'api'.")

        self.known_hosts_check: bool = bool(self.profile.get("known_hosts_check", True))
        self.port: int = _validate_port(self.profile.get("port", 22))
        self.timeout_seconds: float = float(self.profile.get("timeout_seconds", 30.0))
        self.max_artifact_bytes: int = int(
            self.profile.get("max_artifact_bytes", _DEFAULT_MAX_ARTIFACT_BYTES)
        )

        raw_remote_dir = self.profile.get("remote_work_dir", "/var/tmp/b2_jobs")
        if self.mode == "ssh" or raw_remote_dir:
            self.remote_work_dir: str = validate_remote_path(str(raw_remote_dir))
        else:
            self.remote_work_dir = "/var/tmp/b2_jobs"

        direct_host = self.profile.get("host")
        if direct_host is not None:
            validate_host(str(direct_host))

    # ------------------------------------------------------------------
    # Credential / connection config resolution
    # ------------------------------------------------------------------
    def _resolve_ssh_config(self) -> tuple[str, int, str, str | None]:
        host_env = str(self.profile.get("host_env", "B2_SSH_HOST"))
        raw_host = self.profile.get("host") or os.environ.get(host_env, "")
        host = validate_host(str(raw_host))

        user_env = str(self.profile.get("username_env", "B2_SSH_USER"))
        raw_user = self.profile.get("username") or os.environ.get(user_env, "")
        username = _validate_username(str(raw_user))

        key_env = str(self.profile.get("ssh_key_path_env", "B2_SSH_KEY_PATH"))
        raw_key = self.profile.get("ssh_key_path") or os.environ.get(key_env, "")
        key_path = str(raw_key).strip() or None
        if key_path is not None and any(ch in key_path for ch in ("\x00", "\r", "\n")):
            raise SafetyError("SSH key path contains forbidden control characters.")

        return host, self.port, username, key_path

    def _resolve_api_config(self) -> tuple[str, str]:
        url_env = str(self.profile.get("api_endpoint_url_env", "B2_REMOTE_API_URL"))
        raw_url = self.profile.get("api_endpoint_url") or os.environ.get(url_env, "")
        resolve_dns = bool(self.profile.get("resolve_dns", True))
        endpoint_url = validate_url(str(raw_url), allow_http=False, resolve_dns=resolve_dns).rstrip("/")

        token_env = str(self.profile.get("api_token_env", "B2_REMOTE_API_TOKEN"))
        token = str(os.environ.get(token_env, "")).strip()
        if not token:
            raise SafetyError(f"Missing API token in environment variable {token_env!r}.")
        if any(ch in token for ch in ("\r", "\n", "\x00")):
            raise SafetyError("API token contains forbidden control characters.")

        return endpoint_url, token

    def _remote_job_dir(self, job_id: str) -> str:
        safe_id = sanitize_job_id(job_id)
        return validate_remote_path(f"{self.remote_work_dir.rstrip('/')}/{safe_id}")

    # ------------------------------------------------------------------
    # Bundle packaging
    # ------------------------------------------------------------------
    def prepare_bundle(self, spec: RemoteJobSpec, bundle_path: Path | None = None) -> Path:
        """Package dataset files and job metadata into a `job_bundle.zip` archive."""
        existing_bundle = getattr(spec, "bundle_path", None)
        if existing_bundle is not None and Path(existing_bundle).is_file():
            return Path(existing_bundle)

        job_id = _extract_job_id(spec)
        if bundle_path is None:
            output_root = Path(getattr(spec, "output_dir", tempfile.gettempdir()))
            output_root.mkdir(parents=True, exist_ok=True)
            bundle_path = output_root / "job_bundle.zip"
        else:
            bundle_path = Path(bundle_path)
            bundle_path.parent.mkdir(parents=True, exist_ok=True)

        metadata = _spec_to_metadata(spec, job_id)
        dataset_dir = getattr(spec, "dataset_dir", None)

        with zipfile.ZipFile(bundle_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("job_spec.json", json.dumps(metadata, indent=2, sort_keys=True))
            if dataset_dir is not None:
                ds_root = Path(dataset_dir).resolve()
                if ds_root.is_dir():
                    from .base import is_forbidden_secret_file

                    for file_path in sorted(ds_root.rglob("*")):
                        if (
                            file_path.is_file()
                            and not file_path.is_symlink()
                            and not is_forbidden_secret_file(file_path)
                        ):
                            rel = file_path.relative_to(ds_root).as_posix()
                            zf.write(file_path, arcname=f"dataset/{rel}")

        return bundle_path

    # ------------------------------------------------------------------
    # SSH helpers (Paramiko preferred, subprocess ssh/scp fallback)
    # ------------------------------------------------------------------
    def _import_paramiko(self) -> Any | None:
        try:
            import paramiko  # type: ignore[import-not-found]
        except ImportError:
            return None
        return paramiko

    def _connect_paramiko(
        self,
        paramiko_mod: Any,
        host: str,
        port: int,
        username: str,
        key_path: str | None,
    ) -> Any:
        client = paramiko_mod.SSHClient()
        client.load_system_host_keys()
        client.set_missing_host_key_policy(paramiko_mod.RejectPolicy())

        connect_kwargs: dict[str, Any] = {
            "hostname": host,
            "port": port,
            "username": username,
            "timeout": self.timeout_seconds,
            "look_for_keys": key_path is None,
            "allow_agent": False,
        }
        if key_path is not None:
            connect_kwargs["key_filename"] = key_path

        client.connect(**connect_kwargs)
        return client

    def _build_ssh_base_args(
        self,
        host: str,
        port: int,
        username: str,
        key_path: str | None,
    ) -> list[str]:
        strict_val = "yes"
        args = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            f"StrictHostKeyChecking={strict_val}",
            "-p",
            str(port),
        ]
        if key_path is not None:
            args.extend(["-i", key_path])
        args.append(f"{username}@{host}")
        return args

    def _build_scp_base_args(self, port: int, key_path: str | None) -> list[str]:
        strict_val = "yes"
        args = [
            "scp",
            "-o",
            "BatchMode=yes",
            "-o",
            f"StrictHostKeyChecking={strict_val}",
            "-P",
            str(port),
        ]
        if key_path is not None:
            args.extend(["-i", key_path])
        return args

    def _run_subprocess_checked(self, argv: list[str], secrets: Sequence[str] = ()) -> str:
        try:
            proc = subprocess.run(
                argv,
                shell=False,
                check=False,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
            )
        except OSError as exc:
            raise RuntimeError(_safe_redact(f"Subprocess execution failed: {exc}", secrets)) from exc
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(_safe_redact(f"Subprocess command timed out: {exc}", secrets)) from exc

        if proc.returncode != 0:
            err = _safe_redact(proc.stderr.strip() or proc.stdout.strip(), secrets)
            raise RuntimeError(f"Remote SSH command failed (exit={proc.returncode}): {err}")
        return proc.stdout

    def _ssh_exec(
        self,
        host: str,
        port: int,
        username: str,
        key_path: str | None,
        remote_cmd: str,
    ) -> str:
        paramiko_mod = self._import_paramiko()
        if paramiko_mod is not None:
            client = self._connect_paramiko(paramiko_mod, host, port, username, key_path)
            try:
                _stdin, stdout, stderr = client.exec_command(remote_cmd, timeout=self.timeout_seconds)
                exit_status = stdout.channel.recv_exit_status()
                out_text = stdout.read().decode("utf-8", errors="replace")
                err_text = stderr.read().decode("utf-8", errors="replace")
                if exit_status != 0:
                    raise RuntimeError(
                        _safe_redact(f"Remote SSH command failed (exit={exit_status}): {err_text.strip()}")
                    )
                return out_text
            finally:
                client.close()

        argv = self._build_ssh_base_args(host, port, username, key_path) + [remote_cmd]
        return self._run_subprocess_checked(argv)

    def _ssh_upload(
        self,
        host: str,
        port: int,
        username: str,
        key_path: str | None,
        local_path: Path,
        remote_path: str,
    ) -> None:
        safe_remote = validate_remote_path(remote_path)
        paramiko_mod = self._import_paramiko()
        if paramiko_mod is not None:
            client = self._connect_paramiko(paramiko_mod, host, port, username, key_path)
            try:
                sftp = client.open_sftp()
                try:
                    sftp.put(str(local_path), safe_remote)
                finally:
                    sftp.close()
            finally:
                client.close()
            return

        argv = self._build_scp_base_args(port, key_path) + [
            "--",
            str(local_path.resolve()),
            f"{username}@{host}:{safe_remote}",
        ]
        self._run_subprocess_checked(argv)

    def _ssh_download(
        self,
        host: str,
        port: int,
        username: str,
        key_path: str | None,
        remote_path: str,
        local_path: Path,
    ) -> None:
        safe_remote = validate_remote_path(remote_path)
        paramiko_mod = self._import_paramiko()
        if paramiko_mod is not None:
            client = self._connect_paramiko(paramiko_mod, host, port, username, key_path)
            try:
                sftp = client.open_sftp()
                try:
                    sftp.get(safe_remote, str(local_path))
                finally:
                    sftp.close()
            finally:
                client.close()
            return

        argv = self._build_scp_base_args(port, key_path) + [
            "--",
            f"{username}@{host}:{safe_remote}",
            str(local_path.resolve()),
        ]
        self._run_subprocess_checked(argv)

    # ------------------------------------------------------------------
    # IRemoteTrainer interface: submit / poll / download_artifacts
    # ------------------------------------------------------------------
    def submit_job(self, bundle_path: Path, spec: RemoteJobSpec) -> str:
        """Upload the prepared bundle and launch the remote training job."""
        job_id = _extract_job_id(spec)
        if self.mode == "ssh":
            return self._submit_ssh(job_id, Path(bundle_path))
        return self._submit_api(job_id, Path(bundle_path), spec)

    def submit(self, spec: RemoteJobSpec) -> str:
        """Package `job_bundle.zip` and submit the remote training job."""
        bundle_path = self.prepare_bundle(spec)
        return self.submit_job(bundle_path, spec)

    def _submit_ssh(self, job_id: str, bundle_path: Path) -> str:
        host, port, username, key_path = self._resolve_ssh_config()
        remote_job_dir = self._remote_job_dir(job_id)
        remote_bundle = validate_remote_path(f"{remote_job_dir}/job_bundle.zip")

        mkdir_cmd = f"mkdir -p -- {shlex.quote(remote_job_dir)}"
        self._ssh_exec(host, port, username, key_path, mkdir_cmd)
        self._ssh_upload(host, port, username, key_path, bundle_path, remote_bundle)

        launch_cmd = (
            f"cd -- {shlex.quote(remote_job_dir)} && "
            f"nohup python3 -m python_trainer.remote.worker --bundle {shlex.quote(remote_bundle)} "
            f"> train.log 2>&1 < /dev/null & echo $! > job.pid"
        )
        self._ssh_exec(host, port, username, key_path, launch_cmd)
        logger.info("Submitted SSH job %s to %s:%s", job_id, host, remote_job_dir)
        return job_id

    def _submit_api(self, job_id: str, bundle_path: Path, spec: RemoteJobSpec) -> str:
        endpoint_url, token = self._resolve_api_config()
        submit_url = validate_url(
            f"{endpoint_url}/jobs",
            allow_http=False,
            resolve_dns=bool(self.profile.get("resolve_dns", True)),
        )
        headers = {"Authorization": f"Bearer {token}"}
        metadata = _spec_to_metadata(spec, job_id)

        try:
            with bundle_path.open("rb") as fh:
                with requests.post(
                    submit_url,
                    headers=headers,
                    data={"job_id": job_id, "metadata": json.dumps(metadata)},
                    files={"bundle": ("job_bundle.zip", fh, "application/zip")},
                    timeout=self.timeout_seconds,
                    allow_redirects=False,
                ) as resp:
                    status_code = resp.status_code
                    body_text = resp.text[:500]
                    try:
                        payload = resp.json()
                    except ValueError:
                        payload = None
        except requests.RequestException as exc:
            raise RuntimeError(_safe_redact(f"API submit failed: {exc}", (token,))) from None

        if status_code < 200 or status_code >= 300:
            body = _safe_redact(body_text, (token,))
            raise RuntimeError(f"API submit returned HTTP {status_code}: {body}")

        returned_id = job_id
        if isinstance(payload, dict) and payload.get("job_id"):
            returned_id = str(payload["job_id"])

        safe_id = sanitize_job_id(returned_id)
        logger.info("Submitted API job %s to %s", safe_id, _safe_redact(submit_url, (token,)))
        return safe_id

    def poll_status(self, remote_job_id: str) -> RemoteJobStatus:
        """Query and return the normalized status of a submitted remote job."""
        safe_id = sanitize_job_id(remote_job_id)
        if self.mode == "ssh":
            return self._poll_ssh(safe_id)
        return self._poll_api(safe_id)

    def poll(self, job_id: str) -> RemoteJobStatus:
        """Poll remote training job status."""
        return self.poll_status(job_id)

    def _poll_ssh(self, job_id: str) -> RemoteJobStatus:
        host, port, username, key_path = self._resolve_ssh_config()
        remote_job_dir = self._remote_job_dir(job_id)
        status_file = validate_remote_path(f"{remote_job_dir}/status.json")
        done_file = validate_remote_path(f"{remote_job_dir}/DONE.flag")
        fail_file = validate_remote_path(f"{remote_job_dir}/FAILED.flag")

        probe_cmd = (
            f"if [ -f {shlex.quote(status_file)} ]; then cat -- {shlex.quote(status_file)}; "
            f"elif [ -f {shlex.quote(done_file)} ]; then printf '{{\"state\":\"succeeded\"}}'; "
            f"elif [ -f {shlex.quote(fail_file)} ]; then printf '{{\"state\":\"failed\"}}'; "
            f"else printf '{{\"state\":\"running\"}}'; fi"
        )
        raw_out = self._ssh_exec(host, port, username, key_path, probe_cmd).strip()

        state = "running"
        message = ""
        progress: float | None = None
        metrics: dict[str, Any] = {}
        if raw_out:
            try:
                parsed = json.loads(raw_out)
                if isinstance(parsed, dict):
                    state = str(parsed.get("state") or parsed.get("status") or "running").lower()
                    message = str(parsed.get("message", ""))
                    if "progress" in parsed and parsed["progress"] is not None:
                        progress = float(parsed["progress"])
                    if isinstance(parsed.get("metrics"), dict):
                        metrics = parsed["metrics"]
            except ValueError:
                message = raw_out[:300]

        state_map = {
            "pending": RemoteJobStatus.PENDING,
            "queued": RemoteJobStatus.PENDING,
            "running": RemoteJobStatus.RUNNING,
            "succeeded": RemoteJobStatus.SUCCEEDED,
            "complete": RemoteJobStatus.SUCCEEDED,
            "completed": RemoteJobStatus.SUCCEEDED,
            "done": RemoteJobStatus.SUCCEEDED,
            "failed": RemoteJobStatus.FAILED,
            "error": RemoteJobStatus.FAILED,
            "timeout": RemoteJobStatus.TIMEOUT,
        }
        return state_map.get(state, RemoteJobStatus.RUNNING)

    def _poll_api(self, job_id: str) -> RemoteJobStatus:
        endpoint_url, token = self._resolve_api_config()
        status_url = validate_url(
            f"{endpoint_url}/jobs/{job_id}",
            allow_http=False,
            resolve_dns=bool(self.profile.get("resolve_dns", True)),
        )
        headers = {"Authorization": f"Bearer {token}"}

        try:
            with requests.get(
                status_url,
                headers=headers,
                timeout=self.timeout_seconds,
                allow_redirects=False,
            ) as resp:
                status_code = resp.status_code
                body_text = resp.text[:500]
                try:
                    payload = resp.json()
                except ValueError:
                    payload = None
        except requests.RequestException as exc:
            raise RuntimeError(_safe_redact(f"API poll failed: {exc}", (token,))) from None

        if status_code < 200 or status_code >= 300:
            body = _safe_redact(body_text, (token,))
            raise RuntimeError(f"API poll returned HTTP {status_code}: {body}")

        if not isinstance(payload, dict):
            raise RuntimeError("API poll returned invalid JSON payload.")

        state = str(payload.get("state") or payload.get("status") or "unknown").lower()
        state_map = {
            "pending": RemoteJobStatus.PENDING,
            "queued": RemoteJobStatus.PENDING,
            "running": RemoteJobStatus.RUNNING,
            "succeeded": RemoteJobStatus.SUCCEEDED,
            "complete": RemoteJobStatus.SUCCEEDED,
            "completed": RemoteJobStatus.SUCCEEDED,
            "done": RemoteJobStatus.SUCCEEDED,
            "failed": RemoteJobStatus.FAILED,
            "error": RemoteJobStatus.FAILED,
            "timeout": RemoteJobStatus.TIMEOUT,
        }
        return state_map.get(state, RemoteJobStatus.RUNNING)

    def fetch_artifacts(self, remote_job_id: str, output_dir: Path) -> RemoteArtifacts:
        """Download and unpack training artifacts for a completed remote job."""
        return self.download_artifacts(remote_job_id, output_dir)

    def download_artifacts(self, job_id: str, dest_dir: Path) -> RemoteArtifacts:
        """Download remote training artifacts archive and extract it safely via `safe_extract_archive`."""
        safe_id = sanitize_job_id(job_id)
        target_dir = Path(dest_dir).resolve()
        target_dir.mkdir(parents=True, exist_ok=True)

        if self.mode == "ssh":
            extracted = self._download_artifacts_ssh(safe_id, target_dir)
        else:
            extracted = self._download_artifacts_api(safe_id, target_dir)

        weights_path = _find_extracted_file(extracted, ("best.pt", "model.pt", "weights.pt"))
        onnx_path = _find_extracted_file(extracted, ("best.onnx", "model.onnx"))
        metrics_path = _find_extracted_file(extracted, ("metrics.json", "eval_metrics.json"))
        thresholds_path = _find_extracted_file(extracted, ("thresholds.json", "class_thresholds.json"))

        return _construct_dataclass(
            RemoteArtifacts,
            {
                "job_id": safe_id,
                "output_dir": target_dir,
                "artifact_dir": target_dir,
                "files": extracted,
                "weights_path": weights_path,
                "onnx_path": onnx_path,
                "metrics_path": metrics_path,
                "thresholds_path": thresholds_path,
            },
        )

    def _download_artifacts_ssh(self, job_id: str, target_dir: Path) -> list[Path]:
        host, port, username, key_path = self._resolve_ssh_config()
        remote_job_dir = self._remote_job_dir(job_id)
        remote_archive = validate_remote_path(f"{remote_job_dir}/artifacts.zip")

        with tempfile.TemporaryDirectory(prefix="b2_ssh_artifacts_") as tmp_dir:
            local_archive = Path(tmp_dir) / "artifacts.zip"
            self._ssh_download(host, port, username, key_path, remote_archive, local_archive)
            return safe_extract_archive(
                local_archive,
                target_dir,
                max_total_bytes=self.max_artifact_bytes,
            )

    def _download_artifacts_api(self, job_id: str, target_dir: Path) -> list[Path]:
        endpoint_url, token = self._resolve_api_config()
        artifact_url = validate_url(
            f"{endpoint_url}/jobs/{job_id}/artifacts",
            allow_http=False,
            resolve_dns=bool(self.profile.get("resolve_dns", True)),
        )
        headers = {"Authorization": f"Bearer {token}"}

        with tempfile.TemporaryDirectory(prefix="b2_api_artifacts_") as tmp_dir:
            local_archive = Path(tmp_dir) / "artifacts.zip"
            total_bytes = 0
            try:
                with requests.get(
                    artifact_url,
                    headers=headers,
                    stream=True,
                    timeout=self.timeout_seconds,
                    allow_redirects=False,
                ) as resp:
                    if resp.status_code < 200 or resp.status_code >= 300:
                        body = _safe_redact(resp.text[:500], (token,))
                        raise RuntimeError(f"API artifact download returned HTTP {resp.status_code}: {body}")

                    with local_archive.open("wb") as out_fh:
                        for chunk in resp.iter_content(chunk_size=_STREAM_CHUNK_SIZE):
                            if not chunk:
                                continue
                            total_bytes += len(chunk)
                            if total_bytes > self.max_artifact_bytes:
                                raise SafetyError(
                                    f"Downloaded artifact archive exceeded max_artifact_bytes ({self.max_artifact_bytes})."
                                )
                            out_fh.write(chunk)
            except SafetyError:
                raise
            except requests.RequestException as exc:
                raise RuntimeError(_safe_redact(f"API artifact download failed: {exc}", (token,))) from exc

            return safe_extract_archive(
                local_archive,
                target_dir,
                max_total_bytes=self.max_artifact_bytes,
            )

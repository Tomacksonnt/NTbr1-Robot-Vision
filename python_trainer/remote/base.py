"""Base abstractions and security helpers for remote training backends."""

from __future__ import annotations

import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Sequence

_JOB_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]{0,48}$")

_FORBIDDEN_SECRET_NAMES = frozenset(
    {
        ".env",
        ".netrc",
        "kaggle.json",
        "credentials.json",
        "token.json",
        "service_account.json",
        "id_rsa",
        "id_ed25519",
        "id_ecdsa",
    }
)
_FORBIDDEN_SECRET_SUFFIXES = (".pem", ".key", ".pfx", ".p12")


def is_forbidden_secret_file(path: Path) -> bool:
    """Return True if ``path`` looks like a credential, key, or secret file."""
    name = path.name.lower()
    if name in _FORBIDDEN_SECRET_NAMES or name.startswith(".env.") or name.startswith("secrets."):
        return True
    if name.endswith(_FORBIDDEN_SECRET_SUFFIXES):
        return True
    return False


class RemoteJobStatus(str, Enum):
    """Normalized lifecycle status for a remote training job."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    TIMEOUT = "TIMEOUT"


@dataclass
class RemoteJobSpec:
    """Configuration specification for a remote training job."""

    job_id: str
    dataset_dir: Path
    model_config_path: Path
    epochs: int = 50
    batch_size: int = 16
    img_size: tuple[int, int] = (640, 640)
    base_checkpoint: Path | None = None
    extra_args: dict[str, Any] = field(default_factory=dict)


@dataclass
class RemoteArtifacts:
    """Paths to artifacts retrieved from a completed remote training job."""

    output_dir: Path
    onnx_path: Path | None = None
    meta_path: Path | None = None
    checkpoint_path: Path | None = None
    eval_report_path: Path | None = None


def redact_secrets(text: str, secret_values: Sequence[str]) -> str:
    """Replace all non-empty secret strings in ``text`` with ``[REDACTED]``."""
    if not text:
        return text
    redacted = text
    # Sort longest-first to avoid partial redaction of overlapping secret substrings.
    unique_secrets = sorted(
        {secret for secret in secret_values if isinstance(secret, str) and secret},
        key=len,
        reverse=True,
    )
    for secret in unique_secrets:
        redacted = redacted.replace(secret, "[REDACTED]")
    return redacted


def sanitize_job_id(job_id: str) -> str:
    """Validate a job identifier against ``^[a-z0-9][a-z0-9-]{0,48}$``."""
    if not isinstance(job_id, str) or not _JOB_ID_PATTERN.fullmatch(job_id):
        raise ValueError(
            "Invalid job_id: must match '^[a-z0-9][a-z0-9-]{0,48}$' "
            f"(got {job_id!r})"
        )
    return job_id


class IRemoteTrainer(ABC):
    """Abstract interface for remote GPU training providers."""

    @abstractmethod
    def prepare_bundle(self, spec: RemoteJobSpec, work_dir: Path) -> Path:
        """Package dataset, config, and training script into a deployable bundle."""

    @abstractmethod
    def submit_job(self, bundle_path: Path, spec: RemoteJobSpec) -> str:
        """Upload the bundle and launch the remote training job, returning its ID."""

    @abstractmethod
    def poll_status(self, remote_job_id: str) -> RemoteJobStatus:
        """Query and return the normalized status of a submitted remote job."""

    @abstractmethod
    def fetch_artifacts(self, remote_job_id: str, output_dir: Path) -> RemoteArtifacts:
        """Download and unpack training artifacts for a completed remote job."""

    def run_full_lifecycle(
        self,
        spec: RemoteJobSpec,
        work_dir: Path,
        output_dir: Path,
        poll_interval_s: float = 30.0,
        timeout_s: float = 10800.0,
    ) -> RemoteArtifacts:
        """Execute prepare -> submit -> poll -> fetch end to end."""
        sanitize_job_id(spec.job_id)
        if poll_interval_s < 0:
            raise ValueError("poll_interval_s must be >= 0")
        if timeout_s <= 0:
            raise ValueError("timeout_s must be > 0")

        bundle_path = self.prepare_bundle(spec, work_dir)
        remote_job_id = self.submit_job(bundle_path, spec)

        deadline = time.monotonic() + timeout_s
        while True:
            status = self.poll_status(remote_job_id)
            if status is RemoteJobStatus.SUCCEEDED:
                return self.fetch_artifacts(remote_job_id, output_dir)
            if status is RemoteJobStatus.FAILED:
                raise RuntimeError(
                    f"Remote training job '{remote_job_id}' failed."
                )
            if status is RemoteJobStatus.TIMEOUT:
                raise TimeoutError(
                    f"Remote training job '{remote_job_id}' reported timeout."
                )

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"Remote training job '{remote_job_id}' timed out after {timeout_s}s."
                )
            time.sleep(min(poll_interval_s, remaining))


__all__ = [
    "IRemoteTrainer",
    "RemoteArtifacts",
    "RemoteJobSpec",
    "RemoteJobStatus",
    "is_forbidden_secret_file",
    "redact_secrets",
    "sanitize_job_id",
]

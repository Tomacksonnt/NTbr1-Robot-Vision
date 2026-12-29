"""Remote training backend abstractions and implementations."""

from .base import (
    IRemoteTrainer,
    RemoteArtifacts,
    RemoteJobSpec,
    RemoteJobStatus,
    redact_secrets,
    sanitize_job_id,
)
from .colab_trainer import ColabRemoteTrainer
from .kaggle_trainer import KaggleRemoteTrainer
from .ssh_api_trainer import SshApiRemoteTrainer, validate_host, validate_remote_path

__all__ = [
    "RemoteJobStatus",
    "RemoteJobSpec",
    "RemoteArtifacts",
    "IRemoteTrainer",
    "redact_secrets",
    "sanitize_job_id",
    "KaggleRemoteTrainer",
    "ColabRemoteTrainer",
    "SshApiRemoteTrainer",
    "validate_remote_path",
    "validate_host",
]

"""Offline deterministic CLIP-space text encoder and backend factory for YOLO-World."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["OfflineClipTextEncoder", "ClipBackendFactory"]

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _sha256_unit_vector(key: str, embed_dim: int, seed: int) -> np.ndarray:
    """Map an arbitrary string key deterministically to an L2-unit float64 vector."""
    digest = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).digest()
    seed_int = int.from_bytes(digest[:16], byteorder="little", signed=False)
    rng = np.random.Generator(np.random.PCG64(seed_int))
    vec = rng.standard_normal(embed_dim, dtype=np.float64)
    norm = float(np.linalg.norm(vec))
    if norm < 1e-12:
        vec[0] = 1.0
        norm = 1.0
    return vec / norm


def _char_ngrams(token: str, min_n: int = 3, max_n: int = 4) -> list[str]:
    """Extract boundary-marked character n-grams for morphological similarity."""
    padded = f"<{token}>"
    grams: list[str] = []
    for n in range(min_n, max_n + 1):
        if len(padded) < n:
            continue
        for i in range(len(padded) - n + 1):
            grams.append(padded[i : i + n])
    return grams


class OfflineClipTextEncoder(nn.Module):
    """Zero-network deterministic CLIP-space text encoder using token + subword pooling.

    Maps text prompts to L2-normalized ``(K, embed_dim)`` ``torch.float32`` embeddings.
    Multi-word prompts (e.g., ``"red cube"``) share strong positive cosine similarity
    with constituent words (e.g., ``"cube"``) via shared token and character-ngram pooling.
    """

    def __init__(self, embed_dim: int = 512, seed: int = 2026) -> None:
        super().__init__()
        if embed_dim <= 0:
            raise ValueError(f"embed_dim must be positive, got {embed_dim}.")
        self.embed_dim = int(embed_dim)
        self.seed = int(seed)

    @lru_cache(maxsize=4096)
    def _encode_prompt_cached(self, prompt: str) -> tuple[float, ...]:
        normalized = " ".join(prompt.strip().lower().split())
        tokens = _TOKEN_RE.findall(normalized)
        acc = np.zeros(self.embed_dim, dtype=np.float64)

        if not tokens:
            fallback_key = normalized if normalized else "<empty>"
            acc += _sha256_unit_vector(f"fallback:{fallback_key}", self.embed_dim, self.seed)
        else:
            for tok in tokens:
                acc += _sha256_unit_vector(f"tok:{tok}", self.embed_dim, self.seed)
                ngrams = _char_ngrams(tok, min_n=3, max_n=4)
                if ngrams:
                    sub = np.zeros(self.embed_dim, dtype=np.float64)
                    for gram in ngrams:
                        sub += _sha256_unit_vector(f"ng:{gram}", self.embed_dim, self.seed)
                    sub_norm = float(np.linalg.norm(sub))
                    if sub_norm > 1e-12:
                        acc += 0.35 * (sub / sub_norm)

            if len(tokens) > 1:
                phrase = " ".join(tokens)
                acc += 0.20 * _sha256_unit_vector(
                    f"phrase:{phrase}", self.embed_dim, self.seed
                )

        norm = float(np.linalg.norm(acc))
        if norm < 1e-12:
            acc[0] = 1.0
            norm = 1.0
        unit = (acc / norm).astype(np.float32)
        return tuple(float(v) for v in unit)

    @torch.no_grad()
    def encode(
        self,
        prompts: str | Sequence[str],
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        """Encode one or more text prompts into ``(K, embed_dim)`` unit-norm float32 tensor."""
        if isinstance(prompts, str):
            prompt_list = [prompts]
        else:
            prompt_list = [str(p) for p in prompts]

        if not prompt_list:
            out = torch.empty((0, self.embed_dim), dtype=torch.float32)
            return out.to(device) if device is not None else out

        rows = [self._encode_prompt_cached(p) for p in prompt_list]
        tensor = torch.tensor(rows, dtype=torch.float32)
        tensor = F.normalize(tensor, p=2.0, dim=-1, eps=1e-6)
        if device is not None:
            tensor = tensor.to(device)
        return tensor

    def forward(
        self,
        prompts: str | Sequence[str],
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        """Alias for :meth:`encode`."""
        return self.encode(prompts, device=device)


class _OptionalOpenClipEncoder(nn.Module):
    """Wrapper around ``open_clip`` when explicitly requested and installed."""

    def __init__(
        self,
        model_name: str = "ViT-B-32",
        pretrained: str = "laion2b_s34b_b79k",
        embed_dim: int = 512,
    ) -> None:
        super().__init__()
        import open_clip  # type: ignore[import-not-found]

        model, _, _ = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        self.model = model.eval()
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.embed_dim = int(embed_dim)

    @torch.no_grad()
    def encode(
        self,
        prompts: str | Sequence[str],
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        prompt_list = [prompts] if isinstance(prompts, str) else [str(p) for p in prompts]
        if not prompt_list:
            return torch.empty((0, self.embed_dim), dtype=torch.float32, device=device)
        tokens = self.tokenizer(prompt_list)
        if device is not None:
            tokens = tokens.to(device)
            self.model = self.model.to(device)
        feats = self.model.encode_text(tokens).float()
        return F.normalize(feats, p=2.0, dim=-1, eps=1e-6)

    def forward(
        self,
        prompts: str | Sequence[str],
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        return self.encode(prompts, device=device)


class _OptionalTransformersClipEncoder(nn.Module):
    """Wrapper around HuggingFace ``transformers`` CLIP when explicitly requested and installed."""

    def __init__(
        self,
        model_name: str = "openai/clip-vit-base-patch32",
        embed_dim: int = 512,
    ) -> None:
        super().__init__()
        from transformers import CLIPModel, CLIPTokenizer  # type: ignore[import-not-found]

        self.tokenizer = CLIPTokenizer.from_pretrained(model_name, local_files_only=True)
        self.model = CLIPModel.from_pretrained(model_name, local_files_only=True).eval()
        self.embed_dim = int(embed_dim)

    @torch.no_grad()
    def encode(
        self,
        prompts: str | Sequence[str],
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        prompt_list = [prompts] if isinstance(prompts, str) else [str(p) for p in prompts]
        if not prompt_list:
            return torch.empty((0, self.embed_dim), dtype=torch.float32, device=device)
        inputs = self.tokenizer(prompt_list, padding=True, truncation=True, return_tensors="pt")
        if device is not None:
            inputs = {k: v.to(device) for k, v in inputs.items()}
            self.model = self.model.to(device)
        feats = self.model.get_text_features(**inputs).float()
        return F.normalize(feats, p=2.0, dim=-1, eps=1e-6)

    def forward(
        self,
        prompts: str | Sequence[str],
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        return self.encode(prompts, device=device)


class ClipBackendFactory:
    """Factory creating text encoders, defaulting cleanly to ``OfflineClipTextEncoder``."""

    @staticmethod
    def create(
        backend: str = "auto",
        embed_dim: int = 512,
        seed: int = 2026,
        fallback_to_offline: bool = True,
        **kwargs: Any,
    ) -> nn.Module:
        """Create a CLIP-space text encoder for YOLO-World.

        Args:
            backend: One of ``"auto"``, ``"offline"``, ``"open_clip"``, ``"transformers"``.
                ``"auto"`` and ``"offline"`` return :class:`OfflineClipTextEncoder` without
                performing any network calls.
            embed_dim: Output embedding dimensionality (default ``512``).
            seed: Deterministic seed for :class:`OfflineClipTextEncoder`.
            fallback_to_offline: If an optional external backend is requested but missing
                or unavailable offline, fall back to :class:`OfflineClipTextEncoder` when True.
        """
        mode = str(backend).strip().lower()
        if mode in {"auto", "offline"}:
            return OfflineClipTextEncoder(embed_dim=embed_dim, seed=seed)

        if mode == "open_clip":
            try:
                return _OptionalOpenClipEncoder(embed_dim=embed_dim, **kwargs)
            except Exception as exc:
                if not fallback_to_offline:
                    raise RuntimeError(
                        "Requested 'open_clip' backend is unavailable."
                    ) from exc
                return OfflineClipTextEncoder(embed_dim=embed_dim, seed=seed)

        if mode == "transformers":
            try:
                return _OptionalTransformersClipEncoder(embed_dim=embed_dim, **kwargs)
            except Exception as exc:
                if not fallback_to_offline:
                    raise RuntimeError(
                        "Requested 'transformers' CLIP backend is unavailable."
                    ) from exc
                return OfflineClipTextEncoder(embed_dim=embed_dim, seed=seed)

        raise ValueError(
            f"Unsupported text encoder backend {backend!r}. "
            "Expected 'auto', 'offline', 'open_clip', or 'transformers'."
        )

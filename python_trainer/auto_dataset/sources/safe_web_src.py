"""Safe web image collection with SSRF protection, EXIF stripping, and strict validation."""

from __future__ import annotations

from abc import ABC, abstractmethod
import hashlib
import io
import os
from pathlib import Path
import tempfile
from typing import Any

from PIL import Image
import requests

from ..safety import (
    SafetyError,
    safe_download,
    sanitize_class_name,
    validate_image_bytes,
    validate_url,
)

__all__ = [
    "BaseSearchProvider",
    "StaticUrlListProvider",
    "JsonApiSearchProvider",
    "SafeWebImageSource",
]

_CONTAINER_KEYS = ("results", "items", "images", "data", "urls", "hits", "photos", "value")
_URL_FIELD_KEYS = (
    "url",
    "image_url",
    "imageUrl",
    "contentUrl",
    "src",
    "original",
    "link",
    "webformatURL",
    "largeImageURL",
)
_NESTED_URL_KEYS = ("original", "large", "full", "regular", "medium", "url")


class BaseSearchProvider(ABC):
    """Abstract provider that resolves a text query into candidate image URLs."""

    @abstractmethod
    def search(self, query: str, limit: int) -> list[str]:
        """Return up to `limit` candidate image URLs for `query`."""


class StaticUrlListProvider(BaseSearchProvider):
    """Offline or pre-curated URL provider backed by an in-memory mapping."""

    def __init__(self, urls_by_query: dict[str, list[str]]) -> None:
        self._urls_by_query: dict[str, list[str]] = {
            str(k): list(v) for k, v in urls_by_query.items()
        }
        self._normalized_lookup: dict[str, list[str]] = {
            self._normalize_key(k): list(v) for k, v in self._urls_by_query.items()
        }

    @staticmethod
    def _normalize_key(query: str) -> str:
        return " ".join(query.strip().lower().replace("_", " ").split())

    def search(self, query: str, limit: int) -> list[str]:
        if limit <= 0:
            return []
        urls = self._urls_by_query.get(query)
        if urls is None:
            urls = self._normalized_lookup.get(self._normalize_key(query), [])
        return list(urls[:limit])


class JsonApiSearchProvider(BaseSearchProvider):
    """HTTPS JSON API image search provider configured solely via environment variables."""

    def __init__(
        self,
        endpoint_url_env: str = "B2_IMAGE_SEARCH_URL",
        api_key_env: str = "B2_IMAGE_SEARCH_KEY",
        timeout: float = 10.0,
        session: Any = None,
        allow_http: bool = False,
        resolve_dns: bool = True,
    ) -> None:
        self.endpoint_url_env = endpoint_url_env
        self.api_key_env = api_key_env
        self.timeout = timeout
        self.session = session
        self.allow_http = allow_http
        self.resolve_dns = resolve_dns

    @staticmethod
    def _extract_url_from_item(item: Any) -> str | None:
        if isinstance(item, str):
            cleaned = item.strip()
            return cleaned or None
        if not isinstance(item, dict):
            return None
        for key in _URL_FIELD_KEYS:
            val = item.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
            if isinstance(val, dict):
                for nested_key in _NESTED_URL_KEYS:
                    nested_val = val.get(nested_key)
                    if isinstance(nested_val, str) and nested_val.strip():
                        return nested_val.strip()
        return None

    @classmethod
    def _extract_urls(cls, payload: Any, limit: int) -> list[str]:
        raw_items: list[Any] = []
        if isinstance(payload, list):
            raw_items = payload
        elif isinstance(payload, dict):
            for key in _CONTAINER_KEYS:
                candidate = payload.get(key)
                if isinstance(candidate, list):
                    raw_items = candidate
                    break

        urls: list[str] = []
        seen: set[str] = set()
        for item in raw_items:
            url = cls._extract_url_from_item(item)
            if url and url not in seen:
                seen.add(url)
                urls.append(url)
                if len(urls) >= limit:
                    break
        return urls

    def search(self, query: str, limit: int) -> list[str]:
        if limit <= 0:
            return []

        raw_endpoint = os.environ.get(self.endpoint_url_env, "").strip()
        if not raw_endpoint:
            raise SafetyError(
                f"Search endpoint environment variable {self.endpoint_url_env!r} is not set."
            )

        endpoint = validate_url(
            raw_endpoint,
            allow_http=self.allow_http,
            resolve_dns=self.resolve_dns,
        )

        api_key = os.environ.get(self.api_key_env, "").strip()
        headers: dict[str, str] = {"Accept": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        http_client = self.session if self.session is not None else requests
        try:
            resp = http_client.get(
                endpoint,
                params={"q": query, "limit": limit},
                headers=headers,
                timeout=self.timeout,
                allow_redirects=False,
            )
        except requests.RequestException as exc:
            # Do not chain raw exception details that might leak sensitive headers.
            raise SafetyError(
                f"Image search API request failed ({type(exc).__name__})."
            ) from None

        if resp.status_code < 200 or resp.status_code >= 300:
            raise SafetyError(
                f"Image search API returned HTTP status {resp.status_code}."
            )

        try:
            payload = resp.json()
        except ValueError:
            raise SafetyError("Image search API returned invalid JSON payload.") from None

        return self._extract_urls(payload, limit=limit)


class SafeWebImageSource:
    """Downloads, validates, sanitizes (EXIF-free RGB JPEG), and stores web images safely."""

    def __init__(
        self,
        provider: BaseSearchProvider,
        min_size: tuple[int, int] = (128, 128),
        max_bytes: int = 15 * 1024 * 1024,
        timeout: float = 10.0,
        session: Any = None,
        allow_http: bool = False,
        resolve_dns: bool = True,
    ) -> None:
        self.provider = provider
        self.min_size = min_size
        self.max_bytes = max_bytes
        self.timeout = timeout
        self.session = session
        self.allow_http = allow_http
        self.resolve_dns = resolve_dns

    def _reencode_clean_jpeg(self, src_path: Path) -> bytes:
        raw_bytes = src_path.read_bytes()
        validate_image_bytes(
            raw_bytes,
            max_bytes=self.max_bytes,
            min_size=self.min_size,
        )

        with Image.open(src_path) as img:
            width, height = img.size
            if width < self.min_size[0] or height < self.min_size[1]:
                raise SafetyError(
                    f"Image dimensions ({width}x{height}) smaller than min_size "
                    f"({self.min_size[0]}x{self.min_size[1]})."
                )
            rgb_img = img.convert("RGB")
            # Rebuild image from raw pixel bytes to strip all EXIF/XMP/ICC metadata.
            clean_img = Image.frombytes("RGB", rgb_img.size, rgb_img.tobytes())
            out_buf = io.BytesIO()
            clean_img.save(out_buf, format="JPEG", quality=92)
            return out_buf.getvalue()

    @staticmethod
    def _atomic_write_bytes(dest_path: Path, data: bytes) -> None:
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=dest_path.parent,
                prefix=f".{dest_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_path = Path(tmp_file.name)
                tmp_file.write(data)
                tmp_file.flush()
                os.fsync(tmp_file.fileno())
            tmp_path.replace(dest_path)
        except BaseException:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
            raise

    def collect(
        self,
        class_name: str,
        limit: int,
        output_dir: Path,
    ) -> tuple[list[Path], dict[str, int]]:
        """Collect up to `limit` verified, EXIF-free JPEG images for `class_name`."""
        safe_cls = sanitize_class_name(class_name)
        resolved_output = Path(output_dir).resolve()
        class_dir = (resolved_output / safe_cls).resolve()
        if not class_dir.is_relative_to(resolved_output) or class_dir == resolved_output:
            raise SafetyError(
                f"Target class directory {class_dir} escapes output_dir {resolved_output}."
            )
        class_dir.mkdir(parents=True, exist_ok=True)

        target_limit = max(0, int(limit))
        stats: dict[str, int] = {
            "requested": target_limit,
            "saved": 0,
            "rejected": 0,
            "failed": 0,
        }
        saved_paths: list[Path] = []
        if target_limit == 0:
            return (saved_paths, stats)

        query = safe_cls.replace("_", " ")
        try:
            candidate_urls = self.provider.search(query, limit=target_limit * 2)
        except SafetyError:
            stats["rejected"] += 1
            return (saved_paths, stats)
        except (OSError, requests.RequestException):
            stats["failed"] += 1
            return (saved_paths, stats)

        seen_hashes: set[str] = set()
        with tempfile.TemporaryDirectory(prefix=".dl_", dir=class_dir) as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            for idx, url in enumerate(candidate_urls):
                if len(saved_paths) >= target_limit:
                    break

                tmp_download_path = tmp_dir / f"candidate_{idx}.bin"
                try:
                    safe_download(
                        url,
                        tmp_download_path,
                        allowed_dir=class_dir,
                        max_bytes=self.max_bytes,
                        timeout=self.timeout,
                        session=self.session,
                        min_image_size=self.min_size,
                        verify_image=True,
                        allow_http=self.allow_http,
                        resolve_dns=self.resolve_dns,
                    )
                    clean_jpeg = self._reencode_clean_jpeg(tmp_download_path)
                    short_hash = hashlib.sha256(clean_jpeg).hexdigest()[:16]
                    if short_hash in seen_hashes:
                        continue

                    dest_path = (class_dir / f"{short_hash}.jpg").resolve()
                    if not dest_path.is_relative_to(resolved_output):
                        raise SafetyError(
                            f"Destination file {dest_path} escapes output_dir {resolved_output}."
                        )

                    self._atomic_write_bytes(dest_path, clean_jpeg)
                    seen_hashes.add(short_hash)
                    saved_paths.append(dest_path)
                    stats["saved"] += 1
                except SafetyError:
                    stats["rejected"] += 1
                except (OSError, requests.RequestException):
                    stats["failed"] += 1
                finally:
                    tmp_download_path.unlink(missing_ok=True)

        return (saved_paths, stats)

"""Security and safety primitives for automated dataset ingestion.

Protects the training pipeline against:
- Command injection & path traversal via class/category names or file paths
- Server-Side Request Forgery (SSRF), including DNS rebinding / redirect hops
- Malicious non-image payloads disguised with image extensions & decompression bombs
- Archive extraction attacks (Zip-Slip, symlink/hardlink escape, Zip/Tar bombs)
"""

from __future__ import annotations

import io
import ipaddress
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import socket
import stat
import tarfile
import tempfile
import threading
from typing import Any
import urllib.parse
import warnings
import zipfile

from PIL import Image, UnidentifiedImageError
import requests

__all__ = [
    "SafetyError",
    "sanitize_class_name",
    "validate_url",
    "detect_image_magic",
    "validate_image_bytes",
    "safe_download",
    "safe_extract_archive",
]

_CHUNK_SIZE = 65536
_CLASS_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_FORBIDDEN_CLASS_TOKENS = ("..", "/", "\\", ";", "|", "&", "$", "`", "\x00", "\r", "\n")
_BLOCKED_HOSTNAMES = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "ip6-localhost",
        "ip6-loopback",
        "metadata.google.internal",
        "metadata",
        "instance-data",
    }
)
_BLOCKED_HOSTNAME_SUFFIXES = (".local", ".localhost", ".internal")
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
_CGNAT_NETWORK = ipaddress.ip_network("100.64.0.0/10")
_PIL_LOCK = threading.Lock()


class SafetyError(ValueError):
    """Raised when an input, URL, network response, image, or archive violates safety rules."""


def sanitize_class_name(name: str) -> str:
    """Validate and normalize a dataset class name into a safe identifier."""
    if not isinstance(name, str):
        raise SafetyError("Class name must be a string.")

    for token in _FORBIDDEN_CLASS_TOKENS:
        if token in name:
            raise SafetyError(f"Class name contains forbidden sequence: {token!r}")

    cleaned = re.sub(r"[ \t]+", "_", name.strip(" \t"))
    if not cleaned:
        raise SafetyError("Class name must not be empty.")
    if len(cleaned) > 64:
        raise SafetyError(f"Class name exceeds maximum length of 64 characters ({len(cleaned)}).")
    if not _CLASS_NAME_RE.fullmatch(cleaned):
        raise SafetyError(
            f"Class name {cleaned!r} does not match required pattern '^[A-Za-z0-9][A-Za-z0-9_-]{{0,63}}$'."
        )
    return cleaned


def _validate_ip_obj(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address, context: str) -> None:
    """Reject non-public / restricted IPv4 and IPv6 addresses."""
    candidates: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = [ip_obj]
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        candidates.append(ip_obj.ipv4_mapped)

    for addr in candidates:
        if (
            not addr.is_global
            or addr.is_private
            or addr.is_loopback
            or addr.is_link_local
            or addr.is_multicast
            or addr.is_reserved
            or addr.is_unspecified
            or (isinstance(addr, ipaddress.IPv4Address) and addr in _CGNAT_NETWORK)
        ):
            raise SafetyError(f"Blocked restricted IP address {addr} for {context}.")


def _parse_ip_literal(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """Attempt to parse a hostname as an IP literal, rejecting ambiguous numeric forms."""
    if "%" in host:
        raise SafetyError("IPv6 zone identifiers are not allowed in URLs.")

    try:
        return ipaddress.ip_address(host)
    except ValueError:
        pass

    # Guard against decimal/hex/octal integer IPv4 encodings (e.g. 2130706433, 0x7f000001, 0177.0.0.1)
    if host.isdigit() or host.lower().startswith("0x"):
        raise SafetyError(f"Numeric/hex IP encoding {host!r} is not allowed.")
    parts = host.split(".")
    if 2 <= len(parts) <= 4 and all(p.isdigit() or p.lower().startswith("0x") for p in parts):
        raise SafetyError(f"Non-canonical numeric IPv4 literal {host!r} is not allowed.")

    return None


def validate_url(url: str, allow_http: bool = False, resolve_dns: bool = True) -> str:
    """Validate a URL against SSRF, credential injection, and unsafe schemes."""
    if not isinstance(url, str):
        raise SafetyError("URL must be a string.")

    cleaned = url.strip()
    if not cleaned:
        raise SafetyError("URL must not be empty.")
    if any(ch in cleaned for ch in ("\x00", "\r", "\n", "\t")):
        raise SafetyError("URL contains forbidden control characters.")

    try:
        parsed = urllib.parse.urlsplit(cleaned)
    except ValueError as exc:
        raise SafetyError(f"Malformed URL: {exc}") from exc

    scheme = parsed.scheme.lower()
    allowed_schemes = {"http", "https"} if allow_http else {"https"}
    if scheme not in allowed_schemes:
        raise SafetyError(f"Disallowed URL scheme {scheme!r}; allowed: {sorted(allowed_schemes)}.")

    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise SafetyError("URLs containing userinfo credentials are not permitted.")

    raw_hostname = parsed.hostname
    if not raw_hostname:
        raise SafetyError("URL is missing a valid hostname.")

    try:
        port = parsed.port
    except ValueError as exc:
        raise SafetyError(f"URL has an invalid port: {exc}") from exc

    hostname = raw_hostname.strip().rstrip(".").lower()
    if not hostname:
        raise SafetyError("URL hostname is empty after normalization.")

    if hostname in _BLOCKED_HOSTNAMES or hostname.endswith(_BLOCKED_HOSTNAME_SUFFIXES):
        raise SafetyError(f"Blocked internal hostname {hostname!r}.")

    ip_literal = _parse_ip_literal(hostname)
    if ip_literal is not None:
        _validate_ip_obj(ip_literal, context=f"URL host {hostname!r}")

    if resolve_dns:
        effective_port = port or (443 if scheme == "https" else 80)
        try:
            addr_infos = socket.getaddrinfo(raw_hostname, effective_port, type=socket.SOCK_STREAM)
        except (socket.gaierror, OSError) as exc:
            raise SafetyError(f"DNS resolution failed for {hostname!r}: {exc}") from exc

        if not addr_infos:
            raise SafetyError(f"DNS resolution returned no addresses for {hostname!r}.")

        for _family, _socktype, _proto, _canonname, sockaddr in addr_infos:
            raw_ip = str(sockaddr[0]).split("%", 1)[0]
            try:
                resolved_ip = ipaddress.ip_address(raw_ip)
            except ValueError as exc:
                raise SafetyError(f"Resolved invalid IP address {raw_ip!r} for {hostname!r}.") from exc
            _validate_ip_obj(resolved_ip, context=f"resolved host {hostname!r}")

    return cleaned


def detect_image_magic(data: bytes) -> str | None:
    """Inspect magic bytes at the start of `data` to identify JPEG, PNG, or WebP."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        return None
    buf = bytes(data[:12])
    if len(buf) >= 3 and buf[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if len(buf) >= 8 and buf[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if len(buf) >= 12 and buf[:4] == b"RIFF" and buf[8:12] == b"WEBP":
        return "webp"
    return None


def validate_image_bytes(
    data: bytes,
    max_bytes: int = 15 * 1024 * 1024,
    min_size: tuple[int, int] = (32, 32),
    max_pixels: int = 25_000_000,
) -> tuple[str, int, int]:
    """Verify byte size, true magic signature, dimensions, pixel count, and structural integrity."""
    if not isinstance(data, (bytes, bytearray)):
        raise SafetyError("Image payload must be bytes.")
    if len(data) == 0:
        raise SafetyError("Image payload is empty.")
    if len(data) > max_bytes:
        raise SafetyError(f"Image payload ({len(data)} bytes) exceeds max_bytes ({max_bytes}).")

    magic_fmt = detect_image_magic(data)
    if magic_fmt is None:
        raise SafetyError("Payload failed magic-byte verification (expected JPEG, PNG, or WebP).")

    try:
        with _PIL_LOCK:
            prev_max_pixels = Image.MAX_IMAGE_PIXELS
            Image.MAX_IMAGE_PIXELS = max_pixels
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", Image.DecompressionBombWarning)
                    with Image.open(io.BytesIO(data)) as img:
                        width, height = img.size
                        pil_fmt = (img.format or "").lower()
                        if width <= 0 or height <= 0:
                            raise SafetyError(f"Invalid image dimensions: {width}x{height}.")
                        if width * height > max_pixels:
                            raise SafetyError(
                                f"Image pixel count ({width * height}) exceeds max_pixels ({max_pixels})."
                            )
                        if width < min_size[0] or height < min_size[1]:
                            raise SafetyError(
                                f"Image dimensions ({width}x{height}) smaller than min_size ({min_size[0]}x{min_size[1]})."
                            )
                        if pil_fmt not in {"jpeg", "png", "webp"} or pil_fmt != magic_fmt:
                            raise SafetyError(
                                f"Image format mismatch between magic ({magic_fmt!r}) and decoder ({pil_fmt!r})."
                            )
                        img.verify()
            finally:
                Image.MAX_IMAGE_PIXELS = prev_max_pixels
    except SafetyError:
        raise
    except (
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
        UnidentifiedImageError,
        OSError,
        SyntaxError,
        ValueError,
    ) as exc:
        raise SafetyError(f"Invalid or corrupted image payload: {exc}") from exc

    return (magic_fmt, width, height)


def _ensure_within_directory(path: Path, root_dir: Path, label: str = "Destination path") -> Path:
    """Resolve `path` and verify it stays strictly inside `root_dir` (not escaping via .. or symlinks)."""
    resolved_root = root_dir.resolve()
    resolved_target = path.resolve()
    if not resolved_target.is_relative_to(resolved_root):
        raise SafetyError(f"{label} {path} escapes allowed directory {resolved_root}.")
    return resolved_target


def safe_download(
    url: str,
    dest_path: Path,
    allowed_dir: Path | None = None,
    max_bytes: int = 15 * 1024 * 1024,
    timeout: float = 10.0,
    max_redirects: int = 3,
    session: Any = None,
    min_image_size: tuple[int, int] = (32, 32),
    verify_image: bool = True,
    allow_http: bool = False,
    resolve_dns: bool = True,
) -> Path:
    """Download a resource safely with redirect-hop SSRF re-validation, size cap, and atomic write."""
    dest = Path(dest_path)
    if max_bytes <= 0:
        raise SafetyError("max_bytes must be positive.")
    if max_redirects < 0:
        raise SafetyError("max_redirects must be non-negative.")

    if allowed_dir is not None:
        allowed_root = Path(allowed_dir).resolve()
        resolved_dest = _ensure_within_directory(dest, allowed_root, label="Download destination")
        if resolved_dest == allowed_root:
            raise SafetyError("Download destination cannot be the allowed_dir directory itself.")

    if dest.exists() and (dest.is_dir() or dest.is_symlink()):
        raise SafetyError(f"Refusing to overwrite directory or symlink at {dest}.")

    current_url = validate_url(url, allow_http=allow_http, resolve_dns=resolve_dns)
    http_client = session if session is not None else requests

    payload: bytes | None = None
    try:
        for hop in range(max_redirects + 1):
            with http_client.get(
                current_url,
                stream=True,
                timeout=timeout,
                allow_redirects=False,
            ) as resp:
                if resp.status_code in _REDIRECT_STATUSES:
                    if hop >= max_redirects:
                        raise SafetyError(f"Exceeded maximum redirects ({max_redirects}).")
                    location = resp.headers.get("Location")
                    if not location:
                        raise SafetyError("Redirect response is missing a Location header.")
                    next_url = urllib.parse.urljoin(current_url, location.strip())
                    current_url = validate_url(
                        next_url,
                        allow_http=allow_http,
                        resolve_dns=resolve_dns,
                    )
                    continue

                if resp.status_code < 200 or resp.status_code >= 300:
                    raise SafetyError(f"Download failed with HTTP status {resp.status_code}.")

                content_length = resp.headers.get("Content-Length")
                if content_length is not None:
                    try:
                        declared_len = int(content_length)
                    except ValueError:
                        declared_len = -1
                    if declared_len > max_bytes:
                        raise SafetyError(
                            f"Declared Content-Length ({declared_len}) exceeds max_bytes ({max_bytes})."
                        )

                buffer = bytearray()
                for chunk in resp.iter_content(chunk_size=_CHUNK_SIZE):
                    if not chunk:
                        continue
                    if len(buffer) + len(chunk) > max_bytes:
                        raise SafetyError(f"Download stream exceeded max_bytes ({max_bytes}).")
                    buffer.extend(chunk)

                payload = bytes(buffer)
                break
    except SafetyError:
        raise
    except requests.RequestException as exc:
        raise SafetyError(f"HTTP request failed: {exc}") from exc

    if payload is None or len(payload) == 0:
        raise SafetyError("Downloaded payload is empty.")

    if verify_image:
        validate_image_bytes(payload, max_bytes=max_bytes, min_size=min_image_size)

    dest.parent.mkdir(parents=True, exist_ok=True)
    if allowed_dir is not None:
        _ensure_within_directory(dest, Path(allowed_dir), label="Download destination")

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=dest.parent,
            prefix=f".{dest.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(payload)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())

        tmp_path.replace(dest)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise

    return dest


def _resolve_safe_member_dest(raw_name: str, target_root: Path) -> tuple[Path, bool]:
    """Validate an archive member path and return `(resolved_dest, is_empty_root)`.

    Rejects absolute paths, Windows drive letters, UNC paths, null bytes, and `..` segments.
    """
    if not isinstance(raw_name, str) or not raw_name or "\x00" in raw_name:
        raise SafetyError(f"Invalid archive member name: {raw_name!r}")

    if ":" in raw_name or "\\\\" in raw_name or raw_name.startswith(("/", "\\")):
        raise SafetyError(f"Archive member uses absolute, drive, or UNC path: {raw_name!r}")

    member_path = Path(raw_name)
    if (
        member_path.is_absolute()
        or PurePosixPath(raw_name).is_absolute()
        or PureWindowsPath(raw_name).is_absolute()
    ):
        raise SafetyError(f"Archive member path is absolute: {raw_name!r}")

    raw_parts = [part for part in re.split(r"[\\/]+", raw_name) if part != ""]
    if any(part == ".." for part in raw_parts):
        raise SafetyError(f"Archive member contains parent traversal ('..'): {raw_name!r}")

    clean_parts = [part for part in raw_parts if part != "."]
    if not clean_parts:
        return (target_root, True)

    dest = target_root.joinpath(*clean_parts)
    resolved_dest = dest.resolve()
    if not resolved_dest.is_relative_to(target_root):
        raise SafetyError(f"Archive member {raw_name!r} escapes target directory {target_root}.")

    # Ensure no intermediate existing path component is a symlink
    probe = target_root
    for part in clean_parts:
        probe = probe / part
        if probe.is_symlink():
            raise SafetyError(f"Refusing to extract through symlink component {probe}.")

    return (resolved_dest, False)


def _stream_to_file(
    reader: Any,
    dest: Path,
    total_bytes: int,
    max_total_bytes: int,
) -> int:
    """Stream chunks from `reader` to `dest`, enforcing `max_total_bytes` on real decompressed data."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (dest.is_dir() or dest.is_symlink()):
        raise SafetyError(f"Refusing to overwrite directory or symlink at {dest}.")

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=dest.parent,
            prefix=f".{dest.name}.",
            suffix=".part",
            delete=False,
        ) as out_file:
            tmp_path = Path(out_file.name)
            while True:
                chunk = reader.read(_CHUNK_SIZE)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_total_bytes:
                    raise SafetyError(
                        f"Archive extraction exceeded max_total_bytes ({max_total_bytes})."
                    )
                out_file.write(chunk)
            out_file.flush()

        tmp_path.replace(dest)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise

    return total_bytes


def _detect_archive_kind(archive_path: Path) -> str:
    """Determine archive handler ('zip' or 'tar') from file suffixes."""
    lower_name = archive_path.name.lower()
    if lower_name.endswith(".zip"):
        return "zip"
    if lower_name.endswith((".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2")):
        return "tar"
    raise SafetyError(
        f"Unsupported archive format for {archive_path.name!r} "
        "(supported: .zip, .tar, .tar.gz, .tgz, .tar.bz2)."
    )


def safe_extract_archive(
    archive_path: Path,
    target_dir: Path,
    max_total_bytes: int = 2 * 1024 * 1024 * 1024,
    max_files: int = 50_000,
) -> list[Path]:
    """Safely extract `.zip` or `.tar*` archives while defending against Zip-Slip, links, and bombs."""
    src_archive = Path(archive_path)
    if not src_archive.is_file():
        raise SafetyError(f"Archive file does not exist: {src_archive}")
    if max_total_bytes <= 0 or max_files <= 0:
        raise SafetyError("max_total_bytes and max_files must be positive.")

    kind = _detect_archive_kind(src_archive)
    target_root = Path(target_dir).resolve()
    target_root.mkdir(parents=True, exist_ok=True)

    extracted_files: list[Path] = []
    total_bytes = 0

    try:
        if kind == "zip":
            with zipfile.ZipFile(src_archive, mode="r") as zf:
                for info in zf.infolist():
                    mode = (info.external_attr >> 16) & 0xFFFF
                    file_type = stat.S_IFMT(mode)
                    if file_type not in (0, stat.S_IFREG, stat.S_IFDIR):
                        raise SafetyError(
                            f"Archive contains disallowed special or symlink entry: {info.filename!r}"
                        )

                    dest, is_root = _resolve_safe_member_dest(info.filename, target_root)
                    entry_count = entry_count + 1 if "entry_count" in locals() else 1
                    if entry_count > max_files:
                        raise SafetyError(f"Archive exceeds maximum entry count ({max_files}).")
                    if info.is_dir() or file_type == stat.S_IFDIR:
                        if not is_root:
                            dest.mkdir(parents=True, exist_ok=True)
                        continue

                    if is_root:
                        continue

                    if len(extracted_files) + 1 > max_files:
                        raise SafetyError(f"Archive exceeds maximum file count ({max_files}).")
                    if info.file_size < 0:
                        raise SafetyError(f"Archive entry {info.filename!r} has negative file size.")

                    with zf.open(info, mode="r") as member_stream:
                        total_bytes = _stream_to_file(
                            member_stream,
                            dest,
                            total_bytes=total_bytes,
                            max_total_bytes=max_total_bytes,
                        )
                    extracted_files.append(dest)
        else:
            with tarfile.open(src_archive, mode="r:*") as tf:
                for member in tf:
                    if (
                        member.issym()
                        or member.islnk()
                        or member.ischr()
                        or member.isblk()
                        or member.isfifo()
                        or member.isdev()
                    ):
                        raise SafetyError(
                            f"Tar archive contains disallowed link or device entry: {member.name!r}"
                        )
                    if not (member.isfile() or member.isdir()):
                        raise SafetyError(
                            f"Tar archive contains unsupported entry type for {member.name!r}."
                        )

                    dest, is_root = _resolve_safe_member_dest(member.name, target_root)
                    if member.isdir():
                        if not is_root:
                            dest.mkdir(parents=True, exist_ok=True)
                        continue

                    if is_root:
                        continue

                    if len(extracted_files) + 1 > max_files:
                        raise SafetyError(f"Archive exceeds maximum file count ({max_files}).")
                    if member.size < 0:
                        raise SafetyError(f"Tar entry {member.name!r} has negative file size.")

                    member_stream = tf.extractfile(member)
                    if member_stream is None:
                        raise SafetyError(f"Unable to read regular tar entry: {member.name!r}")
                    with member_stream:
                        total_bytes = _stream_to_file(
                            member_stream,
                            dest,
                            total_bytes=total_bytes,
                            max_total_bytes=max_total_bytes,
                        )
                    extracted_files.append(dest)
    except SafetyError:
        raise
    except (zipfile.BadZipFile, tarfile.TarError, EOFError, OSError, RuntimeError) as exc:
        raise SafetyError(f"Failed to extract archive {src_archive}: {exc}") from exc

    return extracted_files

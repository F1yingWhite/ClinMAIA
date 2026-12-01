"""Shared security guard for loading local and remote clinical media safely."""

from __future__ import annotations

import http.client
import ipaddress
import os
import shutil
import socket
import ssl
import tempfile
import urllib.parse
import urllib.request
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

DEFAULT_MAX_MEDIA_BYTES = 50 * 1024 * 1024  # 50 MiB
DEFAULT_MEDIA_TIMEOUT_SECONDS = 15.0
_CHUNK_SIZE = 64 * 1024


def max_media_bytes() -> int:
    raw = os.environ.get("CLINMAIA_MAX_MEDIA_BYTES", "").strip()
    if not raw:
        return DEFAULT_MAX_MEDIA_BYTES
    value = int(raw)
    if value <= 0:
        raise ValueError("CLINMAIA_MAX_MEDIA_BYTES must be positive")
    return value


def media_timeout_seconds() -> float:
    raw = os.environ.get("CLINMAIA_MEDIA_TIMEOUT_SECONDS", "").strip()
    if not raw:
        return DEFAULT_MEDIA_TIMEOUT_SECONDS
    value = float(raw)
    if value <= 0:
        raise ValueError("CLINMAIA_MEDIA_TIMEOUT_SECONDS must be positive")
    return value


def allowed_media_roots() -> list[Path]:
    """Parse permitted local media roots from ``CLINMAIA_ALLOWED_MEDIA_ROOT``."""
    raw = os.environ.get("CLINMAIA_ALLOWED_MEDIA_ROOT", "").strip()
    if not raw:
        return []
    roots: list[Path] = []
    for entry in raw.split(os.pathsep):
        cleaned = entry.strip()
        if cleaned:
            roots.append(Path(cleaned).expanduser().resolve(strict=False))
    return roots


def allowed_media_hosts() -> set[str]:
    """Parse permitted remote media hostnames from ``CLINMAIA_ALLOWED_MEDIA_HOSTS``."""
    raw = os.environ.get("CLINMAIA_ALLOWED_MEDIA_HOSTS", "").strip()
    if not raw:
        return set()
    return {host.strip().lower() for host in raw.split(",") if host.strip()}


def _is_host_allowed(hostname: str, allowlist: set[str]) -> bool:
    host = hostname.strip().lower().rstrip(".")
    for pattern in allowlist:
        candidate = pattern.rstrip(".")
        if candidate.startswith("."):
            if host.endswith(candidate) and len(host) > len(candidate):
                return True
        elif host == candidate:
            return True
    return False


def _is_disallowed_ip(ip_text: str) -> bool:
    ip = ipaddress.ip_address(ip_text)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return bool(
        not ip.is_global
        or ip.is_multicast
        or ip.is_unspecified
        or ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_reserved
    )


def validate_local_media_path(raw_path: str | Path) -> Path:
    """Ensure a local path resolves within ``CLINMAIA_ALLOWED_MEDIA_ROOT`` without symlink escape."""
    roots = allowed_media_roots()
    if not roots:
        raise PermissionError(
            "Local media reads are disabled; set CLINMAIA_ALLOWED_MEDIA_ROOT to permitted directories."
        )
    candidate = Path(str(raw_path).strip()).expanduser()
    resolved_pre = candidate.resolve(strict=False)
    if not any(resolved_pre.is_relative_to(root) for root in roots):
        raise PermissionError(f"Local media path is outside CLINMAIA_ALLOWED_MEDIA_ROOT: {raw_path}")
    if not resolved_pre.exists():
        raise FileNotFoundError(f"Media file not found: {resolved_pre}")
    resolved = candidate.resolve(strict=True)
    if not any(resolved.is_relative_to(root) for root in roots):
        raise PermissionError(f"Resolved symlink target is outside CLINMAIA_ALLOWED_MEDIA_ROOT: {raw_path}")
    if not resolved.is_file():
        raise ValueError(f"Media path is not a regular file: {resolved}")
    return resolved


def validate_remote_media_url(uri: str) -> tuple[str, list[str]]:
    """Validate an HTTP(S) media URL against host allowlist and public-IP DNS checks."""
    parsed = urllib.parse.urlparse(uri.strip())
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        raise ValueError(f"Unsupported media URI scheme: {parsed.scheme!r}")
    if parsed.username or parsed.password:
        raise PermissionError("Embedded credentials in media URLs are not allowed.")
    hostname = (parsed.hostname or "").strip().lower()
    if not hostname:
        raise ValueError("Remote media URL is missing a hostname.")

    allowlist = allowed_media_hosts()
    if not allowlist or not _is_host_allowed(hostname, allowlist):
        raise PermissionError(
            f"Remote media host {hostname!r} is not permitted; configure CLINMAIA_ALLOWED_MEDIA_HOSTS."
        )

    port = parsed.port or (443 if scheme == "https" else 80)
    try:
        addr_info = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise PermissionError(f"Failed to resolve remote media host {hostname!r}: {exc}") from exc

    resolved_ips: list[str] = []
    seen_ips: set[str] = set()
    for _family, _socktype, _proto, _canonname, sockaddr in addr_info:
        ip_str = str(sockaddr[0])
        if _is_disallowed_ip(ip_str):
            raise PermissionError(
                f"Remote media URL host {hostname!r} resolved to disallowed IP address {ip_str!r}."
            )
        if ip_str not in seen_ips:
            seen_ips.add(ip_str)
            resolved_ips.append(ip_str)
    if not resolved_ips:
        raise PermissionError(f"Remote media host {hostname!r} resolved to no IP addresses.")
    return hostname, resolved_ips


class _PinnedHTTPConnection(http.client.HTTPConnection):
    """Direct HTTP connection pinned to a pre-validated IP (no proxy, no second DNS lookup)."""

    def __init__(self, pinned_ip: str, port: int, *, timeout: float) -> None:
        super().__init__(pinned_ip, port=port, timeout=timeout)
        self._pinned_ip = pinned_ip

    def connect(self) -> None:
        self.sock = socket.create_connection((self._pinned_ip, self.port), self.timeout)


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """Direct HTTPS connection pinned to a pre-validated IP with SNI/cert verification for hostname."""

    def __init__(self, pinned_ip: str, hostname: str, port: int, *, timeout: float) -> None:
        context = ssl.create_default_context()
        super().__init__(pinned_ip, port=port, timeout=timeout, context=context)
        self._pinned_ip = pinned_ip
        self._sni_hostname = hostname
        self._ssl_context = context

    def connect(self) -> None:
        raw_sock = socket.create_connection((self._pinned_ip, self.port), self.timeout)
        self.sock = self._ssl_context.wrap_socket(raw_sock, server_hostname=self._sni_hostname)


def _open_pinned_connection(
    *,
    scheme: str,
    pinned_ip: str,
    hostname: str,
    port: int,
    timeout: float,
) -> http.client.HTTPConnection:
    if scheme == "https":
        return _PinnedHTTPSConnection(pinned_ip, hostname, port, timeout=timeout)
    return _PinnedHTTPConnection(pinned_ip, port, timeout=timeout)


def _safe_suffix(uri: str, suffix: str | None) -> str:
    candidate = suffix if suffix is not None else Path(urllib.parse.urlparse(uri).path).suffix
    if candidate and len(candidate) <= 16 and candidate.startswith(".") and candidate[1:].isalnum():
        return candidate
    return ".bin"


def _request_target(parsed: urllib.parse.ParseResult) -> str:
    path = parsed.path or "/"
    if parsed.query:
        return f"{path}?{parsed.query}"
    return path


def fetch_remote_media(uri: str, dest_dir: Path, *, suffix: str | None = None) -> Path:
    """Download a validated HTTP(S) media resource via direct pinned-IP connection."""
    hostname, resolved_ips = validate_remote_media_url(uri)
    parsed = urllib.parse.urlparse(uri.strip())
    scheme = parsed.scheme.lower()
    default_port = 443 if scheme == "https" else 80
    port = parsed.port or default_port
    host_header = f"{hostname}:{port}" if parsed.port and parsed.port != default_port else hostname
    target = _request_target(parsed)

    limit = max_media_bytes()
    timeout = media_timeout_seconds()
    dest_path = dest_dir / f"{uuid4().hex}{_safe_suffix(uri, suffix)}"
    headers = {"Host": host_header, "User-Agent": "ClinMAIA-Inference/1.0", "Connection": "close"}

    last_connect_error: OSError | None = None
    conn: http.client.HTTPConnection | None = None
    for pinned_ip in resolved_ips:
        candidate_conn = _open_pinned_connection(
            scheme=scheme,
            pinned_ip=pinned_ip,
            hostname=hostname,
            port=port,
            timeout=timeout,
        )
        try:
            candidate_conn.connect()
            conn = candidate_conn
            break
        except OSError as exc:
            last_connect_error = exc
            candidate_conn.close()

    if conn is None:
        raise OSError(f"Failed to connect to validated media host {hostname!r}: {last_connect_error}")

    try:
        conn.request("GET", target, headers=headers)
        response = conn.getresponse()
        if 300 <= response.status < 400:
            raise PermissionError(f"HTTP redirects are disabled for media fetches (HTTP {response.status}).")
        if response.status < 200 or response.status >= 300:
            raise OSError(f"Remote media fetch failed with HTTP {response.status} {response.reason}")

        content_length = response.getheader("Content-Length")
        if content_length is not None:
            try:
                parsed_len = int(content_length)
            except ValueError:
                parsed_len = -1
            if parsed_len > limit:
                raise ValueError(f"Remote media exceeds maximum allowed size of {limit} bytes.")

        total = 0
        with dest_path.open("wb") as out:
            while True:
                chunk = response.read(_CHUNK_SIZE)
                if not chunk:
                    break
                total += len(chunk)
                if total > limit:
                    raise ValueError(f"Remote media exceeds maximum allowed size of {limit} bytes.")
                out.write(chunk)
    except Exception:
        dest_path.unlink(missing_ok=True)
        raise
    finally:
        conn.close()
    return dest_path


@contextmanager
def open_request_media_dir(prefix: str = "clinmaia_media_") -> Iterator[Path]:
    """Create a 0o700 request-scoped temporary directory and always delete it on exit."""
    temp_dir = Path(tempfile.mkdtemp(prefix=prefix))
    os.chmod(temp_dir, 0o700)
    try:
        yield temp_dir
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def _materialize_into_dir(uri: str, temp_dir: Path, *, suffix: str | None = None) -> Path:
    raw = str(uri).strip()
    if not raw:
        raise ValueError("Media URI must be a non-empty string.")
    parsed = urllib.parse.urlparse(raw)
    scheme = parsed.scheme.lower()
    if scheme in {"http", "https"}:
        return fetch_remote_media(raw, temp_dir, suffix=suffix)
    if scheme == "file":
        if parsed.netloc and parsed.netloc.lower() not in {"localhost"}:
            raise PermissionError(f"Non-local file:// URI is not permitted: {raw}")
        local_raw = urllib.request.url2pathname(parsed.path)
        return validate_local_media_path(local_raw)
    if scheme:
        raise ValueError(f"Unsupported media URI scheme: {scheme!r}")
    return validate_local_media_path(raw)


@contextmanager
def materialize_media_uri(uri: str, *, suffix: str | None = None) -> Iterator[Path]:
    """Validate and materialize a single media URI with guaranteed temp-file cleanup."""
    with open_request_media_dir() as temp_dir:
        yield _materialize_into_dir(uri, temp_dir, suffix=suffix)


@contextmanager
def materialize_media_uris(uris: Sequence[str], *, suffix: str | None = None) -> Iterator[list[Path]]:
    """Validate and materialize multiple media URIs inside one cleaned-up request temp dir."""
    with open_request_media_dir() as temp_dir:
        paths = [_materialize_into_dir(uri, temp_dir, suffix=suffix) for uri in uris]
        yield paths

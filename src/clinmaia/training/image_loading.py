"""Read encoded training images before DataLoader workers start."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from clinmaia.read_paths import rewrite_read_path
from clinmaia.training.sft_dataset import SFTDataset


def collect_image_paths(dataset: SFTDataset) -> list[str]:
    """Collect unique image paths without materializing repeated row payloads."""
    paths: set[str] = set()
    rows = getattr(dataset, "rows", None)
    if rows is None:
        return []
    for row in rows:
        for message in row.get("messages") or []:
            content = message.get("content") if isinstance(message, dict) else None
            if not isinstance(content, list):
                continue
            for item in content:
                if not isinstance(item, dict) or item.get("type") != "image":
                    continue
                image = item.get("image")
                if isinstance(image, str):
                    paths.add(image)
    return sorted(paths)


def normalize_filer_mount_prefixes(mount_prefixes: Sequence[str] | str | None = None) -> tuple[str, ...]:
    """Normalize configured mount prefixes or ``CLINMAIA_FILER_MOUNT_PREFIXES``."""
    raw: Sequence[str] | str | None = mount_prefixes
    if raw is None:
        raw = os.environ.get("CLINMAIA_FILER_MOUNT_PREFIXES", "")
    items = raw.split(os.pathsep) if isinstance(raw, str) else list(raw)
    normalized: list[str] = []
    for item in items:
        prefix = str(item).strip()
        if not prefix:
            continue
        if not prefix.endswith("/"):
            prefix = f"{prefix}/"
        normalized.append(prefix)
    return tuple(normalized)


def http_filer_url(
    path: str,
    base_url: str,
    mount_prefixes: Sequence[str] | str | None = None,
) -> str | None:
    if not base_url:
        return None
    parsed = urllib.parse.urlsplit(base_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("data.filer_base_url must be an HTTP(S) URL")
    for prefix in normalize_filer_mount_prefixes(mount_prefixes):
        if path.startswith(prefix):
            relative = path[len(prefix) :]
            return f"{base_url.rstrip('/')}/{urllib.parse.quote(relative, safe='/')}"
    return None


def preload_image_bytes(
    paths: list[str],
    *,
    workers: int,
    filer_base_url: str,
    filer_mount_prefixes: Sequence[str] | str | None = None,
    timeout_seconds: float,
    retries: int,
    allow_mount_fallback: bool,
) -> dict[str, bytes]:
    """Load every training image before DataLoader workers start.

    Encoded bytes keep the cache compact and are inherited copy-on-write by
    persistent DataLoader workers. Image decoding then happens from RAM only.
    """
    if workers < 1:
        raise ValueError("data.image_preload_workers must be positive")
    if retries < 1:
        raise ValueError("data.image_preload_retries must be positive")

    if timeout_seconds <= 0:
        raise ValueError("data.image_preload_timeout_seconds must be positive")

    def load_one(path: str) -> tuple[str, bytes, str]:
        url = http_filer_url(path, filer_base_url, mount_prefixes=filer_mount_prefixes)
        last_error: OSError | ValueError | None = None
        if url is not None:
            for attempt in range(retries):
                try:
                    request = urllib.request.Request(url, headers={"Accept-Encoding": "identity"})
                    with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
                        payload = response.read()
                    if not payload:
                        raise ValueError("The image server returned an empty payload")
                    return path, payload, "filer_http"
                except urllib.error.HTTPError as exc:
                    last_error = exc
                    if exc.code not in {408, 429, 500, 502, 503, 504}:
                        break
                except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                    last_error = exc
                except ValueError as exc:
                    last_error = exc
                    break
                if attempt + 1 < retries:
                    time.sleep(min(2**attempt, 8))
        if allow_mount_fallback:
            try:
                payload = Path(rewrite_read_path(path)).read_bytes()
                if not payload:
                    raise ValueError("The image file is empty")
                return path, payload, "mount_fallback"
            except (OSError, ValueError) as exc:
                last_error = exc
        if last_error is None:
            raise ValueError("No image source is configured: provide a filer URL or allow mount fallback")
        raise RuntimeError(f"Unable to preload image {path}: {last_error}") from last_error

    started = time.monotonic()
    cache: dict[str, bytes] = {}
    sources: dict[str, int] = {}
    total_bytes = 0
    with ThreadPoolExecutor(max_workers=min(workers, max(1, len(paths)))) as executor:
        for completed, (path, payload, source) in enumerate(executor.map(load_one, paths), start=1):
            cache[path] = payload
            total_bytes += len(payload)
            sources[source] = sources.get(source, 0) + 1
            if completed % 5000 == 0 or completed == len(paths):
                print(
                    f"[image-preload] completed={completed}/{len(paths)} encoded_gib={total_bytes / (1 << 30):.3f}",
                    flush=True,
                )
    print(
        f"[image-preload] ready images={len(cache)} encoded_gib={total_bytes / (1 << 30):.3f} "
        f"seconds={time.monotonic() - started:.1f} sources={json.dumps(sources, sort_keys=True)}",
        flush=True,
    )
    return cache

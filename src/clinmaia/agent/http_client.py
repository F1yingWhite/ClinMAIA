from __future__ import annotations

import json
import os
from typing import Any
from urllib import error, parse, request

from .config import DEFAULT_UNIFIED_INFERENCE_URL


def url_origin(url: str) -> tuple[str, str, int] | None:
    """Return canonical (scheme, hostname, port) origin for an HTTP(S) URL."""
    parsed = parse.urlsplit(url)
    scheme = (parsed.scheme or "").lower()
    if scheme not in {"http", "https"} or not parsed.hostname:
        return None
    port = parsed.port if parsed.port is not None else (443 if scheme == "https" else 80)
    return (scheme, parsed.hostname.lower(), port)


class _SameOriginAuthRedirectHandler(request.HTTPRedirectHandler):
    """Strip Authorization / API key headers when following a cross-origin redirect."""

    def redirect_request(
        self,
        req: request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> request.Request | None:
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is None:
            return None
        if url_origin(req.full_url) != url_origin(newurl):
            for header_name in ("Authorization", "X-API-Key", "X-Api-Key"):
                redirected.remove_header(header_name)
                redirected.unredirected_hdrs.pop(header_name, None)
                redirected.unredirected_hdrs.pop(header_name.capitalize(), None)
        return redirected


def configured_inference_origins(base_url: str) -> set[tuple[str, str, int]]:
    origins: set[tuple[str, str, int]] = set()
    for candidate in (
        base_url,
        os.environ.get("UNIFIED_INFERENCE_SERVICE_URL", ""),
        os.environ.get("INFERENCE_8020_BASE_URL", ""),
        os.environ.get("CLINMAIA_INFERENCE_BASE_URL", ""),
    ):
        origin = url_origin(candidate.strip()) if candidate and candidate.strip() else None
        if origin is not None:
            origins.add(origin)
    return origins


def build_inference_headers(endpoint: str, *, allowed_base_url: str) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    api_key = os.environ.get("CLINMAIA_INFERENCE_API_KEY", "").strip()
    if not api_key:
        return headers
    target_origin = url_origin(endpoint)
    if target_origin is not None and target_origin in configured_inference_origins(allowed_base_url):
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def open_inference_request(
    endpoint: str,
    payload: bytes,
    *,
    allowed_base_url: str,
    timeout: float,
    method: str = "POST",
) -> Any:
    http_request = request.Request(
        endpoint,
        data=payload,
        headers=build_inference_headers(endpoint, allowed_base_url=allowed_base_url),
        method=method,
    )
    opener = request.build_opener(_SameOriginAuthRedirectHandler())
    return opener.open(http_request, timeout=timeout)


class UnifiedInferenceClient:
    def __init__(
        self,
        base_url: str = DEFAULT_UNIFIED_INFERENCE_URL,
        timeout: float | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout if timeout is not None else float(os.environ.get("MDT_UNIFIED_INFERENCE_TIMEOUT", "180"))

    def predict(
        self,
        task_name: str,
        sample: dict[str, Any],
        *,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        if not isinstance(sample, dict):
            raise TypeError("sample must be a JSON object")

        endpoint = f"{self.base_url}/predict/{task_name}"
        payload = json.dumps(sample, ensure_ascii=False).encode("utf-8")

        try:
            with open_inference_request(
                endpoint,
                payload,
                allowed_base_url=self.base_url,
                timeout=timeout or self.timeout,
            ) as response:
                return dict(json.loads(response.read().decode("utf-8")))
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")
            raise RuntimeError(
                f"unified inference call failed: task={task_name}, status={exc.code}, body={detail}"
            ) from exc
        except error.URLError as exc:
            raise RuntimeError(f"cannot connect to unified inference service {self.base_url}: {exc.reason}") from exc
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"unified inference returned invalid JSON: task={task_name}") from exc

from __future__ import annotations

import json
import os
from typing import Any
from urllib import error, request

from .config import DEFAULT_UNIFIED_INFERENCE_URL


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
        http_request = request.Request(
            endpoint,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with request.urlopen(http_request, timeout=timeout or self.timeout) as response:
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

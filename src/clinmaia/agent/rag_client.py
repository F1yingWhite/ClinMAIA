from __future__ import annotations

import os
import time
from typing import Any

import httpx


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def rag_enabled() -> bool:
    return _env_bool("MDT_RAG_ENABLED", False)


class RagClient:
    def __init__(
        self,
        *,
        base_url: str | None = None,
        timeout: float | None = None,
        top_k: int | None = None,
        api_key: str | None = None,
    ) -> None:
        self.base_url = (base_url or os.environ.get("MDT_RAG_SERVICE_URL") or "http://127.0.0.1:8040").rstrip("/")
        self.timeout = timeout or float(os.environ.get("MDT_RAG_TIMEOUT", "300"))
        self.top_k = top_k or int(os.environ.get("MDT_RAG_TOP_K", "3"))
        self.api_key = api_key

    def _headers(self) -> dict[str, str]:
        for candidate in (
            self.api_key,
            os.environ.get("CLINMAIA_RAG_API_KEY"),
            os.environ.get("CLINMAIA_AGENT_API_KEY"),
        ):
            token = (candidate or "").strip()
            if token:
                return {"Authorization": f"Bearer {token}"}
        return {}

    async def retrieve(
        self,
        queries: list[str],
        *,
        num_to_retrieve: int | None = None,
    ) -> dict[str, Any]:
        clean_queries = [query.strip() for query in queries if str(query).strip()]
        request_payload: dict[str, Any] = {
            "query": clean_queries,
            "num_to_retrieve": num_to_retrieve or self.top_k,
        }
        started = time.perf_counter()
        if not clean_queries:
            return {
                "ok": True,
                "request": request_payload,
                "response": {"ok": True, "queries": [], "docs_per_query": [], "error": ""},
                "docs_per_query": [],
                "latency_ms": 0,
                "error": "",
            }

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(
                    f"{self.base_url}/rag/retrieve",
                    json=request_payload,
                    headers=self._headers(),
                )
                response.raise_for_status()
                data = response.json()
        except Exception as exc:
            return {
                "ok": False,
                "request": request_payload,
                "response": {},
                "docs_per_query": [],
                "latency_ms": int((time.perf_counter() - started) * 1000),
                "error": str(exc),
            }

        docs_per_query = data.get("docs_per_query")
        if not isinstance(docs_per_query, list):
            docs_per_query = []
        return {
            "ok": bool(data.get("ok", True)),
            "request": request_payload,
            "response": data,
            "docs_per_query": docs_per_query,
            "latency_ms": int((time.perf_counter() - started) * 1000),
            "error": str(data.get("error") or ""),
        }

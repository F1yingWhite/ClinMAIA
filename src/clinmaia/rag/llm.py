"""OpenAI-compatible LLM client and telemetry recorder for HippoRAG."""

from __future__ import annotations

import importlib
import json
import logging
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

from .config import load_rag_config

logger = logging.getLogger(__name__)

_RAG_LLM_RECORDER: ContextVar[Callable[[dict[str, Any]], None] | None] = ContextVar(
    "rag_llm_telemetry_recorder",
    default=None,
)


@contextmanager
def rag_llm_telemetry_recorder(
    recorder: Callable[[dict[str, Any]], None],
) -> Iterator[None]:
    """Attach a per-context callback to capture RAG LLM telemetry records."""
    token = _RAG_LLM_RECORDER.set(recorder)
    try:
        yield
    finally:
        _RAG_LLM_RECORDER.reset(token)


def _emit(payload: dict[str, Any]) -> None:
    recorder = _RAG_LLM_RECORDER.get()
    if recorder is not None:
        with suppress(Exception):
            recorder(payload)


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _endpoint(value: str) -> str:
    parsed = urlsplit(value)
    if parsed.scheme and parsed.netloc:
        return f"{parsed.scheme}://{parsed.netloc}{parsed.path.rstrip('/')}"
    return value


def _message_chars(messages: list[dict[str, Any]]) -> int:
    return sum(
        len(
            item.get("content", "")
            if isinstance(item.get("content", ""), str)
            else json.dumps(item.get("content"), ensure_ascii=False, default=str)
        )
        for item in messages
        if isinstance(item, dict)
    )


def _create_openai_client(*, api_key: str, base_url: str, timeout: float) -> Any:
    try:
        openai_module = importlib.import_module("openai")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "The 'openai' package is required for HippoRAG LLM calls. "
            "Install optional dependencies with: uv sync --extra rag"
        ) from exc
    return openai_module.OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)


class SimpleLLM:
    """Thin OpenAI-compatible client used by HippoRAG for OpenIE, reranking, and QA."""

    def __init__(
        self,
        model_name: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 300.0,
        use_vllm: bool = False,
        vllm_url: str = "http://127.0.0.1:8001/v1",
    ) -> None:
        cfg = load_rag_config()
        self.api_key = api_key or cfg.llm_api_key
        configured_base_url = base_url or cfg.llm_base_url
        self.base_url = vllm_url if use_vllm else configured_base_url
        self.model_name = model_name or cfg.llm_model
        self.timeout = timeout
        self._client: Any | None = None

    @property
    def client(self) -> Any:
        if self._client is None:
            self._client = _create_openai_client(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=self.timeout,
            )
        return self._client

    def get_response(
        self,
        query: str | list[dict[str, Any]],
        system_message: str = "你是一个乐于助人的医学AI助手。",
        enable_thinking: bool = True,
    ) -> str | None:
        if isinstance(query, str):
            messages_to_send: list[dict[str, Any]] = [
                {"role": "system", "content": system_message},
                {"role": "user", "content": query},
            ]
        elif isinstance(query, list):
            messages_to_send = [{"role": "system", "content": system_message}, *query]
        else:
            raise TypeError(f"query must be str or list of messages, got {type(query)!r}")

        try:
            temperature = 0.6 if enable_thinking else 0.7
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages_to_send,
                temperature=temperature,
            )
            content = response.choices[0].message.content
            return str(content) if content is not None else None
        except Exception as exc:
            logger.warning("RAG LLM call failed (%s): %s", self.base_url, exc)
            return None

    def infer(self, messages: list[dict[str, Any]], **kwargs: Any) -> tuple[str, dict[str, Any]]:
        temp = float(kwargs.get("temperature", 0.6))
        top_p = float(kwargs.get("top_p", 0.95))
        max_completion_tokens = int(kwargs.get("max_completion_tokens", 512))
        enable_thinking = bool(kwargs.get("enable_thinking", False))

        started = time.perf_counter()
        started_at = _now()
        trace_base = {
            "call_id": f"llm_call_{uuid4().hex[:12]}",
            "provider": "vllm_openai_compatible",
            "model_name": self.model_name,
            "endpoint": _endpoint(self.base_url),
            "operation": "rag.rerank",
            "llm_role": "rag_reranker",
            "requested_max_tokens": max_completion_tokens,
            "temperature": temp,
            "stream": False,
            "message_count": len(messages),
            "input_chars": _message_chars(messages),
            "output_chars": 0,
            "tool_count": 0,
            "started_at": started_at,
            "metadata": {"top_p": top_p, "enable_thinking": enable_thinking},
        }

        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=temp,
                top_p=top_p,
                max_completion_tokens=max_completion_tokens,
                extra_body={"chat_template_kwargs": {"enable_thinking": enable_thinking}},
            )
            resp = str(response.choices[0].message.content or "")
            metadata: dict[str, Any] = {}
            if getattr(response, "usage", None) is not None:
                metadata = {
                    "prompt_tokens": getattr(response.usage, "prompt_tokens", 0),
                    "completion_tokens": getattr(response.usage, "completion_tokens", 0),
                    "finish_reason": response.choices[0].finish_reason if response.choices else "unknown",
                }
            _emit(
                {
                    **trace_base,
                    "status": "success",
                    "completed_at": _now(),
                    "latency_ms": int((time.perf_counter() - started) * 1000),
                    "prompt_tokens": metadata.get("prompt_tokens"),
                    "completion_tokens": metadata.get("completion_tokens"),
                    "total_tokens": (metadata.get("prompt_tokens") or 0) + (metadata.get("completion_tokens") or 0),
                    "output_chars": len(resp),
                    "finish_reason": metadata.get("finish_reason", ""),
                }
            )
            return resp, metadata
        except Exception as exc:
            _emit(
                {
                    **trace_base,
                    "status": "failed",
                    "completed_at": _now(),
                    "latency_ms": int((time.perf_counter() - started) * 1000),
                    "error_type": type(exc).__name__,
                    "error": str(exc)[:500],
                }
            )
            logger.warning("RAG LLM infer failed (%s): %s", self.base_url, exc)
            return "", {}

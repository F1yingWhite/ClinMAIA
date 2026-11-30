from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from functools import cache
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

import httpx

from . import config
from .model_json import parse_model_json, strip_leading_reasoning

_LLM_TELEMETRY_RECORDER: ContextVar[Callable[[dict[str, Any]], None] | None] = ContextVar(
    "llm_telemetry_recorder",
    default=None,
)


@contextmanager
def llm_telemetry_recorder(
    recorder: Callable[[dict[str, Any]], None],
) -> Iterator[None]:
    """Collect compact LLM call metrics in the current async context."""
    token = _LLM_TELEMETRY_RECORDER.set(recorder)
    try:
        yield
    finally:
        _LLM_TELEMETRY_RECORDER.reset(token)


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _safe_endpoint(base_url: str) -> str:
    parsed = urlsplit(base_url)
    if parsed.scheme and parsed.netloc:
        return f"{parsed.scheme}://{parsed.netloc}{parsed.path.rstrip('/')}"
    return base_url.split("?", 1)[0]


def _usage_value(usage: Any, name: str) -> int | None:
    value = getattr(usage, name, None)
    if value is None and isinstance(usage, dict):
        value = usage.get(name)
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _message_chars(messages: list[dict[str, Any]]) -> int:
    total = 0
    for message in messages:
        content = message.get("content", "") if isinstance(message, dict) else ""
        total += len(content if isinstance(content, str) else json.dumps(content, ensure_ascii=False, default=str))
    return total


def _emit_llm_telemetry(payload: dict[str, Any]) -> None:
    recorder = _LLM_TELEMETRY_RECORDER.get()
    if recorder is None:
        return
    try:
        recorder(payload)
    except Exception:
        # Telemetry must never change the clinical pipeline result.
        return


def _debug_payloads_enabled() -> bool:
    return os.environ.get("LLM_DEBUG_PAYLOADS", "0").strip().lower() in {"1", "true", "yes", "on"}


def _normalize_model_name(model: str | None) -> str:
    resolved = model or config.LLM_MODEL_NAME
    if resolved in {"qwen2.5:72b", "qwen2.5-72b"}:
        return config.LLM_MODEL_NAME
    if "qwen3:14b" in resolved:
        return config.LLM_MODEL_NAME
    return resolved


def _vllm_request_timeout() -> httpx.Timeout:
    timeout_seconds = max(
        1.0,
        float(os.environ.get("VLLM_REQUEST_TIMEOUT_SECONDS", "600")),
    )
    return httpx.Timeout(
        timeout=timeout_seconds,
        connect=min(5.0, timeout_seconds),
    )


def _vllm_max_retries() -> int:
    return max(0, int(os.environ.get("VLLM_MAX_RETRIES", "0")))


@cache
def get_cached_llm(
    model: str = config.LLM_MODEL_NAME,
    temp: float = 0.3,
    max_tokens: int = 40000,
) -> Any:
    """Return a cached optional Ollama chat client when explicitly requested."""
    import importlib

    try:
        langchain_ollama = importlib.import_module("langchain_ollama")
    except ImportError as exc:
        raise ImportError(
            "langchain-ollama is required only for non-vLLM Ollama backends. "
            "Use the default OpenAI-compatible vLLM backend or install langchain-ollama."
        ) from exc

    return langchain_ollama.ChatOllama(
        base_url=getattr(config, "VLLM_BASE_URL", "http://127.0.0.1:28082/v1").removesuffix("/v1"),
        model=model,
        temperature=temp,
        max_tokens=max_tokens,
    )


async def get_llm_response(
    messages: list[dict[str, Any]],
    function: str = "vllm",
    model: str = config.LLM_MODEL_NAME,
    temp: float = 0.3,
    max_tokens: int = 40000,
    stream: bool = True,
    tools: list[Any] | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    enable_thinking: bool | None = None,
    telemetry_metadata: dict[str, Any] | None = None,
    response_format: dict[str, Any] | None = None,
    mm_processor_kwargs: dict[str, Any] | None = None,
) -> Any:
    if _debug_payloads_enabled():
        print(f"llm input: {messages}")
    model = _normalize_model_name(model)
    resolved_tools = tools if tools is not None else []
    if function == "vllm":
        return await get_vllm_response(
            messages,
            model,
            temp,
            max_tokens,
            stream,
            resolved_tools,
            base_url=base_url,
            api_key=api_key,
            enable_thinking=enable_thinking,
            telemetry_metadata=telemetry_metadata,
            response_format=response_format,
            mm_processor_kwargs=mm_processor_kwargs,
        )
    llm = get_cached_llm(model=model, temp=temp, max_tokens=max_tokens)
    if stream:
        return llm.astream(messages)
    response = await llm.ainvoke(messages, tools=resolved_tools)
    return _strip_think_from_response(response)


async def get_vllm_response(
    messages: list[dict[str, Any]],
    model: str = config.LLM_MODEL_NAME,
    temp: float = 0.3,
    max_tokens: int = 40000,
    stream: bool = True,
    tools: list[Any] | None = None,
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    enable_thinking: bool | None = None,
    telemetry_metadata: dict[str, Any] | None = None,
    response_format: dict[str, Any] | None = None,
    mm_processor_kwargs: dict[str, Any] | None = None,
    structured_outputs: dict[str, Any] | None = None,
) -> Any:
    try:
        import openai
    except ImportError as exc:
        raise ImportError("openai is required for OpenAI-compatible vLLM calls. Install the agent extra.") from exc

    model = _normalize_model_name(model)
    resolved_base_url = str(base_url or getattr(config, "VLLM_BASE_URL", "http://127.0.0.1:28082/v1"))
    call_id = f"llm_call_{uuid4().hex[:12]}"
    started_at = _utc_now_iso()
    started = time.perf_counter()
    metadata = dict(telemetry_metadata or {})
    trace_base: dict[str, Any] = {
        "call_id": call_id,
        "provider": "vllm_openai_compatible",
        "model_name": model,
        "endpoint": _safe_endpoint(resolved_base_url),
        "operation": str(metadata.pop("operation", "")),
        "llm_role": str(metadata.pop("llm_role", "")),
        "requested_max_tokens": max_tokens,
        "temperature": temp,
        "stream": stream,
        "message_count": len(messages),
        "input_chars": _message_chars(messages),
        "tool_count": len(tools or []),
        "started_at": started_at,
        "metadata": metadata,
    }
    extra_body: dict[str, Any] = {
        "chat_template_kwargs": {
            "enable_thinking": (
                getattr(config, "VLLM_ENABLE_THINKING", False) if enable_thinking is None else enable_thinking
            ),
        }
    }
    async_openai_client = openai.AsyncOpenAI(
        api_key=api_key or getattr(config, "VLLM_API_KEY", "EMPTY"),
        base_url=resolved_base_url,
        timeout=_vllm_request_timeout(),
        max_retries=_vllm_max_retries(),
    )
    if mm_processor_kwargs is not None:
        extra_body["mm_processor_kwargs"] = mm_processor_kwargs
    if structured_outputs is not None:
        extra_body["structured_outputs"] = structured_outputs
    request_kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temp,
        "max_tokens": max_tokens,
        "stream": stream,
        "extra_body": extra_body,
    }
    if response_format:
        request_kwargs["response_format"] = response_format
    if tools:
        request_kwargs["tools"] = tools
        request_kwargs["tool_choice"] = "auto"

    try:
        response: Any = await async_openai_client.chat.completions.create(**request_kwargs)
    except BaseException as exc:
        _emit_llm_telemetry(
            {
                **trace_base,
                "status": "failed",
                "completed_at": _utc_now_iso(),
                "latency_ms": int((time.perf_counter() - started) * 1000),
                "error_type": type(exc).__name__,
                "error": str(exc)[:500],
            }
        )
        raise

    if stream is False:
        raw_response = response
        choice = raw_response.choices[0]
        response = _strip_think_from_response(choice.message)
        content = getattr(response, "content", "") or ""
        usage = getattr(raw_response, "usage", None)
        _emit_llm_telemetry(
            {
                **trace_base,
                "status": "success",
                "completed_at": _utc_now_iso(),
                "latency_ms": int((time.perf_counter() - started) * 1000),
                "prompt_tokens": _usage_value(usage, "prompt_tokens"),
                "completion_tokens": _usage_value(usage, "completion_tokens"),
                "total_tokens": _usage_value(usage, "total_tokens"),
                "output_chars": len(content),
                "finish_reason": str(getattr(choice, "finish_reason", "") or ""),
            }
        )
        if _debug_payloads_enabled():
            print(f"llm response: {response}")
    else:
        _emit_llm_telemetry(
            {
                **trace_base,
                "status": "success",
                "completed_at": _utc_now_iso(),
                "latency_ms": int((time.perf_counter() - started) * 1000),
                "metadata": {**trace_base["metadata"], "usage_unavailable_reason": "stream_not_consumed"},
            }
        )
    return response


def _strip_think_content(content: str) -> str:
    return strip_leading_reasoning(content or "").strip()


def _strip_think_from_response(response: Any) -> Any:
    if hasattr(response, "content"):
        content = getattr(response, "content", None)
        if isinstance(content, str):
            cleaned = _strip_think_content(content)
            try:
                response.content = cleaned
            except Exception:
                if hasattr(response, "model_copy"):
                    try:
                        return response.model_copy(update={"content": cleaned})
                    except Exception:
                        pass
    return response


def extract_json_from_llm_response(content: str) -> Any:
    """Compatibility entry; use parse_model_json directly for repair audit/schema checks."""
    return parse_model_json(content).value

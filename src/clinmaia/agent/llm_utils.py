from __future__ import annotations

import copy
import json
import os
from contextvars import ContextVar
from functools import lru_cache
from itertools import count
from pathlib import Path
from typing import Any

_ENDPOINT_COUNTERS = {
    "MDT_WORKER": count(),
    "MDT_COORDINATOR": count(),
}


@lru_cache(maxsize=2)
def _role_tokenizer(role_prefix):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        _context_model_path(role_prefix),
        local_files_only=True,
    )


def _context_model_path(role_prefix):
    configured = os.environ.get(role_prefix + "_CONTEXT_MODEL_PATH")
    if configured:
        return configured
    candidate = os.environ.get("MDT_WORKER_MODEL_PATH" if role_prefix == "MDT_WORKER" else "UNIFIED_BASE_MODEL_PATH")
    if not candidate:
        candidate = os.environ.get("CLINMAIA_MODEL_PATH", os.environ.get("MDT_WORKER_MODEL_PATH", ""))
    return candidate if Path(candidate).is_dir() else None


def generation_budget(messages, requested, role_prefix):
    tokenizer = _role_tokenizer(role_prefix)
    tokens = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=False
    )
    limit = int(os.environ.get(role_prefix + "_MAX_MODEL_LEN", "32768"))
    input_limit = int(os.environ.get(role_prefix + "_MAX_INPUT_TOKENS", "24000"))
    output_limit = int(os.environ.get(role_prefix + "_MAX_OUTPUT_TOKENS", "8192"))
    budget = min(requested, output_limit)
    if len(tokens) > input_limit or len(tokens) + budget > limit:
        raise ValueError(
            f"context_budget_exceeded: {role_prefix} input={len(tokens)}, "
            f"input_limit={input_limit}, output={budget}, context={limit}"
        )
    return budget, {
        "requested_max_tokens_before_budget": requested,
        "estimated_prompt_tokens": len(tokens),
        "context_limit": limit,
        "input_limit": input_limit,
        "output_limit": output_limit,
        "generation_budget": budget,
        "context_safety_margin": 0,
    }


def coordinator_generation_budget(messages, requested):
    return generation_budget(messages, requested, "MDT_COORDINATOR")


def _estimate_text_tokens(text: str) -> int:
    """Estimate tokens without a local HF tokenizer (CJK/non-ASCII ~1 token, ASCII ~4 chars/token)."""
    if not text:
        return 0
    non_ascii = sum(1 for ch in text if ord(ch) > 127)
    ascii_chars = len(text) - non_ascii
    return non_ascii + (ascii_chars + 3) // 4


def estimate_message_tokens(messages, role_prefix="MDT_COORDINATOR"):
    """Return (token_count, exact) without making a model request."""
    if _context_model_path(role_prefix):
        try:
            tokenizer = _role_tokenizer(role_prefix)
            tokens = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
                return_dict=False,
            )
            return len(tokens), True
        except Exception:
            pass
    # Realistic heuristic fallback when no local HF tokenizer is configured.
    total = 8
    for message in messages:
        total += 4 + _estimate_text_tokens(str(message.get("content", "")))
    return total, False


def _role_endpoints(role_prefix: str) -> list[str]:
    plural = os.environ.get(f"{role_prefix}_VLLM_BASE_URLS", "")
    endpoints = [item.strip().rstrip("/") for item in plural.split(",") if item.strip()]
    if endpoints:
        return list(dict.fromkeys(endpoints))
    role_default = "http://127.0.0.1:28082/v1"
    fallback = os.environ.get(f"{role_prefix}_VLLM_BASE_URL", role_default)
    return [fallback.rstrip("/")]


def _round_robin_endpoints(role_prefix: str) -> list[str]:
    endpoints = _role_endpoints(role_prefix)
    start = next(_ENDPOINT_COUNTERS[role_prefix]) % len(endpoints)
    return endpoints[start:] + endpoints[:start]


MAIN_PROMPT_MAX_CHARS = 200_000


class ContextBudgetError(ValueError):
    def __init__(self, message, payload, omissions):
        super().__init__(message)
        self.context_payload = payload
        self.context_omissions = omissions


JSON_STAGE_AUDIT: ContextVar[list[dict[str, Any]] | None] = ContextVar("v2_json_stage_audit", default=None)


STAGE_INPUT_TARGETS = {
    "legacy.callback_display": ("MDT_CALLBACK_DISPLAY_INPUT_TOKENS", 9000),
    "legacy.risk_scores": ("MDT_LEGACY_RISK_INPUT_TOKENS", 12000),
    "planner.plan": ("MDT_PLANNER_INPUT_TOKENS", 5000),
    "department.plan_tools": ("MDT_TOOL_PLAN_INPUT_TOKENS", 6500),
    "department.synthesize_opinion": ("MDT_OPINION_INPUT_TOKENS", 12000),
    "department.reflect_once": ("MDT_REFLECTION_INPUT_TOKENS", 14000),
    "coordinator.review_round": ("MDT_REVIEW_INPUT_TOKENS", 9000),
    "coordinator.finalize": ("MDT_FINALIZE_MAX_INPUT_TOKENS", 16000),
}


def fit_stage_messages(messages, *, operation, requested_output, role_prefix="MDT_WORKER"):
    """Count the complete prompt; remove optional evidence with retrievable IDs.

    Predictions, schemas, questions, conflict decisions and scalar clinical facts
    are never truncated. If mandatory context cannot fit, use the caller's
    explicit failure/fallback path rather than send an oversized model request.
    """
    if operation not in STAGE_INPUT_TARGETS:
        return messages, {}
    env_name, default = STAGE_INPUT_TARGETS[operation]
    output = min(requested_output, int(os.environ.get(role_prefix + "_MAX_OUTPUT_TOKENS", str(requested_output))))
    target = min(
        int(os.environ.get(env_name, str(default))),
        int(os.environ.get(role_prefix + "_MAX_INPUT_TOKENS", "24000")),
        int(os.environ.get(role_prefix + "_MAX_MODEL_LEN", "32768")) - output - 512,
    )
    result = copy.deepcopy(messages)
    contexts = []
    for index, message in enumerate(result):
        if message.get("role") == "user":
            try:
                value = json.loads(message["content"])
                if isinstance(value, dict):
                    contexts.append((index, value))
            except (ValueError, TypeError):
                pass
    omitted = {}
    before, exact = estimate_message_tokens(result, role_prefix)

    def encode_contexts():
        for index, context in contexts:
            if omitted:
                context["_context_omissions"] = {
                    **context.get("_context_omissions", {}),
                    "token_budget": {
                        "target": target,
                        "removed_evidence": omitted,
                        "retrieve_by": "evidence ID; omitted information is not a negative finding",
                    },
                }
            result[index]["content"] = json.dumps(context, ensure_ascii=False, default=str)

    def optional_lists(node, path=""):
        candidates = []
        if isinstance(node, dict):
            for key, value in node.items():
                if key in {
                    "output_schema",
                    "final_summary_schema",
                    "prediction_schemas",
                    "_context_omissions",
                    "coverage",
                }:
                    continue
                if (
                    key
                    in {"evidence_items", "evidence_index", "patient_evidence_index", "conflict_rag", "rag_guidance"}
                    and isinstance(value, list)
                    and value
                ):
                    candidates.append((len(json.dumps(value[-1], ensure_ascii=False, default=str)), path + key, value))
                else:
                    candidates.extend(optional_lists(value, path + key + "."))
        elif isinstance(node, list):
            for i, value in enumerate(node):
                candidates.extend(optional_lists(value, path + str(i) + "."))
        return candidates

    count = before
    while count > target:
        candidates = [entry for _, context in contexts for entry in optional_lists(context)]
        if not candidates:
            raise ContextBudgetError(
                f"context_budget_exceeded: {operation} mandatory input={count}, target={target}", contexts, omitted
            )
        _, path, values = max(candidates, key=lambda entry: entry[0])
        removed = values.pop()
        ref = removed.get("evidence_id", removed.get("evidence_ids", [])) if isinstance(removed, dict) else ""
        entry = omitted.setdefault(path, {"count": 0, "evidence_ids": []})
        entry["count"] += 1
        if ref:
            entry["evidence_ids"].extend(ref if isinstance(ref, list) else [ref])
        encode_contexts()
        count, exact = estimate_message_tokens(result, role_prefix)
    return result, {
        "stage_input_budget": {
            "target_input_tokens": target,
            "prompt_tokens_before": before,
            "prompt_tokens_after": count,
            "token_count_exact": exact,
            "reserved_output_tokens": output,
            "safety_margin_tokens": 512,
            "omissions": omitted,
        }
    }


def compact_json(value: Any, *, max_chars: int = 12000) -> str:
    """Keep valid JSON and protect task/schema fields when compressing context."""
    view = copy.deepcopy(value)
    omitted = {}

    def clean(node, path=""):
        if isinstance(node, dict):
            for key in list(node):
                if key in {
                    "output_schema",
                    "final_summary_schema",
                    "output",
                    "task_predictions",
                    "current_predictions",
                    "revised_task_predictions",
                    "prediction_revisions",
                }:
                    continue
                if key.startswith("_raw") or key in {
                    "arguments",
                    "output_summary",
                    "raw_model_output",
                    "raw_response_ref",
                    "source_ref",
                    "source_refs",
                }:
                    del node[key]
                    continue
                if key == "evidence_index" and isinstance(node[key], list) and len(node[key]) > 8:
                    omitted[path + key] = len(node[key]) - 8
                    node[key] = node[key][:8]
                clean(node[key], path + key + ".")
        elif isinstance(node, list):
            for index, item in enumerate(node):
                clean(item, path + str(index) + ".")

    clean(view)

    def encode():
        if isinstance(view, dict) and omitted:
            view["_context_omissions"] = dict(omitted)
        return json.dumps(view, ensure_ascii=False, default=str)

    def _collect_lists(node: Any, candidates: list[tuple[int, str, list[Any]]], path: str = "") -> None:
        if isinstance(node, dict):
            for key, child in node.items():
                if key in {"clinical_questions", "output_schema", "final_summary_schema", "answer_requirements"}:
                    continue
                if (
                    isinstance(child, list)
                    and key
                    in {
                        "evidence_index",
                        "evidence_items",
                        "patient_evidence_ledger",
                        "abnormal_observation_refs",
                        "key_findings",
                    }
                    and len(child) > 3
                ):
                    candidates.append((len(json.dumps(child, ensure_ascii=False, default=str)), path + key, child))
                _collect_lists(child, candidates, path + key + ".")
        elif isinstance(node, list):
            for index, child in enumerate(node):
                _collect_lists(child, candidates, path + str(index) + ".")

    text = encode()
    while len(text) > max_chars:
        candidates: list[tuple[int, str, list[Any]]] = []
        _collect_lists(view, candidates)
        if not candidates:
            raise ContextBudgetError(
                f"Structured prompt requires {len(text)} chars, exceeding budget {max_chars}; no safe optional context left",
                view,
                omitted,
            )
        _, path, values = max(candidates, key=lambda item: item[0])
        values.pop()
        omitted[path] = omitted.get(path, 0) + 1
        text = encode()
    return str(text)


def prompt_json(value: Any, *, max_chars: int = MAIN_PROMPT_MAX_CHARS) -> str:
    """Leave mandatory overflow to the token-aware model-call fallback boundary."""
    try:
        return compact_json(value, max_chars=max_chars)
    except ContextBudgetError as exc:
        return json.dumps(exc.context_payload, ensure_ascii=False, default=str)


def message_content(message: Any) -> str:
    content = getattr(message, "content", None)
    if content is not None:
        return str(content)
    if isinstance(message, dict):
        return str(message.get("content", ""))
    return str(message)


async def ask_llm_json(
    messages: list[dict[str, str]],
    *,
    max_tokens: int = 4000,
    fallback: dict[str, Any] | None = None,
    llm_role: str = "worker",
    operation: str = "",
    telemetry_metadata: dict[str, Any] | None = None,
    model_name: str | None = None,
) -> dict[str, Any]:
    try:
        from .common.call_llm import get_llm_response
        from .common.model_json import parse_model_json
    except Exception:
        if fallback is not None:
            return fallback
        raise

    model_call_started = False
    try:
        role_prefix = "MDT_COORDINATOR" if llm_role == "coordinator" else "MDT_WORKER"
        role_default_model = "qwen3.5-9b"
        model = model_name or os.environ.get(
            f"{role_prefix}_LLM_MODEL_NAME",
            role_default_model,
        )
        messages, stage_metadata = fit_stage_messages(
            messages, operation=operation, requested_output=max_tokens, role_prefix=role_prefix
        )
        telemetry_metadata = {**(telemetry_metadata or {}), **stage_metadata}
        if _context_model_path(role_prefix):
            max_tokens, budget_metadata = generation_budget(messages, max_tokens, role_prefix)
            telemetry_metadata = {**(telemetry_metadata or {}), **budget_metadata}
        api_key = os.environ.get(f"{role_prefix}_VLLM_API_KEY", os.environ.get("CLINMAIA_VLLM_API_KEY", "EMPTY"))
        errors: list[str] = []
        for attempt, base_url in enumerate(_round_robin_endpoints(role_prefix), start=1):
            raw = None
            try:
                model_call_started = True
                response = await get_llm_response(
                    messages,
                    stream=False,
                    max_tokens=max_tokens,
                    model=model,
                    base_url=base_url,
                    api_key=api_key,
                    enable_thinking=False,
                    response_format={"type": "json_object"},
                    telemetry_metadata={
                        "operation": operation,
                        "llm_role": llm_role,
                        "endpoint_attempt": attempt,
                        "response_format": {"type": "json_object"},
                        **(telemetry_metadata or {}),
                    },
                )
                raw = message_content(response)
                json_result = parse_model_json(raw)
                parsed = json_result.value
                normalization = "none"
                if operation == "department.plan_tools" and isinstance(parsed, list):
                    parsed = {"tool_plan": parsed}
                    normalization = "tool_list_to_plan"
                if (
                    operation == "department.synthesize_opinion"
                    and isinstance(parsed, dict)
                    and "opinion" not in parsed
                    and "risk_level" in parsed
                    and ("answers" in parsed or "summary" in parsed)
                ):
                    parsed = {"opinion": parsed, "consult_requests": parsed.get("consult_requests", [])}
                    normalization = "flat_department_opinion"
                valid = isinstance(parsed, dict)
                if valid and operation == "department.synthesize_opinion":
                    valid = isinstance(parsed.get("opinion"), dict)
                if valid and operation == "department.plan_tools":
                    valid = isinstance(parsed.get("tool_plan"), list)
                audit = JSON_STAGE_AUDIT.get()
                if audit is not None:
                    audit.append(
                        {
                            "operation": operation,
                            "model": model,
                            "raw_output": raw,
                            "normalization": normalization,
                            "fallback_used": not valid,
                            "messages": messages,
                            "telemetry_metadata": telemetry_metadata or {},
                            "json_repairs": list(json_result.repairs),
                            "json_warnings": list(json_result.warnings),
                        }
                    )
                if valid and isinstance(parsed, dict):
                    return dict(parsed)
                errors.append(f"{base_url}: invalid_json")
            except Exception as exc:
                audit = JSON_STAGE_AUDIT.get()
                if audit is not None:
                    audit.append(
                        {
                            "operation": operation,
                            "model": model,
                            "fallback_used": True,
                            "error": str(exc),
                            "error_category": getattr(exc, "category", "model_call_error"),
                            "raw_output": raw,
                        }
                    )
                errors.append(f"{base_url}: {type(exc).__name__}")
        if errors and fallback is None:
            raise RuntimeError("all LLM endpoints failed: " + "; ".join(errors))
    except Exception as exc:
        audit = JSON_STAGE_AUDIT.get()
        if audit is not None and not model_call_started:
            audit.append(
                {
                    "operation": operation,
                    "fallback_used": fallback is not None,
                    "error": str(exc),
                    "error_category": "context_budget_exceeded"
                    if "context_budget_exceeded" in str(exc)
                    else "precall_error",
                    "model_call_started": False,
                }
            )
        if fallback is not None:
            return fallback
        raise

    return fallback or {}

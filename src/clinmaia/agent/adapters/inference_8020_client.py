from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from urllib import error
from uuid import uuid4

import yaml

from ..config import DEFAULT_UNIFIED_INFERENCE_URL
from ..http_client import open_inference_request
from ..state import ModelTaskResult

REGISTRY_PATH = Path(__file__).resolve().parents[1] / "config" / "model_task_registry.yaml"

LEGACY_TASK_ALIASES = {
    "task17_1_delivery_outcome_classification": "delivery_outcome",
    "task20_1_pph_classification": "pph_classification",
}


class ModelTaskRegistryError(RuntimeError):
    pass


@dataclass(frozen=True)
class ModelTaskSpec:
    task_id: str
    task_name: str
    enabled: bool
    service: str
    endpoint: str
    method: str
    owner_agents: tuple[str, ...]
    modality: str
    required_fields: tuple[str, ...]
    optional_fields: tuple[str, ...] = ()
    input_schema: dict[str, Any] = field(default_factory=dict)
    output_schema: dict[str, Any] = field(default_factory=dict)
    clinical_impact: str = "medium"
    timeout_ms: int = 30000
    retry: dict[str, Any] = field(default_factory=dict)
    fallback_policy: str = "mark_failed"
    description: str = ""
    source_tools: tuple[str, ...] = ()
    task_category: str = ""

    @classmethod
    def from_dict(cls, payload: dict[str, Any], defaults: dict[str, Any]) -> ModelTaskSpec:
        task_id = str(payload.get("task_id") or "").strip()
        if not task_id:
            raise ModelTaskRegistryError("model task registry entry missing task_id")
        endpoint = str(payload.get("endpoint") or f"/predict/{task_id}").strip()
        owner_agents = tuple(str(item) for item in payload.get("owner_agents") or [])
        if not owner_agents:
            raise ModelTaskRegistryError(f"model task {task_id} missing owner_agents")
        required_fields = tuple(str(item) for item in payload.get("required_fields") or [])
        if not required_fields:
            raise ModelTaskRegistryError(f"model task {task_id} missing required_fields")
        return cls(
            task_id=task_id,
            task_name=str(payload.get("task_name") or task_id),
            enabled=bool(payload.get("enabled", True)),
            service=str(payload.get("service") or defaults.get("service") or "8020"),
            endpoint=endpoint,
            method=str(payload.get("method") or defaults.get("method") or "POST").upper(),
            owner_agents=owner_agents,
            modality=str(payload.get("modality") or "structured"),
            required_fields=required_fields,
            optional_fields=tuple(str(item) for item in payload.get("optional_fields") or []),
            input_schema=dict(payload.get("input_schema") or {}),
            output_schema=dict(payload.get("output_schema") or {}),
            clinical_impact=_clinical_impact(payload.get("clinical_impact") or "medium"),
            timeout_ms=int(payload.get("timeout_ms") or defaults.get("timeout_ms") or 30000),
            retry=dict(payload.get("retry") or defaults.get("retry") or {}),
            fallback_policy=str(payload.get("fallback_policy") or defaults.get("fallback_policy") or "mark_failed"),
            description=str(payload.get("description") or ""),
            source_tools=tuple(str(item) for item in payload.get("source_tools") or []),
            task_category=str(payload.get("task_category") or ""),
        )


class ModelTaskRegistry:
    def __init__(self, path: Path | str = REGISTRY_PATH) -> None:
        self.path = Path(path)
        self._tasks: dict[str, ModelTaskSpec] = {}
        self._aliases: dict[str, str] = {}
        self.reload()

    def reload(self) -> None:
        try:
            payload = yaml.safe_load(self.path.read_text(encoding="utf-8-sig")) or {}
        except FileNotFoundError as exc:
            raise ModelTaskRegistryError(f"model task registry not found: {self.path}") from exc
        except yaml.YAMLError as exc:
            raise ModelTaskRegistryError(f"invalid model task registry YAML: {self.path}: {exc}") from exc

        defaults = dict(payload.get("defaults") or {})
        tasks = payload.get("tasks") or []
        if not isinstance(tasks, list):
            raise ModelTaskRegistryError("model task registry field tasks must be a list")

        parsed: dict[str, ModelTaskSpec] = {}
        aliases: dict[str, str] = dict(LEGACY_TASK_ALIASES)
        for item in tasks:
            if not isinstance(item, dict):
                continue
            spec = ModelTaskSpec.from_dict(item, defaults)
            if spec.task_id in parsed:
                raise ModelTaskRegistryError(f"duplicate model task_id: {spec.task_id}")
            parsed[spec.task_id] = spec
            aliases[spec.task_id] = spec.task_id
            endpoint_task = spec.endpoint.rstrip("/").split("/")[-1]
            if endpoint_task:
                aliases[endpoint_task] = spec.task_id
            for source_tool in spec.source_tools:
                aliases[source_tool] = spec.task_id

        self._tasks = parsed
        self._aliases = aliases

    def get(self, task_id: str) -> ModelTaskSpec:
        resolved = self.resolve_task_id(task_id)
        try:
            return self._tasks[resolved]
        except KeyError as exc:
            raise ModelTaskRegistryError(f"model task not registered: {task_id}") from exc

    def resolve_task_id(self, task_or_alias: str) -> str:
        key = str(task_or_alias or "").strip()
        if not key:
            raise ModelTaskRegistryError("task_id must be non-empty")
        return self._aliases.get(key, key)

    def list_tasks(self) -> list[ModelTaskSpec]:
        return list(self._tasks.values())

    def required_missing(self, spec: ModelTaskSpec, sample: dict[str, Any]) -> list[str]:
        missing: list[str] = []
        for expression in spec.required_fields:
            if not _expression_satisfied(sample, expression):
                missing.append(expression)
        return missing


class RegistryInferenceClient:
    def __init__(
        self,
        *,
        base_url: str | None = None,
        registry: ModelTaskRegistry | None = None,
    ) -> None:
        self.base_url = (
            base_url or os.environ.get("UNIFIED_INFERENCE_SERVICE_URL") or DEFAULT_UNIFIED_INFERENCE_URL
        ).rstrip("/")
        self.registry = registry or ModelTaskRegistry()

    def invoke_model_task(
        self,
        task_id: str,
        sample: dict[str, Any],
        *,
        requested_by_agent: str = "",
        input_refs: list[str] | None = None,
        evidence_refs: list[str] | None = None,
        timeout: float | None = None,
        required_fields_prevalidated: bool = False,
    ) -> ModelTaskResult:
        started = time.perf_counter()
        result_id = f"model_{_safe_id(task_id)}_{uuid4().hex[:8]}"
        input_refs = input_refs or []
        evidence_refs = evidence_refs or []

        try:
            spec = self.registry.get(task_id)
        except Exception as exc:
            return ModelTaskResult(
                result_id=result_id,
                task_id=str(task_id or ""),
                status="failed",
                requested_by_agent=requested_by_agent,
                service="8020",
                error=str(exc),
                latency_ms=_elapsed_ms(started),
            )

        base: dict[str, Any] = {
            "result_id": result_id,
            "task_id": spec.task_id,
            "task_name": spec.task_name,
            "requested_by_agent": requested_by_agent,
            "owner_agents": list(spec.owner_agents),
            "service": spec.service,
            "endpoint": spec.endpoint,
            "clinical_impact": spec.clinical_impact,
            "input_refs": input_refs,
            "evidence_refs": evidence_refs,
            "input_summary": _summarize_input(sample),
        }

        if not spec.enabled:
            return ModelTaskResult(
                **base,
                status="skipped",
                error=f"model task disabled: {spec.task_id}",
                latency_ms=_elapsed_ms(started),
            )
        if requested_by_agent and requested_by_agent not in spec.owner_agents:
            return ModelTaskResult(
                **base,
                status="skipped",
                error=f"agent {requested_by_agent} is not allowed to call model task {spec.task_id}",
                latency_ms=_elapsed_ms(started),
            )
        if not isinstance(sample, dict) or _is_effectively_empty(sample):
            return ModelTaskResult(
                **base,
                status="missing_input",
                missing_fields=list(spec.required_fields),
                error="model task input is empty",
                latency_ms=_elapsed_ms(started),
            )

        missing = [] if required_fields_prevalidated else self.registry.required_missing(spec, sample)
        if missing:
            return ModelTaskResult(
                **base,
                status="missing_input",
                missing_fields=missing,
                error="required model task input missing",
                latency_ms=_elapsed_ms(started),
            )

        attempts = max(1, int((spec.retry or {}).get("max_attempts") or 1))
        last_error = ""
        for attempt in range(attempts):
            try:
                raw_response = self._post(spec, sample, timeout=timeout)
                if spec.service == "8050_prediction":
                    return ModelTaskResult.model_validate(raw_response)
                confidence = _extract_confidence(raw_response)
                return ModelTaskResult(
                    **base,
                    status="success",
                    output=raw_response,
                    output_summary=_summarize_output(raw_response),
                    confidence=confidence,
                    model_name=str(_nested_get(raw_response, ("model_name", "model", "modelName")) or ""),
                    model_version=str(_nested_get(raw_response, ("model_version", "modelVersion", "version")) or ""),
                    latency_ms=_elapsed_ms(started),
                )
            except TimeoutError as exc:
                last_error = f"model task timeout: {exc}"
                if attempt == attempts - 1:
                    return ModelTaskResult(
                        **base,
                        status="timeout",
                        error=last_error,
                        latency_ms=_elapsed_ms(started),
                    )
            except Exception as exc:
                last_error = str(exc)
                if attempt == attempts - 1:
                    return ModelTaskResult(
                        **base,
                        status="failed",
                        error=last_error,
                        latency_ms=_elapsed_ms(started),
                    )

        return ModelTaskResult(
            **base,
            status="failed",
            error=last_error or "model task failed",
            latency_ms=_elapsed_ms(started),
        )

    def _post(self, spec: ModelTaskSpec, sample: dict[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
        if spec.method != "POST":
            raise ModelTaskRegistryError(f"unsupported model task method: {spec.method}")
        endpoint = spec.endpoint if spec.endpoint.startswith("http") else f"{self.base_url}{spec.endpoint}"
        payload = json.dumps(sample, ensure_ascii=False, default=str).encode("utf-8")
        timeout_seconds = timeout if timeout is not None else spec.timeout_ms / 1000
        try:
            with open_inference_request(
                endpoint,
                payload,
                allowed_base_url=self.base_url,
                timeout=timeout_seconds,
                method="POST",
            ) as response:
                decoded = response.read().decode("utf-8")
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")
            raise RuntimeError(
                f"8020 model task call failed: task={spec.task_id}, status={exc.code}, body={detail}"
            ) from exc
        except error.URLError as exc:
            reason = getattr(exc, "reason", exc)
            raise RuntimeError(f"cannot connect to 8020 inference service {self.base_url}: {reason}") from exc
        try:
            parsed = json.loads(decoded)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"8020 model task returned invalid JSON: task={spec.task_id}") from exc
        if not isinstance(parsed, dict):
            raise RuntimeError(f"8020 model task returned non-object JSON: task={spec.task_id}")
        return parsed


def _clinical_impact(value: Any) -> str:
    text = str(value or "medium").lower()
    return text if text in {"high", "medium", "low"} else "medium"


def _safe_id(value: str) -> str:
    return re.sub(r"[^0-9A-Za-z_]+", "_", str(value or "task"))[:80] or "task"


def _elapsed_ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)


def _is_effectively_empty(value: Any) -> bool:
    if value in (None, "", [], {}):
        return True
    if isinstance(value, dict):
        return all(_is_effectively_empty(item) for item in value.values())
    if isinstance(value, list):
        return all(_is_effectively_empty(item) for item in value)
    return False


def _expression_satisfied(sample: dict[str, Any], expression: str) -> bool:
    groups = [part.strip() for part in str(expression).split(" OR ") if part.strip()]
    if not groups:
        return True
    return any(_and_expression_satisfied(sample, group) for group in groups)


def _and_expression_satisfied(sample: dict[str, Any], expression: str) -> bool:
    parts = [part.strip() for part in str(expression).split(" AND ") if part.strip()]
    return all(_field_satisfied(sample, part) for part in parts)


def _field_satisfied(sample: dict[str, Any], field_path: str) -> bool:
    value = _value_from_path(sample, field_path)
    if not _is_effectively_empty(value):
        return True
    leaf = field_path.split(".")[-1]
    return _has_key_like(sample, leaf)


def _value_from_path(data: Any, path: str) -> Any:
    current = data
    for part in path.split("."):
        if not isinstance(current, dict):
            return None
        current = current.get(part)
    return current


def _has_key_like(value: Any, token: str) -> bool:
    normalized_token = _normalize_token(token)
    if not normalized_token:
        return False
    if isinstance(value, dict):
        for key, item in value.items():
            normalized_key = _normalize_token(key)
            if normalized_token in normalized_key and not _is_effectively_empty(item):
                return True
            if _has_key_like(item, token):
                return True
    if isinstance(value, list):
        return any(_has_key_like(item, token) for item in value)
    return False


def _normalize_token(value: Any) -> str:
    return re.sub(r"[^0-9a-z]+", "", str(value or "").lower())


def _summarize_input(sample: Any) -> dict[str, Any]:
    if not isinstance(sample, dict):
        return {"type": type(sample).__name__}
    keys = sorted(str(key) for key in sample)
    return {
        "top_level_keys": keys[:50],
        "field_count": len(keys),
        "size_chars": len(json.dumps(sample, ensure_ascii=False, default=str)),
    }


def _summarize_output(value: Any, *, max_chars: int = 800) -> str:
    if value in (None, ""):
        return ""
    text = json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= max_chars else f"{text[:max_chars]}...(truncated)"


def _extract_confidence(value: Any) -> Literal["high", "medium", "low", "unknown"]:
    raw = _nested_get(value, ("confidence", "confidence_score", "probability", "score"))
    score = _number(raw)
    if score is None and isinstance(value, dict):
        probabilities = value.get("probabilities") or value.get("probs")
        score = _max_probability(probabilities)
    if score is not None:
        if score >= 0.8:
            return "high"
        if score >= 0.5:
            return "medium"
        return "low"
    text = str(raw or "").lower()
    if text == "high":
        return "high"
    if text == "medium":
        return "medium"
    if text == "low":
        return "low"
    return "unknown"


def _nested_get(value: Any, keys: tuple[str, ...]) -> Any:
    if not isinstance(value, dict):
        return None
    for key in keys:
        if key in value and value.get(key) not in (None, ""):
            return value.get(key)
    for item in value.values():
        nested = _nested_get(item, keys)
        if nested not in (None, ""):
            return nested
    return None


def _number(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if not isinstance(value, str):
        return None
    match = re.search(r"\d+(?:\.\d+)?", value)
    if not match:
        return None
    try:
        number = float(match.group(0))
    except ValueError:
        return None
    return number / 100 if number > 1 else number


def _max_probability(value: Any) -> float | None:
    if isinstance(value, dict):
        numbers = [_number(item) for item in value.values()]
    elif isinstance(value, list):
        numbers = [_number(item) for item in value]
    else:
        return None
    valid = [item for item in numbers if item is not None]
    return max(valid) if valid else None

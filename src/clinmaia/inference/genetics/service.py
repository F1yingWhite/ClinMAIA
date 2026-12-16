"""ClinMAIA Genetics modality inference backend (M2-06, M2-07, M2-08).

Supports the three manuscript genetic interpretation tasks:
- ``genetic_nipt_risk`` (M2-06): NIPT/NIPT-PLUS chromosomal screening interpretation
- ``genetic_cnv_risk`` (M2-07): CMA/CNV copy-number risk interpretation
- ``genetic_wes_risk`` (M2-08): WES/VCF fetal single-gene disease risk interpretation
- ``genetic_report_interpretation``: compatibility dispatcher across the three tasks

External Runtime Requirement
----------------------------
The genetic Safe-RAG evidence enrichment and strict schema validation depend on an
optional external ``genediag`` runtime bundle (providing ``src/genediag`` and
``scripts/strict_predict.py`` plus a SQLite knowledge index). Configure it via:

- ``CLINMAIA_GENEDIAG_RUNTIME_ROOT`` (or ``GENEDIAG_RUNTIME_ROOT``): path to the bundle root
- ``CLINMAIA_GENEDIAG_RAG_DB`` (or ``GENEDIAG_RAG_DB``): optional path to the SQLite RAG DB
  (defaults to ``<runtime_root>/rag/genetic_knowledge_open_v1.sqlite3``)

When the external bundle is not configured, ``health()`` reports ``status="degraded"``
with a clear message and prediction requests fail gracefully with HTTP 503.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
import threading
from pathlib import Path
from typing import Any

from fastapi import HTTPException

from ..device_config import base_model_path_for
from ..shared_lora_runtime import (
    run_with_shared_lora,
    service_lora_task_config,
    shared_lora_runtime_snapshot,
)

SERVICE_NAME = "genetic_tools_service"
TASK_TYPE = "genetics"
TASK_NUMBERS: dict[str, str] = {
    "genetic_wes_risk": "10",
    "genetic_nipt_risk": "11",
    "genetic_cnv_risk": "12",
}
DISPATCH_TASK = "genetic_report_interpretation"

TASK_METADATA: dict[str, dict[str, Any]] = {
    "genetic_wes_risk": {
        "title": "WES/VCF fetal single-gene disease risk interpretation (M2-08)",
        "description": "Interpret WES/VCF candidate variants with exact-allele Safe-RAG evidence.",
        "paper_task_id": "M2-08",
        "required_any": ["candidates", "report_text"],
        "optional_fields": ["case_id", "test_type", "genome_build", "complete_trio", "phenotypes"],
    },
    "genetic_nipt_risk": {
        "title": "NIPT/NIPT-PLUS chromosomal risk interpretation (M2-06)",
        "description": "Normalize NIPT indicators and generate screening-risk counseling output.",
        "paper_task_id": "M2-06",
        "required_any": ["observations", "report_text"],
        "optional_fields": ["event_id", "test_type", "gestational_age", "fetal_fraction"],
    },
    "genetic_cnv_risk": {
        "title": "CMA/CNV copy-number risk interpretation (M2-07)",
        "description": "Interpret CNV intervals with ClinGen dosage and interval Safe-RAG evidence.",
        "paper_task_id": "M2-07",
        "required_any": ["cnv_findings", "report_text"],
        "optional_fields": ["case_id", "test_type", "genome_build", "phenotypes"],
    },
    DISPATCH_TASK: {
        "title": "Genetic report compatibility dispatcher",
        "description": "Routes combined NIPT/CMA/WES requests to M2-06, M2-07, or M2-08.",
        "required_any": [
            "task_id",
            "test_type",
            "candidates",
            "observations",
            "cnv_findings",
            "clinical_context",
            "screening",
        ],
        "optional_fields": ["report_text", "diagnostic_pdf_urls", "procedure"],
    },
}

TASK_ALIASES: dict[str, str] = {name: name for name in TASK_METADATA}
TASK_ALIASES.update(
    {
        "M2-06": "genetic_nipt_risk",
        "M2-07": "genetic_cnv_risk",
        "M2-08": "genetic_wes_risk",
        "genetic_task10": "genetic_wes_risk",
        "genetic_task11": "genetic_nipt_risk",
        "genetic_task12": "genetic_cnv_risk",
        "task10_1_interpret_nipt_cma_report": DISPATCH_TASK,
        "task10_1": DISPATCH_TASK,
        "interpret_nipt_cma_report": DISPATCH_TASK,
        "nipt_cma_report": DISPATCH_TASK,
    }
)

_runtime_modules: dict[str, Any] | None = None
_runtime_load_lock = threading.Lock()


def _runtime_root() -> Path:
    raw = os.environ.get("CLINMAIA_GENEDIAG_RUNTIME_ROOT") or os.environ.get("GENEDIAG_RUNTIME_ROOT")
    if not raw or not raw.strip():
        raise RuntimeError(
            "External genediag runtime is not configured. Set CLINMAIA_GENEDIAG_RUNTIME_ROOT "
            "(or GENEDIAG_RUNTIME_ROOT) to a directory containing src/genediag and scripts/strict_predict.py."
        )
    root = Path(raw).expanduser().resolve()
    required = (root / "src" / "genediag", root / "scripts" / "strict_predict.py")
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise RuntimeError(f"External genediag runtime bundle is incomplete; missing: {missing}")
    return root


def _rag_db_path(root: Path | None = None) -> Path:
    runtime_root = root or _runtime_root()
    raw = os.environ.get("CLINMAIA_GENEDIAG_RAG_DB") or os.environ.get("GENEDIAG_RAG_DB")
    path = Path(raw).expanduser() if raw and raw.strip() else runtime_root / "rag" / "genetic_knowledge_open_v1.sqlite3"
    if not path.is_file():
        raise RuntimeError(f"Genetic Safe-RAG SQLite database not found: {path}")
    return path


def _load_runtime_modules() -> dict[str, Any]:
    global _runtime_modules
    if _runtime_modules is not None:
        return _runtime_modules
    with _runtime_load_lock:
        if _runtime_modules is not None:
            return _runtime_modules
        root = _runtime_root()
        for path in (root / "scripts", root / "src"):
            value = str(path)
            if value not in sys.path:
                sys.path.insert(0, value)
        strict_predict = importlib.import_module("strict_predict")
        _runtime_modules = {
            "EvidenceStore": importlib.import_module("genediag.rag.index").EvidenceStore,
            "enrich_payload": importlib.import_module("genediag.runtime_rag_v12").enrich_payload,
            "extract_json": importlib.import_module("genediag.modeling.infer").extract_json,
            "TASK_PROMPTS": strict_predict.TASK_PROMPTS,
            "compact_payload": strict_predict.compact_payload,
            "strict_errors": strict_predict.strict_errors,
        }
        return _runtime_modules


def _resolve_task_name(task_name: Any) -> str:
    if not isinstance(task_name, str) or not task_name.strip():
        raise HTTPException(status_code=400, detail="task_name must be a non-empty string")
    canonical = TASK_ALIASES.get(task_name)
    if canonical is None:
        raise HTTPException(status_code=404, detail=f"unsupported genetic task_name: {task_name}")
    return canonical


def _task_from_sample(sample: dict[str, Any]) -> str:
    raw_value = str(sample.get("task_id") or sample.get("task") or "").strip()
    upper = raw_value.upper()
    if upper in {"M2-06", "M2-07", "M2-08"}:
        return {"M2-06": "genetic_nipt_risk", "M2-07": "genetic_cnv_risk", "M2-08": "genetic_wes_risk"}[upper]
    raw = raw_value.lower().removeprefix("task")
    if raw in {"10", "11", "12"}:
        return {"10": "genetic_wes_risk", "11": "genetic_nipt_risk", "12": "genetic_cnv_risk"}[raw]
    test_type = str(sample.get("test_type") or "").upper()
    legacy_text = json.dumps(
        {
            "clinical_context": sample.get("clinical_context"),
            "report_text": sample.get("report_text"),
            "screening": sample.get("screening"),
            "diagnostic_pdf_urls": sample.get("diagnostic_pdf_urls"),
            "procedure": sample.get("procedure"),
        },
        ensure_ascii=False,
        default=str,
    ).upper()
    dispatch_text = f"{test_type} {legacy_text}"
    if "NIPT" in dispatch_text or sample.get("observations"):
        return "genetic_nipt_risk"
    if any(marker in dispatch_text for marker in ("CMA", "CNV", "ARRAY")) or sample.get("cnv_findings"):
        return "genetic_cnv_risk"
    if any(marker in dispatch_text for marker in ("WES", "VCF")) or sample.get("candidates"):
        return "genetic_wes_risk"
    raise HTTPException(
        status_code=400,
        detail={
            "message": "cannot determine genetic subtask",
            "required": "task_id/test_type or candidates/observations/cnv_findings",
        },
    )


def _is_non_empty(value: Any) -> bool:
    return value not in (None, "", [], {})


def _validate_sample(task_name: str, sample: Any) -> dict[str, Any]:
    if not isinstance(sample, dict):
        raise HTTPException(status_code=400, detail="sample must be a JSON object")
    if task_name == DISPATCH_TASK:
        task_name = _task_from_sample(sample)
    required_any = TASK_METADATA[task_name]["required_any"]
    legacy_report_present = any(
        _is_non_empty(sample.get(field)) for field in ("clinical_context", "screening", "diagnostic_pdf_urls")
    )
    if not any(_is_non_empty(sample.get(field)) for field in required_any) and not legacy_report_present:
        raise HTTPException(
            status_code=400,
            detail={
                "message": "genetic task input is insufficient",
                "task_name": task_name,
                "required_any": required_any,
            },
        )
    normalized = dict(sample)
    if not _is_non_empty(normalized.get("report_text")):
        legacy_report = sample.get("clinical_context")
        if not _is_non_empty(legacy_report):
            legacy_report = sample.get("screening") or sample.get("diagnostic_pdf_urls")
        if _is_non_empty(legacy_report):
            normalized["report_text"] = (
                legacy_report
                if isinstance(legacy_report, str)
                else json.dumps(legacy_report, ensure_ascii=False, default=str)
            )
    normalized["task_id"] = TASK_NUMBERS[task_name]
    if task_name == "genetic_wes_risk":
        normalized.setdefault("case_id", str(sample.get("patient_id") or "runtime-wes-case"))
        normalized.setdefault("test_type", "WES")
    elif task_name == "genetic_nipt_risk":
        identifier = str(
            sample.get("event_id") or sample.get("case_id") or sample.get("patient_id") or "runtime-nipt-event"
        )
        normalized["event_id"] = identifier
        normalized.setdefault("case_id", identifier)
        normalized.setdefault("test_type", "NIPT")
    else:
        normalized.setdefault("case_id", str(sample.get("patient_id") or "runtime-cnv-case"))
        normalized.setdefault("test_type", "CMA_CNV")
    return normalized


def _adapter_config(task_name: str) -> Any:
    config = service_lora_task_config("genetic_tools").get(task_name)
    if config is None:
        raise RuntimeError(f"Genetic LoRA runtime is not configured for {task_name}")
    if not (config.adapter_path / "adapter_model.safetensors").is_file():
        raise RuntimeError(f"Genetic LoRA adapter weights not found under {config.adapter_path}")
    return config


def _base_model_path(config: Any) -> str:
    env_var = config.base_model_env_var or "GENEDIAG_BASE_MODEL"
    value = os.environ.get(env_var)
    if value and value.strip():
        return value.strip()
    if config.base_model_path:
        return str(config.base_model_path)
    return base_model_path_for("genediag", "GENEDIAG_BASE_MODEL")


def _enrich(task_name: str, sample: dict[str, Any]) -> dict[str, Any]:
    modules = _load_runtime_modules()
    store = modules["EvidenceStore"](str(_rag_db_path()))
    try:
        enriched: dict[str, Any] = modules["enrich_payload"](
            sample,
            {
                "task_id": f"task{TASK_NUMBERS[task_name]}",
                "raw_id": sample.get("case_id") or sample.get("event_id"),
                "center": sample.get("center") or "runtime",
            },
            store,
        )
        return enriched
    finally:
        store.close()


def _input_device(model: Any) -> Any:
    try:
        return model.get_input_embeddings().weight.device
    except Exception:
        return next(model.parameters()).device


def _generate(handle: Any, prompt: str, payload: dict[str, Any]) -> tuple[str, Any]:
    import torch

    modules = _load_runtime_modules()
    tokenizer = handle.tokenizer
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False}
    try:
        rendered = tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking")
        rendered = tokenizer.apply_chat_template(messages, **kwargs)
    inputs = tokenizer(
        [rendered],
        padding=True,
        truncation=True,
        max_length=int(os.environ.get("GENEDIAG_MAX_INPUT_TOKENS", "16384")),
        return_tensors="pt",
    ).to(_input_device(handle.model))
    with torch.inference_mode():
        output = handle.model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=int(os.environ.get("GENEDIAG_MAX_NEW_TOKENS", "256")),
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    raw = str(
        tokenizer.batch_decode(
            output[:, inputs["input_ids"].shape[1] :],
            skip_special_tokens=True,
        )[0]
    ).strip()
    return raw, modules["extract_json"](raw)


def _predict(task_name: str, sample: dict[str, Any]) -> dict[str, Any]:
    canonical = _resolve_task_name(task_name)
    if canonical == DISPATCH_TASK:
        canonical = _task_from_sample(sample)
    normalized = _validate_sample(canonical, sample)
    try:
        modules = _load_runtime_modules()
        enriched = _enrich(canonical, normalized)
        compact = modules["compact_payload"](enriched)
        task_number = TASK_NUMBERS[canonical]
        config = _adapter_config(canonical)
        base_model_path = _base_model_path(config)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    def callback(handle: Any) -> tuple[str, Any]:
        return _generate(handle, modules["TASK_PROMPTS"][task_number], compact)

    (raw, prediction), _ = run_with_shared_lora(
        adapter_name=canonical,
        base_model_path=base_model_path,
        adapter_path=config.adapter_path,
        callback=callback,
        model_family=config.model_family,
        processor_path=config.processor_path,
        dtype_name=config.dtype,
        device_map=config.device_map,
        runtime_group=config.runtime_group,
    )
    return {
        "task_name": canonical,
        "task": f"task{task_number}",
        "paper_task_id": TASK_METADATA[canonical].get("paper_task_id"),
        "mode": "Qwen3.5-9B-LoRA-Safe-RAG",
        "model": {
            "base_model_path": base_model_path,
            "adapter_path": str(config.adapter_path),
            "lora_runtime": "shared",
        },
        "available_evidence_ids": [
            row.get("evidence_id")
            for row in enriched.get("retrieved_evidence", [])
            if isinstance(row, dict) and row.get("evidence_id")
        ],
        "prediction": prediction,
        "raw_model_output": raw,
        "strict_validation_errors": modules["strict_errors"](task_number, prediction),
    }


def health() -> dict[str, Any]:
    """Return readiness status for the genetics backend and external ``genediag`` bundle."""
    try:
        root = _runtime_root()
        rag_db = _rag_db_path(root)
        error: str | None = None
    except Exception as exc:
        root = None
        rag_db = None
        error = str(exc)
    configs = service_lora_task_config("genetic_tools")
    return {
        "status": "ok" if error is None and len(configs) == 3 else "degraded",
        "loaded": bool(shared_lora_runtime_snapshot()),
        "task_count": 3,
        "runtime_root": str(root) if root else None,
        "rag_db": str(rag_db) if rag_db else None,
        "adapters": {name: str(config.adapter_path) for name, config in configs.items()},
        "error": error,
    }


def _task_entries() -> list[dict[str, Any]]:
    configs = service_lora_task_config("genetic_tools")
    return [
        {
            "task_name": task_name,
            "source": SERVICE_NAME,
            "type": TASK_TYPE,
            "route_aliases": sorted(
                alias for alias, canonical in TASK_ALIASES.items() if canonical == task_name and alias != task_name
            ),
            "load_strategy": "safe_rag_shared_lora",
            "adapter_path": str(configs[task_name].adapter_path) if task_name in configs else None,
            **metadata,
        }
        for task_name, metadata in TASK_METADATA.items()
    ]

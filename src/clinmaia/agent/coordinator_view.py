"""Coordinator input projections; complete originals remain in the result trace."""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from typing import Any

from .clinical_context import bounded_value


def as_dict(value: Any) -> dict[str, Any]:
    if hasattr(value, "model_dump"):
        return dict(value.model_dump())
    return value if isinstance(value, dict) else {}


def _unique(values: list[Any], *, limit: int | None = None) -> list[Any]:
    result: list[Any] = []
    seen: set[str] = set()
    for value in values:
        marker = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
        if marker in seen:
            continue
        seen.add(marker)
        result.append(value)
        if limit is not None and len(result) >= limit:
            break
    return result


def _truncate_text(value: Any, max_chars: int) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    if len(text) <= max_chars:
        return text
    candidate = text[:max_chars]
    boundaries = [candidate.rfind(mark) for mark in ("。", "；", "！", "？", ". ", "; ")]
    boundary = max(boundaries)
    if boundary >= max_chars // 2:
        candidate = candidate[: boundary + 1]
    return candidate.rstrip() + "…"


def _compact_value(value: Any, *, text_limit: int = 180, depth: int = 0) -> Any:
    """Bound arbitrary evidence values without changing scalar predictions."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return _truncate_text(value, text_limit)
    if depth >= 2:
        return _truncate_text(value, text_limit)
    if isinstance(value, dict):
        result: dict[str, Any] = {}
        for key, child in list(value.items())[:16]:
            result[str(key)] = _compact_value(child, text_limit=text_limit, depth=depth + 1)
        return result
    if isinstance(value, list):
        return [_compact_value(item, text_limit=text_limit, depth=depth + 1) for item in value[:12]]
    return _truncate_text(value, text_limit)


def _tool_prediction_view(tool_result: dict[str, Any]) -> dict[str, Any]:
    result = tool_result.get("result") or {}
    result = result if isinstance(result, dict) else {}
    output = result.get("output")
    if output is None:
        for key in ("prediction", "predicted_label", "predicted_labels"):
            if key in result:
                output = result[key]
                break
    return {
        key: value
        for key, value in {
            "task_id": result.get("task_id") or tool_result.get("task_name"),
            "task_name": result.get("task_name") or tool_result.get("task_name"),
            "result_id": result.get("result_id"),
            "status": result.get("status") or tool_result.get("status"),
            # Model task output is protected: retain values and shape verbatim.
            "prediction": output,
            "confidence": result.get("confidence"),
            "clinical_impact": result.get("clinical_impact"),
            "missing_fields": result.get("missing_fields") or tool_result.get("missing_information", []),
            "evidence_refs": result.get("evidence_refs") or tool_result.get("input_evidence_refs", []),
            "error": result.get("error") or tool_result.get("error"),
        }.items()
        if value not in (None, "", [])
    }


def department_view(value: Any, *, compression_level: int = 0) -> dict[str, Any]:
    """General coordinator projection used during review rounds."""
    data = as_dict(value)
    level = min(max(compression_level, 0), 3)
    summary_limit = (700, 500, 350, 240)[level]
    answer_limit = (500, 350, 240, 160)[level]
    note_limit = (240, 180, 140, 100)[level]
    opinion = data.get("opinion", {})
    omissions: dict = {}
    questions = data.get("clinical_questions", [])
    answers = []
    for index, answer in enumerate(opinion.get("answers", []), 1):
        answers.append(
            {
                "question_id": answer.get("question_id") or f"Q{index}",
                "answer": bounded_value(
                    answer.get("answer", ""), text_limit=answer_limit, path=f"answer.{index}", omissions=omissions
                ),
                "evidence_refs": answer.get("evidence_refs", []),
            }
        )
    from .prediction_tools import task_id

    tools = []
    for item in data.get("tool_results", []):
        view = _tool_prediction_view(item)
        result = item.get("result") or {}
        native = isinstance(result, dict) and result.get("service") == "8050_prediction"
        if not native and not task_id(item.get("task_name", "")):
            # Review schedules consultations; ordinary tool bodies are already
            # interpreted in the opinion and remain in the complete trace.
            view["tool_output_available"] = view.pop("prediction", None) is not None
        tools.append(view)
    requests: defaultdict[str, dict[str, list[Any]]] = defaultdict(
        lambda: {"request_ids": [], "suggested_tests": [], "evidence_refs": []}
    )
    for request in data.get("evidence_requests", []):
        key = request.get("requested_evidence_type", "general") + "|" + request.get("status", "pending")
        group = requests[key]
        group["request_ids"].append(request.get("request_id"))
        text = request.get("suggested_test") or request.get("reason")
        if text and text not in group["suggested_tests"]:
            group["suggested_tests"].append(text)
        group["evidence_refs"] = list(dict.fromkeys(group["evidence_refs"] + request.get("evidence_refs", [])))
    return {
        "agent_id": data["agent_id"],
        "department_name": data.get("department_name"),
        "questions": {f"Q{i + 1}": question for i, question in enumerate(questions)},
        "opinion": {
            "risk_level": opinion.get("risk_level"),
            "confidence": opinion.get("confidence"),
            "generation_status": opinion.get("generation_status"),
            "summary": bounded_value(
                opinion.get("summary"), text_limit=summary_limit, path="summary", omissions=omissions
            ),
            "answers": answers,
            "recommendations": [
                bounded_value(x, text_limit=note_limit, path=f"recommendation.{i}", omissions=omissions)
                for i, x in enumerate(opinion.get("recommendations", []))
            ],
            "limitations": [
                bounded_value(x, text_limit=note_limit, path=f"limitation.{i}", omissions=omissions)
                for i, x in enumerate(opinion.get("limitations", []))
            ],
            "quality_issue_count": len(opinion.get("quality_issues", [])),
        },
        "tool_statuses": tools,
        "consult_requests": data.get("consult_requests", []),
        "evidence_requests_by_type": dict(requests),
        "coverage": {"complete": not bool(omissions), "omissions": omissions, "full_department_trace_available": True},
    }


def finalize_department_view(value: Any, *, level: int = 0) -> dict[str, Any]:
    """Smaller final-answer view; prediction outputs remain unchanged."""
    data = as_dict(value)
    opinion = data.get("opinion") or {}
    summary_limits = (700, 500, 350, 240)
    answer_limits = (500, 350, 240, 160)
    item_limits = (10, 8, 6, 4)
    level = min(max(level, 0), len(summary_limits) - 1)
    answers = []
    for index, answer in enumerate(opinion.get("answers", [])[: item_limits[level]], 1):
        answers.append(
            {
                "question_id": answer.get("question_id") or f"Q{index}",
                "answer": _truncate_text(answer.get("answer"), answer_limits[level]),
                "evidence_refs": _unique(answer.get("evidence_refs", []), limit=8),
            }
        )
    tool_predictions = [_tool_prediction_view(item) for item in data.get("tool_results", [])]
    tool_predictions = [item for item in tool_predictions if item]
    return {
        "agent_id": data.get("agent_id"),
        "department_name": data.get("department_name"),
        "opinion": {
            "risk_level": opinion.get("risk_level"),
            "confidence": opinion.get("confidence"),
            "generation_status": opinion.get("generation_status"),
            "summary": _truncate_text(opinion.get("summary"), summary_limits[level]),
            "answers": answers,
            "recommendations": [
                _truncate_text(item, 260)
                for item in _unique(opinion.get("recommendations", []), limit=item_limits[level])
            ],
            "limitations": [
                _truncate_text(item, 220) for item in _unique(opinion.get("limitations", []), limit=item_limits[level])
            ],
        },
        "task_predictions": tool_predictions,
        "consult_requests": [
            {
                "to_agent": item.get("to_agent"),
                "priority": item.get("priority"),
                "reason": _truncate_text(item.get("reason"), 220),
                "evidence_refs": _unique(item.get("evidence_refs", []), limit=8),
            }
            for item in data.get("consult_requests", [])[: item_limits[level]]
        ],
    }


def agent_capabilities(agents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {key: agent[key] for key in ["agent_id", "department_name", "responsibility"] if key in agent}
        for agent in agents
    ]


def evidence_ledger(departments: list[Any]) -> list[dict[str, Any]]:
    """Complete evidence projection used by legacy callers."""
    ledger: dict[str, dict[str, Any]] = {}
    for department in departments:
        for evidence in as_dict(department).get("evidence_items", []):
            if evidence["evidence_type"] == "rag_kg" or str(evidence.get("source_path", "")).startswith(
                "prediction_inputs."
            ):
                continue
            ledger.setdefault(
                evidence["evidence_id"],
                {
                    key: evidence[key]
                    for key in ["evidence_id", "evidence_type", "summary", "content"]
                    if key in evidence
                },
            )

    def priority(item: dict[str, Any]) -> int:
        content = item.get("content")
        if isinstance(content, dict) and content.get("measurement") == "体温":
            return 3
        if item["evidence_type"] == "delivery":
            return 2
        if isinstance(content, dict) and content.get("abnormal_flag"):
            return 1
        return 0

    return sorted(ledger.values(), key=priority, reverse=True)


def finalize_evidence_ledger(departments: list[Any], *, level: int = 0) -> list[dict[str, Any]]:
    """Evidence index for final synthesis without full source documents."""
    limits = (40, 28, 20, 14)
    text_limits = (260, 220, 180, 140)
    level = min(max(level, 0), len(limits) - 1)
    ledger: dict[str, dict[str, Any]] = {}
    referenced: set[str] = set()
    for department in departments:
        data = as_dict(department)
        opinion = data.get("opinion") or {}
        for answer in opinion.get("answers", []):
            referenced.update(answer.get("evidence_refs", []))
        for tool in data.get("tool_results", []):
            referenced.update(tool.get("input_evidence_refs", []))
            result = tool.get("result") or {}
            if isinstance(result, dict):
                referenced.update(result.get("evidence_refs", []))
        for evidence in data.get("evidence_items", []):
            if evidence.get("evidence_type") == "rag_kg":
                continue
            evidence_id = evidence.get("evidence_id")
            if not evidence_id:
                continue
            content = evidence.get("content")
            abnormal = bool(isinstance(content, dict) and content.get("abnormal_flag"))
            ledger.setdefault(
                evidence_id,
                {
                    "evidence_id": evidence_id,
                    "evidence_type": evidence.get("evidence_type"),
                    "summary": _truncate_text(evidence.get("summary"), text_limits[level]),
                    "key_values": _compact_value(content, text_limit=120 if level < 2 else 80),
                    "abnormal_flag": abnormal,
                    "referenced": evidence_id in referenced,
                },
            )
    ordered = sorted(
        ledger.values(),
        key=lambda item: (item["referenced"], item["abnormal_flag"]),
        reverse=True,
    )
    return ordered[: limits[level]]


def conflict_view(value: Any) -> dict[str, Any]:
    value = value or {}
    if isinstance(value, list):
        conflicts = value
        answer_implications = []
    else:
        conflicts = value.get("structured_resolved_conflicts") or value.get("resolved_conflicts") or []
        answer_implications = value.get("answer_implications", [])
    keys = [
        "conflict_id",
        "conflict_type",
        "status",
        "title",
        "agents_involved",
        "arbiter_decision",
        "resolution_strategy",
        "decision_confidence",
        "requires_human_review",
        "evidence_refs",
        "rag_refs",
    ]
    decisions = [{key: conflict[key] for key in keys if key in conflict} for conflict in conflicts]
    return {
        "decisions": [item for item in decisions if item.get("conflict_type") != "evidence_insufficiency"],
        "evidence_gaps": [item for item in decisions if item.get("conflict_type") == "evidence_insufficiency"],
        "answer_implications": list(dict.fromkeys(answer_implications)),
    }


def finalize_conflict_view(value: Any, *, level: int = 0) -> dict[str, Any]:
    source = conflict_view(value)
    text_limits = (500, 380, 280, 200)
    ref_limits = (12, 10, 8, 6)
    level = min(max(level, 0), len(text_limits) - 1)
    decisions = []
    for item in source["decisions"]:
        decisions.append(
            {
                key: result
                for key, result in {
                    "conflict_id": item.get("conflict_id"),
                    "conflict_type": item.get("conflict_type"),
                    "status": item.get("status"),
                    "title": _truncate_text(item.get("title"), 180),
                    "agents_involved": _unique(item.get("agents_involved", []), limit=6),
                    "arbiter_decision": _truncate_text(item.get("arbiter_decision"), text_limits[level]),
                    "resolution_strategy": item.get("resolution_strategy"),
                    "decision_confidence": item.get("decision_confidence"),
                    "requires_human_review": item.get("requires_human_review"),
                    "evidence_refs": _unique(item.get("evidence_refs", []), limit=ref_limits[level]),
                    "rag_refs": _unique(item.get("rag_refs", []), limit=ref_limits[level]),
                }.items()
                if result not in (None, "", [])
            }
        )
    # Identical rule decisions need only one full explanation; retain all IDs and topics.
    grouped: dict[str, dict[str, Any]] = {}
    for item in decisions:
        marker = json.dumps(
            {
                key: item.get(key)
                for key in (
                    "conflict_type",
                    "status",
                    "arbiter_decision",
                    "resolution_strategy",
                    "requires_human_review",
                )
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        if marker not in grouped:
            grouped[marker] = dict(item, conflict_ids=[item.get("conflict_id")], titles=[item.get("title")])
            grouped[marker].pop("conflict_id", None)
            grouped[marker].pop("title", None)
            continue
        group = grouped[marker]
        group["conflict_ids"] = _unique(group["conflict_ids"] + [item.get("conflict_id")])
        group["titles"] = _unique(group["titles"] + [item.get("title")])
        group["agents_involved"] = _unique(group.get("agents_involved", []) + item.get("agents_involved", []), limit=8)
        group["evidence_refs"] = _unique(
            group.get("evidence_refs", []) + item.get("evidence_refs", []), limit=ref_limits[level]
        )
        group["rag_refs"] = _unique(group.get("rag_refs", []) + item.get("rag_refs", []), limit=ref_limits[level])
    return {
        "decisions": list(grouped.values()),
        "conflict_count": len(source["decisions"]),
        "evidence_gap_count": len(source["evidence_gaps"]),
        "evidence_gaps": [
            {
                "title": _truncate_text(item.get("title"), 180),
                "agents_involved": item.get("agents_involved", []),
                "arbiter_decision": _truncate_text(item.get("arbiter_decision"), text_limits[level]),
            }
            for item in source["evidence_gaps"][: 10 if level < 2 else 6]
        ],
        "answer_implications": [
            _truncate_text(item, text_limits[level])
            for item in _unique(source["answer_implications"], limit=10 if level < 2 else 6)
        ],
    }


def _planner_view(value: Any) -> dict[str, Any]:
    data = as_dict(value)
    return {
        key: result
        for key, result in {
            "case_phase": data.get("case_phase"),
            "selected_agents": [
                {
                    "agent_id": item.get("agent_id"),
                    "priority": item.get("priority"),
                    "reason": _truncate_text(item.get("reason"), 240),
                    "evidence_refs": _unique(item.get("evidence_refs", []), limit=8),
                }
                for item in data.get("selected_agents", [])
            ],
            "reasoning_summary": _truncate_text(data.get("reasoning_summary"), 300),
        }.items()
        if result not in (None, "", [])
    }


def _case_view(value: Any) -> dict[str, Any]:
    data = as_dict(value)
    return {
        key: result
        for key, result in {
            "case_id": data.get("case_id"),
            "patient_profile": _compact_value(data.get("patient_profile", {}), text_limit=220),
            "user_request": data.get("user_request"),
            "chief_concern": _truncate_text(data.get("chief_concern"), 500),
            "case_phase": data.get("case_phase"),
            "detected_phases": data.get("detected_phases", []),
            "phase_triggers": _unique(data.get("phase_triggers", []), limit=12),
            "phase_evidence_refs": _unique(data.get("phase_evidence_refs", []), limit=16),
            "key_signals": [_truncate_text(item, 180) for item in _unique(data.get("key_signals", []), limit=20)],
            "available_evidence_types": _unique(data.get("available_evidence_types", [])),
            "available_prediction_tasks": _unique(data.get("available_prediction_tasks", [])),
            "key_findings": data.get("key_findings", []),
            "current_treatments": data.get("current_treatments", []),
            "missing_information": data.get("missing_information", []),
            "decision_time": data.get("decision_time", ""),
            "preprocessing_metadata": data.get("preprocessing_metadata", {}),
        }.items()
        if result not in (None, "", [])
    }


def _rag_key(item: dict[str, Any]) -> str:
    for key in ("evidence_id", "document_id", "source_id", "doc_id"):
        if item.get(key):
            return str(item[key])
    text = f"{item.get('title', '')}|{item.get('summary', '')}|{item.get('doc', '')}"
    return hashlib.sha256(re.sub(r"\s+", "", text).encode("utf-8")).hexdigest()


def _rag_guidance(*groups: list[Any], level: int = 0) -> tuple[list[dict[str, Any]], int]:
    limits = (8, 6, 4, 3)
    text_limits = (600, 420, 300, 200)
    level = min(max(level, 0), len(limits) - 1)
    merged: dict[str, dict[str, Any]] = {}
    total = 0
    for group in groups:
        for raw in group or []:
            total += 1
            item = as_dict(raw)
            key = _rag_key(item)
            content = item.get("summary") or item.get("doc") or item.get("content") or ""
            if isinstance(content, dict):
                content = content.get("excerpt") or content.get("doc") or content.get("text") or ""
            view = {
                "evidence_id": item.get("evidence_id") or key,
                "title": _truncate_text(item.get("title") or item.get("source") or "", 160),
                "relevant_excerpt": _truncate_text(content, text_limits[level]),
            }
            if key not in merged or len(view["relevant_excerpt"]) > len(merged[key]["relevant_excerpt"]):
                merged[key] = view
    return list(merged.values())[: limits[level]], total


def _compact_matrix_items(items: list[dict[str, Any]], *, level: int, missing: bool = False) -> list[dict[str, Any]]:
    text_limits = (420, 320, 240, 170)
    ref_limits = (10, 8, 6, 4)
    level = min(max(level, 0), len(text_limits) - 1)
    if not missing:
        result = []
        item_limits = (30, 20, 12, 8)
        for item in items[: item_limits[level]]:
            result.append(
                {
                    key: value
                    for key, value in {
                        "kind": item.get("kind"),
                        "topic": item.get("topic"),
                        "status": item.get("status"),
                        "title": _truncate_text(item.get("title"), 180),
                        "description": _truncate_text(item.get("description"), text_limits[level]),
                        "recommendation": _truncate_text(item.get("recommendation"), text_limits[level]),
                        "agents_involved": item.get("agents_involved")
                        or ([item.get("agent_id")] if item.get("agent_id") else []),
                        "evidence_refs": _unique(item.get("evidence_refs", []), limit=ref_limits[level]),
                    }.items()
                    if value not in (None, "", [])
                }
            )
        return result

    groups: dict[tuple[str, str, str], dict[str, Any]] = {}
    for item in items:
        key = (
            str(item.get("kind", "insufficient_evidence")),
            str(item.get("topic", "general")),
            str(item.get("agent_id", "")),
        )
        group = groups.setdefault(
            key,
            {
                "kind": key[0],
                "topic": key[1],
                "agents": [key[2]] if key[2] else [],
                "descriptions": [],
                "evidence_refs": [],
                "occurrence_count": 0,
            },
        )
        description = _truncate_text(item.get("description") or item.get("recommendation"), text_limits[level])
        if description:
            group["descriptions"] = _unique(group["descriptions"] + [description], limit=5 if level < 2 else 3)
        group["evidence_refs"] = _unique(
            group["evidence_refs"] + item.get("evidence_refs", []), limit=ref_limits[level]
        )
        group["occurrence_count"] += 1
    group_limits = (30, 20, 12, 8)
    return list(groups.values())[: group_limits[level]]


def _consensus_matrix_view(value: Any, *, level: int = 0) -> tuple[dict[str, Any], dict[str, int]]:
    data = as_dict(value)
    if not data:
        return {}, {"missing_evidence_before": 0, "missing_evidence_after": 0}
    result: dict[str, Any] = {}
    scalar_keys = (
        "matrix_id",
        "status",
        "overall_consensus_level",
        "high_risk_conflict",
        "summary",
    )
    for key in scalar_keys:
        if key in data:
            result[key] = _truncate_text(data[key], 300) if key == "summary" else data[key]
    list_fields = (
        "consensus_items",
        "partial_conflict_items",
        "conflict_items",
        "insufficient_evidence_items",
        "system_error_items",
        "comparison_pending_items",
    )
    for key in list_fields:
        if key in data:
            result[key] = _compact_matrix_items(
                data.get(key) or [], level=level, missing=key == "insufficient_evidence_items"
            )
    for key in ("evidence_refs", "model_task_result_refs", "utility_result_refs"):
        if key in data:
            result[key] = _unique(data.get(key) or [], limit=12 if level < 2 else 8)
    before = len(data.get("insufficient_evidence_items") or [])
    after = len(result.get("insufficient_evidence_items") or [])
    return result, {"missing_evidence_before": before, "missing_evidence_after": after}


def _source_evidence_count(departments: list[Any]) -> int:
    evidence_ids = {
        evidence.get("evidence_id")
        for department in departments
        for evidence in as_dict(department).get("evidence_items", [])
        if evidence.get("evidence_id") and evidence.get("evidence_type") != "rag_kg"
    }
    return len(evidence_ids)


def build_finalize_context(
    *,
    case_brief: Any,
    planner_output: Any,
    department_outputs: list[Any],
    final_rag_evidence_items: list[Any] | None = None,
    resolved_conflicts: dict[str, Any] | None = None,
    final_answer_rag_evidence_items: list[Any] | None = None,
    consensus_matrix: Any = None,
    compression_level: int = 0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build a bounded semantic context for the final model call.

    Full source objects remain in MdtCaseState and traces. This projection protects
    tool predictions, conflict decisions, evidence identifiers, and structured
    scalar values while removing repeated prompts and long source documents.
    """
    departments = [finalize_department_view(item, level=compression_level) for item in department_outputs]
    rag, rag_before = _rag_guidance(
        final_rag_evidence_items or [],
        final_answer_rag_evidence_items or [],
        level=compression_level,
    )
    matrix, matrix_report = _consensus_matrix_view(consensus_matrix, level=compression_level)
    evidence = finalize_evidence_ledger(department_outputs, level=compression_level)
    conflicts = finalize_conflict_view(resolved_conflicts, level=compression_level)
    context = {
        "case_brief": _case_view(case_brief),
        "planner_output": _planner_view(planner_output),
        "department_outputs": departments,
        "rag_guidance": rag,
        "resolved_conflicts": conflicts,
        "consensus_matrix": matrix,
        "patient_evidence_index": evidence,
    }
    report = {
        "compression_level": compression_level,
        "rag_items_before": rag_before,
        "rag_items_after": len(rag),
        "department_count": len(departments),
        "task_prediction_count": sum(len(item.get("task_predictions", [])) for item in departments),
        "evidence_items_before": _source_evidence_count(department_outputs),
        "evidence_items_after": len(evidence),
        "conflict_decisions_before": len(conflict_view(resolved_conflicts).get("decisions", [])),
        "conflict_decisions_after": len(conflicts.get("decisions", [])),
        **matrix_report,
    }
    return context, report

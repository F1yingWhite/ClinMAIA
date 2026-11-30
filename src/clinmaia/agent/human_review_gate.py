from __future__ import annotations

from typing import Any, cast

from .state import HumanReviewResult, MdtCaseState


def evaluate_human_review_gate(state: MdtCaseState) -> HumanReviewResult:
    """Decide whether the MDT result needs human review."""

    reasons: list[str] = []
    trigger_types: list[str] = []
    evidence_refs: list[str] = []
    conflict_refs: list[str] = []
    department_refs: list[str] = [output.agent_id for output in state.department_outputs]

    risk_level = _overall_risk_level(state)
    if any(
        item.get("status") == "failed" or item.get("unresolved_conflict_ids") for item in state.department_reflections
    ):
        trigger_types.append("department_reflection")
        reasons.append("Department reflection failed or reported remaining disagreement.")
    if risk_level in {"high", "critical"} or state.complexity.level in {"high", "critical"}:
        trigger_types.append("high_risk")
        reasons.append(f"High-risk case signal detected: risk={risk_level}, complexity={state.complexity.level}.")

    for conflict in state.resolved_conflicts:
        if (
            conflict.requires_human_review
            or conflict.status in {"unresolved", "partially_resolved"}
            or conflict.severity == "high"
        ):
            trigger_types.append("conflict")
            conflict_refs.append(conflict.conflict_id)
            reasons.append(f"Conflict requires review: {conflict.conflict_type}/{conflict.status}/{conflict.severity}.")
            evidence_refs.extend(conflict.evidence_refs)
            evidence_refs.extend(conflict.rag_refs)

    if state.final_summary and state.final_summary.raw_summary.get("output_validation", {}).get("fallback_used"):
        trigger_types.append("output_schema")
        reasons.append("Final coordinator output failed validation or used a fallback.")
    if (
        state.final_summary
        and state.final_summary.raw_summary.get("consistency_validation", {}).get("status") == "requires_review"
    ):
        trigger_types.append("output_consistency")
        reasons.append("Model consensus differs from the authoritative consensus matrix.")
    for output in state.department_outputs:
        if output.opinion.generation_status in {"fallback", "partial_fallback"}:
            trigger_types.append("output_schema")
            reasons.append(f"{output.agent_id}: incomplete or invalid department output; inspect output_validation.")
    if state.consensus_matrix:
        if state.consensus_matrix.comparison_pending_items:
            trigger_types.append("unverified_comparison")
            reasons.append("Claim object or time context is insufficient for comparison.")
        if state.consensus_matrix.system_error_items:
            trigger_types.append("system_error")
            reasons.append(
                f"Consensus matrix records {len(state.consensus_matrix.system_error_items)} system error(s)."
            )
        if state.consensus_matrix.conflict_items:
            trigger_types.append("conflict")
            reasons.append(f"Consensus matrix contains {len(state.consensus_matrix.conflict_items)} conflict item(s).")
        if state.consensus_matrix.insufficient_evidence_items:
            trigger_types.append("insufficient_evidence")
            reasons.append(
                f"Consensus matrix contains {len(state.consensus_matrix.insufficient_evidence_items)} insufficient-evidence item(s)."
            )
            for item in state.consensus_matrix.insufficient_evidence_items:
                evidence_refs.extend(item.get("evidence_refs") or [])

    if state.evidence.pending_requests:
        trigger_types.append("insufficient_evidence")
        reasons.append(f"There are {len(state.evidence.pending_requests)} pending evidence request(s).")

    if state.rag_trace.unavailable or state.rag_trace.errors:
        trigger_types.append("system_error")
        reasons.append("RAG service is unavailable or returned errors; this is not missing patient evidence.")

    failures = [item.result_id for item in state.model_task_results if item.status in {"failed", "timeout"}]
    if (
        failures
        or any(item.status == "failed" for item in state.model_calls)
        or any(item.severity in {"error", "fatal"} for item in state.errors)
    ):
        trigger_types.append("system_error")
        reasons.append("Model invocation or pipeline execution failed; inspect the recorded system errors.")

    low_confidence_refs = _low_confidence_high_impact_results(state)
    if low_confidence_refs:
        trigger_types.append("low_confidence_high_impact")
        reasons.append(f"Low-confidence high-impact model task result(s): {', '.join(low_confidence_refs[:5])}.")

    trigger_types = _dedupe(trigger_types)
    requires_review = bool(trigger_types)
    review_level = _review_level(trigger_types, risk_level, state)
    return HumanReviewResult(
        requires_human_review=requires_review,
        review_level=cast(Any, review_level if requires_review else "none"),
        status="required" if requires_review else "not_required",
        review_reasons=_dedupe(reasons),
        trigger_types=trigger_types,
        risk_level=cast(Any, risk_level),
        evidence_refs=_dedupe(evidence_refs),
        model_task_result_refs=low_confidence_refs,
        conflict_refs=_dedupe(conflict_refs),
        department_output_refs=department_refs,
        recommended_reviewer_roles=_reviewer_roles(trigger_types, risk_level),
        review_summary=_summary(trigger_types, reasons),
    )


def _overall_risk_level(state: MdtCaseState) -> str:
    if state.final_summary and state.final_summary.overall_risk_level != "unknown":
        return state.final_summary.overall_risk_level
    levels = [
        output.opinion.risk_level for output in state.department_outputs if output.opinion.risk_level != "unknown"
    ]
    if "high" in levels:
        return "high"
    if "medium" in levels:
        return "medium"
    if "low" in levels:
        return "low"
    return {
        "critical": "high",
        "high": "high",
        "moderate": "medium",
        "low": "low",
    }.get(state.complexity.level, "unknown")


def _low_confidence_high_impact_results(state: MdtCaseState) -> list[str]:
    refs: list[str] = []
    for result in state.model_task_results:
        high_impact = result.clinical_impact in {"high", "critical"}
        low_confidence = result.confidence in {"low", "unknown"}
        concerning_status = result.status in {"failed", "timeout", "missing_input"}
        if high_impact and (low_confidence or concerning_status):
            refs.append(result.result_id)
    return _dedupe(refs)


def _review_level(trigger_types: list[str], risk_level: str, state: MdtCaseState) -> str:
    if risk_level == "critical" or state.complexity.level == "critical":
        return "urgent"
    if "conflict" in trigger_types and risk_level in {"high", "critical"}:
        return "urgent"
    if "low_confidence_high_impact" in trigger_types and risk_level in {"high", "critical"}:
        return "urgent"
    return "routine"


def _reviewer_roles(trigger_types: list[str], risk_level: str) -> list[str]:
    roles: list[str] = []
    if risk_level in {"high", "critical"}:
        roles.append("maternal_fetal_medicine_senior")
    if "conflict" in trigger_types:
        roles.append("mdt_chair")
    if "insufficient_evidence" in trigger_types:
        roles.append("responsible_department_attending")
    if "low_confidence_high_impact" in trigger_types:
        roles.append("model_safety_reviewer")
    if "system_error" in trigger_types:
        roles.append("system_operator")
    return _dedupe(roles) or ["mdt_chair"]


def _summary(trigger_types: list[str], reasons: list[str]) -> str:
    if not trigger_types:
        return "Human review is not required by the current gate rules."
    return f"Human review required; triggers={', '.join(trigger_types)}; reasons={len(reasons)}."


def _dedupe(values: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        if not value or value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result

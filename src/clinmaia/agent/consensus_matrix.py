from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, cast
from uuid import uuid4

from .schemas import DepartmentOutput
from .state import ConflictClaim, ConsensusMatrix, ResolvedConflict, utc_now_iso
from .system_issues import is_system_issue


def build_consensus_matrix(
    *,
    department_outputs: list[DepartmentOutput],
    claims: list[ConflictClaim] | None = None,
    resolved_conflicts: list[ResolvedConflict] | None = None,
    rag_trace: dict[str, Any] | None = None,
) -> ConsensusMatrix:
    """Build a deterministic MDT consensus matrix from department outputs."""

    matrix = ConsensusMatrix(
        matrix_id=f"consensus_{uuid4().hex[:8]}",
        status="skipped" if not department_outputs else "success",
        source_department_output_refs=[output.agent_id for output in department_outputs],
        created_at=utc_now_iso(),
    )
    matrix.system_error_items = _system_errors(department_outputs, rag_trace or {})
    if not department_outputs:
        if matrix.system_error_items:
            matrix.status = "partial"
        matrix.summary = "No department outputs were available for consensus generation."
        return matrix

    from .claim_extractor import extract_claims_from_department_outputs

    claims = list(claims) if claims is not None else extract_claims_from_department_outputs(department_outputs)
    resolved_conflicts = resolved_conflicts or []
    rag_trace = rag_trace or {}

    from itertools import combinations

    from .claim_alignment import claims_comparable, comparison_reason
    from .claim_extractor import extract_claims_from_department_outputs

    actual_claims = claims if claims is not None else extract_claims_from_department_outputs(department_outputs)
    for left, right in combinations(actual_claims, 2):
        reason = comparison_reason(left, right)
        if (
            reason in {"unknown_time", "unknown_subject", "unknown_target"}
            and left.claim_type == right.claim_type
            and left.target == right.target
            and left.claim_type in {"diagnosis", "management", "risk_level", "follow_up"}
        ):
            matrix.comparison_pending_items.append(
                {
                    "status": "not_comparable",
                    "reason": reason,
                    "claim_refs": [left.claim_id, right.claim_id],
                    "topic": left.target,
                    "agents_involved": [left.agent_id, right.agent_id],
                }
            )
        if (
            claims_comparable(left, right)
            and left.action == right.action
            and left.polarity == right.polarity
            and left.polarity != "uncertain"
            and (left.claim_type == right.claim_type == "risk_level" or left.claim == right.claim)
        ):
            # Text recommendations need exact agreement as well as matching context.
            matrix.consensus_items.append(
                {
                    "kind": "consensus",
                    "status": "consensus",
                    "topic": left.target,
                    "description": left.claim,
                    "supporting_agents": [left.agent_id, right.agent_id],
                    "claim_refs": [left.claim_id, right.claim_id],
                    "evidence_refs": _dedupe(left.evidence_refs + right.evidence_refs),
                }
            )
    matrix.insufficient_evidence_items.extend(_evidence_gaps(department_outputs, claims, rag_trace))

    for conflict in resolved_conflicts:
        item = _conflict_item(conflict)
        if conflict.conflict_type == "evidence_insufficiency":
            matrix.insufficient_evidence_items.append(item)
        elif conflict.status in {"unresolved", "partially_resolved"} or conflict.severity == "high":
            matrix.conflict_items.append(item)
        else:
            matrix.partial_conflict_items.append(item)

    matrix.evidence_refs = _dedupe(_collect_evidence_refs(department_outputs, claims, resolved_conflicts))
    matrix.high_risk_conflict = any(
        item.get("severity") == "high" or item.get("conflict_type") == "risk_level_conflict"
        for item in matrix.conflict_items
    )
    matrix.overall_consensus_level = cast(Any, _overall_level(matrix))
    matrix.status = cast(Any, _status(matrix))
    matrix.summary = _summary(matrix)
    return matrix


def _risk_level_consensus(outputs: list[DepartmentOutput]) -> dict[str, Any]:
    levels = [output.opinion.risk_level for output in outputs if output.opinion.risk_level != "unknown"]
    agents_by_level: dict[str, list[str]] = defaultdict(list)
    for output in outputs:
        if output.opinion.risk_level != "unknown":
            agents_by_level[output.opinion.risk_level].append(output.agent_id)

    if not levels:
        return {
            "kind": "partial_conflict",
            "topic": "overall_risk_level",
            "status": "insufficient_evidence",
            "description": "No department provided a determinate risk level.",
            "agents_involved": [output.agent_id for output in outputs],
        }

    counts = Counter(levels)
    most_common_level, most_common_count = counts.most_common(1)[0]
    item = {
        "topic": "overall_risk_level",
        "risk_level": most_common_level,
        "supporting_agents": agents_by_level.get(most_common_level, []),
        "distribution": dict(counts),
    }
    if len(counts) == 1:
        return {"kind": "consensus", "status": "consensus", **item}
    if most_common_count >= 2:
        return {
            "kind": "partial_conflict",
            "status": "partial_conflict",
            "conflicting_agents": {
                level: agents for level, agents in agents_by_level.items() if level != most_common_level
            },
            **item,
        }
    return {
        "kind": "conflict",
        "status": "conflict",
        "conflicting_agents": dict(agents_by_level),
        **item,
    }


def _shared_recommendations(outputs: list[DepartmentOutput]) -> list[dict[str, Any]]:
    buckets: dict[str, dict[str, Any]] = {}
    for output in outputs:
        for recommendation in output.opinion.recommendations:
            key = _normalize(recommendation)
            if not key:
                continue
            bucket = buckets.setdefault(
                key,
                {
                    "kind": "consensus",
                    "topic": "recommendation",
                    "status": "consensus",
                    "recommendation": recommendation,
                    "supporting_agents": [],
                    "evidence_refs": [],
                },
            )
            bucket["supporting_agents"].append(output.agent_id)
            bucket["evidence_refs"].extend(_department_evidence_refs(output))
    return [
        {
            **item,
            "supporting_agents": _dedupe(item["supporting_agents"]),
            "evidence_refs": _dedupe(item["evidence_refs"]),
        }
        for item in buckets.values()
        if len(set(item["supporting_agents"])) >= 2
    ]


def _evidence_gaps(
    outputs: list[DepartmentOutput],
    claims: list[ConflictClaim],
    rag_trace: dict[str, Any],
) -> list[dict[str, Any]]:
    gaps: list[dict[str, Any]] = []
    for output in outputs:
        for request in output.evidence_requests:
            if request.status == "pending":
                gaps.append(
                    {
                        "kind": "insufficient_evidence",
                        "topic": request.requested_evidence_type or "evidence_gap",
                        "agent_id": output.agent_id,
                        "description": request.reason or request.suggested_test or request.requested_evidence_type,
                        "evidence_refs": list(request.evidence_refs),
                    }
                )
        for limitation in output.opinion.limitations:
            if _looks_like_evidence_gap(limitation):
                gaps.append(
                    {
                        "kind": "insufficient_evidence",
                        "topic": "department_limitation",
                        "agent_id": output.agent_id,
                        "description": limitation,
                        "evidence_refs": _department_evidence_refs(output),
                    }
                )
    for claim in claims:
        if claim.claim_type == "evidence" and claim.action == "request_more_evidence":
            gaps.append(
                {
                    "kind": "insufficient_evidence",
                    "topic": claim.target or "evidence_gap",
                    "agent_id": claim.agent_id,
                    "description": claim.claim,
                    "evidence_refs": list(claim.evidence_refs),
                }
            )
    return _dedupe_items(gaps)


def _system_errors(outputs: list[DepartmentOutput], rag_trace: dict[str, Any]) -> list[dict[str, Any]]:
    errors: list[dict[str, Any]] = []
    for error in rag_trace.get("errors") or []:
        errors.append(
            {
                "kind": "system_error",
                "topic": "rag_unavailable",
                "agent_id": "rag",
                "description": str(error.get("error") or error),
                "evidence_refs": [],
            }
        )
    if rag_trace.get("unavailable") and not errors:
        errors.append(
            {
                "kind": "system_error",
                "topic": "rag_unavailable",
                "agent_id": "rag",
                "description": "RAG service unavailable",
                "evidence_refs": [],
            }
        )
    for output in outputs:
        for result in output.tool_results:
            if result.status == "failed":
                errors.append(
                    {
                        "kind": "system_error",
                        "topic": "tool_failure",
                        "agent_id": output.agent_id,
                        "task_name": result.task_name,
                        "description": result.error,
                        "evidence_refs": [],
                    }
                )
        for limitation in output.opinion.limitations:
            if is_system_issue(limitation):
                errors.append(
                    {
                        "kind": "system_error",
                        "topic": "department_failure",
                        "agent_id": output.agent_id,
                        "description": limitation,
                        "evidence_refs": [],
                    }
                )
    return _dedupe_items(errors)


def _conflict_item(conflict: ResolvedConflict) -> dict[str, Any]:
    return {
        "kind": "conflict",
        "conflict_id": conflict.conflict_id,
        "conflict_type": conflict.conflict_type,
        "status": conflict.status,
        "severity": conflict.severity,
        "title": conflict.title,
        "agents_involved": list(conflict.agents_involved),
        "decision_confidence": conflict.decision_confidence,
        "requires_human_review": conflict.requires_human_review,
        "evidence_refs": list(conflict.evidence_refs),
        "rag_refs": list(conflict.rag_refs),
    }


def _overall_level(matrix: ConsensusMatrix) -> str:
    if matrix.conflict_items:
        return "low"
    if matrix.partial_conflict_items or matrix.insufficient_evidence_items or matrix.comparison_pending_items:
        return "medium"
    if matrix.consensus_items:
        return "high"
    return "unknown"


def _status(matrix: ConsensusMatrix) -> str:
    if matrix.errors:
        return "failed"
    if (
        matrix.conflict_items
        or matrix.partial_conflict_items
        or matrix.insufficient_evidence_items
        or matrix.system_error_items
        or matrix.comparison_pending_items
    ):
        return "partial"
    return "success" if matrix.consensus_items else "skipped"


def _summary(matrix: ConsensusMatrix) -> str:
    return (
        f"consensus={len(matrix.consensus_items)}, "
        f"partial_conflict={len(matrix.partial_conflict_items)}, "
        f"conflict={len(matrix.conflict_items)}, "
        f"insufficient_evidence={len(matrix.insufficient_evidence_items)}, "
        f"system_errors={len(matrix.system_error_items)}"
    )


def _department_evidence_refs(output: DepartmentOutput) -> list[str]:
    refs: list[str] = []
    for item in output.evidence_items:
        refs.append(item.evidence_id)
    for answer in output.opinion.answers:
        refs.extend(answer.evidence_refs)
    for request in output.evidence_requests:
        refs.extend(request.evidence_refs)
    return _dedupe(refs)


def _collect_evidence_refs(
    outputs: list[DepartmentOutput],
    claims: list[ConflictClaim],
    conflicts: list[ResolvedConflict],
) -> list[str]:
    refs: list[str] = []
    for output in outputs:
        refs.extend(_department_evidence_refs(output))
    for claim in claims:
        refs.extend(claim.evidence_refs)
    for conflict in conflicts:
        refs.extend(conflict.evidence_refs)
        refs.extend(conflict.rag_refs)
    return refs


def _looks_like_evidence_gap(value: str) -> bool:
    return not is_system_issue(value) and any(
        term in str(value).lower()
        for term in ("缺少", "缺乏", "缺失", "不足", "需要补充", "待补充", "missing", "pending")
    )


def _normalize(value: str) -> str:
    return " ".join(str(value or "").lower().split())[:160]


def _dedupe(values: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        if not value or value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result


def _dedupe_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for item in items:
        key = (str(item.get("kind") or ""), str(item.get("topic") or ""), str(item.get("description") or ""))
        if key in seen:
            continue
        seen.add(key)
        result.append(item)
    return result

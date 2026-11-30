"""Build the public MDT decision as a deterministic projection of runtime state."""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any

from .prediction_tools import collect_task_predictions
from .schemas import CoordinatorOutput, MdtDecision
from .state import MdtCaseState


def build_mdt_decision(
    *,
    state: MdtCaseState,
    coordinator_outputs: Iterable[CoordinatorOutput] = (),
) -> MdtDecision:
    """Assemble a stable decision object without another model call.

    Existing runtime objects remain authoritative. This function only projects
    their structured contents into the public MdtDecision contract.
    """

    warnings: list[str] = []
    final_summary = state.final_summary
    matrix = state.consensus_matrix

    problem_list = _dedupe_strings(final_summary.key_findings if final_summary else [])
    if not final_summary:
        warnings.append("final_summary_unavailable")
    if problem_list:
        warnings.append("primary_problem_unavailable_from_structured_source")

    task_predictions = collect_task_predictions(state.department_outputs)
    failed_prediction_ids = [
        str(item.get("task_id") or item.get("tool_name") or "unknown")
        for item in task_predictions
        if item.get("status") != "success"
    ]
    if failed_prediction_ids:
        warnings.append("non_success_task_predictions:" + ",".join(_dedupe_strings(failed_prediction_ids)))

    consensus = list(matrix.consensus_items) if matrix else []
    if matrix is None:
        warnings.append("consensus_matrix_unavailable")

    unresolved_conflicts = [
        item.model_dump() for item in state.resolved_conflicts if item.status in {"unresolved", "partially_resolved"}
    ]

    missing_evidence: list[dict[str, Any]] = []
    if matrix:
        missing_evidence.extend(_copy_dicts(matrix.insufficient_evidence_items))
    for request in state.evidence.pending_requests:
        missing_evidence.append(
            {
                "kind": "pending_evidence_request",
                **request.model_dump(),
            }
        )
    missing_evidence = _dedupe_dicts(missing_evidence)

    additional_consults = _additional_consults(state, coordinator_outputs)
    pending_consults = [item for item in additional_consults if item.get("status") == "pending"]
    if pending_consults:
        warnings.append("pending_additional_consults")

    human_review_required = state.human_review.requires_human_review
    from typing import Literal

    decision: Literal["finalize", "request_additional_consult", "human_review"]
    if pending_consults:
        decision = "request_additional_consult"
    elif human_review_required:
        decision = "human_review"
    else:
        decision = "finalize"

    return MdtDecision(
        decision=decision,
        problem_list=problem_list,
        primary_problem=None,
        task_predictions=task_predictions,
        multidisciplinary_consensus=consensus,
        unresolved_conflicts=unresolved_conflicts,
        missing_evidence=missing_evidence,
        additional_consults=additional_consults,
        human_review_required=human_review_required,
        final_response=final_summary.answer_to_user_request if final_summary else "",
        construction_warnings=_dedupe_strings(warnings),
    )


def _additional_consults(
    state: MdtCaseState,
    coordinator_outputs: Iterable[CoordinatorOutput],
) -> list[dict[str, Any]]:
    completed_agents = {output.agent_id for output in state.department_outputs}
    result: list[dict[str, Any]] = []
    for output in coordinator_outputs:
        for action in output.next_actions:
            if action.type != "schedule_agent" or not action.agent_id:
                continue
            result.append(
                {
                    "agent_id": action.agent_id,
                    "reason": action.reason,
                    "clinical_questions": list(action.clinical_questions),
                    "evidence_refs": list(action.evidence_refs),
                    "status": "completed" if action.agent_id in completed_agents else "pending",
                }
            )
    return _dedupe_dicts(result)


def _copy_dicts(values: Iterable[Any]) -> list[dict[str, Any]]:
    return [dict(value) for value in values if isinstance(value, dict)]


def _dedupe_strings(values: Iterable[Any]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        result.append(text)
    return result


def _dedupe_dicts(values: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for value in values:
        key = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
        if key in seen:
            continue
        seen.add(key)
        result.append(value)
    return result


def mark_mdt_decision_for_review(response: dict[str, Any], reason: str) -> None:
    """Keep decision projections aligned with post-run quality gates."""
    for decision in (
        response.get("mdt_decision"),
        (response.get("state_snapshot") or {}).get("mdt_decision"),
    ):
        if not isinstance(decision, dict):
            continue
        decision["human_review_required"] = True
        if decision.get("decision") != "request_additional_consult":
            decision["decision"] = "human_review"
        warnings = decision.setdefault("construction_warnings", [])
        if reason not in warnings:
            warnings.append(reason)

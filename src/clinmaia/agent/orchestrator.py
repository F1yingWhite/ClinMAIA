from __future__ import annotations

import asyncio
import copy
import hashlib
import json
from typing import Any, Literal

from .agents import get_agent
from .claim_extractor import extract_claims_from_department_outputs
from .common.call_llm import llm_telemetry_recorder
from .complexity_classifier import classify_case_complexity
from .config import MAX_MDT_AGENTS, candidate_agents_for_phases, normalize_agent_id
from .conflict_resolver import resolve_conflicts
from .consensus_matrix import build_consensus_matrix
from .evidence_store import EvidenceProcessor, EvidenceStore
from .human_review_gate import evaluate_human_review_gate
from .mdt_coordinator_agent import MdtCoordinatorAgent
from .mdt_decision import build_mdt_decision
from .planner_agent import PlannerAgent
from .planner_guardrails import apply_planner_guardrails
from .rag_evidence import (
    build_final_conflict_rag_evidence,
    build_rag_evidence_for_plans,
)
from .schemas import (
    CoordinatorAction,
    DepartmentOutput,
    DepartmentPlan,
    EvidenceItem,
    EvidenceRequest,
    MdtRunResult,
)
from .state import (
    FinalSummary,
    MdtCaseState,
    ModelCallTrace,
    ModelTaskResult,
    RagTraceState,
    RawCaseDataRef,
    ResolvedConflict,
    create_initial_state,
)
from .trajectory_logger import finalize_trajectory, trace_stage


def _plan_from_action(action: CoordinatorAction) -> DepartmentPlan:
    return DepartmentPlan(
        agent_id=normalize_agent_id(action.agent_id),
        priority="medium",
        reason=action.reason,
        clinical_questions=action.clinical_questions,
        evidence_refs=action.evidence_refs,
    )


def _raw_case_data_ref(case_data: dict[str, Any]) -> RawCaseDataRef:
    try:
        raw = json.dumps(case_data, ensure_ascii=False, sort_keys=True, default=str)
    except Exception:
        raw = str(case_data)
    return RawCaseDataRef(
        ref_type="inline",
        case_data_hash=hashlib.sha256(raw.encode("utf-8", errors="replace")).hexdigest(),
        summary={
            "top_level_keys": sorted(str(key) for key in case_data)[:50],
            "size_chars": len(raw),
        },
        retained_inline=False,
    )


def _merge_rag_state(state_calls: list[dict[str, Any]], trace: dict[str, Any]) -> list[dict[str, Any]]:
    merged = list(state_calls)
    merged.extend(trace.get("calls", []) or [])
    return merged


def _merge_rag_trace(target: dict[str, Any], trace: dict[str, Any]) -> dict[str, Any]:
    target.setdefault("calls", []).extend(trace.get("calls", []) or [])
    target.setdefault("errors", []).extend(trace.get("errors", []) or [])
    if trace.get("error") and not target.get("error"):
        target["error"] = trace.get("error")
    return target


def _rag_error_items(*payloads: dict[str, Any]) -> list[dict[str, Any]]:
    errors: list[dict[str, Any]] = []
    for payload in payloads:
        for item in payload.get("errors", []) or []:
            if isinstance(item, dict):
                errors.append(item)
        if payload.get("error") and not payload.get("errors"):
            errors.append({"stage": payload.get("stage") or "rag", "error": payload.get("error")})
    return errors


def _dedupe_rag_errors(errors: list[dict[str, Any]]) -> list[dict[str, Any]]:
    deduped: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, str]] = set()
    for item in errors:
        key = (
            str(item.get("stage") or ""),
            str(item.get("agent_id") or ""),
            str(item.get("query") or ""),
            str(item.get("error") or ""),
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    return deduped


def _rag_trace_result_count(trace: dict[str, Any]) -> int:
    return sum(int(call.get("result_count") or 0) for call in trace.get("calls", []) or [])


def _collect_model_task_results(
    state: MdtCaseState,
    outputs: list[DepartmentOutput],
) -> None:
    known_ids = {item.result_id for item in state.model_task_results}
    for output in outputs:
        for tool_result in output.tool_results:
            payload = tool_result.result
            if not isinstance(payload, dict) or payload.get("service") not in {"8020", "8050_prediction"}:
                continue
            try:
                item = ModelTaskResult.model_validate(payload)
            except Exception:
                continue
            if item.result_id in known_ids:
                continue
            state.model_task_results.append(
                item.model_copy(
                    update={
                        "output": None,
                        "raw_response_ref": (
                            f"department_output:{output.agent_id}:tool_result:{tool_result.task_name}"
                        ),
                    }
                )
            )
            known_ids.add(item.result_id)


def _collect_rag_model_calls(
    state: MdtCaseState,
    trace: dict[str, Any],
) -> None:
    known_ids = {item.call_id for item in state.model_calls}
    for rag_call in trace.get("calls", []) or []:
        response = rag_call.get("response") or {}
        for payload in response.get("model_calls", []) or []:
            if not isinstance(payload, dict):
                continue
            try:
                item = ModelCallTrace.model_validate(payload)
            except Exception:
                continue
            if item.call_id in known_ids:
                continue
            state.model_calls.append(item)
            known_ids.add(item.call_id)


def _risk_level(value: Any) -> Literal["high", "medium", "low", "unknown"]:
    text = str(value or "unknown")
    if text == "high":
        return "high"
    if text == "medium":
        return "medium"
    if text == "low":
        return "low"
    return "unknown"


def _final_summary_state(value: dict[str, Any]) -> FinalSummary:
    return FinalSummary(
        answer_to_user_request=str(value.get("answer_to_user_request") or ""),
        overall_risk_level=_risk_level(value.get("overall_risk_level")),
        key_findings=list(value.get("key_findings") or []),
        cross_department_consensus=list(value.get("cross_department_consensus") or []),
        conflicts=list(value.get("conflicts") or []),
        recommendations=list(value.get("recommendations") or []),
        limitations=list(value.get("limitations") or []),
        requires_human_review=bool(value.get("requires_human_review", False)),
        raw_summary=value,
    )


async def run_mdt_case(
    case_data: dict[str, Any],
    user_request: str = "",
    *,
    case_id: str | None = None,
    evidence_store: EvidenceStore | None = None,
    planner: PlannerAgent | None = None,
    coordinator: MdtCoordinatorAgent | None = None,
    max_rounds: int = 2,
    max_selected_agents: int = MAX_MDT_AGENTS,
) -> MdtRunResult:
    state = create_initial_state(
        case_id=case_id,
        user_request=user_request,
        raw_case_data_ref=_raw_case_data_ref(case_data),
    )

    def record_model_call(payload: dict[str, Any]) -> None:
        state.model_calls.append(ModelCallTrace.model_validate(payload))

    with llm_telemetry_recorder(record_model_call):
        return await _run_mdt_case_impl(
            state=state,
            case_data=case_data,
            user_request=user_request,
            evidence_store=evidence_store,
            planner=planner,
            coordinator=coordinator,
            max_rounds=max_rounds,
            max_selected_agents=max_selected_agents,
        )


async def _run_mdt_case_impl(
    *,
    state: MdtCaseState,
    case_data: dict[str, Any],
    user_request: str,
    evidence_store: EvidenceStore | None,
    planner: PlannerAgent | None,
    coordinator: MdtCoordinatorAgent | None,
    max_rounds: int,
    max_selected_agents: int,
) -> MdtRunResult:
    with trace_stage(
        state,
        stage="orchestrator.init",
        input_summary={
            "case_id": state.case_meta.case_id,
            "max_rounds": max_rounds,
            "max_selected_agents": max_selected_agents,
        },
    ) as trace:
        trace.set_output(run_id=state.run_id)

    store = evidence_store or EvidenceProcessor()
    planner = planner or PlannerAgent(max_selected_agents=max_selected_agents)
    coordinator = coordinator or MdtCoordinatorAgent(max_rounds=max_rounds)

    normalized_case_data = _normalize_case_envelope(case_data)
    case_data = normalized_case_data

    with trace_stage(
        state,
        stage="evidence_processor.add_case",
        input_summary={"case_data_hash": state.raw_case_data_ref.case_data_hash},
    ) as trace:
        case_brief = store.add_case(
            case_data,
            case_id=state.case_meta.case_id or None,
            user_request=user_request,
        )
        filtered_case_data = store.get_filtered_case_data(case_brief.case_id) or normalized_case_data
        state.debug["cumulative_case_data"] = copy.deepcopy(filtered_case_data)
        case_data = filtered_case_data
        state.case_meta.case_id = case_brief.case_id
        state.case_brief = case_brief
        state.evidence.available_evidence_types = list(case_brief.available_evidence_types)
        state.evidence.evidence_index = list(case_brief.evidence_index)
        trace.set_output(
            case_id=case_brief.case_id,
            case_phase=case_brief.case_phase,
            detected_phases=case_brief.detected_phases,
            phase_triggers=case_brief.phase_triggers,
            phase_evidence_refs=case_brief.phase_evidence_refs,
            available_evidence_types=case_brief.available_evidence_types,
            evidence_count=len(case_brief.evidence_index),
        )

    with trace_stage(state, stage="complexity_classifier.classify") as trace:
        state.complexity = classify_case_complexity(
            case_brief=case_brief,
            case_data=case_data,
            user_request=user_request,
        )
        trace.set_output(level=state.complexity.level, triggers=state.complexity.triggers)

    with trace_stage(state, stage="planner.plan_with_guardrails") as trace:
        candidate_agent_ids = candidate_agents_for_phases(list(case_brief.detected_phases))
        from .prediction_tools import requested_prediction_plans

        candidate_agent_ids |= set(requested_prediction_plans(case_brief))
        state.planner.candidate_agent_ids = sorted(candidate_agent_ids)
        planner_output = await planner.plan(case_brief, user_request=user_request)
        state.planner.llm_output = planner_output
        guardrail_result = apply_planner_guardrails(
            case_brief=case_brief,
            case_data=case_data,
            user_request=user_request,
            selected_agents=list(planner_output.selected_agents),
            candidate_agent_ids=candidate_agent_ids,
            max_selected_agents=max_selected_agents,
        )
        planner_output = planner_output.model_copy(
            update={
                "case_phase": case_brief.case_phase,
                "selected_agents": guardrail_result.selected_agents,
            }
        )
        state.planner.final_output = planner_output
        state.planner.guardrail_additions = list(guardrail_result.additions)
        state.planner.selected_agent_ids = [item.agent_id for item in planner_output.selected_agents]
        state.planner.not_selected_agents = list(planner_output.not_selected_agents)
        state.selected_agents = list(planner_output.selected_agents)
        trace.set_output(
            candidate_agent_ids=state.planner.candidate_agent_ids,
            selected_agents=state.planner.selected_agent_ids,
            guardrail_additions=[item.model_dump() for item in guardrail_result.additions],
        )

    current_plan = list(planner_output.selected_agents)
    with trace_stage(
        state,
        stage="rag.department_evidence",
        input_summary={"agent_ids": [item.agent_id for item in current_plan]},
    ) as trace:
        rag_evidence_by_agent, rag_trace, summary_rag = await build_rag_evidence_for_plans(
            case_brief=case_brief,
            plans=current_plan,
        )
        _collect_rag_model_calls(state, rag_trace)
        trace.set_output(
            call_count=len(rag_trace.get("calls", [])),
            result_count=_rag_trace_result_count(rag_trace),
            error_count=len(rag_trace.get("errors", [])),
        )
    state.rag_trace = RagTraceState(
        calls=_merge_rag_state(state.rag_trace.calls, rag_trace),
        summary=dict(summary_rag),
        unavailable=bool(rag_trace.get("error") or summary_rag.get("error")),
        errors=_rag_error_items(rag_trace, summary_rag),
    )
    department_outputs: list[DepartmentOutput] = []
    coordinator_outputs = []
    completed_agents: set[str] = set()
    pending_evidence_requests: list[EvidenceRequest] = []

    for round_index in range(max_rounds + 1):
        pending = [plan for plan in current_plan if plan.agent_id not in completed_agents]
        if pending:
            for plan in pending:
                rag_evidence_by_agent.setdefault(plan.agent_id, [])
            with trace_stage(
                state,
                stage="department_round",
                input_summary={
                    "round_index": round_index,
                    "agent_ids": [item.agent_id for item in pending],
                },
            ) as trace:
                outputs = await _run_department_round(pending, case_brief, store, rag_evidence_by_agent)
                department_outputs.extend(outputs)
                state.department_outputs = list(department_outputs)
                _collect_model_task_results(state, outputs)
                completed_agents.update(output.agent_id for output in outputs)
                new_requests = [
                    request for output in outputs for request in output.evidence_requests if request.status == "pending"
                ]
                pending_evidence_requests.extend(store.add_evidence_requests(case_brief.case_id, new_requests))
                state.evidence.pending_requests = list(pending_evidence_requests)
                trace.set_output(
                    round_index=round_index,
                    completed_agents=[output.agent_id for output in outputs],
                    pending_evidence_requests=len(pending_evidence_requests),
                )

        with trace_stage(
            state,
            stage="coordinator.review_round",
            input_summary={"round_index": round_index, "department_output_count": len(department_outputs)},
        ) as trace:
            review = await coordinator.review_round(
                case_brief=case_brief,
                current_plan=current_plan,
                department_outputs=department_outputs,
                round_index=round_index,
            )
            coordinator_outputs.append(review)
            state.debug.setdefault("coordinator_outputs", []).append(review.model_dump())
            scheduled_agents: list[str] = []
            if not review.stop:
                for action in review.next_actions:
                    if action.type != "schedule_agent" or not action.agent_id:
                        continue
                    if action.agent_id in {plan.agent_id for plan in current_plan}:
                        continue
                    current_plan.append(_plan_from_action(action))
                    state.selected_agents = list(current_plan)
                    scheduled_agents.append(action.agent_id)
            trace.set_output(
                round_index=round_index,
                stop=review.stop,
                scheduled_agents=scheduled_agents,
            )
        if review.stop:
            break

    with trace_stage(state, stage="claim_extractor.extract") as trace:
        conflict_claims = extract_claims_from_department_outputs(department_outputs)
        state.conflicts = conflict_claims
        state.debug["conflict_claims"] = [claim.model_dump() for claim in conflict_claims]
        trace.set_output(
            claim_count=len(conflict_claims),
            claim_types=sorted({claim.claim_type for claim in conflict_claims}),
        )

    from .conflict_resolver import detect_conflicts, extract_department_signals
    from .prediction_tools import detect_prediction_conflicts

    detected_conflicts = detect_conflicts(extract_department_signals(department_outputs), conflict_claims)
    detected_conflicts.extend(detect_prediction_conflicts(department_outputs))
    has_substantive_conflict = any(
        conflict.get("conflict_type") != "evidence_insufficiency" for conflict in detected_conflicts
    )

    with trace_stage(state, stage="rag.final_conflict") as trace:
        if has_substantive_conflict:
            final_rag_evidence, final_rag_trace, final_summary_rag = await build_final_conflict_rag_evidence(
                case_brief=case_brief,
                department_outputs=department_outputs,
            )
        else:
            final_rag_evidence = []
            final_rag_trace = {
                "enabled": False,
                "stage": "final_conflict_rag",
                "calls": [],
                "errors": [],
                "error": "",
                "skip_reason": "no_substantive_conflict",
            }
            final_summary_rag = {
                "enabled": False,
                "queries": [],
                "context": "",
                "result_count": 0,
                "error": "",
                "skip_reason": "no_substantive_conflict",
            }
        _collect_rag_model_calls(state, final_rag_trace)
        final_calls = final_rag_trace.get("calls")
        final_errors = final_rag_trace.get("errors")
        trace.set_output(
            skipped=not has_substantive_conflict,
            call_count=len(final_calls) if isinstance(final_calls, list) else 0,
            result_count=_rag_trace_result_count(final_rag_trace),
            error_count=len(final_errors) if isinstance(final_errors, list) else 0,
        )
    _merge_rag_trace(rag_trace, final_rag_trace)
    state.rag_trace.calls = _merge_rag_state(state.rag_trace.calls, final_rag_trace)
    summary_rag.setdefault("queries", []).extend(final_summary_rag.get("queries", []))
    summary_rag["queries"] = list(dict.fromkeys(summary_rag.get("queries", [])))
    if final_summary_rag.get("context"):
        parts = [str(summary_rag.get("context") or ""), str(final_summary_rag.get("context") or "")]
        summary_rag["context"] = "\n".join(item for item in parts if item)[:8000]
    if final_summary_rag.get("error") and not summary_rag.get("error"):
        summary_rag["error"] = final_summary_rag.get("error")

    from .department_reflection import reflect_conflicting_departments

    if has_substantive_conflict:
        with trace_stage(state, stage="department.conflict_reflection") as trace:
            state.debug["conflicts_before_reflection"] = detected_conflicts
            department_outputs, state.department_reflections = await reflect_conflicting_departments(
                department_outputs=department_outputs,
                case_brief=case_brief,
                conflicts=detected_conflicts,
                rag_evidence=final_rag_evidence,
            )
            state.department_outputs = list(department_outputs)
            # Recompute downstream conflict/consensus state from revised answers.
            # There is no edge back to reflection, even when conflicts remain.
            conflict_claims = extract_claims_from_department_outputs(department_outputs)
            state.conflicts = conflict_claims
            state.debug["conflict_claims"] = [claim.model_dump() for claim in conflict_claims]
            trace.set_output(
                reflected_agents=[a["agent_id"] for a in state.department_reflections],
                failures=sum(a["status"] == "failed" for a in state.department_reflections),
            )

    with trace_stage(state, stage="conflict_resolver.resolve") as trace:
        resolved_conflicts = resolve_conflicts(
            department_outputs=department_outputs,
            conflict_rag_evidence_items=final_rag_evidence,
            claims=conflict_claims,
        )
        state.resolved_conflicts = [
            ResolvedConflict.model_validate(item)
            for item in resolved_conflicts.get("structured_resolved_conflicts", [])
        ]
        state.debug["resolved_conflicts_legacy"] = resolved_conflicts
        trace.set_output(resolved_conflict_count=len(state.resolved_conflicts))

    with trace_stage(state, stage="consensus_matrix.build") as trace:
        state.consensus_matrix = build_consensus_matrix(
            department_outputs=department_outputs,
            claims=conflict_claims,
            resolved_conflicts=state.resolved_conflicts,
            rag_trace=state.rag_trace.model_dump(),
        )
        trace.set_output(
            status=state.consensus_matrix.status,
            consensus_count=len(state.consensus_matrix.consensus_items),
            partial_conflict_count=len(state.consensus_matrix.partial_conflict_items),
            conflict_count=len(state.consensus_matrix.conflict_items),
            insufficient_evidence_count=len(state.consensus_matrix.insufficient_evidence_items),
        )

    final_answer_rag_evidence: list[EvidenceItem] = []
    with trace_stage(state, stage="rag.final_answer") as trace:
        trace.set_output(skipped=True, skip_reason="duplicate_final_rag_disabled")
    summary_rag["conflict_resolution_context"] = final_summary_rag.get("context", "")
    summary_rag["final_answer_context"] = ""
    summary_rag["result_count"] = _rag_trace_result_count(rag_trace)
    state.rag_trace.summary = dict(summary_rag)
    if rag_trace.get("error") or summary_rag.get("error"):
        state.rag_trace.unavailable = True
        state.rag_trace.errors = _dedupe_rag_errors(
            list(state.rag_trace.errors) + _rag_error_items(rag_trace, summary_rag)
        )

    with trace_stage(state, stage="coordinator.finalize") as trace:
        final = await coordinator.finalize(
            case_brief=case_brief,
            planner_output=planner_output,
            department_outputs=department_outputs,
            final_rag_evidence_items=final_rag_evidence,
            resolved_conflicts=resolved_conflicts,
            consensus_matrix=state.consensus_matrix,
            final_answer_rag_evidence_items=final_answer_rag_evidence,
        )
        from .prediction_tools import collect_task_predictions

        final.final_summary["task_predictions"] = collect_task_predictions(department_outputs)
        if state.department_reflections:
            final.final_summary["department_reflections"] = state.department_reflections
            final.final_summary["tool_task_predictions"] = collect_task_predictions(
                department_outputs, include_revisions=False
            )
        pending_evidence_requests = store.list_evidence_requests(case_brief.case_id, status="pending")
        state.evidence.pending_requests = list(pending_evidence_requests)
        final.final_summary["pending_evidence_requests"] = [
            request.model_dump() for request in pending_evidence_requests
        ]
        state.final_summary = _final_summary_state(final.final_summary)
        coordinator_outputs.append(final)
        state.debug.setdefault("coordinator_outputs", []).append(final.model_dump())
        trace.set_output(
            overall_risk_level=state.final_summary.overall_risk_level if state.final_summary else "unknown",
            recommendation_count=len(state.final_summary.recommendations) if state.final_summary else 0,
        )

    with trace_stage(state, stage="human_review_gate.evaluate") as trace:
        state.human_review = evaluate_human_review_gate(state)
        final.final_summary["requires_human_review"] = state.human_review.requires_human_review
        final.final_summary["human_review"] = state.human_review.model_dump()
        state.final_summary = _final_summary_state(final.final_summary)
        trace.set_output(
            requires_human_review=state.human_review.requires_human_review,
            review_level=state.human_review.review_level,
            trigger_types=state.human_review.trigger_types,
        )
    with trace_stage(state, stage="mdt_decision.build") as trace:
        state.mdt_decision = build_mdt_decision(
            state=state,
            coordinator_outputs=coordinator_outputs,
        )
        trace.set_output(
            decision=state.mdt_decision.decision,
            task_prediction_count=len(state.mdt_decision.task_predictions),
            unresolved_conflict_count=len(state.mdt_decision.unresolved_conflicts),
            missing_evidence_count=len(state.mdt_decision.missing_evidence),
            human_review_required=state.mdt_decision.human_review_required,
        )
    finalize_trajectory(state)

    return MdtRunResult(
        case_id=case_brief.case_id,
        case_brief=case_brief,
        planner_output=planner_output,
        department_outputs=department_outputs,
        coordinator_outputs=coordinator_outputs,
        final_summary=final.final_summary,
        mdt_decision=state.mdt_decision,
        pending_evidence_requests=pending_evidence_requests,
        rag_trace=rag_trace,
        summary_rag=summary_rag,
        state_snapshot=state.model_dump(),
    )


async def _run_department_round(
    plans: list[DepartmentPlan],
    case_brief: Any,
    evidence_loader: Any,
    rag_evidence_by_agent: dict[str, list[EvidenceItem]] | None = None,
) -> list[DepartmentOutput]:
    async def run_one(plan: DepartmentPlan) -> DepartmentOutput:
        agent = get_agent(plan.agent_id)
        return await agent.run(
            case_brief=case_brief,
            clinical_questions=plan.clinical_questions,
            evidence_loader=evidence_loader,
            evidence_refs=plan.evidence_refs,
            extra_evidence_items=(rag_evidence_by_agent or {}).get(plan.agent_id, []),
        )

    return await asyncio.gather(*(run_one(plan) for plan in plans))


def run_mdt_case_sync(
    case_data: dict[str, Any],
    user_request: str = "",
    **kwargs: Any,
) -> MdtRunResult:
    return asyncio.run(run_mdt_case(case_data, user_request, **kwargs))


def _normalize_case_envelope(case_data: dict[str, Any]) -> dict[str, Any]:
    """Normalize optional `userData` envelopes so top-level fields and `prediction_inputs` stay aligned."""
    if not isinstance(case_data, dict):
        raise TypeError("case_data must be a JSON object")
    copied: dict[str, Any] = json.loads(json.dumps(case_data, ensure_ascii=False, default=str))
    raw_user_data = copied.get("userData")
    if not isinstance(raw_user_data, dict):
        return copied
    outer_meta = {k: v for k, v in copied.items() if k != "userData"}
    inner = dict(raw_user_data)
    if isinstance(outer_meta.get("prediction_inputs"), dict) and isinstance(inner.get("prediction_inputs"), dict):
        inner["prediction_inputs"] = {**outer_meta["prediction_inputs"], **inner["prediction_inputs"]}
    return {**outer_meta, **inner}


def _merge_values_lossless(prior_value: dict[str, Any], delta_value: dict[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = json.loads(json.dumps(prior_value, ensure_ascii=False, default=str))
    for key, value in (delta_value or {}).items():
        existing = merged.get(key)
        if isinstance(existing, list) and isinstance(value, list):
            merged[key] = [*existing, *value]
        elif isinstance(existing, dict) and isinstance(value, dict):
            merged[key] = _merge_values_lossless(existing, value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _merge_longitudinal_case_data(
    prior_case_data: dict[str, Any],
    delta_evidence: dict[str, Any],
) -> dict[str, Any]:
    """Merge incremental longitudinal evidence (E_{k+1} = E_k U delta_E_{k+1}) without mutating prior records."""
    normalized_prior = _normalize_case_envelope(prior_case_data)
    normalized_delta = _normalize_case_envelope(delta_evidence or {})
    return _merge_values_lossless(normalized_prior, normalized_delta)


def _extract_prior_snapshot(
    prior_state: MdtCaseState | dict[str, Any],
    *,
    prior_case_data: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    raw: dict[str, Any] = prior_state.model_dump() if isinstance(prior_state, MdtCaseState) else dict(prior_state or {})
    if "state_snapshot" in raw and isinstance(raw["state_snapshot"], dict):
        raw = dict(raw["state_snapshot"])
    raw_debug = raw.get("debug")
    prior_debug: dict[str, Any] = raw_debug if isinstance(raw_debug, dict) else {}
    raw_cumulative = prior_debug.get("cumulative_case_data")
    resolved_prior: dict[str, Any]
    if isinstance(prior_case_data, dict) and prior_case_data:
        resolved_prior = _normalize_case_envelope(prior_case_data)
    elif isinstance(raw_cumulative, dict) and raw_cumulative and not raw_cumulative.get("redacted"):
        resolved_prior = _normalize_case_envelope(raw_cumulative)
    else:
        # Backward-compatible reconstruction for legacy snapshots that predate debug.cumulative_case_data.
        reconstructed: dict[str, Any] = {}
        raw_evidence = raw.get("evidence")
        if isinstance(raw_evidence, dict):
            items = [item for item in (raw_evidence.get("items") or []) if isinstance(item, dict)]
            if items:
                reconstructed["prior_evidence_items"] = [
                    {
                        "evidence_id": item.get("evidence_id"),
                        "evidence_type": item.get("evidence_type"),
                        "summary": item.get("summary"),
                        "content": item.get("content"),
                    }
                    for item in items
                ]
        raw_brief = raw.get("case_brief")
        if isinstance(raw_brief, dict):
            profile = raw_brief.get("patient_profile")
            if isinstance(profile, dict) and profile:
                reconstructed["patient"] = copy.deepcopy(profile)
            if not reconstructed.get("prior_evidence_items"):
                idx_items = [item for item in (raw_brief.get("evidence_index") or []) if isinstance(item, dict)]
                if idx_items:
                    reconstructed["prior_evidence_items"] = copy.deepcopy(idx_items)
        if not reconstructed:
            raise ValueError(
                "prior_state does not contain debug.cumulative_case_data or legacy evidence items; "
                "provide prior_case_data or a non-empty prior snapshot before running a longitudinal update."
            )
        resolved_prior = reconstructed
    prior_record = {
        "prior_run_id": raw.get("run_id"),
        "prior_case_id": (raw.get("case_meta") or {}).get("case_id")
        if isinstance(raw.get("case_meta"), dict)
        else None,
        "prior_case_phase": (raw.get("case_brief") or {}).get("case_phase")
        if isinstance(raw.get("case_brief"), dict)
        else None,
        "prior_mdt_decision": raw.get("mdt_decision"),
        "prior_final_summary": raw.get("final_summary"),
    }
    prior_history = list(prior_debug.get("longitudinal_history") or [])
    prior_history.append(prior_record)
    return resolved_prior, {
        "visit_index": len(prior_history) + 1,
        "prior_run_id": raw.get("run_id"),
        "longitudinal_history": prior_history,
    }


async def update_mdt_case(
    prior_state: MdtCaseState | dict[str, Any],
    delta_evidence: dict[str, Any],
    user_request: str = "",
    *,
    prior_case_data: dict[str, Any] | None = None,
    case_id: str | None = None,
    max_rounds: int = 2,
    max_selected_agents: int = MAX_MDT_AGENTS,
    evidence_store: EvidenceStore | None = None,
) -> MdtRunResult:
    """Compute longitudinal state transition S_{k+1} = Phi(S_k, delta_E_{k+1}, q_{k+1}, phi_{k+1})."""
    resolved_prior, lineage = _extract_prior_snapshot(prior_state, prior_case_data=prior_case_data)
    cumulative_case_data = _merge_longitudinal_case_data(resolved_prior, delta_evidence)
    resolved_case_id = case_id
    if not resolved_case_id:
        last_record = lineage["longitudinal_history"][-1] if lineage["longitudinal_history"] else {}
        resolved_case_id = last_record.get("prior_case_id")
    result = await run_mdt_case(
        cumulative_case_data,
        user_request=user_request,
        case_id=resolved_case_id,
        max_rounds=max_rounds,
        max_selected_agents=max_selected_agents,
        evidence_store=evidence_store,
    )
    debug_block = result.state_snapshot.setdefault("debug", {})
    debug_block["visit_index"] = lineage["visit_index"]
    debug_block["prior_run_id"] = lineage["prior_run_id"]
    debug_block["longitudinal_history"] = lineage["longitudinal_history"]
    return result


def update_mdt_case_sync(
    prior_state: MdtCaseState | dict[str, Any],
    delta_evidence: dict[str, Any],
    user_request: str = "",
    **kwargs: Any,
) -> MdtRunResult:
    return asyncio.run(update_mdt_case(prior_state, delta_evidence, user_request, **kwargs))

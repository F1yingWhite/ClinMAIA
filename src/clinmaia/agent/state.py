from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from .schemas import (
    CaseBrief,
    DepartmentOutput,
    DepartmentPlan,
    EvidenceItem,
    EvidenceRequest,
    MdtDecision,
    MdtRunResult,
    PlannerOutput,
)

SCHEMA_VERSION = "schema_v0.1"

ComplexityLevel = Literal["low", "moderate", "high", "critical", "unknown"]
RiskLevel = Literal["high", "medium", "low", "unknown"]
ResultStatus = Literal["success", "failed", "skipped", "missing_input", "timeout"]
ClinicalImpact = Literal["high", "medium", "low"]
Confidence = Literal["high", "medium", "low", "unknown"]


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def new_run_id() -> str:
    return f"mdt_run_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{uuid4().hex[:8]}"


class CaseMeta(BaseModel):
    case_id: str = ""
    medical_record_no: str = ""
    source_system: str = ""
    created_at: str = Field(default_factory=utc_now_iso)
    tags: list[str] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict)


class RawCaseDataRef(BaseModel):
    ref_type: Literal["inline", "file", "object_store", "redacted_summary"] = "inline"
    source_path: str = ""
    case_data_hash: str = ""
    summary: dict[str, Any] = Field(default_factory=dict)
    retained_inline: bool = False


class EvidenceState(BaseModel):
    items: list[EvidenceItem] = Field(default_factory=list)
    available_evidence_types: list[str] = Field(default_factory=list)
    evidence_index: list[dict[str, Any]] = Field(default_factory=list)
    pending_requests: list[EvidenceRequest] = Field(default_factory=list)


class ComplexityState(BaseModel):
    level: ComplexityLevel = "unknown"
    triggers: list[str] = Field(default_factory=list)
    rationale: str = ""
    evidence_refs: list[str] = Field(default_factory=list)
    classified_at: str = ""


class PlannerGuardrailAddition(BaseModel):
    agent_id: str
    source: Literal["phase_coverage", "risk_override", "consult_request", "other"] = "other"
    phase: str = ""
    reason: str = ""
    trigger: str = ""
    evidence_refs: list[str] = Field(default_factory=list)


class PlannerState(BaseModel):
    llm_output: PlannerOutput | None = None
    fallback_output: PlannerOutput | None = None
    final_output: PlannerOutput | None = None
    candidate_agent_ids: list[str] = Field(default_factory=list)
    guardrail_additions: list[PlannerGuardrailAddition] = Field(default_factory=list)
    selected_agent_ids: list[str] = Field(default_factory=list)
    not_selected_agents: list[dict[str, str]] = Field(default_factory=list)
    errors: list[dict[str, Any]] = Field(default_factory=list)


class ModelTaskResult(BaseModel):
    result_id: str
    task_id: str
    task_name: str = ""
    status: ResultStatus
    requested_by_agent: str = ""
    owner_agents: list[str] = Field(default_factory=list)
    service: str = "8020"
    endpoint: str = ""
    model_name: str = ""
    model_version: str = ""
    input_refs: list[str] = Field(default_factory=list)
    input_summary: dict[str, Any] = Field(default_factory=dict)
    missing_fields: list[str] = Field(default_factory=list)
    output: Any = None
    output_summary: str = ""
    confidence: Confidence = "unknown"
    clinical_impact: ClinicalImpact = "medium"
    evidence_refs: list[str] = Field(default_factory=list)
    error: str = ""
    latency_ms: int | None = None
    created_at: str = Field(default_factory=utc_now_iso)
    raw_response_ref: str = ""


class UtilityResult(BaseModel):
    result_id: str
    utility_id: str
    utility_name: str = ""
    status: ResultStatus
    requested_by_agent: str = ""
    service: Literal["8030", "local", "adapter"] = "local"
    endpoint: str = ""
    category: Literal[
        "calculation",
        "conversion",
        "redaction",
        "callback",
        "legacy_adapter",
        "validation",
        "other",
    ] = "other"
    input_refs: list[str] = Field(default_factory=list)
    input_summary: dict[str, Any] = Field(default_factory=dict)
    missing_fields: list[str] = Field(default_factory=list)
    output: Any = None
    output_summary: str = ""
    error: str = ""
    latency_ms: int | None = None
    created_at: str = Field(default_factory=utc_now_iso)
    raw_response_ref: str = ""


class RagTraceState(BaseModel):
    calls: list[dict[str, Any]] = Field(default_factory=list)
    summary: dict[str, Any] = Field(default_factory=dict)
    unavailable: bool = False
    errors: list[dict[str, Any]] = Field(default_factory=list)


class ConsensusMatrix(BaseModel):
    matrix_id: str = ""
    status: Literal["success", "partial", "failed", "skipped"] = "skipped"
    source_department_output_refs: list[str] = Field(default_factory=list)
    consensus_items: list[dict[str, Any]] = Field(default_factory=list)
    partial_conflict_items: list[dict[str, Any]] = Field(default_factory=list)
    conflict_items: list[dict[str, Any]] = Field(default_factory=list)
    insufficient_evidence_items: list[dict[str, Any]] = Field(default_factory=list)
    system_error_items: list[dict[str, Any]] = Field(default_factory=list)
    comparison_pending_items: list[dict[str, Any]] = Field(default_factory=list)
    overall_consensus_level: Literal["high", "medium", "low", "unknown"] = "unknown"
    high_risk_conflict: bool = False
    evidence_refs: list[str] = Field(default_factory=list)
    model_task_result_refs: list[str] = Field(default_factory=list)
    utility_result_refs: list[str] = Field(default_factory=list)
    summary: str = ""
    created_at: str = ""
    errors: list[dict[str, Any]] = Field(default_factory=list)


class ConflictClaim(BaseModel):
    claim_id: str
    agent_id: str = ""
    claim: str = ""
    claim_type: Literal["diagnosis", "risk_level", "management", "follow_up", "evidence", "other"] = "other"
    target: str = ""
    action: str = ""
    polarity: Literal["positive", "negative", "uncertain", "not_applicable"] = "uncertain"
    time_horizon: str = ""
    subject_id: str = ""
    condition: str = ""
    evidence_refs: list[str] = Field(default_factory=list)
    confidence: Confidence = "unknown"


class ResolvedConflict(BaseModel):
    conflict_id: str
    status: Literal["resolved", "partially_resolved", "unresolved", "waived"]
    conflict_type: Literal[
        "risk_level_conflict",
        "diagnosis_conflict",
        "management_conflict",
        "evidence_insufficiency",
        "maternal_fetal_tradeoff",
        "other",
    ] = "other"
    title: str = ""
    severity: Literal["high", "medium", "low", "unknown"] = "unknown"
    source_consensus_item_refs: list[str] = Field(default_factory=list)
    agents_involved: list[str] = Field(default_factory=list)
    conflicting_claims: list[dict[str, Any]] = Field(default_factory=list)
    evidence_refs: list[str] = Field(default_factory=list)
    model_task_result_refs: list[str] = Field(default_factory=list)
    utility_result_refs: list[str] = Field(default_factory=list)
    rag_refs: list[str] = Field(default_factory=list)
    resolution_strategy: Literal[
        "evidence_priority",
        "guideline_priority",
        "risk_priority",
        "defer_to_human",
        "request_more_evidence",
        "no_action",
    ] = "defer_to_human"
    arbiter_decision: str = ""
    decision_confidence: Confidence = "unknown"
    follow_up_actions: list[str] = Field(default_factory=list)
    requires_human_review: bool = False
    human_review_reason: str = ""
    created_at: str = Field(default_factory=utc_now_iso)
    errors: list[dict[str, Any]] = Field(default_factory=list)


class HumanReviewResult(BaseModel):
    requires_human_review: bool = False
    review_level: Literal["none", "routine", "urgent"] = "none"
    status: Literal["not_required", "required", "completed", "waived"] = "not_required"
    review_reasons: list[str] = Field(default_factory=list)
    trigger_types: list[str] = Field(default_factory=list)
    risk_level: RiskLevel = "unknown"
    evidence_refs: list[str] = Field(default_factory=list)
    model_task_result_refs: list[str] = Field(default_factory=list)
    utility_result_refs: list[str] = Field(default_factory=list)
    conflict_refs: list[str] = Field(default_factory=list)
    department_output_refs: list[str] = Field(default_factory=list)
    recommended_reviewer_roles: list[str] = Field(default_factory=list)
    review_summary: str = ""
    decision: Literal["pending", "approved", "rejected", "modified", "waived"] = "pending"
    reviewer_id: str = ""
    reviewed_at: str = ""
    reviewer_notes: str = ""


class FinalSummary(BaseModel):
    answer_to_user_request: str = ""
    overall_risk_level: RiskLevel = "unknown"
    key_findings: list[str] = Field(default_factory=list)
    cross_department_consensus: list[str] = Field(default_factory=list)
    conflicts: list[dict[str, Any]] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    requires_human_review: bool = False
    raw_summary: dict[str, Any] = Field(default_factory=dict)


class ModelCallTrace(BaseModel):
    call_id: str
    provider: str = "vllm_openai_compatible"
    model_name: str = ""
    endpoint: str = ""
    operation: str = ""
    llm_role: str = ""
    status: Literal["success", "failed"] = "success"
    requested_max_tokens: int | None = None
    temperature: float | None = None
    stream: bool = False
    message_count: int = 0
    input_chars: int = 0
    output_chars: int = 0
    tool_count: int = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    finish_reason: str = ""
    started_at: str = ""
    completed_at: str = ""
    latency_ms: int | None = None
    error_type: str = ""
    error: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class TrajectoryEvent(BaseModel):
    event_id: str = Field(default_factory=lambda: f"event_{uuid4().hex[:8]}")
    stage: str
    status: Literal["started", "success", "failed", "skipped"] = "success"
    input_summary: dict[str, Any] = Field(default_factory=dict)
    output_summary: dict[str, Any] = Field(default_factory=dict)
    latency_ms: int | None = None
    model_call_ids: list[str] = Field(default_factory=list)
    model_task_result_ids: list[str] = Field(default_factory=list)
    error: str = ""
    created_at: str = Field(default_factory=utc_now_iso)


class PipelineError(BaseModel):
    error_id: str = Field(default_factory=lambda: f"err_{uuid4().hex[:8]}")
    stage: str
    severity: Literal["fatal", "error", "warning", "info"] = "error"
    message: str
    exception_type: str = ""
    recoverable: bool = True
    details: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=utc_now_iso)


class MdtCaseState(BaseModel):
    schema_version: str = SCHEMA_VERSION
    run_id: str = Field(default_factory=new_run_id)
    case_meta: CaseMeta = Field(default_factory=CaseMeta)
    user_request: str = ""
    raw_case_data_ref: RawCaseDataRef = Field(default_factory=RawCaseDataRef)
    case_brief: CaseBrief | None = None
    evidence: EvidenceState = Field(default_factory=EvidenceState)
    complexity: ComplexityState = Field(default_factory=ComplexityState)
    planner: PlannerState = Field(default_factory=PlannerState)
    selected_agents: list[DepartmentPlan] = Field(default_factory=list)
    department_outputs: list[DepartmentOutput] = Field(default_factory=list)
    model_task_results: list[ModelTaskResult] = Field(default_factory=list)
    department_reflections: list[dict[str, Any]] = Field(default_factory=list)
    utility_results: list[UtilityResult] = Field(default_factory=list)
    rag_trace: RagTraceState = Field(default_factory=RagTraceState)
    consensus_matrix: ConsensusMatrix | None = None
    conflicts: list[ConflictClaim] = Field(default_factory=list)
    resolved_conflicts: list[ResolvedConflict] = Field(default_factory=list)
    human_review: HumanReviewResult = Field(default_factory=HumanReviewResult)
    final_summary: FinalSummary | None = None
    mdt_decision: MdtDecision | None = None
    model_calls: list[ModelCallTrace] = Field(default_factory=list)
    trajectory: list[TrajectoryEvent] = Field(default_factory=list)
    errors: list[PipelineError] = Field(default_factory=list)
    debug: dict[str, Any] = Field(default_factory=dict)

    def add_error(
        self,
        *,
        stage: str,
        message: str,
        severity: Literal["fatal", "error", "warning", "info"] = "error",
        exception_type: str = "",
        recoverable: bool = True,
        details: dict[str, Any] | None = None,
    ) -> PipelineError:
        error = PipelineError(
            stage=stage,
            message=message,
            severity=severity,
            exception_type=exception_type,
            recoverable=recoverable,
            details=details or {},
        )
        self.errors.append(error)
        return error

    def add_trajectory_event(
        self,
        *,
        stage: str,
        status: Literal["started", "success", "failed", "skipped"] = "success",
        input_summary: dict[str, Any] | None = None,
        output_summary: dict[str, Any] | None = None,
        latency_ms: int | None = None,
        model_call_ids: list[str] | None = None,
        model_task_result_ids: list[str] | None = None,
        error: str = "",
    ) -> TrajectoryEvent:
        event = TrajectoryEvent(
            stage=stage,
            status=status,
            input_summary=input_summary or {},
            output_summary=output_summary or {},
            latency_ms=latency_ms,
            model_call_ids=model_call_ids or [],
            model_task_result_ids=model_task_result_ids or [],
            error=error,
        )
        self.trajectory.append(event)
        return event


def create_initial_state(
    *,
    case_id: str | None = None,
    user_request: str = "",
    raw_case_data_ref: RawCaseDataRef | None = None,
) -> MdtCaseState:
    return MdtCaseState(
        case_meta=CaseMeta(case_id=case_id or ""),
        user_request=user_request,
        raw_case_data_ref=raw_case_data_ref or RawCaseDataRef(),
    )


def state_from_run_result(result: MdtRunResult, *, run_id: str | None = None) -> MdtCaseState:
    final_summary = FinalSummary(raw_summary=result.final_summary)
    if isinstance(result.final_summary, dict):
        final_summary.answer_to_user_request = str(result.final_summary.get("answer_to_user_request") or "")
        final_summary.overall_risk_level = result.final_summary.get("overall_risk_level") or "unknown"
        final_summary.key_findings = list(result.final_summary.get("key_findings") or [])
        final_summary.cross_department_consensus = list(result.final_summary.get("cross_department_consensus") or [])
        final_summary.conflicts = list(result.final_summary.get("conflicts") or [])
        final_summary.recommendations = list(result.final_summary.get("recommendations") or [])

    state = MdtCaseState(
        run_id=run_id or new_run_id(),
        case_meta=CaseMeta(case_id=result.case_id),
        user_request=result.case_brief.user_request,
        case_brief=result.case_brief,
        evidence=EvidenceState(
            available_evidence_types=list(result.case_brief.available_evidence_types),
            evidence_index=list(result.case_brief.evidence_index),
            pending_requests=list(result.pending_evidence_requests),
        ),
        planner=PlannerState(
            llm_output=result.planner_output,
            final_output=result.planner_output,
            selected_agent_ids=[item.agent_id for item in result.planner_output.selected_agents],
            not_selected_agents=list(result.planner_output.not_selected_agents),
        ),
        selected_agents=list(result.planner_output.selected_agents),
        department_outputs=list(result.department_outputs),
        rag_trace=RagTraceState(calls=list(result.rag_trace.get("calls", [])), summary=result.summary_rag),
        final_summary=final_summary,
    )
    if result.rag_trace.get("error"):
        state.rag_trace.errors.append({"stage": "rag", "error": result.rag_trace.get("error")})
    return state

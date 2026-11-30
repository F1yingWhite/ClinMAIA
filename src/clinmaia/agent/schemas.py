from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field

Priority = Literal["high", "medium", "low"]
AtomicCasePhase = Literal["pregnancy", "intrapartum", "postpartum", "neonatal"]
CasePhase = Literal["pregnancy", "intrapartum", "postpartum", "neonatal", "mixed", "unclear"]
RiskLevel = Literal["high", "medium", "low", "unknown"]
Confidence = Annotated[float, Field(ge=0, le=100, strict=True, allow_inf_nan=False)]
EvidenceRequestStatus = Literal["pending", "fulfilled", "waived", "unavailable"]
ConflictType = Literal[
    "risk_level_conflict",
    "diagnosis_conflict",
    "management_conflict",
    "evidence_insufficiency",
    "maternal_fetal_tradeoff",
    "other",
]


class CaseBrief(BaseModel):
    key_findings: list[dict[str, Any]] = Field(default_factory=list)
    current_treatments: list[dict[str, Any]] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    decision_time: str = ""
    preprocessing_metadata: dict[str, Any] = Field(default_factory=dict)
    available_prediction_tasks: list[str] = Field(default_factory=list)
    case_id: str
    patient_profile: dict[str, Any] = Field(default_factory=dict)
    user_request: str = ""
    chief_concern: str = ""
    case_phase: CasePhase = "unclear"
    detected_phases: list[AtomicCasePhase] = Field(default_factory=list)
    phase_triggers: list[str] = Field(default_factory=list)
    phase_evidence_refs: list[str] = Field(default_factory=list)
    key_signals: list[str] = Field(default_factory=list)
    available_evidence_types: list[str] = Field(default_factory=list)
    evidence_index: list[dict[str, Any]] = Field(default_factory=list)
    evidence_catalog: dict[str, Any] = Field(default_factory=dict)


class PhaseDetectionResult(BaseModel):
    case_phase: CasePhase = "unclear"
    detected_phases: list[AtomicCasePhase] = Field(default_factory=list)
    phase_triggers: list[str] = Field(default_factory=list)
    phase_evidence_refs: list[str] = Field(default_factory=list)


class EvidenceItem(BaseModel):
    evidence_id: str
    evidence_type: str
    summary: str
    content: Any = None
    source_path: str = ""
    keywords: list[str] = Field(default_factory=list)
    source_paths: list[str] = Field(default_factory=list)
    subject: str = "unknown"
    observed_at: str = ""
    unit: str = ""
    abnormal: bool = False


class EvidenceQuery(BaseModel):
    case_id: str
    evidence_types: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    refs: list[str] = Field(default_factory=list)
    max_items: int = Field(default=20, ge=1, le=100)
    reason: str = ""
    subject: str = ""
    start_time: str = ""
    end_time: str = ""
    include_related: bool = False
    subjects: list[str] = Field(default_factory=list)


class EvidenceRequest(BaseModel):
    request_id: str
    case_id: str = ""
    from_agent: str = ""
    requested_evidence_type: str = "general"
    suggested_test: str = ""
    reason: str = ""
    priority: Priority = "medium"
    status: EvidenceRequestStatus = "pending"
    related_question: str = ""
    related_tool: str = ""
    evidence_refs: list[str] = Field(default_factory=list)
    created_stage: str = ""


class DepartmentPlan(BaseModel):
    agent_id: str
    priority: Priority = "medium"
    reason: str = ""
    clinical_questions: list[str] = Field(default_factory=list)
    evidence_needs: list[str] = Field(default_factory=list)
    evidence_refs: list[str] = Field(default_factory=list)


class PlannerOutput(BaseModel):
    case_phase: CasePhase = "unclear"
    selected_agents: list[DepartmentPlan] = Field(default_factory=list)
    not_selected_agents: list[dict[str, str]] = Field(default_factory=list)
    reasoning_summary: str = ""


class ToolCallPlan(BaseModel):
    input_evidence_refs: list[str] = Field(default_factory=list)
    task_name: str
    reason: str = ""
    arguments: dict[str, Any] = Field(default_factory=dict)
    input_status: Literal["ready", "missing_input", "not_relevant"] = "ready"
    missing_information: list[str] = Field(default_factory=list)


class ToolCallResult(BaseModel):
    input_evidence_refs: list[str] = Field(default_factory=list)
    task_name: str
    status: Literal["success", "failed", "skipped"] = "skipped"
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: Any = None
    error: str = ""
    reason: str = ""
    missing_information: list[str] = Field(default_factory=list)


class ConsultRequest(BaseModel):
    from_agent: str
    to_agent: str
    priority: Priority = "medium"
    reason: str = ""
    clinical_questions: list[str] = Field(default_factory=list)
    evidence_refs: list[str] = Field(default_factory=list)


class QuestionAnswer(BaseModel):
    question_id: str = ""
    question: str = ""
    answer: str = ""
    evidence_refs: list[str] = Field(default_factory=list)


class DepartmentOpinion(BaseModel):
    output_validation: dict[str, Any] = Field(default_factory=dict)
    generation_status: str = "unverified"
    quality_issues: list[str] = Field(default_factory=list)
    risk_level: RiskLevel = "unknown"
    confidence: Confidence | None = None
    answers: list[QuestionAnswer] = Field(default_factory=list)
    summary: str = ""
    recommendations: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class DepartmentOutput(BaseModel):
    agent_id: str
    department_name: str
    clinical_questions: list[str] = Field(default_factory=list)
    evidence_items: list[EvidenceItem] = Field(default_factory=list)
    tool_plan: list[ToolCallPlan] = Field(default_factory=list)
    tool_results: list[ToolCallResult] = Field(default_factory=list)
    opinion: DepartmentOpinion = Field(default_factory=DepartmentOpinion)
    consult_requests: list[ConsultRequest] = Field(default_factory=list)
    evidence_requests: list[EvidenceRequest] = Field(default_factory=list)
    prediction_revisions: list[dict[str, Any]] = Field(default_factory=list)
    reflection: dict[str, Any] | None = None


class MdtConflict(BaseModel):
    conflict_type: ConflictType = "other"
    title: str = ""
    agents_involved: list[str] = Field(default_factory=list)
    description: str = ""
    evidence_refs: list[str] = Field(default_factory=list)
    resolution_strategy: str = ""
    arbiter_decision: str = ""
    follow_up_actions: list[str] = Field(default_factory=list)


class CoordinatorAction(BaseModel):
    type: Literal["schedule_agent", "merge_question", "reject_request", "finish"]
    agent_id: str = ""
    reason: str = ""
    clinical_questions: list[str] = Field(default_factory=list)
    evidence_refs: list[str] = Field(default_factory=list)


class CoordinatorOutput(BaseModel):
    output_validation: dict[str, Any] = Field(default_factory=dict)
    stop: bool = False
    next_actions: list[CoordinatorAction] = Field(default_factory=list)
    accepted_consults: list[ConsultRequest] = Field(default_factory=list)
    rejected_consults: list[dict[str, str]] = Field(default_factory=list)
    final_summary: dict[str, Any] = Field(default_factory=dict)


class MdtDecision(BaseModel):
    """Deterministic, task-agnostic projection of the completed MDT run."""

    decision: Literal["finalize", "request_additional_consult", "human_review"] = "finalize"
    problem_list: list[str] = Field(default_factory=list)
    primary_problem: str | None = None
    task_predictions: list[dict[str, Any]] = Field(default_factory=list)
    multidisciplinary_consensus: list[dict[str, Any]] = Field(default_factory=list)
    unresolved_conflicts: list[dict[str, Any]] = Field(default_factory=list)
    missing_evidence: list[dict[str, Any]] = Field(default_factory=list)
    additional_consults: list[dict[str, Any]] = Field(default_factory=list)
    human_review_required: bool = False
    final_response: str = ""
    construction_warnings: list[str] = Field(default_factory=list)


class MdtRunResult(BaseModel):
    case_id: str
    case_brief: CaseBrief
    planner_output: PlannerOutput
    department_outputs: list[DepartmentOutput] = Field(default_factory=list)
    coordinator_outputs: list[CoordinatorOutput] = Field(default_factory=list)
    final_summary: dict[str, Any] = Field(default_factory=dict)
    mdt_decision: MdtDecision | None = None
    pending_evidence_requests: list[EvidenceRequest] = Field(default_factory=list)
    rag_trace: dict[str, Any] = Field(default_factory=dict)
    summary_rag: dict[str, Any] = Field(default_factory=dict)
    state_snapshot: dict[str, Any] = Field(default_factory=dict)

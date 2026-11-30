from __future__ import annotations

import json
from typing import Any, Literal, cast

from pydantic import BaseModel, Field

from .config import (
    AGENT_CONFIGS,
    AGENT_PHASE_COVERAGE,
    DEFAULT_AGENT_BY_PHASE,
    MAX_MDT_AGENTS,
    candidate_agents_for_phases,
    normalize_agent_id,
)
from .schemas import CaseBrief, DepartmentPlan
from .state import PlannerGuardrailAddition

Priority = Literal["high", "medium", "low"]


class PlannerGuardrailResult(BaseModel):
    selected_agents: list[DepartmentPlan] = Field(default_factory=list)
    additions: list[PlannerGuardrailAddition] = Field(default_factory=list)


def _compact_text(*values: Any) -> str:
    parts: list[str] = []
    for value in values:
        if value is None:
            continue
        if isinstance(value, str):
            parts.append(value)
        else:
            try:
                parts.append(json.dumps(value, ensure_ascii=False, default=str))
            except Exception:
                parts.append(str(value))
    return "\n".join(parts).lower()


GUARDRAILS: tuple[dict[str, Any], ...] = (
    {
        "agent_id": "general_obstetrics",
        "priority": "high",
        "terms": (
            "ctg",
            "fhr",
            "toco",
            "late deceleration",
            "acidosis",
            "bleeding",
            "shock",
            "\u80ce\u76d1",
            "\u80ce\u5fc3",
            "\u5bab\u7f29",
            "\u5bab\u53e3",
            "\u4ea7\u7a0b",
            "\u51fa\u8840",
            "\u4f11\u514b",
            "\u9178\u4e2d\u6bd2",
            "\u665a\u671f\u51cf\u901f",
        ),
        "reason": "Intrapartum, CTG, delivery, or obstetric emergency signals require general obstetrics review.",
        "questions": ["Assess labor, CTG, fetal acidosis, delivery timing, and hemorrhage risk."],
        "needs": ["ctg", "delivery", "vitals", "labs"],
    },
    {
        "agent_id": "fetal_medicine",
        "priority": "high",
        "terms": (
            "nipt",
            "cma",
            "karyotype",
            "wes",
            "mri",
            "ultrasound",
            "placenta",
            "cervix",
            "\u8d85\u58f0",
            "\u6838\u78c1",
            "\u80ce\u76d8",
            "\u5bab\u9888",
            "\u67d3\u8272\u4f53",
            "\u9057\u4f20",
        ),
        "reason": "Fetal imaging, placenta, cervix, or genetics signals require fetal medicine review.",
        "questions": ["Assess fetal imaging, placenta/cervix findings, and genetics-related risk."],
        "needs": ["ultrasound", "mri", "genetics"],
    },
    {
        "agent_id": "neonatology",
        "priority": "high",
        "terms": (
            "neonate",
            "newborn",
            "apgar",
            "jaundice",
            "bilirubin",
            "feeding",
            "lactation",
            "\u65b0\u751f\u513f",
            "\u9ec4\u75b8",
            "\u80c6\u7ea2\u7d20",
            "\u5582\u517b",
            "\u54fa\u4e73",
            "\u7a92\u606f",
        ),
        "reason": "Neonatal, feeding, jaundice, or lactation signals require neonatology review.",
        "questions": ["Assess neonatal transition, feeding, jaundice/asphyxia risk, and postpartum dyad management."],
        "needs": ["neonate", "delivery", "medication", "labs"],
    },
    {
        "agent_id": "maternal_medicine",
        "priority": "high",
        "terms": (
            "thrombosis",
            "d-dimer",
            "infection",
            "autoimmune",
            "\u8840\u6813",
            "d-\u4e8c\u805a\u4f53",
            "\u611f\u67d3",
            "\u514d\u75ab",
        ),
        "reason": "Maternal infection, immunity, thrombosis, or critical-risk signals require maternal medicine review.",
        "questions": [
            "Assess maternal complications, infection/immunity, thrombosis, and high-risk maternal management."
        ],
        "needs": ["labs", "vitals", "general"],
    },
    {
        "agent_id": "maternal_medicine",
        "priority": "medium",
        "terms": (
            "gdm",
            "ogtt",
            "hba1c",
            "hypertension",
            "nutrition",
            "antenatal",
            "\u598a\u5a20\u671f\u7cd6\u5c3f\u75c5",
            "\u8840\u7cd6",
            "\u8840\u538b",
            "\u8425\u517b",
            "\u5b55\u671f",
        ),
        "reason": "Maternal metabolism, blood pressure, nutrition, or antenatal medical signals require maternal medicine review.",
        "questions": ["Assess antenatal glucose, blood pressure, nutrition, and maternal medical management."],
        "needs": ["labs", "vitals", "general"],
    },
)

CROSS_PHASE_RISK_TERMS: dict[str, tuple[str, ...]] = {
    "general_obstetrics": (
        "ctg",
        "fhr",
        "toco",
        "late deceleration",
        "acidosis",
        "bleeding",
        "shock",
        "胎监",
        "胎心",
        "宫缩",
        "宫口",
        "产程",
        "出血",
        "休克",
        "酸中毒",
        "晚期减速",
    ),
    "fetal_medicine": (
        "fgr",
        "umbilical artery",
        "placenta",
        "nipt",
        "cma",
        "karyotype",
        "wes",
        "胎儿生长受限",
        "脐动脉",
        "胎盘",
        "染色体",
        "遗传",
    ),
    "neonatology": (
        "neonate",
        "newborn",
        "apgar",
        "jaundice",
        "bilirubin",
        "asphyxia",
        "新生儿",
        "黄疸",
        "胆红素",
        "窒息",
    ),
    "maternal_medicine": (
        "thrombosis",
        "d-dimer",
        "infection",
        "autoimmune",
        "血栓",
        "d-二聚体",
        "感染",
        "免疫",
    ),
}


def _make_plan(rule: dict[str, Any]) -> DepartmentPlan:
    return DepartmentPlan(
        agent_id=rule["agent_id"],
        priority=rule.get("priority", "medium"),
        reason=rule.get("reason", "Added by planner guardrail."),
        clinical_questions=list(rule.get("questions") or []),
        evidence_needs=list(rule.get("needs") or []),
    )


def _is_empty(value: Any) -> bool:
    if value in (None, "", [], {}):
        return True
    if isinstance(value, dict):
        return all(_is_empty(item) for item in value.values())
    if isinstance(value, list):
        return all(_is_empty(item) for item in value)
    return False


def _without_empty_values(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            str(key): compacted
            for key, item in value.items()
            if not _is_empty(item)
            for compacted in [_without_empty_values(item)]
        }
    if isinstance(value, list):
        return [_without_empty_values(item) for item in value if not _is_empty(item)]
    return value


def _evidence_text(case_brief: CaseBrief, case_data: dict[str, Any] | None) -> str:
    return _compact_text(
        case_brief.patient_profile,
        case_brief.chief_concern,
        case_brief.key_signals,
        case_brief.evidence_index,
        _without_empty_values(case_data or {}),
    )


def _matching_evidence_refs(case_brief: CaseBrief, term: str) -> list[str]:
    refs: list[str] = []
    lowered_term = term.lower()
    for item in case_brief.evidence_index:
        if lowered_term not in _compact_text(item):
            continue
        evidence_id = str(item.get("evidence_id") or "")
        if evidence_id and evidence_id not in refs:
            refs.append(evidence_id)
    return refs


def _phase_default_plan(phase: str, agent_id: str) -> DepartmentPlan:
    return DepartmentPlan(
        agent_id=agent_id,
        priority="high",
        reason=f"No selected agent covered detected phase: {phase}.",
        clinical_questions=[f"Assess the evidence and risks for the detected {phase} phase."],
        evidence_needs=[phase],
    )


def _ordered_unique(*groups: list[str]) -> list[str]:
    ordered: list[str] = []
    for group in groups:
        for agent_id in group:
            if agent_id not in ordered:
                ordered.append(agent_id)
    return ordered


def apply_planner_guardrails(
    *,
    case_brief: CaseBrief,
    case_data: dict[str, Any] | None,
    user_request: str,
    selected_agents: list[DepartmentPlan],
    candidate_agent_ids: set[str] | None = None,
    max_selected_agents: int = MAX_MDT_AGENTS,
) -> PlannerGuardrailResult:
    configured_agent_ids = {config.agent_id for config in AGENT_CONFIGS}
    candidates = candidate_agent_ids or candidate_agents_for_phases(list(case_brief.detected_phases))
    candidates = {normalize_agent_id(agent_id) for agent_id in candidates} & configured_agent_ids

    plans_by_id: dict[str, DepartmentPlan] = {}
    planner_order: list[str] = []
    for plan in selected_agents:
        agent_id = normalize_agent_id(plan.agent_id)
        if agent_id not in candidates or agent_id in plans_by_id:
            continue
        plans_by_id[agent_id] = plan.model_copy(update={"agent_id": agent_id})
        planner_order.append(agent_id)

    evidence_text = _evidence_text(case_brief, case_data)
    risk_order: list[str] = []
    signal_order: list[str] = []
    additions: list[PlannerGuardrailAddition] = []

    for rule in GUARDRAILS:
        evidence_term = next(
            (term for term in rule["terms"] if term.lower() in evidence_text),
            "",
        )
        risk_term = next(
            (term for term in CROSS_PHASE_RISK_TERMS.get(rule["agent_id"], ()) if term.lower() in evidence_text),
            "",
        )
        if evidence_term and rule["agent_id"] in candidates:
            source = "other"
            trigger = evidence_term
            priority_order = signal_order
        elif risk_term:
            source = "risk_override"
            trigger = risk_term
            priority_order = risk_order
        else:
            continue
        plan = _make_plan(rule)
        priority_order.append(plan.agent_id)
        if plan.agent_id not in plans_by_id:
            plans_by_id[plan.agent_id] = plan
            additions.append(
                PlannerGuardrailAddition(
                    agent_id=plan.agent_id,
                    source=cast(Any, source),
                    reason=rule.get("reason", "Added by planner guardrail."),
                    trigger=trigger,
                    evidence_refs=_matching_evidence_refs(case_brief, trigger),
                )
            )

    coverage_order: list[str] = []
    detected_phases: list[str] = list(case_brief.detected_phases)
    if not detected_phases and case_brief.case_phase in DEFAULT_AGENT_BY_PHASE:
        detected_phases = [str(case_brief.case_phase)]
    for phase in detected_phases:
        if any(phase in AGENT_PHASE_COVERAGE.get(agent_id, set()) for agent_id in plans_by_id):
            continue
        default_agent_id = DEFAULT_AGENT_BY_PHASE.get(phase)
        if not default_agent_id:
            continue
        if default_agent_id not in plans_by_id:
            plans_by_id[default_agent_id] = _phase_default_plan(phase, default_agent_id)
            additions.append(
                PlannerGuardrailAddition(
                    agent_id=default_agent_id,
                    source="phase_coverage",
                    phase=phase,
                    reason=f"Added default agent to cover detected phase: {phase}.",
                    trigger=f"phase_coverage:{phase}",
                    evidence_refs=list(case_brief.phase_evidence_refs),
                )
            )
        coverage_order.append(default_agent_id)

    ordered_agent_ids = _ordered_unique(
        risk_order,
        coverage_order,
        signal_order,
        planner_order,
        list(plans_by_id),
    )
    from .prediction_tools import requested_prediction_plans

    required = requested_prediction_plans(case_brief)
    if len(required) > max_selected_agents:
        raise ValueError("max_selected_agents is smaller than the number of explicitly requested task owners")
    for agent_id, plan in required.items():
        existing = plans_by_id.get(agent_id)
        if existing:
            existing.clinical_questions = list(dict.fromkeys(existing.clinical_questions + plan.clinical_questions))
            existing.evidence_refs = list(dict.fromkeys(existing.evidence_refs + plan.evidence_refs))
        else:
            plans_by_id[agent_id] = plan
        additions.append(
            PlannerGuardrailAddition(
                agent_id=agent_id, source="other", trigger="explicit_prediction_task", reason=plan.reason
            )
        )
    ordered_agent_ids = list(required) + [agent for agent in ordered_agent_ids if agent not in required]
    retained_ids = ordered_agent_ids[:max_selected_agents]
    retained = set(retained_ids)
    return PlannerGuardrailResult(
        selected_agents=[plans_by_id[agent_id] for agent_id in retained_ids],
        additions=[item for item in additions if item.agent_id in retained],
    )

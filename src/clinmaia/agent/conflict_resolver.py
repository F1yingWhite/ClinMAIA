from __future__ import annotations

import re
from itertools import combinations
from typing import Any, cast
from uuid import uuid4

from .claim_alignment import claims_comparable
from .claim_extractor import extract_claims_from_department_outputs
from .mdt_coordinator_agent import CONFLICT_RESOLUTION_GUIDE
from .schemas import DepartmentOutput, EvidenceItem
from .state import ConflictClaim, ResolvedConflict
from .system_issues import is_system_issue

RISK_ORDER = {"unknown": 0, "low": 1, "medium": 2, "high": 3}
ESCALATION_DECISIONS = ("住院", "转诊", "急诊", "终止妊娠", "手术", "用药")


def _explicit_management_opposition(left: ConflictClaim, right: ConflictClaim) -> bool:
    """Require an explicit yes/no decision about the same intervention."""
    for accept, reject in ((left, right), (right, left)):
        accepted = accept.claim
        rejected = reject.claim
        for decision in ESCALATION_DECISIONS:
            refusal = rf"(?:不建议|无需|不需|暂不|不必|不应|不宜|避免|拒绝|不用)(?:立即|马上)?{re.escape(decision)}"
            if decision in accepted and not re.search(refusal, accepted) and re.search(refusal, rejected):
                return True
    return False


def _as_text(value: Any) -> str:
    if value in (None, "", [], {}):
        return ""
    if isinstance(value, list):
        return " ".join(_as_text(item) for item in value)
    if isinstance(value, dict):
        return " ".join(_as_text(item) for item in value.values())
    return str(value)


def _dedupe(values: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        result.append(text)
    return result


def _evidence_refs(output: DepartmentOutput) -> list[str]:
    refs: list[str] = []
    for answer in output.opinion.answers:
        refs.extend(answer.evidence_refs)
    for request in output.evidence_requests:
        refs.extend(request.evidence_refs)
    for item in output.evidence_items:
        refs.append(item.evidence_id)
    return _dedupe(refs)


def _rag_refs(items: list[EvidenceItem]) -> list[str]:
    return [item.evidence_id for item in items if str(item.evidence_id).startswith("rag_")]


def _claim_dict(claim: ConflictClaim) -> dict[str, Any]:
    return claim.model_dump()


def _claim_refs(claims: list[ConflictClaim]) -> list[str]:
    refs: list[str] = []
    for claim in claims:
        refs.extend(claim.evidence_refs)
    return _dedupe(refs)


def _agents_from_claims(claims: list[ConflictClaim]) -> list[str]:
    return _dedupe([claim.agent_id for claim in claims])


def _risk_from_claim(claim: ConflictClaim) -> str:
    action = str(claim.action or "")
    if action.startswith("classify:"):
        risk = action.split(":", 1)[1]
        return risk if risk in RISK_ORDER else "unknown"
    lowered = claim.claim.lower()
    for risk in ("high", "medium", "low"):
        if risk in lowered:
            return risk
    return "unknown"


def _contains_any(text: str, terms: tuple[str, ...]) -> bool:
    lowered = text.lower()
    return any(term.lower() in lowered for term in terms)


def extract_department_signals(department_outputs: list[DepartmentOutput]) -> list[dict[str, Any]]:
    signals: list[dict[str, Any]] = []
    for output in department_outputs:
        answers_text = " ".join(answer.answer for answer in output.opinion.answers if answer.answer)
        tool_missing = [item for result in output.tool_results for item in result.missing_information if item]
        signals.append(
            {
                "agent_id": output.agent_id,
                "department_name": output.department_name,
                "risk_level": output.opinion.risk_level,
                "summary": output.opinion.summary,
                "answers_text": answers_text,
                "recommendations": list(output.opinion.recommendations),
                "limitations": list(output.opinion.limitations),
                "evidence_requests": [item.model_dump() for item in output.evidence_requests],
                "tool_missing_information": tool_missing,
                "evidence_refs": _evidence_refs(output),
            }
        )
    return signals


def detect_conflicts(signals: list[dict[str, Any]], claims: list[ConflictClaim] | None = None) -> list[dict[str, Any]]:
    # An explicitly supplied claim set is authoritative, including an empty set.
    # Keyword fallback must not reintroduce pairs rejected by object/time checks.
    if claims is None:
        return _dedupe_conflicts(_detect_signal_conflicts(signals))
    conflicts = _detect_claim_conflicts(claims)
    conflicts.extend(
        item for item in _detect_signal_conflicts(signals) if item.get("conflict_type") == "evidence_insufficiency"
    )
    return _dedupe_conflicts(conflicts)


def _detect_claim_conflicts(claims: list[ConflictClaim]) -> list[dict[str, Any]]:
    conflicts: list[dict[str, Any]] = []
    for left, right in combinations(claims, 2):
        if not claims_comparable(left, right):
            continue
        kind = ""
        if left.claim_type == right.claim_type == "risk_level":
            levels = {_risk_from_claim(left), _risk_from_claim(right)}
            if "unknown" not in levels and len(levels) > 1:
                kind = "risk_level_conflict"
        elif {left.claim_type, right.claim_type} <= {"management", "follow_up"}:
            if _explicit_management_opposition(left, right):
                kind = "management_conflict"
        elif left.claim_type == right.claim_type == "diagnosis":
            polarities = {left.polarity, right.polarity}
            if polarities == {"positive", "negative"}:
                kind = "diagnosis_conflict"
            elif "uncertain" in polarities and polarities & {"positive", "negative"}:
                kind = "evidence_insufficiency"
        if kind:
            involved = [left, right]
            conflicts.append(
                {
                    "conflict_id": _conflict_id(kind),
                    "conflict_type": kind,
                    "title": f"{left.target} [{left.time_horizon}] {kind}: {left.claim_id}/{right.claim_id}",
                    "agents_involved": _agents_from_claims(involved),
                    "description": "同对象、可比较时间范围内的跨科室主张差异。",
                    "conflicting_claims": [_claim_dict(claim) for claim in involved],
                    "evidence_refs": _claim_refs(involved),
                }
            )

    evidence_claims = [
        claim for claim in claims if claim.claim_type == "evidence" and claim.action == "request_more_evidence"
    ]
    for claim in evidence_claims:
        conflicts.append(
            {
                "conflict_id": _conflict_id("evidence_insufficiency"),
                "conflict_type": "evidence_insufficiency",
                "title": f"{claim.agent_id} 证据不足：{claim.target or 'evidence'}",
                "agents_involved": [claim.agent_id],
                "description": claim.claim,
                "conflicting_claims": [_claim_dict(claim)],
                "evidence_refs": list(claim.evidence_refs),
            }
        )

    return conflicts


def _detect_signal_conflicts(signals: list[dict[str, Any]]) -> list[dict[str, Any]]:
    conflicts: list[dict[str, Any]] = []
    known_risks = {
        signal.get("risk_level")
        for signal in signals
        if signal.get("risk_level") and signal.get("risk_level") != "unknown"
    }
    if len(known_risks) > 1:
        conflicts.append(
            {
                "conflict_id": _conflict_id("risk_level_conflict"),
                "conflict_type": "risk_level_conflict",
                "title": "科室风险等级判断不一致",
                "agents_involved": [signal["agent_id"] for signal in signals],
                "description": "不同科室给出的 risk_level 不一致："
                + "；".join(f"{signal['agent_id']}={signal.get('risk_level')}" for signal in signals),
            }
        )

    for signal in signals:
        gaps = [
            item
            for item in (
                list(signal.get("limitations") or [])
                + list(signal.get("tool_missing_information") or [])
                + [
                    str(request.get("suggested_test") or request.get("reason") or "")
                    for request in signal.get("evidence_requests") or []
                    if request.get("status") == "pending"
                ]
            )
            if not is_system_issue(str(item))
            and any(
                marker in str(item).lower()
                for marker in ("缺少", "缺乏", "缺失", "missing", "不足", "未检索", "输入", "pending")
            )
        ]
        if gaps:
            conflicts.append(
                {
                    "conflict_id": _conflict_id("evidence_insufficiency"),
                    "conflict_type": "evidence_insufficiency",
                    "title": f"{signal.get('department_name') or signal.get('agent_id')} 证据不足",
                    "agents_involved": [signal["agent_id"]],
                    "description": "；".join(str(item) for item in gaps[:3]),
                }
            )

    recommendation_text = {
        signal["agent_id"]: _as_text([signal.get("recommendations"), signal.get("answers_text")]) for signal in signals
    }
    observe_terms = ("观察", "随访", "复查", "保守", "继续妊娠")
    escalate_terms = ("转诊", "立即", "急诊", "终止妊娠", "住院", "干预")
    observe_agents = [
        agent_id for agent_id, text in recommendation_text.items() if any(term in text for term in observe_terms)
    ]
    escalate_agents = [
        agent_id for agent_id, text in recommendation_text.items() if any(term in text for term in escalate_terms)
    ]
    if observe_agents and escalate_agents:
        conflicts.append(
            {
                "conflict_id": _conflict_id("management_conflict"),
                "conflict_type": "management_conflict",
                "title": "处置建议存在观察与升级干预差异",
                "agents_involved": sorted(set(observe_agents + escalate_agents)),
                "description": "部分科室建议观察/随访，部分科室建议转诊、急诊、住院或更积极干预。",
            }
        )

    all_text = _as_text(signals).lower()
    if any(term in all_text for term in ("鉴别", "倾向", "诊断", "gdm", "pe", "子痫前期", "妊娠期糖尿病")):
        conflicts.append(
            {
                "conflict_id": _conflict_id("diagnosis_conflict"),
                "conflict_type": "diagnosis_conflict",
                "title": "诊断判断或鉴别诊断需要对齐",
                "agents_involved": [signal["agent_id"] for signal in signals],
                "description": "各科室诊断判断或诊断侧重点可能不同，需要保留鉴别诊断并标注病例证据。",
            }
        )
    if any(term in all_text for term in ("母体", "孕妇", "胎儿", "胎龄", "成熟度", "早产", "分娩时机")):
        conflicts.append(
            {
                "conflict_id": _conflict_id("maternal_fetal_tradeoff"),
                "conflict_type": "maternal_fetal_tradeoff",
                "title": "母胎风险收益需要权衡",
                "agents_involved": [signal["agent_id"] for signal in signals],
                "description": "病例或科室意见涉及母体安全、胎儿风险、孕周/成熟度或分娩时机，需要单独权衡。",
            }
        )
    return conflicts


def _conflict_id(conflict_type: str) -> str:
    return f"conflict_{conflict_type}_{uuid4().hex[:8]}"


def _dedupe_conflicts(conflicts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for conflict in conflicts:
        key = (str(conflict.get("conflict_type") or ""), str(conflict.get("title") or ""))
        if key in seen:
            continue
        seen.add(key)
        result.append(conflict)
    return result


def resolve_conflicts(
    *,
    department_outputs: list[DepartmentOutput],
    conflict_rag_evidence_items: list[EvidenceItem] | None = None,
    claims: list[ConflictClaim] | None = None,
) -> dict[str, Any]:
    signals = extract_department_signals(department_outputs)
    claims = list(claims) if claims is not None else extract_claims_from_department_outputs(department_outputs)
    detected = detect_conflicts(signals, claims)
    from .prediction_tools import detect_prediction_conflicts

    detected.extend(detect_prediction_conflicts(department_outputs))
    rag_items = conflict_rag_evidence_items or []
    rag_evidence_refs = _rag_refs(rag_items)
    resolved = [_resolve_one_conflict(conflict, signals, rag_evidence_refs) for conflict in detected]
    structured = [_structured_resolved_conflict(conflict) for conflict in resolved]
    answer_implications = _dedupe(
        [str(implication) for conflict in resolved for implication in conflict.get("answer_implications", [])]
    )
    return {
        "signals": signals,
        "claims": [claim.model_dump() for claim in claims],
        "detected_conflicts": detected,
        "resolved_conflicts": resolved,
        "structured_resolved_conflicts": [item.model_dump() for item in structured],
        "answer_implications": answer_implications,
    }


def _resolve_one_conflict(
    conflict: dict[str, Any],
    signals: list[dict[str, Any]],
    rag_evidence_refs: list[str],
) -> dict[str, Any]:
    involved = set(conflict.get("agents_involved") or [])
    signals = [item for item in signals if item.get("agent_id") in involved]
    conflict_type = str(conflict.get("conflict_type") or "other")
    resolver = {
        "risk_level_conflict": _resolve_risk_level,
        "diagnosis_conflict": _resolve_diagnosis,
        "management_conflict": _resolve_management,
        "evidence_insufficiency": _resolve_evidence_gap,
        "maternal_fetal_tradeoff": _resolve_tradeoff,
    }.get(conflict_type, _resolve_other)
    result = resolver(conflict, signals)
    result.setdefault("conflict_id", conflict.get("conflict_id") or _conflict_id(conflict_type))
    result.setdefault("conflict_type", conflict_type)
    result.setdefault("title", conflict.get("title") or "")
    result.setdefault("agents_involved", conflict.get("agents_involved") or [])
    result.setdefault("description", conflict.get("description") or "")
    result.setdefault("conflicting_claims", conflict.get("conflicting_claims") or [])
    base_refs = _collect_case_refs(signals, result.get("agents_involved") or [])
    result.setdefault("evidence_refs", _dedupe(base_refs + list(conflict.get("evidence_refs") or [])))
    result.setdefault("rag_evidence_refs", rag_evidence_refs)
    result.setdefault(
        "resolution_strategy", CONFLICT_RESOLUTION_GUIDE.get(conflict_type, {}).get("strategy", "MDT Arbiter 综合权衡")
    )
    result.setdefault("follow_up_actions", [])
    result["evidence_refs"] = _dedupe(list(result.get("evidence_refs") or []) + rag_evidence_refs)
    result.setdefault("status", "resolved")
    result.setdefault("severity", _conflict_severity(result))
    result.setdefault("decision_confidence", _decision_confidence(result))
    result.setdefault("requires_human_review", _requires_human_review(result))
    if result.get("requires_human_review") and not result.get("human_review_reason"):
        result["human_review_reason"] = "冲突严重程度或证据不足需要人工复核。"
    return result


def _structured_resolved_conflict(conflict: dict[str, Any]) -> ResolvedConflict:
    strategy = _resolution_strategy_key(
        str(conflict.get("conflict_type") or "other"), str(conflict.get("resolution_strategy") or "")
    )
    return ResolvedConflict(
        conflict_id=str(conflict.get("conflict_id") or _conflict_id(str(conflict.get("conflict_type") or "other"))),
        status=cast(
            Any,
            _bounded(
                str(conflict.get("status") or "resolved"),
                {"resolved", "partially_resolved", "unresolved", "waived"},
                "resolved",
            ),
        ),
        conflict_type=cast(
            Any,
            _bounded(
                str(conflict.get("conflict_type") or "other"),
                {
                    "risk_level_conflict",
                    "diagnosis_conflict",
                    "management_conflict",
                    "evidence_insufficiency",
                    "maternal_fetal_tradeoff",
                    "other",
                },
                "other",
            ),
        ),
        title=str(conflict.get("title") or ""),
        severity=cast(
            Any,
            _bounded(str(conflict.get("severity") or "unknown"), {"high", "medium", "low", "unknown"}, "unknown"),
        ),
        agents_involved=list(conflict.get("agents_involved") or []),
        conflicting_claims=list(conflict.get("conflicting_claims") or []),
        evidence_refs=list(conflict.get("evidence_refs") or []),
        rag_refs=list(conflict.get("rag_evidence_refs") or []),
        resolution_strategy=cast(Any, strategy),
        arbiter_decision=str(conflict.get("arbiter_decision") or ""),
        decision_confidence=cast(
            Any,
            _bounded(
                str(conflict.get("decision_confidence") or "unknown"), {"high", "medium", "low", "unknown"}, "unknown"
            ),
        ),
        follow_up_actions=list(conflict.get("follow_up_actions") or []),
        requires_human_review=bool(conflict.get("requires_human_review", False)),
        human_review_reason=str(conflict.get("human_review_reason") or ""),
    )


def _resolution_strategy_key(conflict_type: str, strategy_text: str) -> str:
    if conflict_type == "risk_level_conflict":
        return "risk_priority"
    if conflict_type == "evidence_insufficiency":
        return "request_more_evidence"
    if "人工" in strategy_text or "human" in strategy_text.lower():
        return "defer_to_human"
    if "证据" in strategy_text:
        return "evidence_priority"
    if "指南" in strategy_text:
        return "guideline_priority"
    return "evidence_priority"


def _conflict_severity(conflict: dict[str, Any]) -> str:
    conflict_type = str(conflict.get("conflict_type") or "")
    if conflict_type == "risk_level_conflict":
        return "high"
    if conflict_type in {"management_conflict", "maternal_fetal_tradeoff"}:
        return "medium"
    if conflict_type == "evidence_insufficiency":
        return "medium"
    return "low"


def _decision_confidence(conflict: dict[str, Any]) -> str:
    if conflict.get("conflict_type") == "evidence_insufficiency":
        return "medium"
    if conflict.get("conflicting_claims"):
        return "medium"
    return "low"


def _requires_human_review(conflict: dict[str, Any]) -> bool:
    return str(conflict.get("severity") or "") == "high" or conflict.get("conflict_type") == "risk_level_conflict"


def _bounded(value: str, allowed: set[str], default: str) -> str:
    return value if value in allowed else default


def _collect_case_refs(signals: list[dict[str, Any]], agents: list[str]) -> list[str]:
    selected = set(agents)
    refs: list[str] = []
    for signal in signals:
        if selected and signal.get("agent_id") not in selected:
            continue
        refs.extend(signal.get("evidence_refs") or [])
    return _dedupe(refs)


def _resolve_risk_level(conflict: dict[str, Any], signals: list[dict[str, Any]]) -> dict[str, Any]:
    best = max(signals, key=lambda item: RISK_ORDER.get(str(item.get("risk_level") or "unknown"), 0), default={})
    risk = str(best.get("risk_level") or "unknown")
    return {
        "arbiter_decision": f"按有科室支持的最高风险等级处理，当前仲裁风险等级为 {risk}；低风险判断保留为对应科室视角，但最终回答按仲裁风险等级组织。",
        "answer_implications": [
            f"最终风险等级应按 {risk} 处理。",
            "如存在高风险或中高风险科室意见，最终建议应优先体现安全边界和升级监测要求。",
        ],
        "resolved_risk_level": risk,
        "resolution_basis": "highest-supported-risk",
    }


def _resolve_diagnosis(conflict: dict[str, Any], signals: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "arbiter_decision": "不将不同科室诊断侧重点强行合并为单一诊断；最终回答应保留主要诊断/鉴别诊断，并标注支持证据和待补充证据。",
        "answer_implications": [
            "最终回答应保留仲裁后的诊断和鉴别诊断状态，避免把待排诊断写成已确诊。",
            "诊断相关建议必须回到病例证据、科室 evidence_refs 和必要的补充检查。",
        ],
        "diagnostic_resolution": "keep-differential-diagnoses",
    }


def _resolve_management(conflict: dict[str, Any], signals: list[dict[str, Any]]) -> dict[str, Any]:
    high_or_medium = any(RISK_ORDER.get(str(signal.get("risk_level") or "unknown"), 0) >= 2 for signal in signals)
    preferred = "升级监测/转诊或住院评估" if high_or_medium else "严密观察随访并设置升级条件"
    return {
        "arbiter_decision": f"管理建议按风险收益评估处理；当前首选方案为{preferred}，单纯观察仅作为风险可控且补充资料支持时的备选。",
        "answer_implications": [
            f"最终处置建议应以{preferred}为首选。",
            "如采用观察/随访，必须同时说明触发转诊、急诊或进一步干预的条件。",
        ],
        "management_resolution": {
            "preferred_option": preferred,
            "fallback_option": "补充关键检查后再决定是否降级为门诊随访",
        },
    }


def _resolve_evidence_gap(conflict: dict[str, Any], signals: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "arbiter_decision": "不将缺失信息推断为阴性结果；受缺失资料影响的诊断、风险分层或处置建议需要在最终回答中标注不确定性。",
        "answer_implications": [
            "最终回答必须说明哪些结论受证据不足限制。",
            "最终建议中应列出需要补充的检查、原始报告或关键时序资料。",
        ],
        "follow_up_actions": ["补充缺失检查、原始报告或关键时序资料后复核 MDT 判断"],
        "evidence_gap_resolution": "do-not-assume-negative",
    }


def _resolve_tradeoff(conflict: dict[str, Any], signals: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "arbiter_decision": "母胎权衡以母体安全优先，同时结合胎儿风险、孕周/成熟度、监测条件和分娩时机决定是否争取胎儿获益。",
        "answer_implications": [
            "最终回答应明确母体安全与胎儿获益之间的权衡结论。",
            "若母体风险进展或监测条件不足，应优先升级处理；若母体稳定，可在严密监测下争取胎儿获益。",
        ],
        "tradeoff_resolution": "maternal-safety-first-with-fetal-benefit",
    }


def _resolve_other(conflict: dict[str, Any], signals: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "arbiter_decision": "由 MDT Arbiter 综合病例证据、科室意见、工具结果和 RAG 通用医学原则形成最终权衡。",
        "answer_implications": ["最终回答应体现 MDT Arbiter 对该分歧的综合权衡结果。"],
    }

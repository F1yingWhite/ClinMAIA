from __future__ import annotations

import hashlib
import re
from typing import Any, cast

from .schemas import DepartmentOutput
from .state import ConflictClaim
from .system_issues import is_system_issue

DIAGNOSIS_TERMS = (
    "诊断",
    "鉴别",
    "考虑",
    "倾向",
    "符合",
    "gdm",
    "pe",
    "子痫前期",
    "妊娠期糖尿病",
    "感染",
    "血栓",
    "窒息",
    "黄疸",
)
MANAGEMENT_TERMS = (
    "建议",
    "处理",
    "干预",
    "住院",
    "转诊",
    "急诊",
    "终止妊娠",
    "用药",
    "治疗",
    "监测",
)
FOLLOW_UP_TERMS = ("随访", "复查", "观察", "门诊", "产检", "复诊")
EVIDENCE_GAP_TERMS = ("缺少", "缺乏", "缺失", "不足", "未见", "无法", "需要补充", "待补充", "missing", "pending")
NEGATION_TERMS = ("不支持", "未见", "无明显", "排除", "不能诊断", "不建议")
POSITIVE_TERMS = ("支持", "符合", "建议", "需要", "应", "考虑", "提示")
URGENT_TERMS = ("立即", "急诊", "住院", "终止妊娠", "抢救", "输血", "高危")
SHORT_TERM_TERMS = ("立即", "急诊", "住院", "当前", "本次", "产时", "分娩", "新生儿")
FOLLOW_UP_HORIZON_TERMS = ("随访", "复查", "门诊", "产后", "长期", "出院后")


def extract_claims_from_department_outputs(department_outputs: list[DepartmentOutput]) -> list[ConflictClaim]:
    claims: list[ConflictClaim] = []
    seen: set[tuple[str, str, str, str]] = set()
    for output in department_outputs:
        for claim in _extract_output_claims(output):
            key = (claim.agent_id, claim.claim_type, claim.target, _normalize_text(claim.claim))
            if key in seen:
                continue
            seen.add(key)
            claims.append(claim)
    return claims


def _extract_output_claims(output: DepartmentOutput) -> list[ConflictClaim]:
    claims: list[ConflictClaim] = []
    if output.opinion.generation_status in {"fallback", "partial_fallback"}:
        return claims
    evidence_refs = _evidence_refs(output)
    seq = 1

    if output.opinion.risk_level != "unknown":
        claims.append(
            _claim(
                output=output,
                seq=seq,
                claim=f"{output.department_name} 判断整体风险等级为 {output.opinion.risk_level}",
                claim_type="risk_level",
                target="overall_case_risk",
                action=f"classify:{output.opinion.risk_level}",
                polarity="positive",
                time_horizon="current_encounter",
                evidence_refs=evidence_refs,
                confidence=_risk_confidence(output.opinion.risk_level),
                subject_id="case",
            )
        )
        seq += 1

    if output.opinion.summary:
        claims.append(
            _claim_from_text(
                output=output,
                seq=seq,
                text=output.opinion.summary,
                default_type="other",
                default_target="department_summary",
                evidence_refs=evidence_refs,
            )
        )
        seq += 1

    for answer in output.opinion.answers:
        for text in _split_claim_text(answer.answer):
            refs = _dedupe(list(answer.evidence_refs) + evidence_refs)
            claims.append(
                _claim_from_text(
                    output=output,
                    seq=seq,
                    text=text,
                    default_type="other",
                    default_target=_target_from_question(answer.question) or "clinical_question",
                    evidence_refs=refs,
                )
            )
            seq += 1

    for recommendation in output.opinion.recommendations:
        for text in _split_claim_text(recommendation):
            claims.append(
                _claim_from_text(
                    output=output,
                    seq=seq,
                    text=text,
                    default_type="management",
                    default_target="management_plan",
                    evidence_refs=evidence_refs,
                )
            )
            seq += 1

    for limitation in output.opinion.limitations:
        if is_system_issue(limitation):
            continue
        claims.append(
            _claim_from_text(
                output=output,
                seq=seq,
                text=limitation,
                default_type="evidence",
                default_target="evidence_gap",
                evidence_refs=evidence_refs,
            )
        )
        seq += 1

    for request in output.evidence_requests:
        text = request.suggested_test or request.reason or request.requested_evidence_type
        if not text:
            continue
        claims.append(
            _claim(
                output=output,
                seq=seq,
                claim=f"需要补充证据：{text}",
                claim_type="evidence",
                target=request.requested_evidence_type or "evidence_gap",
                action="request_more_evidence",
                polarity="uncertain",
                time_horizon="next_step",
                evidence_refs=_dedupe(list(request.evidence_refs) + evidence_refs),
                confidence="medium",
            )
        )
        seq += 1

    return claims


def _claim_from_text(
    *,
    output: DepartmentOutput,
    seq: int,
    text: str,
    default_type: str,
    default_target: str,
    evidence_refs: list[str],
) -> ConflictClaim:
    text = _clean_text(text)
    claim_type = _claim_type(text, default_type)
    return _claim(
        output=output,
        seq=seq,
        claim=text,
        claim_type=claim_type,
        target=_target(text, default_target, claim_type),
        action=_action(text, claim_type),
        polarity=_polarity(text, claim_type),
        time_horizon=_time_horizon(text, claim_type),
        evidence_refs=evidence_refs,
        confidence=_confidence(text, claim_type),
    )


def _claim(
    *,
    output: DepartmentOutput,
    seq: int,
    claim: str,
    claim_type: str,
    target: str,
    action: str,
    polarity: str,
    time_horizon: str,
    evidence_refs: list[str],
    confidence: str,
    subject_id: str | None = None,
) -> ConflictClaim:
    claim = _clean_text(claim)
    return ConflictClaim(
        claim_id=_claim_id(output.agent_id, seq, claim),
        agent_id=output.agent_id,
        claim=claim,
        claim_type=cast(
            Any,
            _bounded(
                claim_type, {"diagnosis", "risk_level", "management", "follow_up", "evidence", "other"}, "other"
            ),
        ),
        target=target,
        action=action,
        polarity=cast(
            Any,
            _bounded(polarity, {"positive", "negative", "uncertain", "not_applicable"}, "uncertain"),
        ),
        time_horizon=time_horizon,
        subject_id=_subject(claim) if subject_id is None else subject_id,
        condition=_condition(claim),
        evidence_refs=_dedupe(evidence_refs),
        confidence=cast(Any, _bounded(confidence, {"high", "medium", "low", "unknown"}, "unknown")),
    )


def _claim_id(agent_id: str, seq: int, claim: str) -> str:
    digest = hashlib.sha1(f"{agent_id}|{seq}|{claim}".encode("utf-8", errors="replace")).hexdigest()[:8]
    return f"claim_{_safe_id(agent_id)}_{seq:03d}_{digest}"


def _claim_type(text: str, default_type: str) -> str:
    lowered = text.lower()
    if _contains_any(lowered, EVIDENCE_GAP_TERMS):
        return "evidence"
    if _contains_any(lowered, FOLLOW_UP_TERMS):
        return "follow_up"
    if _contains_any(lowered, MANAGEMENT_TERMS):
        return "management"
    if _contains_any(lowered, DIAGNOSIS_TERMS):
        return "diagnosis"
    return (
        default_type
        if default_type in {"diagnosis", "risk_level", "management", "follow_up", "evidence", "other"}
        else "other"
    )


def _target(text: str, default_target: str, claim_type: str) -> str:
    lowered = text.lower()
    if any(term in lowered for term in ("ctg", "胎监", "胎心", "fhr")):
        return "fetal_monitoring"
    if any(term in lowered for term in ("出血", "pph", "输血", "休克")):
        return "postpartum_hemorrhage"
    if any(term in lowered for term in ("血糖", "ogtt", "gdm", "糖尿病")):
        return "glucose_metabolism"
    if any(term in lowered for term in ("血压", "子痫", "pe", "尿蛋白")):
        return "hypertensive_disorder"
    if any(term in lowered for term in ("新生儿", "apgar", "窒息", "胆红素", "黄疸")):
        return "neonatal_status"
    if any(term in lowered for term in ("超声", "mri", "nipt", "cma", "遗传")):
        return "imaging_or_genetics"
    if "住院" in lowered:
        return "admission_decision"
    if "转诊" in lowered:
        return "referral_decision"
    if "终止妊娠" in lowered:
        return "delivery_decision"
    if claim_type == "risk_level":
        return "overall_risk"
    return default_target


def _target_from_question(question: str) -> str:
    if not question:
        return ""
    return _target(question, "clinical_question", _claim_type(question, "other"))


def _action(text: str, claim_type: str) -> str:
    lowered = text.lower()
    if claim_type == "risk_level":
        return "classify"
    if claim_type == "evidence":
        return "request_more_evidence" if _contains_any(lowered, EVIDENCE_GAP_TERMS) else "assess_evidence"
    if claim_type == "follow_up":
        return "follow_up"
    if claim_type == "diagnosis":
        return "diagnose_or_differentiate"
    if any(term in lowered for term in URGENT_TERMS):
        return "escalate"
    if any(term in lowered for term in ("观察", "随访", "复查", "保守")):
        return "monitor"
    if any(term in lowered for term in ("用药", "治疗")):
        return "treat"
    return "recommend" if claim_type == "management" else "state"


def _polarity(text: str, claim_type: str) -> str:
    lowered = text.lower()
    if _contains_any(lowered, NEGATION_TERMS):
        return "negative"
    if claim_type == "evidence" and _contains_any(lowered, EVIDENCE_GAP_TERMS):
        return "uncertain"
    if _contains_any(lowered, POSITIVE_TERMS):
        return "positive"
    return "uncertain"


def _time_horizon(text: str, claim_type: str) -> str:
    lowered = text.lower()
    current = any(
        term in lowered for term in ("当前", "本次", "立即", "现在", "产时", "暂不住院", "无需住院", "不建议住院")
    )
    future = any(term in lowered for term in ("后续", "出院后", "产后", "长期", "明日", "下次"))
    if current and future:
        return "unspecified"
    if future:
        return "follow_up"
    if current:
        return "current_encounter"
    if claim_type == "follow_up" or any(term in lowered for term in FOLLOW_UP_HORIZON_TERMS):
        return "follow_up"
    if any(term in lowered for term in SHORT_TERM_TERMS):
        return "current_encounter"
    if claim_type == "evidence":
        return "next_step"
    return "unspecified"


def _confidence(text: str, claim_type: str) -> str:
    lowered = text.lower()
    if claim_type == "evidence" and _contains_any(lowered, EVIDENCE_GAP_TERMS):
        return "medium"
    if any(term in lowered for term in ("明确", "高度", "符合", "必须", "立即")):
        return "high"
    if any(term in lowered for term in ("可能", "倾向", "考虑", "建议")):
        return "medium"
    if any(term in lowered for term in ("无法", "不足", "待")):
        return "low"
    return "unknown"


def _risk_confidence(risk_level: str) -> str:
    return "high" if risk_level == "high" else "medium"


def _evidence_refs(output: DepartmentOutput) -> list[str]:
    refs: list[str] = []
    for answer in output.opinion.answers:
        refs.extend(answer.evidence_refs)
    for request in output.evidence_requests:
        refs.extend(request.evidence_refs)
    for item in output.evidence_items:
        refs.append(item.evidence_id)
    for result in output.tool_results:
        if isinstance(result.result, dict):
            result_id = result.result.get("result_id")
            if result_id:
                refs.append(str(result_id))
    return _dedupe(refs)


def _split_claim_text(text: str) -> list[str]:
    cleaned = _clean_text(text)
    if not cleaned:
        return []
    parts = [part.strip() for part in re.split(r"[。；;\n]+", cleaned) if part.strip()]
    if not parts:
        return [cleaned]
    clauses: list[str] = []
    for part in parts:
        # Split coordinated actions, but keep ordinary comma-separated evidence together.
        clauses.extend(
            piece.strip()
            for piece in re.split(
                r"[，,](?=(?:(?:并|同时|随后)(?:建议|应|立即|启动|进行|制定|安排|继续|严密|定期|密切|随访|复查|监测|咨询|转诊|住院|观察)|(?:仅)?门诊(?:随访|复查|观察)))",
                part,
            )
            if piece.strip()
        )
    return clauses[:4]


def _clean_text(value: Any, *, max_chars: int = 500) -> str:
    text = " ".join(str(value or "").split())
    return text[:max_chars]


def _normalize_text(value: str) -> str:
    return re.sub(r"\s+", "", str(value or "").lower())


def _contains_any(text: str, terms: tuple[str, ...]) -> bool:
    return any(term.lower() in text for term in terms)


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


def _safe_id(value: str) -> str:
    return re.sub(r"[^0-9A-Za-z_]+", "_", str(value or "agent"))[:50] or "agent"


def _bounded(value: str, allowed: set[str], default: str) -> str:
    return value if value in allowed else default


def _subject(text):
    groups = [("mother", ("母体", "孕妇")), ("fetus", ("胎儿",)), ("neonate", ("新生儿",))]
    found = [name for name, terms in groups if any(term in text for term in terms)]
    return found[0] if len(found) == 1 else "ambiguous" if found else ""


def _condition(text):
    import re

    match = re.search(r"(?:如果|一旦|若|当(?!前))([^，,；;。]+)", text)
    return match.group(0) if match else ""

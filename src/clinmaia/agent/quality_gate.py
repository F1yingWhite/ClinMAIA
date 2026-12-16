"""Deterministic evidence checks; these do not certify clinical accuracy."""

import re
from datetime import UTC, datetime

from .evidence_store import EvidenceStore


def evaluate_output_quality(case_data, response):
    store = EvidenceStore()
    brief = store.add_case(case_data, case_id=response["case_id"])
    items = store._items[brief.case_id]
    known = {i.evidence_id for i in items}
    issues = []
    departments = response.get("department_outputs", [])
    for d in departments:
        known.update(e["evidence_id"] for e in d.get("evidence_items", []))
        for t in d.get("tool_results", []):
            if isinstance(t.get("result"), dict) and t["result"].get("result_id"):
                known.add(t["result"]["result_id"])
    for d in departments:
        opinion = d.get("opinion", {})
        if opinion.get("generation_status") != "model":
            issues.append(
                {"type": "fallback_opinion", "agent_id": d["agent_id"], "status": opinion.get("generation_status")}
            )
        for answer in opinion.get("answers", []):
            unknown = [r for r in answer.get("evidence_refs", []) if r not in known]
            if unknown:
                issues.append({"type": "unknown_evidence_reference", "agent_id": d["agent_id"], "refs": unknown})
        for tool in d.get("tool_results", []):
            if tool.get("status") == "success" and not tool.get("input_evidence_refs"):
                issues.append(
                    {"type": "unresolved_tool_input_provenance", "agent_id": d["agent_id"], "task": tool["task_name"]}
                )
    summary = response.get("final_summary", {})
    text = str(summary.get("answer_to_user_request", ""))
    abnormal = [
        i
        for i in items
        if isinstance(i.content, dict)
        and str(i.content.get("abnormal_flag", "")).upper() in {"H", "L", "HH", "LL", "↑", "↓"}
    ]
    if abnormal and re.search(r"(无|没有|未见)(明显)?异常(的)?(实验室|检验|化验)", text):
        issues.append({"type": "unexplained_all_labs_normal", "evidence_refs": [i.evidence_id for i in abnormal]})
    for item in items:
        d = item.content
        if not isinstance(d, dict) or d.get("measurement") != "体温":
            continue
        try:
            fever = float(d.get("value")) >= 38
        except (TypeError, ValueError):
            continue
        if fever and str(d["value"]) not in text:
            issues.append(
                {
                    "type": "fever_not_in_final_answer",
                    "evidence_ref": item.evidence_id,
                    "value": d["value"],
                    "event_time": d.get("event_time"),
                }
            )
    delivery = case_data.get("delivery") if isinstance(case_data, dict) else None
    labor = delivery.get("labor_observations") if isinstance(delivery, dict) else None
    if isinstance(labor, list) and 1 < len(labor) <= 3:
        parsed_times = []
        for entry in labor:
            if not isinstance(entry, dict):
                continue
            raw_time = entry.get("event_time")
            if not isinstance(raw_time, str) or not raw_time.strip():
                continue
            try:
                dt = datetime.fromisoformat(raw_time.strip().replace("Z", "+00:00"))
            except ValueError:
                continue
            if dt.tzinfo is not None:
                dt = dt.astimezone(UTC).replace(tzinfo=None)
            parsed_times.append(dt)
        if len(parsed_times) > 1:
            times = sorted(parsed_times)
            if (times[-1] - times[0]).total_seconds() > 86400:
                for match in re.finditer(r"停滞|进展(?:速度)?(?:较慢|缓慢)|产程延长", text):
                    preceding = text[max(0, match.start() - 20) : match.start()]
                    if not re.search(r"无法|不能|不足|不宜|不支持|不能确认", preceding):
                        issues.append({"type": "sparse_multiday_labor_claim_requires_review", "claim": match.group()})
    return {
        "requires_review": bool(issues),
        "issues": issues,
        "clinical_accuracy_certified": False,
        "scope": "schema/fallback, provenance, lab-normality and fever coverage checks only",
    }

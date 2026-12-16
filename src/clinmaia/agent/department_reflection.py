"""One conflict-triggered department revision, followed by normal coordination."""

from __future__ import annotations

import copy
import json
import os
from typing import Any

import jsonschema

from .clinical_context import brief_view
from .llm_utils import ask_llm_json
from .prediction_tools import (
    collect_task_predictions,
    normalize_prediction_contract,
    opinion_tool_view,
    prompt_evidence,
    specs,
)
from .prompt_contracts import prediction_example
from .schemas import DepartmentOpinion, DepartmentOutput

EDITABLE_OPINION_FIELDS = {"risk_level", "confidence", "answers", "summary", "recommendations", "limitations"}


def _identities(value: Any, path: tuple = ()) -> dict:
    result = {}
    if isinstance(value, dict):
        for key, item in value.items():
            if key in {"request_id", "question_id", "question", "case_id"}:
                result[path + (key,)] = item
            result.update(_identities(item, path + (key,)))
    elif isinstance(value, list):
        for i, item in enumerate(value):
            result.update(_identities(item, path + (i,)))
    return result


def validate_prediction(task: str, value: Any, before: dict) -> dict:
    # Reject NaN/Infinity, preserve batch/question identities, validate full schema.
    json.dumps(value, allow_nan=False)
    jsonschema.validate(value, specs()[task]["output_schema"])
    if _identities(value) != _identities(before):
        raise ValueError("prediction identity/order changed")
    result = normalize_prediction_contract(task, value)
    if task == "M3-04":
        percentile = result["efw_percentile"]
        result["growth_category"] = (
            None if percentile is None else "lt10" if percentile < 10 else "gt90" if percentile > 90 else "10to90"
        )
    return dict(result)


def _view(department: DepartmentOutput) -> dict[str, Any]:
    return {
        "agent_id": department.agent_id,
        "department_name": department.department_name,
        "clinical_questions": department.clinical_questions,
        "opinion": {k: v for k, v in department.opinion.model_dump().items() if k in EDITABLE_OPINION_FIELDS},
        "evidence_items": [prompt_evidence(e) for e in department.evidence_items if e.evidence_type != "rag_kg"],
        "rag_guidance": [prompt_evidence(e) for e in department.evidence_items if e.evidence_type == "rag_kg"],
        "tool_results": [opinion_tool_view(t) for t in department.tool_results],
        "consult_requests": [x.model_dump() for x in department.consult_requests],
        "evidence_requests": [x.model_dump() for x in department.evidence_requests],
    }


def _check_refs(refs: Any, known: set[str]) -> None:
    if not isinstance(refs, list) or any(not isinstance(ref, str) or ref not in known for ref in refs):
        raise ValueError("unknown reflection evidence reference")


async def reflect_department(
    *,
    department: DepartmentOutput,
    case_brief: Any,
    conflicts: list[dict],
    peers: list[DepartmentOutput],
    rag_evidence: list[Any],
) -> DepartmentOutput:
    if department.reflection is not None or not conflicts:
        return department
    originals = collect_task_predictions([department], include_revisions=False)
    eligible = {p["task_id"]: p for p in originals if p["status"] == "success" and isinstance(p["output"], dict)}
    evidence = {e.evidence_id: e for d in [department, *peers] for e in d.evidence_items}
    evidence.update({e.evidence_id: e for e in rag_evidence})
    known = set(evidence)
    for d in [department, *peers]:
        for tool in d.tool_results:
            known.update(tool.input_evidence_refs)
            if isinstance(tool.result, dict) and tool.result.get("result_id"):
                known.add(tool.result["result_id"])
    conflict_ids = {c["conflict_id"] for c in conflicts}
    context = {
        "case_brief": brief_view(case_brief),
        "original_department": _view(department),
        "conflicts": conflicts,
        "peer_departments": [_view(d) for d in peers],
        "conflict_rag": [prompt_evidence(e) for e in rag_evidence],
        "current_predictions": originals,
        "prediction_schemas": {task: specs()[task]["output_schema"] for task in eligible},
        "output_schema": {
            "decision": "keep | revise | unresolved",
            "reason": "反思结论及依据",
            "evidence_refs": ["已提供的证据ID"],
            "unresolved_conflict_ids": ["仍有分歧的冲突ID"],
            "opinion_updates": "仅包含需要修改的risk_level/confidence/answers/summary/recommendations/limitations；confidence为0到100的JSON数值，不修改时{}",
            "prediction_updates": [
                {
                    "task_id": "仅限current_predictions中成功的任务",
                    "prediction": "符合该任务完整schema的对象",
                    "reason": "修改理由",
                }
            ],
        },
    }
    model = os.environ.get("MDT_BASE_LLM_MODEL_NAME", "qwen3.5-9b")
    if model in {spec["model"] for spec in specs().values()}:
        raise ValueError("reflection requires the base model, not a specialty LoRA")
    example_updates = []
    if eligible:
        example_task = next(iter(eligible))
        example_updates = [
            {
                "task_id": example_task,
                "prediction": prediction_example(example_task, specs()[example_task]["output_schema"], {}),
                "reason": "现有证据明确推翻本专科原预测，因此修订。",
            }
        ]
    keep_example = {
        "decision": "keep",
        "reason": "已复核冲突，但现有证据不足以推翻本专科原结论，保持预测并保留分歧。",
        "evidence_refs": [],
        "unresolved_conflict_ids": sorted(conflict_ids)[:1],
        "opinion_updates": {},
        "prediction_updates": [],
    }
    revise_example = {
        "decision": "revise",
        "reason": "任务定义或可靠病例证据明确证明本专科原结论错误。",
        "evidence_refs": [],
        "unresolved_conflict_ids": [],
        "opinion_updates": {},
        "prediction_updates": example_updates,
    }
    reflection_examples = (
        "\nOne-shot示例A（证据不足，保持原值）：\n"
        + json.dumps(keep_example, ensure_ascii=False, indent=2)
        + "\nOne-shot示例B（证据足以推翻原值，才允许修订）：\n"
        + json.dumps(revise_example, ensure_ascii=False, indent=2)
    )
    parsed = await ask_llm_json(
        [
            {
                "role": "system",
                "content": (
                    f"你是{department.department_name}（{department.agent_id}）专科Agent。"
                    "Coordinator发现以下冲突，请对本专科原输出反思一次。"
                    "先检查患者对象、预测目标、适用条件和时间窗是否一致。其他科室意见和工具输出不是标准答案；不要为了达成一致而修改。"
                    "保留原病例证据、工具结果和检索知识，只修订冲突涉及的答案、建议或预测，无关内容保持不变。"
                    "工具原始结果不可修改；如不采纳工具预测，在prediction_updates写专科修订值及理由。"
                    "没有可修改预测时prediction_updates必须为空数组，不得凭空添加任务。"
                    "不得补造患者事实或使用未来结局，RAG不是本患者事实。证据不足可保留分歧。"
                    "本次仅有一次反思机会，不调用工具，不请求新的会诊轮次。"
                    "opinion_updates.answers若修改须返回完整原问题列表，保持问题ID、文本和顺序。"
                    "冲突本身不是修改理由。只有任务定义或可靠病例证据足以推翻原预测时才能修改；否则必须keep或unresolved。"
                    "prediction_updates只包含确有必要修改的完整预测；无需修改时必须为空数组。"
                    "只返回符合output_schema的JSON，必须说明理由并列出剩余冲突。" + reflection_examples
                ),
            },
            {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
        ],
        max_tokens=8192,
        model_name=model,
        operation="department.reflect_once",
        telemetry_metadata={
            "agent_id": department.agent_id,
            "reflection_round": 1,
            "conflict_ids": sorted(conflict_ids),
        },
    )
    if parsed.get("decision") not in {"keep", "revise", "unresolved"}:
        raise ValueError("invalid reflection decision")
    if not isinstance(parsed.get("reason"), str) or not parsed["reason"].strip():
        raise ValueError("reflection reason required")
    _check_refs(parsed.get("evidence_refs"), known)
    unresolved = parsed.get("unresolved_conflict_ids")
    if not isinstance(unresolved, list) or any(not isinstance(c, str) or c not in conflict_ids for c in unresolved):
        raise ValueError("unknown unresolved conflict")
    if parsed["decision"] == "unresolved" and not unresolved:
        raise ValueError("unresolved decision requires conflict IDs")
    updates = parsed.get("opinion_updates")
    revisions = parsed.get("prediction_updates")
    if not isinstance(updates, dict) or set(updates) - EDITABLE_OPINION_FIELDS or not isinstance(revisions, list):
        raise ValueError("invalid reflection update fields")
    after = department.model_copy(deep=True)
    opinion = DepartmentOpinion.model_validate({**department.opinion.model_dump(), **updates})
    if [(a.question_id, a.question) for a in opinion.answers] != [
        (a.question_id, a.question) for a in department.opinion.answers
    ]:
        raise ValueError("opinion question identity/order changed")
    for answer in opinion.answers:
        _check_refs(answer.evidence_refs, known)
    if updates:
        opinion.generation_status = "model"
        opinion.output_validation = {"status": "valid", "fallback_used": False, "stage": "department.reflection"}
        after.opinion = opinion
    seen = set()
    for revision in revisions:
        if not isinstance(revision, dict) or revision.get("task_id") not in eligible:
            raise ValueError("cannot revise absent or unsuccessful prediction")
        task = revision["task_id"]
        if task in seen:
            raise ValueError("duplicate prediction revision")
        seen.add(task)
        if not isinstance(revision.get("reason"), str) or not revision["reason"].strip():
            raise ValueError("prediction revision requires reason")
        before = eligible[task]["output"]
        value = validate_prediction(task, revision.get("prediction"), before)
        for item in value.get("key_evidence", []):
            _check_refs([item.get("evidence_ref")], known)
        after.prediction_revisions.append(
            {
                "task_id": task,
                "before": copy.deepcopy(before),
                "after": value,
                "reason": revision["reason"],
                "model_name": model,
                "reflection_round": 1,
                "tool_result_id": eligible[task].get("result_id"),
            }
        )
    changed = after.opinion.model_dump(include=EDITABLE_OPINION_FIELDS) != department.opinion.model_dump(
        include=EDITABLE_OPINION_FIELDS
    ) or any(r["before"] != r["after"] for r in after.prediction_revisions)
    repairs: list[dict[str, str]] = []
    if parsed["decision"] == "keep" and changed:
        repairs.append(
            {
                "kind": "keep_updates_discarded",
                "reason": "decision=keep is authoritative; proposed opinion/prediction changes were ignored",
            }
        )
        after = department.model_copy(deep=True)
        changed = False
    # Carry newly cited peer/RAG evidence into the updated department for provenance.
    cited = set(parsed["evidence_refs"])
    cited.update(ref for a in after.opinion.answers for ref in a.evidence_refs)
    cited.update(e["evidence_ref"] for r in after.prediction_revisions for e in r["after"].get("key_evidence", []))
    existing = {e.evidence_id for e in after.evidence_items}
    after.evidence_items.extend(
        evidence[ref].model_copy(deep=True) for ref in sorted(cited - existing) if ref in evidence
    )
    after.reflection = {
        "status": "success",
        "round": 1,
        "model_name": model,
        "decision": parsed["decision"],
        "changed": changed,
        "reason": parsed["reason"],
        "evidence_refs": parsed["evidence_refs"],
        "conflict_ids": sorted(conflict_ids),
        "unresolved_conflict_ids": unresolved,
        "repairs": repairs,
        "before_opinion": department.opinion.model_dump(),
        "after_opinion": after.opinion.model_dump(),
        "prediction_revisions": copy.deepcopy(after.prediction_revisions),
    }
    return after


async def reflect_conflicting_departments(
    *, department_outputs: list[DepartmentOutput], case_brief: Any, conflicts: list[dict], rag_evidence: list[Any]
) -> tuple[list[DepartmentOutput], list[dict]]:
    from .agents import get_agent

    # Missing evidence alone is not disagreement between departments.
    conflicts = [c for c in conflicts if c.get("conflict_type") != "evidence_insufficiency"]
    outputs = []
    audits = []
    attempted_agents = set()
    for department in department_outputs:
        related = [c for c in conflicts if department.agent_id in c.get("agents_involved", [])]
        if not related or department.reflection is not None or department.agent_id in attempted_agents:
            outputs.append(department)
            continue
        attempted_agents.add(department.agent_id)
        peer_ids = {a for c in related for a in c.get("agents_involved", [])} - {department.agent_id}
        # Peers always see original snapshots, not another department's revision.
        peers = [d.model_copy(deep=True) for d in department_outputs if d.agent_id in peer_ids]
        try:
            revised = await get_agent(department.agent_id).reflect_once(
                department=department.model_copy(deep=True),
                case_brief=case_brief,
                conflicts=copy.deepcopy(related),
                peers=peers,
                rag_evidence=rag_evidence,
            )
        except Exception as exc:
            revised = department.model_copy(deep=True)
            revised.reflection = {
                "status": "failed",
                "round": 1,
                "error": str(exc),
                "conflict_ids": [c["conflict_id"] for c in related],
                "changed": False,
                "before_opinion": department.opinion.model_dump(),
                "after_opinion": department.opinion.model_dump(),
            }
        outputs.append(revised)
        audits.append({"agent_id": department.agent_id, **(revised.reflection or {})})
    return outputs, audits

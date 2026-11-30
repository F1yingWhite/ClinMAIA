from __future__ import annotations

import asyncio
import json
import os
from typing import Any

from .rag_client import RagClient, rag_enabled
from .schemas import CaseBrief, DepartmentOutput, DepartmentPlan, EvidenceItem


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except ValueError:
        return default


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _short_text(value: Any, *, max_chars: int) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    text = " ".join(text.split())
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "...[truncated]"


def _agent_queries(
    *,
    case_brief: CaseBrief,
    plan: DepartmentPlan,
    max_queries: int,
) -> list[str]:
    signals = "；".join(case_brief.key_signals[:8])
    concern = case_brief.chief_concern or case_brief.user_request
    queries: list[str] = []
    for question in plan.clinical_questions:
        question = str(question).strip()
        if not question:
            continue
        context = f"病例关注点：{concern}。关键信号：{signals}。临床问题：{question}"
        queries.append(_short_text(context, max_chars=700))
        if len(queries) >= max_queries:
            break
    if not queries and (case_brief.user_request or concern):
        queries.append(_short_text(f"病例关注点：{concern}。用户请求：{case_brief.user_request}", max_chars=700))
    return list(dict.fromkeys(queries))[:max_queries]


def _normalize_docs(value: Any) -> list[Any]:
    if not isinstance(value, list):
        return []
    return value


def _flatten_docs(docs_per_query: list[Any]) -> list[tuple[int, int, Any]]:
    flattened: list[tuple[int, int, Any]] = []
    for query_index, docs in enumerate(docs_per_query):
        for doc_index, doc in enumerate(_normalize_docs(docs)):
            flattened.append((query_index, doc_index, doc))
    return flattened


def _compact_response(response: dict[str, Any], *, max_doc_chars: int) -> dict[str, Any]:
    compacted = dict(response)
    docs_per_query = []
    for docs in response.get("docs_per_query") or []:
        docs_per_query.append([_short_text(doc, max_chars=max_doc_chars) for doc in _normalize_docs(docs)])
    compacted["docs_per_query"] = docs_per_query
    return compacted


def _docs_per_query_counts(docs_per_query: list[Any]) -> list[int]:
    return [len(_normalize_docs(docs)) for docs in docs_per_query]


def _rag_call_trace(
    *,
    stage: str,
    queries: list[str],
    top_k: int,
    result: dict[str, Any],
    evidence_ids: list[str],
    response_for_log: dict[str, Any],
    agent_id: str = "",
    clinical_questions: list[str] | None = None,
) -> dict[str, Any]:
    docs_per_query = result.get("docs_per_query") or []
    result_count = len(evidence_ids)
    error_text = str(result.get("error") or "")
    call: dict[str, Any] = {
        "stage": stage,
        "agent_id": agent_id,
        "clinical_questions": list(clinical_questions or []),
        "query": queries[0] if len(queries) == 1 else list(queries),
        "queries": list(queries),
        "top_k": top_k,
        "request": result.get("request") or {},
        "response": response_for_log,
        "result_count": result_count,
        "docs_per_query_counts": _docs_per_query_counts(docs_per_query),
        "evidence_ids": list(evidence_ids),
        "latency_ms": result.get("latency_ms", 0),
        "error": error_text,
        "ok": bool(result.get("ok", False)),
    }
    if result_count == 0 and not error_text:
        call["warning"] = "empty_result"
    return call


def _rag_error_entry(call: dict[str, Any]) -> dict[str, Any] | None:
    error_text = str(call.get("error") or "")
    if not error_text:
        return None
    return {
        "stage": call.get("stage") or "rag",
        "agent_id": call.get("agent_id") or "",
        "query": call.get("query") or "",
        "top_k": call.get("top_k"),
        "latency_ms": call.get("latency_ms"),
        "error": error_text,
    }


def _append_trace_call(trace: dict[str, Any], call: dict[str, Any]) -> None:
    trace.setdefault("calls", []).append(call)
    error_entry = _rag_error_entry(call)
    if error_entry:
        trace.setdefault("errors", []).append(error_entry)
        if not trace.get("error"):
            trace["error"] = error_entry["error"]


def _trace_result_count(trace: dict[str, Any]) -> int:
    return sum(int(call.get("result_count") or 0) for call in trace.get("calls", []) or [])


async def build_rag_evidence_for_plans(
    *,
    case_brief: CaseBrief,
    plans: list[DepartmentPlan],
    client: RagClient | None = None,
) -> tuple[dict[str, list[EvidenceItem]], dict[str, Any], dict[str, Any]]:
    max_queries = min(1, max(0, _env_int("MDT_RAG_MAX_QUERIES_PER_AGENT", 1)))
    top_k = _env_int("MDT_RAG_TOP_K", 3)
    max_doc_chars = _env_int("MDT_RAG_LOG_MAX_DOC_CHARS", 1500)
    log_full_docs = _env_bool("MDT_RAG_LOG_FULL_DOCS", False)
    enabled = rag_enabled()
    trace: dict[str, Any] = {
        "enabled": enabled,
        "service_url": os.environ.get("MDT_RAG_SERVICE_URL", "http://127.0.0.1:8040"),
        "top_k": top_k,
        "max_queries_per_agent": max_queries,
        "calls": [],
        "errors": [],
        "error": "",
    }
    summary: dict[str, Any] = {
        "enabled": enabled,
        "queries": [],
        "context": "",
        "result_count": 0,
        "error": "",
    }
    if not enabled or not plans:
        return {}, trace, summary

    rag_client = client or RagClient(top_k=top_k)
    evidence_by_agent: dict[str, list[EvidenceItem]] = {}
    counters: dict[str, int] = {}

    async def retrieve_for_plan(plan: DepartmentPlan) -> tuple[DepartmentPlan, list[str], dict[str, Any]]:
        queries = _agent_queries(case_brief=case_brief, plan=plan, max_queries=max_queries)
        result = await rag_client.retrieve(queries, num_to_retrieve=top_k)
        return plan, queries, result

    results = await asyncio.gather(*(retrieve_for_plan(plan) for plan in plans))
    for plan, queries, result in results:
        summary["queries"].extend(queries)
        response_for_log = (
            result["response"] if log_full_docs else _compact_response(result["response"], max_doc_chars=max_doc_chars)
        )
        evidence_items: list[EvidenceItem] = []
        evidence_ids: list[str] = []
        for query_index, doc_index, doc in _flatten_docs(result["docs_per_query"]):
            counters[plan.agent_id] = counters.get(plan.agent_id, 0) + 1
            evidence_id = f"rag_kg_{plan.agent_id}_{counters[plan.agent_id]:03d}"
            query = queries[query_index] if query_index < len(queries) else ""
            item = EvidenceItem(
                evidence_id=evidence_id,
                evidence_type="rag_kg",
                summary=_short_text(doc, max_chars=600),
                content={
                    "query": query,
                    "doc": doc,
                    "query_index": query_index,
                    "doc_index": doc_index,
                },
                source_path=f"rag_service:/rag/retrieve agent={plan.agent_id}",
                keywords=[plan.agent_id, query],
            )
            evidence_items.append(item)
            evidence_ids.append(evidence_id)
        evidence_by_agent[plan.agent_id] = evidence_items
        call = _rag_call_trace(
            stage="department_evidence",
            agent_id=plan.agent_id,
            clinical_questions=list(plan.clinical_questions),
            queries=queries,
            top_k=top_k,
            result=result,
            evidence_ids=evidence_ids,
            response_for_log=response_for_log,
        )
        _append_trace_call(trace, call)
        if result["error"] and not summary["error"]:
            summary["error"] = result["error"]

    summary["queries"] = list(dict.fromkeys(summary["queries"]))
    summary["result_count"] = _trace_result_count(trace)
    context_parts = [item.summary for items in evidence_by_agent.values() for item in items]
    summary["context"] = "\n".join(context_parts)[:8000]
    return evidence_by_agent, trace, summary


def _department_view(output: DepartmentOutput) -> str:
    opinion = output.opinion
    parts = [
        f"{output.department_name}({output.agent_id})",
        f"risk_level={opinion.risk_level}",
    ]
    if opinion.summary:
        parts.append(f"summary={opinion.summary}")
    if opinion.recommendations:
        parts.append("recommendations=" + "；".join(opinion.recommendations[:4]))
    for answer in opinion.answers[:3]:
        if answer.answer:
            parts.append(f"answer={_short_text(answer.answer, max_chars=300)}")
    return "；".join(parts)


def _detect_final_conflict_types(department_outputs: list[DepartmentOutput]) -> list[str]:
    conflict_types: list[str] = []
    risk_levels = {
        output.opinion.risk_level
        for output in department_outputs
        if output.opinion.risk_level != "unknown"
    }
    if len(risk_levels) > 1:
        conflict_types.append("risk_level_conflict")

    all_text = "\n".join(
        " ".join(
            [
                output.opinion.summary,
                " ".join(output.opinion.recommendations),
                " ".join(output.opinion.limitations),
                " ".join(answer.answer for answer in output.opinion.answers),
            ]
        )
        for output in department_outputs
    ).lower()
    if any(term in all_text for term in ("缺", "missing", "不足", "ctg", "胎监")):
        conflict_types.append("evidence_insufficiency")
    if any(term in all_text for term in ("鉴别", "倾向", "诊断", "gdm", "pe", "子痫前期", "妊娠期糖尿病")):
        conflict_types.append("diagnosis_conflict")
    if any(term in all_text for term in ("观察", "随访", "继续妊娠")) and any(
        term in all_text for term in ("转诊", "立即", "终止妊娠", "急诊", "住院", "干预")
    ):
        conflict_types.append("management_conflict")
    if any(term in all_text for term in ("母体", "孕妇", "胎儿", "胎龄", "成熟度", "早产", "分娩时机")):
        conflict_types.append("maternal_fetal_tradeoff")

    if not conflict_types:
        conflict_types.append("management_conflict")
    return list(dict.fromkeys(conflict_types))


def _conflict_query_focus(conflict_type: str) -> str:
    mapping = {
        "risk_level_conflict": "风险等级冲突：检索妊娠高危风险分层、high/medium 判定依据，以及多科室证据对齐原则。",
        "diagnosis_conflict": "诊断冲突：检索 GDM、PE/子痫前期、胎儿生长受限等鉴别诊断和证据标注原则。",
        "management_conflict": "管理冲突：检索继续观察、立即转诊、住院干预或终止妊娠之间的风险收益评估原则。",
        "evidence_insufficiency": "证据不足：检索 CTG、实验室、超声、生命体征等关键缺失资料下的补充检查建议。",
        "maternal_fetal_tradeoff": "母胎权衡：检索母体安全风险、胎儿成熟度、孕周和分娩时机的 MDT 权衡原则。",
    }
    return mapping.get(conflict_type, "MDT 观点差异：检索产科多学科诊断、风险分层和管理建议协调原则。")


def _final_conflict_queries(
    *,
    case_brief: CaseBrief,
    department_outputs: list[DepartmentOutput],
    max_queries: int,
) -> list[str]:
    if len(department_outputs) < 2:
        return []

    risk_levels = {
        output.opinion.risk_level
        for output in department_outputs
        if output.opinion.risk_level != "unknown"
    }
    views = [_department_view(output) for output in department_outputs if output.opinion]
    if not views:
        return []

    conflict_types = _detect_final_conflict_types(department_outputs)
    if len(risk_levels) > 1 and "risk_level_conflict" not in conflict_types:
        conflict_types.insert(0, "risk_level_conflict")

    queries: list[str] = []
    for conflict_type in conflict_types:
        query = (
            f"用户请求：{case_brief.user_request}。病例关注点：{case_brief.chief_concern}。"
            f"关键信号：{'；'.join(case_brief.key_signals[:8])}。"
            f"冲突类型：{conflict_type}。检索重点：{_conflict_query_focus(conflict_type)}"
            f"各科室意见：{' || '.join(views)}。"
            "请检索相关医学知识，用于协调产科 MDT 在诊断、风险分层、治疗建议、补充检查或母胎风险收益权衡上的不一致。"
        )
        queries.append(_short_text(query, max_chars=1200))
        if len(queries) >= max_queries:
            break
    return list(dict.fromkeys(queries))[:max_queries]

    # 第一版用保守规则：风险等级不一致时一定查；否则也针对多科室治疗/诊断建议差异做一次协调检索。
    conflict_hint = "各科室风险等级不一致" if len(risk_levels) > 1 else "各科室诊断、治疗或随访建议可能存在侧重点差异"
    query = (
        f"用户请求：{case_brief.user_request}。病例关注点：{case_brief.chief_concern}。"
        f"关键信号：{'；'.join(case_brief.key_signals[:8])}。"
        f"MDT观点差异：{conflict_hint}。"
        f"各科室意见：{' || '.join(views)}。"
        "请检索相关医学知识，用于协调产科MDT各科室在诊断、风险分层、治疗建议或随访建议上的不一致。"
    )
    return [_short_text(query, max_chars=1200)][:max_queries]


async def build_final_conflict_rag_evidence(
    *,
    case_brief: CaseBrief,
    department_outputs: list[DepartmentOutput],
    client: RagClient | None = None,
) -> tuple[list[EvidenceItem], dict[str, Any], dict[str, Any]]:
    max_queries = _env_int("MDT_RAG_MAX_FINAL_QUERIES", 1)
    top_k = _env_int("MDT_RAG_TOP_K", 3)
    max_doc_chars = _env_int("MDT_RAG_LOG_MAX_DOC_CHARS", 1500)
    log_full_docs = _env_bool("MDT_RAG_LOG_FULL_DOCS", False)
    enabled = rag_enabled()
    trace: dict[str, Any] = {
        "enabled": enabled,
        "stage": "final_conflict_rag",
        "calls": [],
        "errors": [],
        "error": "",
    }
    summary: dict[str, Any] = {
        "enabled": enabled,
        "queries": [],
        "context": "",
        "result_count": 0,
        "error": "",
    }
    if not enabled:
        return [], trace, summary

    queries = _final_conflict_queries(
        case_brief=case_brief,
        department_outputs=department_outputs,
        max_queries=max_queries,
    )
    summary["queries"] = list(queries)
    if not queries:
        return [], trace, summary

    rag_client = client or RagClient(top_k=top_k)
    result = await rag_client.retrieve(queries, num_to_retrieve=top_k)
    response_for_log = (
        result["response"] if log_full_docs else _compact_response(result["response"], max_doc_chars=max_doc_chars)
    )

    evidence_items: list[EvidenceItem] = []
    evidence_ids: list[str] = []
    for index, (query_index, doc_index, doc) in enumerate(_flatten_docs(result["docs_per_query"]), start=1):
        query = queries[query_index] if query_index < len(queries) else ""
        evidence_id = f"rag_kg_final_conflict_{index:03d}"
        item = EvidenceItem(
            evidence_id=evidence_id,
            evidence_type="rag_kg",
            summary=_short_text(doc, max_chars=600),
            content={
                "query": query,
                "doc": doc,
                "query_index": query_index,
                "doc_index": doc_index,
                "stage": "final_conflict_rag",
            },
            source_path="rag_service:/rag/retrieve stage=final_conflict_rag",
            keywords=["final_conflict_rag", query],
        )
        evidence_items.append(item)
        evidence_ids.append(evidence_id)

    call = _rag_call_trace(
        stage="final_conflict_rag",
        queries=queries,
        top_k=top_k,
        result=result,
        evidence_ids=evidence_ids,
        response_for_log=response_for_log,
    )
    _append_trace_call(trace, call)
    if result["error"]:
        summary["error"] = result["error"]
    summary["result_count"] = _trace_result_count(trace)
    summary["context"] = "\n".join(item.summary for item in evidence_items)[:8000]
    return evidence_items, trace, summary


def _final_answer_queries(
    *,
    case_brief: CaseBrief,
    department_outputs: list[DepartmentOutput],
    resolved_conflicts: dict[str, Any] | None,
    max_queries: int,
) -> list[str]:
    if max_queries <= 0:
        return []
    views = [_department_view(output) for output in department_outputs if output.opinion]
    implications = []
    if isinstance(resolved_conflicts, dict):
        implications = [str(item) for item in resolved_conflicts.get("answer_implications") or [] if str(item).strip()]
    query = (
        f"用户请求：{case_brief.user_request}。病例关注点：{case_brief.chief_concern}。"
        f"关键信号：{'；'.join(case_brief.key_signals[:8])}。"
        f"MDT 仲裁后回答影响：{'；'.join(implications[:8])}。"
        f"各科室意见摘要：{' || '.join(views[:5])}。"
        "请检索相关通用医学原则，用于组织最终面向用户的解释、治疗/随访建议和补充检查建议。"
        "不要引入病例中不存在的患者事实，不要推翻 MDT 仲裁结论。"
    )
    return [_short_text(query, max_chars=1200)][:max_queries]


async def build_final_answer_rag_evidence(
    *,
    case_brief: CaseBrief,
    department_outputs: list[DepartmentOutput],
    resolved_conflicts: dict[str, Any] | None = None,
    client: RagClient | None = None,
) -> tuple[list[EvidenceItem], dict[str, Any], dict[str, Any]]:
    max_queries = _env_int("MDT_RAG_MAX_FINAL_ANSWER_QUERIES", 1)
    top_k = _env_int("MDT_RAG_TOP_K", 3)
    max_doc_chars = _env_int("MDT_RAG_LOG_MAX_DOC_CHARS", 1500)
    log_full_docs = _env_bool("MDT_RAG_LOG_FULL_DOCS", False)
    enabled = rag_enabled()
    trace: dict[str, Any] = {
        "enabled": enabled,
        "stage": "final_answer_rag",
        "calls": [],
        "errors": [],
        "error": "",
    }
    summary: dict[str, Any] = {
        "enabled": enabled,
        "queries": [],
        "context": "",
        "result_count": 0,
        "error": "",
    }
    if not enabled:
        return [], trace, summary

    queries = _final_answer_queries(
        case_brief=case_brief,
        department_outputs=department_outputs,
        resolved_conflicts=resolved_conflicts,
        max_queries=max_queries,
    )
    summary["queries"] = list(queries)
    if not queries:
        return [], trace, summary

    rag_client = client or RagClient(top_k=top_k)
    result = await rag_client.retrieve(queries, num_to_retrieve=top_k)
    response_for_log = (
        result["response"] if log_full_docs else _compact_response(result["response"], max_doc_chars=max_doc_chars)
    )

    evidence_items: list[EvidenceItem] = []
    evidence_ids: list[str] = []
    for index, (query_index, doc_index, doc) in enumerate(_flatten_docs(result["docs_per_query"]), start=1):
        query = queries[query_index] if query_index < len(queries) else ""
        evidence_id = f"rag_kg_final_answer_{index:03d}"
        item = EvidenceItem(
            evidence_id=evidence_id,
            evidence_type="rag_kg",
            summary=_short_text(doc, max_chars=600),
            content={
                "query": query,
                "doc": doc,
                "query_index": query_index,
                "doc_index": doc_index,
                "stage": "final_answer_rag",
            },
            source_path="rag_service:/rag/retrieve stage=final_answer_rag",
            keywords=["final_answer_rag", query],
        )
        evidence_items.append(item)
        evidence_ids.append(evidence_id)

    call = _rag_call_trace(
        stage="final_answer_rag",
        queries=queries,
        top_k=top_k,
        result=result,
        evidence_ids=evidence_ids,
        response_for_log=response_for_log,
    )
    _append_trace_call(trace, call)
    if result["error"]:
        summary["error"] = result["error"]
    summary["result_count"] = _trace_result_count(trace)
    summary["context"] = "\n".join(item.summary for item in evidence_items)[:8000]
    return evidence_items, trace, summary

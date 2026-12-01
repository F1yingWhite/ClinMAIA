"""LLM-backed clinical text helpers (LactMed safety/risk & lab-report interpretation)."""

from __future__ import annotations

import asyncio
import difflib
import importlib
import ipaddress
import json
import os
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

LACTMED_SAFETY_SYSTEM_PROMPT = """你是一名专业的母胎医学专家和临床药师。
请根据提供的 LactMed 数据库检索结果，为用户查询的药物生成哺乳期用药安全评估报告。
只输出合法 JSON：
{
  "drug_evaluations": [
    {
      "queried_name": "用户查询的药物名称",
      "matched_name": "数据库匹配到的药物标准名（未找到则为空）",
      "is_found": true,
      "safety_summary": "哺乳期安全用药总结",
      "contraindications": ["禁忌或注意事项1"]
    }
  ],
  "overall_advice": "整体综合用药建议"
}"""

LACTMED_RISK_SYSTEM_PROMPT = """你是一名母胎医学专家和临床药师。
请根据 LactMed 数据库文本和 Hale 哺乳期危险度分级标准（L1-L5），评估药物风险等级。
只输出合法 JSON：
{
  "evaluations": [
    {
      "queried_name": "用户查询的名称",
      "matched_name": "匹配到的标准名",
      "is_found": true,
      "lactmed_summary": "LactMed文本核心内容总结（50字内）",
      "estimated_risk_level": "L1 / L2 / L3 / L4 / L5 / Unknown",
      "reasoning": "结合文本说明评定依据"
    }
  ],
  "overall_advice": "综合临床建议"
}"""

LAB_REPORT_SYSTEM_PROMPT = """你是一名经验丰富的临床医生。请根据患者临床背景和检验/检查记录，生成结构化综合医学解读报告。
只输出合法 JSON：
{
  "overall_status": "critical/abnormal/normal",
  "key_abnormalities": [
    {"item_name": "项目名称", "value": "结果", "trend": "high/low/positive/critical/abnormal", "clinical_significance": "临床意义"}
  ],
  "interpretation_summary": {
    "blood_routine": "血常规相关解读；无相关记录时写未提供相关记录",
    "biochemistry": "生化相关解读；无相关记录时写未提供相关记录",
    "urine_or_stool": "尿便相关解读；无相关记录时写未提供相关记录",
    "imaging_or_exam": "影像或其他检查解读；无相关记录时写未提供相关记录",
    "comprehensive_conclusion": "综合结论，150-300字"
  },
  "recommendations": ["建议1", "建议2"]
}"""

_LAB_FIELD_ALIASES = {
    "报告单名称": "report_name",
    "报告名称": "report_name",
    "检验类别": "report_name",
    "检查类别": "report_name",
    "项目名称": "item_name",
    "检验项目": "item_name",
    "检查项目": "item_name",
    "结果": "result",
    "检验结果": "result",
    "检查结果": "result",
    "单位": "unit",
    "参考区间": "reference_range",
    "参考范围": "reference_range",
    "异常提示": "abnormal_flag",
    "异常标志": "abnormal_flag",
    "采样时间": "sample_time",
    "报告时间": "report_time",
    "类别": "category",
}


def _env_first(*names: str, default: str = "") -> str:
    for name in names:
        value = os.environ.get(name)
        if value is not None and value.strip():
            return value.strip()
    return default


def _lactmed_records_path() -> Path | None:
    raw = _env_first("CLINMAIA_LACTMED_RECORDS_PATH", "LACTMED_RECORDS_PATH")
    return Path(raw).expanduser() if raw else None


def _load_lactmed_records() -> list[dict[str, Any]]:
    path = _lactmed_records_path()
    if path is None or not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def _search_drugs(query: str, records: list[dict[str, Any]], top_k: int = 1, min_score: float = 0.7) -> list[tuple[float, dict[str, Any]]]:
    normalized = query.lower().strip()
    results: list[tuple[float, dict[str, Any]]] = []
    for item in records:
        drug_name = str(item.get("drug_name") or "").lower()
        aliases = [str(a).lower() for a in item.get("aliases", []) if a]
        name_score = difflib.SequenceMatcher(None, normalized, drug_name).ratio()
        alias_score = max((difflib.SequenceMatcher(None, normalized, alias).ratio() for alias in aliases), default=0.0)
        contains_score = 0.85 if (normalized in drug_name or any(normalized in alias for alias in aliases)) else 0.0
        final_score = max(name_score, alias_score, contains_score)
        if final_score >= min_score:
            results.append((final_score, item))
    results.sort(key=lambda pair: pair[0], reverse=True)
    return results[:top_k]


def _is_loopback_endpoint(base_url: str) -> bool:
    parsed = urlsplit(base_url.strip())
    hostname = (parsed.hostname or "").strip().lower()
    if hostname in {"localhost", "127.0.0.1", "::1"}:
        return True
    try:
        return bool(ipaddress.ip_address(hostname).is_loopback)
    except ValueError:
        return False


def _validate_llm_base_url(base_url: str) -> None:
    if _is_loopback_endpoint(base_url):
        return
    allow_remote = os.environ.get("CLINMAIA_ALLOW_REMOTE_LLM", "").strip().lower() in {"1", "true", "yes", "on"}
    if not allow_remote:
        raise PermissionError(
            f"Refusing to send clinical text to non-loopback LLM endpoint {base_url!r}; "
            "set CLINMAIA_ALLOW_REMOTE_LLM=1 to explicitly authorize remote endpoints."
        )


def _call_openai_chat_sync(messages: list[dict[str, str]], *, max_tokens: int = 2000) -> str:
    try:
        openai_mod = importlib.import_module("openai")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "The 'openai' package is required for LLM-assisted text interpretation tasks. "
            "Install optional dependencies with: uv sync --extra agent"
        ) from exc

    base_url = _env_first(
        "CLINMAIA_LLM_BASE_URL",
        "MDT_WORKER_VLLM_BASE_URL",
        "OPENAI_BASE_URL",
        default="http://127.0.0.1:28082/v1",
    )
    _validate_llm_base_url(base_url)
    api_key = _env_first(
        "CLINMAIA_LLM_API_KEY",
        "MDT_WORKER_VLLM_API_KEY",
        "OPENAI_API_KEY",
        default="EMPTY",
    )
    model = _env_first(
        "CLINMAIA_LLM_MODEL",
        "MDT_WORKER_VLLM_MODEL",
        "OPENAI_MODEL",
        default="qwen3.5-9b",
    )
    client: Any = openai_mod.OpenAI(api_key=api_key, base_url=base_url, timeout=120.0)
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.1,
        max_tokens=max_tokens,
    )
    return str(response.choices[0].message.content or "")


async def _call_openai_json(system_prompt: str, user_prompt: str, *, max_tokens: int = 2000) -> dict[str, Any]:
    raw = await asyncio.to_thread(
        _call_openai_chat_sync,
        [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
        max_tokens=max_tokens,
    )
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        match = re.search(r"(\{[\s\S]*\})", cleaned)
        if match:
            try:
                parsed = json.loads(match.group(1))
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass
    return {"raw_response": raw}


def _clean_text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _build_lactmed_prompt(drug_names: list[str], search_results: dict[str, dict[str, Any] | None]) -> str:
    lines = ["以下是检索到的 LactMed 药物参考信息：", "=" * 40]
    for drug in drug_names:
        matched = search_results.get(drug)
        lines.append(f"\n【查询药物】: {drug}")
        if matched:
            lines.append(f"- 标准名: {matched.get('drug_name', '')}")
            lines.append(f"- 临床摘要: {matched.get('summary', '')}")
        else:
            lines.append("- 检索结果: 未检索到记录（可配置 CLINMAIA_LACTMED_RECORDS_PATH 提供本地 LactMed JSON）")
    lines.append("=" * 40)
    return "\n".join(lines)


async def lactation_drug_safety(arguments: dict[str, Any]) -> dict[str, Any]:
    """Retrieve LactMed drug safety evidence and synthesize maternal-fetal advice (task5_1)."""
    drug_names = [str(name).strip() for name in arguments.get("drug_names", []) if str(name).strip()]
    if not drug_names:
        return {"taskInput": arguments, "modelEvaluation": "", "suggestion": {"error": "drug_names must be non-empty"}}

    records = _load_lactmed_records()
    search_results = {
        drug: (matches[0][1] if (matches := _search_drugs(drug, records, top_k=1)) else None) for drug in drug_names
    }
    user_prompt = _build_lactmed_prompt(drug_names, search_results)
    try:
        report = await _call_openai_json(LACTMED_SAFETY_SYSTEM_PROMPT, user_prompt)
    except Exception as exc:
        report = {
            "drug_evaluations": [
                {
                    "queried_name": drug,
                    "matched_name": (search_results[drug] or {}).get("drug_name", ""),
                    "is_found": bool(search_results[drug]),
                    "safety_summary": (search_results[drug] or {}).get("summary", "数据库中暂无该药物数据。"),
                    "contraindications": [f"LLM 分析暂不可用：{exc}"],
                }
                for drug in drug_names
            ],
            "overall_advice": f"LLM 分析暂不可用：{exc}",
        }

    evals = report.get("drug_evaluations", []) if isinstance(report.get("drug_evaluations"), list) else []
    eval_lines = [
        f"{idx}. 查询药物：{_clean_text(item.get('queried_name'))}；匹配名称：{_clean_text(item.get('matched_name')) or '未匹配'}。"
        for idx, item in enumerate(evals, start=1)
        if isinstance(item, dict)
    ]
    if overall := _clean_text(report.get("overall_advice")):
        eval_lines.append(f"整体建议：{overall}")

    sections = []
    for item in evals:
        if not isinstance(item, dict):
            continue
        title = _clean_text(item.get("queried_name")) or "Unknown"
        summary = _clean_text(item.get("safety_summary")) or "暂无数据。"
        contras = item.get("contraindications", [])
        contra_text = "；".join(_clean_text(v) for v in contras if _clean_text(v)) if isinstance(contras, list) else _clean_text(contras)
        sections.append(f"{title}\n安全性总结：{summary}\n禁忌或注意事项：{contra_text or '无明确提示'}")

    return {
        "taskInput": arguments,
        "modelEvaluation": "\n".join(eval_lines) or "未获得有效检索结果。",
        "suggestion": "\n\n".join(sections) or _clean_text(report.get("raw_response")) or "建议咨询临床药师。",
    }


async def evaluate_lactation_risk_level(arguments: dict[str, Any]) -> dict[str, Any]:
    """Estimate Hale L1-L5 lactation risk levels from LactMed summaries (task8_2)."""
    drug_names = [str(name).strip() for name in arguments.get("drug_names", []) if str(name).strip()]
    if not drug_names:
        return {"error": "drug_names must be non-empty"}

    records = _load_lactmed_records()
    search_results = {
        drug: (matches[0][1] if (matches := _search_drugs(drug, records, top_k=1)) else None) for drug in drug_names
    }
    user_prompt = _build_lactmed_prompt(drug_names, search_results)
    try:
        report = await _call_openai_json(LACTMED_RISK_SYSTEM_PROMPT, user_prompt)
    except Exception as exc:
        report = {
            "evaluations": [
                {
                    "queried_name": drug,
                    "matched_name": (search_results[drug] or {}).get("drug_name"),
                    "is_found": bool(search_results[drug]),
                    "lactmed_summary": (search_results[drug] or {}).get("summary", ""),
                    "estimated_risk_level": "Unknown",
                    "reasoning": f"LLM 定级暂不可用：{exc}",
                }
                for drug in drug_names
            ],
            "overall_advice": "建议人工结合 LactMed 摘要复核哺乳期用药风险。",
        }

    evals = report.get("evaluations", []) if isinstance(report.get("evaluations"), list) else []
    eval_lines = [
        f"{idx}. 查询药物：{_clean_text(item.get('queried_name'))}；预估 Hale 风险等级：{_clean_text(item.get('estimated_risk_level')) or 'Unknown'}。"
        for idx, item in enumerate(evals, start=1)
        if isinstance(item, dict)
    ]
    suggestion_parts = []
    for item in evals:
        if not isinstance(item, dict):
            continue
        title = _clean_text(item.get("queried_name")) or "Unknown"
        parts = [p for p in (_clean_text(item.get("lactmed_summary")), _clean_text(item.get("reasoning"))) if p]
        if parts:
            suggestion_parts.append(f"{title}\n" + "\n".join(parts))
    if advice := _clean_text(report.get("overall_advice")):
        suggestion_parts.append(f"综合建议\n{advice}")

    return {
        "taskInput": {"drug_names": {"description": "查询药物列表", "value": drug_names}},
        "modelEvaluation": "\n".join(eval_lines) or "未获得有效风险等级评估结果。",
        "suggestion": "\n\n".join(suggestion_parts) or "建议人工复核原始记录。",
    }


async def interpret_excel_lab_report(arguments: dict[str, Any]) -> dict[str, Any]:
    """Interpret structured laboratory/examination records with optional clinical context (task25_1)."""
    raw_records = arguments.get("records") or arguments.get("lab_records") or arguments.get("exam_records")
    if not isinstance(raw_records, list) or not raw_records:
        raise ValueError("records must be a non-empty list of laboratory/exam items")

    normalized_records: list[dict[str, Any]] = []
    for item in raw_records:
        if not isinstance(item, dict):
            raise ValueError("every entry in records must be a JSON object")
        norm = {_LAB_FIELD_ALIASES.get(str(k), str(k)): v for k, v in item.items()}
        if "item_name" not in norm or "result" not in norm:
            raise ValueError("each record must contain 'item_name' and 'result'")
        normalized_records.append(norm)

    patient_id = arguments.get("patient_id") or arguments.get("patid")
    clinical_context = _clean_text(arguments.get("clinical_context"))
    # Never include caller patient identifiers in prompts dispatched to the LLM.
    lines = ["=== 临床背景 ===", clinical_context or "未提供详细临床背景。", "", "=== 检验/检查记录 ==="]
    for rec in normalized_records:
        lines.append(
            " | ".join(
                [
                    _clean_text(rec.get("report_name")) or "未分类报告",
                    _clean_text(rec.get("item_name")),
                    _clean_text(rec.get("result")),
                    _clean_text(rec.get("unit")),
                    _clean_text(rec.get("reference_range")),
                    _clean_text(rec.get("abnormal_flag")),
                ]
            )
        )

    interpretation = await _call_openai_json(LAB_REPORT_SYSTEM_PROMPT, "\n".join(lines), max_tokens=3000)
    summary = interpretation.get("interpretation_summary", {})
    if not isinstance(summary, dict):
        summary = {}
    recommendations = interpretation.get("recommendations", [])
    suggestion = (
        "\n".join(f"{i}. {item}" for i, item in enumerate(recommendations, start=1))
        if isinstance(recommendations, list) and recommendations
        else _clean_text(recommendations) or "建议结合临床由医生复核检验检查结果。"
    )
    eval_lines = [
        f"患者标识：{patient_id or '未提供'}。",
        f"记录数量：{len(normalized_records)} 条。",
        f"综合状态：{interpretation.get('overall_status', 'unknown')}。",
        f"综合结论：{summary.get('comprehensive_conclusion', '未生成综合结论')}。",
    ]
    return {
        "taskInput": {
            "patient_id": patient_id,
            "clinical_context": clinical_context,
            "records": normalized_records,
        },
        "modelEvaluation": "\n".join(eval_lines),
        "suggestion": suggestion,
    }

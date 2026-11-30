from __future__ import annotations

import asyncio
import json
import os
import re
from typing import Any

from .adapters.inference_8020_client import ModelTaskRegistryError, RegistryInferenceClient
from .clinical_context import brief_view, evidence_view
from .config import AgentConfig, ToolSpec
from .http_client import UnifiedInferenceClient
from .llm_utils import MAIN_PROMPT_MAX_CHARS, ask_llm_json, compact_json, prompt_json
from .prediction_tools import (
    opinion_tool_view,
    predict,
    prompt_evidence,
    specs as prediction_specs,
    task_id as prediction_task_id,
)
from .schemas import (
    CaseBrief,
    ConsultRequest,
    DepartmentOpinion,
    DepartmentOutput,
    EvidenceItem,
    EvidenceQuery,
    EvidenceRequest,
    QuestionAnswer,
    ToolCallPlan,
    ToolCallResult,
)
from .tool_argument_mapper import refine_tool_plan, task_is_applicable
from .tool_output_validation import validate_single_label_output

AGENT_EVIDENCE_HINTS = {
    "maternal_medicine": {
        "types": ["labs", "vitals", "medication", "general"],
        "keywords": [
            "OGTT",
            "HbA1c",
            "血糖",
            "血压",
            "尿蛋白",
            "孕周",
            "营养",
            "感染",
            "免疫",
            "血栓",
            "D-二聚体",
            "眼底",
        ],
    },
    "fetal_medicine": {
        "types": ["ultrasound", "mri", "genetics", "general"],
        "keywords": [
            "超声",
            "MRI",
            "胎儿",
            "胎盘",
            "头围",
            "羊水",
            "脐带",
            "脐动脉",
            "FGR",
            "NIPT",
            "NIPT-PLUS",
            "CMA",
            "CNV",
            "WES",
            "VCF",
            "ClinVar",
            "HPO",
            "variant",
            "染色体",
            "遗传",
        ],
    },
    "general_obstetrics": {
        "types": ["ctg", "delivery", "vitals", "labs", "ultrasound", "general"],
        "keywords": ["CTG", "胎心", "宫缩", "宫口", "宫颈", "产程", "分娩方式", "出血", "休克", "酸中毒", "剖宫产"],
    },
    "neonatology": {
        "types": ["neonate", "delivery", "medication", "labs", "general"],
        "keywords": ["新生儿", "Apgar", "窒息", "胆红素", "黄疸", "呼吸", "生长", "哺乳", "用药"],
    },
}


DEFAULT_TOOL_TIMEOUTS = {
    "cv": float(os.environ.get("MDT_CV_TOOL_TIMEOUT", "180")),
    "text": float(os.environ.get("MDT_TEXT_TOOL_TIMEOUT", "180")),
    "time_series": float(os.environ.get("MDT_TIME_SERIES_TOOL_TIMEOUT", "90")),
    "genetics": float(os.environ.get("MDT_GENETIC_TOOL_TIMEOUT", "180")),
}

TASK_TIMEOUTS = {
    "task2_1_gdm_ogtt_eval": float(os.environ.get("MDT_GDM_TOOL_TIMEOUT", "120")),
    "task3_1_immune_infection_label": float(os.environ.get("MDT_LORA_TOOL_TIMEOUT", "180")),
    "task4_1_maternal_thrombosis_risk": float(os.environ.get("MDT_LORA_TOOL_TIMEOUT", "180")),
    "task8_1_neonatal_feeding_labels": float(os.environ.get("MDT_LORA_TOOL_TIMEOUT", "180")),
    "task8_1_lactation_labels": float(os.environ.get("MDT_LORA_TOOL_TIMEOUT", "180")),
    "task8_1_preterm_gut_labels": float(os.environ.get("MDT_LORA_TOOL_TIMEOUT", "180")),
    "task5_1_lactation_drug_safety": float(os.environ.get("MDT_LACTATION_TOOL_TIMEOUT", "120")),
}


def _merge_evidence_items(
    primary: list[EvidenceItem],
    supplemental: list[EvidenceItem],
) -> list[EvidenceItem]:
    merged: list[EvidenceItem] = []
    seen: set[tuple[str, str]] = set()
    for item in list(primary) + list(supplemental):
        key = (item.evidence_id, item.source_path)
        if key in seen:
            continue
        seen.add(key)
        merged.append(item)
    return merged


class MdtDepartmentAgent:
    async def reflect_once(self, **kwargs: Any) -> DepartmentOutput:
        """Reflect on the supplied conflicts once using the base model, not LoRA."""
        from .department_reflection import reflect_department

        if kwargs["department"].agent_id != self.config.agent_id:
            raise ValueError("reflection department does not match agent")
        return await reflect_department(**kwargs)

    def __init__(
        self,
        config: AgentConfig,
        *,
        client: UnifiedInferenceClient | None = None,
        registry_client: RegistryInferenceClient | None = None,
    ) -> None:
        self.config = config
        self.client = client or UnifiedInferenceClient()
        self.registry_client = registry_client or RegistryInferenceClient()
        self._tool_by_name: dict[str, ToolSpec] = {}
        for tool in config.tools:
            self._tool_by_name[tool.task_name] = tool
            for alias in tool.aliases:
                self._tool_by_name[alias] = tool

    @property
    def agent_id(self) -> str:
        return self.config.agent_id

    @property
    def department_name(self) -> str:
        return self.config.department_name

    def list_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "task_name": tool.task_name,
                "modality": tool.modality,
                "aliases": list(tool.aliases),
                "description": tool.description,
            }
            for tool in self.config.tools
        ]

    def can_call(self, task_or_alias: str) -> bool:
        return task_or_alias in self._tool_by_name

    def resolve_tool(self, task_or_alias: str) -> ToolSpec:
        try:
            return self._tool_by_name[task_or_alias]
        except KeyError as exc:
            raise KeyError(f"{self.department_name} cannot call tool/task: {task_or_alias}") from exc

    def call_tool(
        self,
        task_or_alias: str,
        sample: dict[str, Any],
        *,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        tool = self.resolve_tool(task_or_alias)
        call_timeout = timeout or self._tool_timeout(tool)
        registry_task_id = self._registry_task_id_for_tool(tool)
        if prediction_task_id(tool.task_name):
            result = asyncio.run(predict(tool.task_name, sample, self.agent_id)).model_dump()
        elif registry_task_id:
            result = self.registry_client.invoke_model_task(
                registry_task_id,
                sample,
                requested_by_agent=self.agent_id,
                timeout=call_timeout,
            ).model_dump()
        else:
            result = self.client.predict(tool.task_name, sample, timeout=call_timeout)
        return {
            "agent_id": self.agent_id,
            "department_name": self.department_name,
            "requested_task": task_or_alias,
            "task_name": tool.task_name,
            "modality": tool.modality,
            "result": result,
        }

    def _tool_timeout(self, tool: ToolSpec) -> float:
        return TASK_TIMEOUTS.get(tool.task_name) or DEFAULT_TOOL_TIMEOUTS.get(tool.modality, self.client.timeout)

    def _registry_task_id_for_tool(self, tool: ToolSpec) -> str | None:
        for candidate in (tool.task_name, *tool.aliases):
            try:
                return self.registry_client.registry.get(candidate).task_id
            except ModelTaskRegistryError:
                continue
        return None

    def _is_registry_model_task(self, task_or_alias: str) -> bool:
        try:
            tool = self.resolve_tool(task_or_alias)
        except KeyError:
            try:
                self.registry_client.registry.get(task_or_alias)
            except ModelTaskRegistryError:
                return False
            return True
        return self._registry_task_id_for_tool(tool) is not None

    def call_tools(
        self,
        requests: list[dict[str, Any]],
        *,
        timeout: float | None = None,
        continue_on_error: bool = True,
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for item in requests:
            task_name = str(item.get("task_name") or item.get("tool_name") or "")
            sample = item.get("sample", item.get("arguments", {}))
            try:
                if not isinstance(sample, dict):
                    raise TypeError("sample must be a JSON object")
                results.append(self.call_tool(task_name, sample, timeout=timeout))
            except Exception as exc:
                if not continue_on_error:
                    raise
                results.append(
                    {
                        "agent_id": self.agent_id,
                        "department_name": self.department_name,
                        "requested_task": task_name,
                        "status": "failed",
                        "error": str(exc),
                    }
                )
        return results

    async def run(
        self,
        *,
        case_brief: CaseBrief,
        clinical_questions: list[str],
        evidence_loader: Any,
        evidence_refs: list[str] | None = None,
        extra_evidence_items: list[EvidenceItem] | None = None,
        max_evidence_items: int = 20,
    ) -> DepartmentOutput:
        evidence_items = await self._load_relevant_evidence(
            case_brief=case_brief,
            clinical_questions=clinical_questions,
            evidence_loader=evidence_loader,
            evidence_refs=evidence_refs or [],
            max_evidence_items=max_evidence_items,
        )
        for tid in case_brief.available_prediction_tasks:
            spec = prediction_specs()[tid]
            if spec["specialty_id"] == self.agent_id:
                extra = await self._load_tool_evidence(
                    case_id=case_brief.case_id, task_name=spec["tool_name"], evidence_loader=evidence_loader
                )
                evidence_items = _merge_evidence_items(evidence_items, extra)
        if extra_evidence_items:
            evidence_items = list(evidence_items) + list(extra_evidence_items)
        tool_plan = await self._build_tool_plan(case_brief, clinical_questions, evidence_items, evidence_loader)
        tool_results = await self._execute_tool_plan(tool_plan)
        opinion, consult_requests = await self._build_department_opinion(
            case_brief,
            clinical_questions,
            evidence_items,
            tool_results,
        )
        evidence_requests = self._build_evidence_requests(
            case_brief=case_brief,
            clinical_questions=clinical_questions,
            tool_plan=tool_plan,
            tool_results=tool_results,
            opinion=opinion,
        )
        return DepartmentOutput(
            agent_id=self.agent_id,
            department_name=self.department_name,
            clinical_questions=clinical_questions,
            evidence_items=evidence_items,
            tool_plan=tool_plan,
            tool_results=tool_results,
            opinion=opinion,
            consult_requests=consult_requests,
            evidence_requests=evidence_requests,
        )

    async def _load_relevant_evidence(
        self,
        *,
        case_brief: CaseBrief,
        clinical_questions: list[str],
        evidence_loader: Any,
        evidence_refs: list[str],
        max_evidence_items: int,
    ) -> list[EvidenceItem]:
        hints = AGENT_EVIDENCE_HINTS.get(self.agent_id, {})
        query = EvidenceQuery(
            case_id=case_brief.case_id,
            evidence_types=list(hints.get("types", [])),
            keywords=list(dict.fromkeys(list(hints.get("keywords", [])) + clinical_questions)),
            refs=evidence_refs,
            include_related=True,
            subjects={
                "maternal_medicine": ["mother", "unknown"],
                "fetal_medicine": ["fetus", "mother", "unknown"],
                "neonatology": ["neonate", "unknown"],
            }.get(self.agent_id, []),
            max_items=max_evidence_items,
            reason=f"{self.department_name} 回答本科室临床问题时按需加载证据",
        )
        result = evidence_loader.query(query)
        if asyncio.iscoroutine(result):
            result = await result
        items = list(result)
        if items or not query.keywords:
            return items

        fallback_query = query.model_copy(
            update={"keywords": [], "reason": f"{query.reason}；关键词未命中，按证据类型回退"}
        )
        fallback_result = evidence_loader.query(fallback_query)
        if asyncio.iscoroutine(fallback_result):
            fallback_result = await fallback_result
        return list(fallback_result)

    async def _build_tool_plan(
        self,
        case_brief: CaseBrief,
        clinical_questions: list[str],
        evidence_items: list[EvidenceItem],
        evidence_loader: Any,
    ) -> list[ToolCallPlan]:
        fallback = self._fallback_tool_plan(case_brief, clinical_questions, evidence_items)
        messages = [
            {
                "role": "system",
                "content": (
                    "你是一个科室 Agent 的工具选择器。你只能从本科室工具白名单中选择工具，不能选择其他科室工具。"
                    "根据病例摘要、临床问题和已加载证据，只选择最多3个不同工具及理由。参数由程序从证据映射，不输出arguments，不枚举所有证据ID。"
                    "如果证据不足，请将 input_status 设为 missing_input，并列出 missing_information。"
                    '不要输出最终诊断。输出必须是合法 JSON，格式为 {"tool_plan": [...]}。'
                ),
            },
            {
                "role": "user",
                "content": prompt_json(
                    {
                        "agent": self.public_dict(),
                        "case_brief": brief_view(case_brief),
                        "clinical_questions": clinical_questions,
                        "evidence_items": [
                            evidence_view(item, planning=True)
                            for item in evidence_items
                            if item.evidence_type != "rag_kg"
                        ],
                        "output_schema": {
                            "tool_plan": [
                                {
                                    "task_name": "必须来自本科室 tools.task_name",
                                    "reason": "选择理由",
                                    "input_status": "ready | missing_input | not_relevant",
                                    "missing_information": ["缺失字段"],
                                }
                            ]
                        },
                    },
                    max_chars=MAIN_PROMPT_MAX_CHARS,
                ),
            },
        ]
        parsed = await ask_llm_json(
            messages,
            max_tokens=3072,
            fallback={"tool_plan": [item.model_dump() for item in fallback]},
            operation="department.plan_tools",
            telemetry_metadata={"agent_id": self.agent_id},
            model_name=os.environ.get("MDT_BASE_LLM_MODEL_NAME", "qwen3.5-9b"),
        )
        raw_plan = parsed.get("tool_plan", [])
        if not isinstance(raw_plan, list):
            return fallback

        allowed = {tool.task_name for tool in self.config.tools}
        plan: list[ToolCallPlan] = []
        for item in raw_plan:
            if not isinstance(item, dict):
                continue
            task_name = str(item.get("task_name") or "")
            if task_name not in allowed:
                continue
            try:
                if any(existing.task_name == task_name for existing in plan):
                    continue
                plan.append(ToolCallPlan.model_validate({**item, "arguments": {}}))
                if len(plan) >= 3:
                    break
            except Exception:
                continue
        plan = [
            item
            for item in plan
            if task_is_applicable(
                item.task_name,
                case_brief=case_brief,
                clinical_questions=clinical_questions,
                evidence_items=evidence_items,
            )
        ]
        if "tool_plan" not in parsed:
            plan = fallback
        for tid in case_brief.available_prediction_tasks:
            spec = prediction_specs()[tid]
            if (
                spec["specialty_id"] == self.agent_id
                and tid.lower() in case_brief.user_request.lower()
                and not any(p.task_name == spec["tool_name"] for p in plan)
            ):
                plan = plan[:2] + [
                    ToolCallPlan(task_name=spec["tool_name"], reason="用户明确请求该预测任务且提供原生输入")
                ]
        refined: list[ToolCallPlan] = []
        for item in plan:
            tool_evidence_items = await self._load_tool_evidence(
                case_id=case_brief.case_id,
                task_name=item.task_name,
                evidence_loader=evidence_loader,
            )
            refined.append(
                refine_tool_plan(
                    item,
                    case_brief=case_brief,
                    clinical_questions=clinical_questions,
                    evidence_items=_merge_evidence_items(evidence_items, tool_evidence_items),
                )
            )
        return refined

    async def _load_tool_evidence(
        self,
        *,
        case_id: str,
        task_name: str,
        evidence_loader: Any,
    ) -> list[EvidenceItem]:
        tid = prediction_task_id(task_name)
        if tid and hasattr(evidence_loader, "get_item"):
            try:
                item = evidence_loader.get_item(case_id, "prediction_input_" + tid.lower().replace("-", "_"))
                if asyncio.iscoroutine(item):
                    item = await item
                return [item]
            except KeyError:
                return []
        if not hasattr(evidence_loader, "slice_for_tool"):
            return []
        result = evidence_loader.slice_for_tool(case_id, task_name, max_items=40)
        if asyncio.iscoroutine(result):
            result = await result
        return list(result or [])

    def _fallback_tool_plan(
        self,
        case_brief: CaseBrief,
        clinical_questions: list[str],
        evidence_items: list[EvidenceItem],
    ) -> list[ToolCallPlan]:
        text = compact_json(
            {
                "brief": brief_view(case_brief),
                "questions": clinical_questions,
                "evidence": [prompt_evidence(item) for item in evidence_items if item.evidence_type != "rag_kg"],
            },
            max_chars=MAIN_PROMPT_MAX_CHARS,
        ).lower()
        selected: list[ToolCallPlan] = []
        for tool in self.config.tools:
            if not task_is_applicable(
                tool.task_name,
                case_brief=case_brief,
                clinical_questions=clinical_questions,
                evidence_items=evidence_items,
            ):
                continue
            haystack = f"{tool.task_name} {' '.join(tool.aliases)} {tool.description}".lower()
            matched = any(token in text for token in haystack.replace("_", " ").split() if len(token) >= 3)
            if matched or any(keyword.lower() in text for keyword in tool.description.split("、")):
                selected.append(
                    ToolCallPlan(
                        task_name=tool.task_name,
                        reason="规则 fallback 根据临床问题和证据关键词选择",
                        arguments={
                            "case_brief": brief_view(case_brief),
                            "clinical_questions": clinical_questions,
                            "evidence_items": [prompt_evidence(item) for item in evidence_items],
                        },
                        input_status="ready",
                    )
                )
        selected.sort(
            key=lambda item: sum(
                1
                for token in (
                    f"{item.task_name} {self.resolve_tool(item.task_name).description}".lower()
                    .replace("_", " ")
                    .split()
                )
                if len(token) >= 3 and token in text
            ),
            reverse=True,
        )
        return selected[:3]

    async def _execute_tool_plan(self, tool_plan: list[ToolCallPlan]) -> list[ToolCallResult]:
        results: list[ToolCallResult] = []
        for item in tool_plan:
            if item.input_status != "ready":
                results.append(
                    ToolCallResult(
                        task_name=item.task_name,
                        status="skipped",
                        arguments=item.arguments,
                        reason=item.reason,
                        missing_information=item.missing_information,
                    )
                )
                continue
            if not item.arguments:
                results.append(
                    ToolCallResult(
                        task_name=item.task_name,
                        status="skipped",
                        reason="empty tool arguments",
                        missing_information=["工具入参为空"],
                    )
                )
                continue
            try:
                tool = self.resolve_tool(item.task_name)
                registry_task_id = self._registry_task_id_for_tool(tool)
                if prediction_task_id(item.task_name):
                    result = await predict(item.task_name, item.arguments, self.agent_id)
                    results.append(
                        ToolCallResult(
                            task_name=item.task_name,
                            status="success"
                            if result.status == "success"
                            else "skipped"
                            if result.status in {"skipped", "missing_input"}
                            else "failed",
                            result=result.model_dump(),
                            arguments=item.arguments,
                            reason=item.reason,
                            error=result.error,
                            input_evidence_refs=item.input_evidence_refs,
                            missing_information=result.missing_fields,
                        )
                    )
                elif registry_task_id:
                    results.append(await self._execute_registry_model_task(item, registry_task_id))
                else:
                    response = await asyncio.to_thread(
                        self.call_tool,
                        item.task_name,
                        item.arguments,
                        timeout=self._tool_timeout(self.resolve_tool(item.task_name)),
                    )
                    results.append(
                        ToolCallResult(
                            task_name=item.task_name,
                            status="success",
                            arguments=item.arguments,
                            result=response.get("result"),
                            reason=item.reason,
                        )
                    )
            except Exception as exc:
                results.append(
                    ToolCallResult(
                        task_name=item.task_name,
                        status="failed",
                        arguments=item.arguments,
                        error=str(exc),
                        reason=item.reason,
                    )
                )
        refs_by_task = {item.task_name: item.input_evidence_refs for item in tool_plan}
        for result in results:
            result.input_evidence_refs = list(refs_by_task.get(result.task_name, []))
        return results

    async def _execute_registry_model_task(self, item: ToolCallPlan, registry_task_id: str) -> ToolCallResult:
        model_result = await asyncio.to_thread(
            self.registry_client.invoke_model_task,
            registry_task_id,
            item.arguments,
            requested_by_agent=self.agent_id,
            input_refs=list(item.input_evidence_refs),
            timeout=self._tool_timeout(self.resolve_tool(item.task_name)),
            required_fields_prevalidated=True,
        )
        raw_tool_output = model_result.output
        output_audit = None
        if model_result.status == "success":
            validated, output_audit, validation_error = validate_single_label_output(model_result.output)
            if validation_error:
                model_result.status = "failed"
                model_result.error = validation_error
            else:
                model_result.output = validated
                model_result.output_summary = compact_json(validated, max_chars=6000)
        from typing import Literal

        status: Literal["success", "failed", "skipped"]
        if model_result.status == "success":
            status = "success"
        elif model_result.status in {"missing_input", "skipped"}:
            status = "skipped"
        else:
            status = "failed"
        return ToolCallResult(
            task_name=item.task_name,
            status=status,
            arguments=item.arguments,
            result={
                **model_result.model_dump(),
                "_raw_tool_output": raw_tool_output,
                "_output_parse_audit": output_audit,
            },
            error=model_result.error,
            reason=item.reason,
            missing_information=list(model_result.missing_fields),
        )

    async def _build_department_opinion(
        self,
        case_brief: CaseBrief,
        clinical_questions: list[str],
        evidence_items: list[EvidenceItem],
        tool_results: list[ToolCallResult],
    ) -> tuple[DepartmentOpinion, list[ConsultRequest]]:
        fallback = self._fallback_department_opinion(
            tool_results,
            clinical_questions=clinical_questions,
            evidence_items=evidence_items,
        )
        messages = [
            {
                "role": "system",
                "content": (
                    "你是指定科室的 MDT 会诊 Agent。请只基于病例摘要、已加载证据和本科室工具结果形成本科室意见。"
                    "evidence_type=rag_kg 的证据是外部医学知识参考，不是本患者病例事实；不得把 RAG 中未在病例出现的症状、检查或诊断当成本患者事实。"
                    "输出时请区分病例内证据、工具结果和外部知识参考。"
                    "预测工具output是固定模型预测，引用时不得改写类别、置信度或数值；可以解释依据和限制，但不能把预测写成已经发生的患者事实。"
                    "你的核心任务是逐项回答 Planner 分配给本科室的 clinical_questions；每个回答都必须服务于 case_brief.user_request。"
                    "不能只复述检索到的证据或工具状态；必须给出本科室结论、依据和与用户请求相关的建议。"
                    "如果用户请求是出院诊断、治疗建议、随访建议等，answer 必须明确给出本科室相关诊断/建议/依据。"
                    "如果某个 clinical_question 证据不足，必须在对应 answer 中说明缺失信息。"
                    "你可以提出请求其他科室协作的 consult_requests，但不能直接调用其他科室。"
                    '输出必须是合法 JSON，格式为 {"opinion": {...}, "consult_requests": [...]}。'
                    "opinion.answers 必须按question_id逐项覆盖clinical_questions，不复述问题全文；每项最多列5个实际采用的证据ID，禁止枚举不存在的ID；risk_level只能为high、medium、low、unknown。"
                    "opinion.confidence 必须为0到100的JSON数值，不能用等级、字符串或百分号；表示对本科室本次综合判断的未校准自评把握程度，不是疾病发生概率。"
                    "confidence 必须综合病例证据完整性、证据一致性和工具结果填写，不能复制示例值；预测工具输出的confidence仍引用原值，不用本科室confidence覆盖工具预测confidence。"
                ),
            },
            {
                "role": "user",
                "content": prompt_json(
                    {
                        "agent": self.public_dict(),
                        "case_brief": brief_view(case_brief),
                        "user_request": case_brief.user_request,
                        "clinical_questions": clinical_questions,
                        "question_ids": {f"Q{i + 1}": q for i, q in enumerate(clinical_questions)},
                        "answer_requirements": [
                            "直接回答 clinical_question，且必须服务于 user_request。",
                            "不要把“当前检索到哪些证据”当作答案主体。",
                            "工具失败或缺入参只能写入 limitations，不要作为拒绝回答的主答案。",
                        ],
                        "evidence_items": [
                            prompt_evidence(item) for item in evidence_items if item.evidence_type != "rag_kg"
                        ],
                        "rag_guidance": [
                            prompt_evidence(item) for item in evidence_items if item.evidence_type == "rag_kg"
                        ],
                        "tool_results": [opinion_tool_view(item) for item in tool_results],
                        "output_schema": {
                            "opinion": {
                                "risk_level": "high | medium | low | unknown",
                                "confidence": "0到100的JSON数值，本次综合判断的自评把握度",
                                "answers": [
                                    {
                                        "question_id": "Q1、Q2等，与question_ids对应",
                                        "answer": "本科室对该问题的回答",
                                        "evidence_refs": ["使用到的 evidence_id，可为空"],
                                    }
                                ],
                                "summary": "本科室综合摘要",
                                "recommendations": ["本科室建议"],
                                "limitations": ["证据局限或缺失信息"],
                            },
                            "consult_requests": [
                                {
                                    "to_agent": "目标 agent_id",
                                    "priority": "high | medium | low",
                                    "reason": "为什么需要协作",
                                    "clinical_questions": ["请求对方科室回答的问题"],
                                    "evidence_refs": ["相关 evidence_id"],
                                }
                            ],
                        },
                        "available_consult_targets": [
                            "maternal_medicine",
                            "fetal_medicine",
                            "general_obstetrics",
                            "neonatology",
                        ],
                    },
                    max_chars=MAIN_PROMPT_MAX_CHARS,
                ),
            },
        ]
        parsed = await ask_llm_json(
            messages,
            max_tokens=3072,
            fallback={
                "opinion": fallback.model_dump(),
                "consult_requests": [],
            },
            operation="department.synthesize_opinion",
            telemetry_metadata={"agent_id": self.agent_id},
            model_name=os.environ.get("MDT_BASE_LLM_MODEL_NAME", "qwen3.5-9b"),
        )
        from .opinion_validation import validate_answer_coverage, validate_opinion

        opinion = validate_opinion(parsed.get("opinion"), fallback)
        opinion = validate_answer_coverage(opinion, clinical_questions)
        opinion = self._ensure_question_answers(opinion, clinical_questions, evidence_items)
        if opinion.generation_status != "model":
            opinion.output_validation.update(fallback_used=True)
            opinion.output_validation["coverage_issues"] = list(opinion.quality_issues)

        consults: list[ConsultRequest] = []
        for item in parsed.get("consult_requests") or []:
            if not isinstance(item, dict):
                continue
            payload = {"from_agent": self.agent_id, **item}
            if payload.get("to_agent") == self.agent_id:
                continue
            try:
                consults.append(ConsultRequest.model_validate(payload))
            except Exception:
                continue
        return opinion, consults

    def _ensure_question_answers(
        self,
        opinion: DepartmentOpinion,
        clinical_questions: list[str],
        evidence_items: list[EvidenceItem],
    ) -> DepartmentOpinion:
        by_question = {item.question: item for item in opinion.answers}
        for index, question in enumerate(clinical_questions, 1):
            match = next((a for a in opinion.answers if a.question_id == f"Q{index}"), None)
            if match is not None:
                by_question[question] = match.model_copy(update={"question": question})
        evidence_refs = [item.evidence_id for item in evidence_items[:5]]
        answers: list[QuestionAnswer] = []
        for question in clinical_questions:
            if (
                question in by_question
                and by_question[question].answer
                and not self._is_low_value_answer(by_question[question].answer)
            ):
                answers.append(by_question[question])
            else:
                opinion.generation_status = "partial_fallback" if opinion.generation_status == "model" else "fallback"
                opinion.quality_issues.append("missing_or_unusable_answer: " + question)
                answers.append(
                    QuestionAnswer(
                        question=question,
                        answer=self._fallback_answer_for_question(
                            question,
                            opinion,
                            evidence_items,
                        ),
                        evidence_refs=evidence_refs,
                    )
                )
        opinion.answers = answers
        return opinion

    def _is_low_value_answer(self, answer: str) -> bool:
        text = str(answer or "").strip()
        return not text or any(
            marker in text for marker in ("本科室可确认的相关问题包括", "本科室已围绕用户请求形成本科室意见")
        )

    def _fallback_answer_for_question(
        self,
        question: str,
        opinion: DepartmentOpinion,
        evidence_items: list[EvidenceItem],
    ) -> str:
        if opinion.summary and not self._is_low_value_answer(opinion.summary):
            base = opinion.summary
        else:
            base = self._request_oriented_fallback_answer(question, evidence_items)
        if self._looks_like_discharge_request(question):
            return base
        return f"针对“{question}”，{base}"

    def _request_oriented_fallback_answer(
        self,
        question: str,
        evidence_items: list[EvidenceItem],
    ) -> str:
        if self._looks_like_discharge_request(question):
            return self._fallback_discharge_treatment_answer(evidence_items)

        facts = [item for item in evidence_items if item.evidence_type != "rag_kg"]
        if not facts:
            return "当前没有可引用的病例事实，无法可靠回答该问题；需补充相应原始观察。"
        snippets = [f"{item.evidence_id}: {item.summary}" for item in facts[:3]]
        return "可核验的病例资料：" + "；".join(snippets) + "。专业分析未通过输出校验，本条仅整理事实，需人工复核。"

    def _fallback_discharge_treatment_answer(self, evidence_items: list[EvidenceItem]) -> str:
        evidence_text = self._evidence_text(evidence_items)
        diagnoses: list[str] = []
        recommendations: list[str] = []

        if self.agent_id == "maternal_medicine":
            diagnoses = self._present_terms(
                evidence_text,
                [
                    ("重度子痫前期/妊娠期高血压疾病", ("重度子痫前期", "血压升高")),
                    ("妊娠期糖代谢异常", ("妊娠期糖尿病", "OGTT", "血糖", "HbA1c")),
                    ("感染/免疫相关疾病风险", ("感染", "免疫", "TORCH", "ANA", "CRP")),
                    ("血栓风险需复核", ("血栓", "D-二聚体")),
                    ("胎儿生长受限", ("胎儿生长受限", "FGR")),
                    ("剖宫产术后状态", ("子宫下段剖宫产", "剖宫产")),
                    ("试管婴儿妊娠状态", ("试管婴儿",)),
                ],
            )
            recommendations = [
                "产后继续监测血压，按医嘱调整降压药，警惕头痛、眼花、上腹痛等子痫前期预警症状",
                "复查血糖、尿蛋白、血常规、肝肾功能和凝血功能，评估母体疾病恢复情况",
                "围绕低出生体重/胎儿生长受限安排产后母婴随访和营养评估",
            ]
        elif self.agent_id == "fetal_medicine":
            diagnoses = self._present_terms(
                evidence_text,
                [
                    ("胎儿染色体异常/性染色体异常风险", ("胎儿染色体异常", "NIPT", "CMA", "47,XXX", "45,X")),
                    ("胎儿生长受限", ("胎儿生长受限", "FGR")),
                    ("胎盘或脐带/脐动脉异常风险", ("胎盘", "脐动脉", "S/D", "球拍状胎盘")),
                    ("胎位异常", ("胎位异常", "臀位", "横位")),
                ],
            )
            recommendations = [
                "将产前影像、胎盘/脐血流和遗传筛查异常作为出院记录的重要风险依据，注明检查来源和不确定性",
                "建议遗传咨询，必要时结合新生儿表型和后续检测结果复核染色体异常相关诊断",
                "对胎儿生长受限、胎盘/脐血流异常相关问题安排产后及儿科随访",
            ]
        elif self.agent_id == "general_obstetrics":
            diagnoses = self._present_terms(
                evidence_text,
                [
                    ("子宫下段剖宫产术后状态", ("子宫下段剖宫产", "剖宫产")),
                    ("产后出血风险需复核", ("产后出血", "出血")),
                    ("产程/分娩方式相关问题", ("产程", "宫口", "分娩方式", "顺转剖")),
                    ("胎心监护或胎儿酸中毒风险需复核", ("CTG", "胎监", "酸中毒", "晚期减速")),
                ],
            )
            recommendations = [
                "出院诊断中应体现实际分娩方式和术后状态",
                "若原始记录无产后出血、休克或严重胎儿窘迫证据，不建议仅因工具缺失而追加急性产时诊断",
                "术后关注切口、恶露、贫血和感染风险，按剖宫产术后常规随访",
            ]
        elif self.agent_id == "neonatology":
            diagnoses = self._present_terms(
                evidence_text,
                [
                    ("早产儿/低出生体重儿", ("低出生体重", "1590", "早产")),
                    ("新生儿呼吸窘迫综合征或呼吸问题", ("呼吸窘迫", "RDS", "呼吸")),
                    ("新生儿颅内出血风险或诊断", ("颅内出血",)),
                    ("新生儿贫血", ("新生儿贫血",)),
                    ("黄疸/胆红素随访需求", ("黄疸", "胆红素")),
                ],
            )
            recommendations = [
                "新生儿侧重点记录呼吸、体重、黄疸、贫血及颅内出血相关问题，并与新生儿科出院小结一致",
                "安排体重增长、喂养耐受、胆红素和神经系统随访；如仍住新生儿科，应以其专科出院诊断为准",
                "母亲产后关注乳量、哺乳衔接、切口恢复和血压复查",
            ]

        if not diagnoses:
            diagnoses = ["本科室未从已加载证据中确认可直接写入出院主诊断的专科诊断"]
        return (
            "本科室建议关注的出院诊断/问题为："
            + "、".join(diagnoses)
            + "。治疗和随访建议："
            + "；".join(recommendations)
            + "。"
        )

    @staticmethod
    def _looks_like_discharge_request(question: str) -> bool:
        text = str(question or "")
        return "出院" in text or "discharge" in text.lower()

    @staticmethod
    def _evidence_text(evidence_items: list[EvidenceItem]) -> str:
        # Local rule scanning is not an LLM input and must not fail its prompt budget.
        return json.dumps(
            [item.model_dump() for item in evidence_items if item.evidence_type != "rag_kg"],
            ensure_ascii=False,
            default=str,
        )

    @staticmethod
    def _present_terms(text: str, candidates: list[tuple[str, tuple[str, ...]]]) -> list[str]:
        present: list[str] = []
        for label, markers in candidates:
            if any(marker and marker in text for marker in markers):
                present.append(label)
        return present

    def _fallback_department_opinion(
        self,
        tool_results: list[ToolCallResult],
        *,
        clinical_questions: list[str],
        evidence_items: list[EvidenceItem],
    ) -> DepartmentOpinion:
        missing = [
            f"{item.task_name}: {', '.join(item.missing_information)}"
            for item in tool_results
            if item.status == "skipped" and item.missing_information
        ]
        failures = [item.task_name for item in tool_results if item.status == "failed"]
        evidence_refs = [item.evidence_id for item in evidence_items[:5]]
        answers = [
            QuestionAnswer(
                question=question,
                answer=self._fallback_answer_for_question(
                    question,
                    DepartmentOpinion(summary=""),
                    evidence_items,
                ),
                evidence_refs=evidence_refs,
            )
            for question in clinical_questions
        ]
        if any(item.answer for item in answers):
            summary = f"{self.department_name} 已围绕用户请求形成本科室意见。"
        else:
            summary = f"{self.department_name} 已完成本科室审阅，但当前可用证据有限。"

        limitations = ["自动化工具结果仅作为辅助证据；工具失败或缺入参不代表本科室无法基于病历作答。"]
        if missing:
            limitations.append("缺失工具入参：" + "；".join(missing[:5]))
        if failures:
            limitations.append("工具执行失败：" + "、".join(failures[:5]))
        return DepartmentOpinion(
            generation_status="fallback",
            quality_issues=["model_opinion_unavailable"],
            risk_level="unknown",
            confidence=None,
            answers=answers,
            summary=summary,
            recommendations=[
                "结合本科室意见、原始病历和工具结果进行人工复核；工具失败或缺入参仅作为证据局限记录，不应替代临床判断。"
            ],
            limitations=limitations,
        )

    @staticmethod
    def _fallback_confidence(
        success: int,
        failed: int,
        skipped: int,
        evidence_items: list[EvidenceItem],
    ) -> str:
        if not evidence_items:
            return "low"
        if success > 0 and failed == 0 and skipped == 0:
            return "high"
        if success > 0 or (evidence_items and failed == 0):
            return "medium"
        return "low"

    def _build_evidence_requests(
        self,
        *,
        case_brief: CaseBrief,
        clinical_questions: list[str],
        tool_plan: list[ToolCallPlan],
        tool_results: list[ToolCallResult],
        opinion: DepartmentOpinion,
    ) -> list[EvidenceRequest]:
        requests: list[EvidenceRequest] = []
        seen: set[tuple[str, str, str]] = set()

        def add_request(
            *,
            suggested_test: str,
            reason: str,
            requested_evidence_type: str = "general",
            priority: str = "medium",
            related_tool: str = "",
            related_question: str = "",
            created_stage: str = "",
        ) -> None:
            suggested = str(suggested_test or "").strip()
            if not suggested:
                return
            evidence_type = requested_evidence_type or self._infer_evidence_type(suggested)
            key = (evidence_type, suggested.lower(), related_tool)
            if key in seen:
                return
            seen.add(key)
            requests.append(
                EvidenceRequest(
                    request_id=f"req_{self.agent_id}_{len(requests) + 1:03d}",
                    case_id=case_brief.case_id,
                    from_agent=self.agent_id,
                    requested_evidence_type=evidence_type,
                    suggested_test=suggested,
                    reason=reason,
                    priority=priority if priority in {"high", "medium", "low"} else "medium",  # type: ignore[arg-type]
                    status="pending",
                    related_question=related_question,
                    related_tool=related_tool,
                    created_stage=created_stage,
                )
            )

        plan_by_tool = {item.task_name: item for item in tool_plan}
        related_question = clinical_questions[0] if clinical_questions else ""
        for plan in tool_plan:
            if plan.input_status != "missing_input" or not plan.missing_information:
                continue
            evidence_type = self._infer_evidence_type(" ".join(plan.missing_information) + " " + plan.task_name)
            for item in plan.missing_information:
                add_request(
                    suggested_test=item,
                    reason=f"{self.department_name} 工具计划 {plan.task_name} 标记输入不足。",
                    requested_evidence_type=evidence_type,
                    related_tool=plan.task_name,
                    related_question=related_question,
                    created_stage="tool_plan_missing_input",
                )

        for result in tool_results:
            missing = [item for item in result.missing_information if item]
            if not missing:
                continue
            _matched_plan = plan_by_tool.get(result.task_name)
            evidence_type = self._infer_evidence_type(" ".join(missing) + " " + result.task_name)
            for item in missing:
                add_request(
                    suggested_test=item,
                    reason=f"{self.department_name} 工具 {result.task_name} 缺少必要输入，无法完整评估。",
                    requested_evidence_type=evidence_type,
                    priority="high" if result.status == "skipped" else "medium",
                    related_tool=result.task_name,
                    related_question=related_question,
                    created_stage="tool_missing_input",
                )

        for limitation in opinion.limitations:
            if not self._looks_like_missing_evidence(limitation):
                continue
            add_request(
                suggested_test=self._suggested_test_from_limitation(limitation),
                reason=f"{self.department_name} 意见提示证据不足：{limitation}",
                requested_evidence_type=self._infer_evidence_type(limitation),
                related_question=clinical_questions[0] if clinical_questions else "",
                created_stage="opinion_limitation",
            )

        return requests

    @staticmethod
    def _looks_like_missing_evidence(value: str) -> bool:
        text = str(value or "").lower()
        return any(marker in text for marker in ("缺", "不足", "missing", "未提供", "未检索", "输入"))

    @staticmethod
    def _suggested_test_from_limitation(value: str) -> str:
        text = str(value or "").strip()
        text = re.sub(r"^缺失[^：:]*[：:]", "", text)
        text = re.sub(r"^证据[^：:]*[：:]", "", text)
        return text[:300] or value

    @staticmethod
    def _infer_evidence_type(value: str) -> str:
        text = str(value or "").lower()
        mapping = [
            ("ctg", ("ctg", "胎监", "胎心", "宫缩")),
            (
                "labs",
                (
                    "lab",
                    "labs",
                    "尿蛋白",
                    "肝功能",
                    "肾功能",
                    "血小板",
                    "platelet",
                    "protein",
                    "alt",
                    "ast",
                    "creatinine",
                    "ogtt",
                    "hba1c",
                ),
            ),
            ("vitals", ("血压", "bp", "sbp", "dbp", "心率", "体温", "vital")),
            ("ultrasound", ("超声", "b超", "脐动脉", "s/d", "胎儿生长", "羊水")),
            ("mri", ("mri", "磁共振")),
            ("genetics", ("nipt", "cma", "染色体", "基因", "karyotype")),
            ("delivery", ("产程", "分娩", "宫口", "出血", "apgar")),
            ("neonate", ("新生儿", "胆红素", "黄疸", "呼吸", "出生体重")),
            ("medication", ("用药", "drug", "medication", "哺乳")),
        ]
        for evidence_type, markers in mapping:
            if any(marker in text for marker in markers):
                return evidence_type
        return "general"

    def public_dict(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "department_name": self.department_name,
            "description": self.config.description,
            "responsibility": self.config.responsibility,
            "tools": self.list_tools(),
        }

from __future__ import annotations

import json
import math
import os
import re
from typing import Any

from .agents import list_agents
from .clinical_context import brief_view
from .coordinator_view import (
    agent_capabilities,
    build_finalize_context,
    department_view,
)
from .llm_utils import (
    MAIN_PROMPT_MAX_CHARS,
    ask_llm_json,
    estimate_message_tokens,
    prompt_json,
)
from .schemas import (
    CaseBrief,
    ConsultRequest,
    CoordinatorAction,
    CoordinatorOutput,
    DepartmentOutput,
    DepartmentPlan,
    MdtConflict,
)

CONFLICT_RESOLUTION_GUIDE: dict[str, dict[str, str]] = {
    "risk_level_conflict": {
        "label": "Risk-level conflict",
        "example": "高危 Agent 判 high，孕期管理判 medium",
        "strategy": "final_conflict_rag + 要求双方证据对齐",
    },
    "diagnosis_conflict": {
        "label": "Diagnosis conflict",
        "example": "一个 Agent 倾向 GDM，一个强调 PE",
        "strategy": "保留鉴别诊断并标注证据",
    },
    "management_conflict": {
        "label": "Management conflict",
        "example": "继续观察 vs 立即转诊",
        "strategy": "风险收益评估",
    },
    "evidence_insufficiency": {
        "label": "Evidence insufficiency",
        "example": "CTG 缺失但产时 Agent 需要",
        "strategy": "生成补充检查建议",
    },
    "maternal_fetal_tradeoff": {
        "label": "Maternal-fetal trade-off",
        "example": "母体风险和胎儿成熟度冲突",
        "strategy": "MDT Arbiter 风险收益权衡",
    },
}


class MdtCoordinatorAgent:
    def __init__(self, *, max_rounds: int = 2) -> None:
        self.max_rounds = max_rounds

    async def review_round(
        self,
        *,
        case_brief: CaseBrief,
        current_plan: list[DepartmentPlan],
        department_outputs: list[DepartmentOutput],
        round_index: int,
    ) -> CoordinatorOutput:
        fallback = self._fallback_review(current_plan, department_outputs, round_index)
        messages = [
            {
                "role": "system",
                "content": (
                    "你是 MDT Coordinator。你负责处理科室 Agent 提出的协作请求、追加会诊、去重合并问题、控制会诊轮次。"
                    "你不能直接调用 tool，不能替科室做专业判断。"
                    "如果需要追加科室，输出 schedule_agent action；如果可以结束，stop=true。"
                    "输出必须是合法 JSON。"
                ),
            },
            {
                "role": "user",
                "content": prompt_json(
                    {
                        "case_brief": brief_view(case_brief),
                        "current_plan": [item.model_dump() for item in current_plan],
                        "department_outputs": [department_view(item) for item in department_outputs],
                        "round_index": round_index,
                        "max_rounds": self.max_rounds,
                        "available_agents": agent_capabilities(list_agents()),
                    },
                    max_chars=MAIN_PROMPT_MAX_CHARS,
                ),
            },
        ]
        review_payload = json.loads(messages[1]["content"])
        target = min(
            int(os.environ.get("MDT_REVIEW_INPUT_TOKENS", "9000")),
            int(os.environ.get("MDT_COORDINATOR_MAX_INPUT_TOKENS", "24000")),
            int(os.environ.get("MDT_COORDINATOR_MAX_MODEL_LEN", "32768")) - 5000 - 512,
        )
        review_compression = {}
        for level in range(4):
            if level:
                review_payload["department_outputs"] = [
                    department_view(item, compression_level=level) for item in department_outputs
                ]
                messages[1]["content"] = prompt_json(review_payload)
            count, exact = estimate_message_tokens(messages, "MDT_COORDINATOR")
            review_compression = {"compression_level": level, "prompt_tokens": count, "token_count_exact": exact}
            if count <= target:
                break
        parsed = await ask_llm_json(
            messages,
            max_tokens=5000,
            fallback=fallback.model_dump(),
            llm_role="coordinator",
            operation="coordinator.review_round",
            telemetry_metadata={"round_index": round_index, "review_context_compression": review_compression},
        )
        return self._coerce_output(parsed, fallback, current_plan)

    async def finalize(
        self,
        *,
        case_brief: CaseBrief,
        planner_output: Any,
        department_outputs: list[DepartmentOutput],
        final_rag_evidence_items: list[Any] | None = None,
        resolved_conflicts: dict[str, Any] | None = None,
        final_answer_rag_evidence_items: list[Any] | None = None,
        consensus_matrix: Any = None,
    ) -> CoordinatorOutput:
        from .final_consistency import apply_consensus_contract

        fallback = CoordinatorOutput(
            stop=True,
            next_actions=[CoordinatorAction(type="finish", reason="MDT 流程完成")],
            final_summary=self._fallback_summary(case_brief, department_outputs),
        )
        system_content = (
            "你是 MDT Coordinator，负责基于各科室输出形成最终 MDT 汇总。"
            "只能基于输入中的病例摘要、科室意见、工具结果和协作请求总结，不要编造检查结果。"
            "final_summary.answer_to_user_request 必须直接回答 user_request，不能写成‘各科室已完成评估’这类流程状态。"
            "如果 user_request 要求出院主诊断和治疗建议，answer_to_user_request 必须包含建议诊断和治疗/随访建议。"
            "你还要作为 MDT Arbiter 识别和处理科室间冲突。"
            "证据不足不是科室意见冲突；仅将真正的意见分歧列入 conflicts，缺失资料列入 evidence_gaps。"
            "resolved_conflicts 是已经完成的仲裁结果，优先级高于重新推断的冲突结论。"
            "结合 resolved_conflicts.answer_implications 中的要求形成具体病例结论，"
            "不要将这些内部指令原文复制或追加到 answer_to_user_request 或 recommendations。"
            "management_conflict 采用仲裁后的首选方案；risk_level_conflict 采用仲裁后的风险等级；"
            "evidence_insufficiency 必须说明结论限制及需要补充的资料。"
            "final_summary.confidence必须为0到100的JSON数值，综合各科证据完整性、一致性、工具结果和未解决问题独立评估；"
            "它表示最终综合判断的未校准自评把握程度，不是患者发生疾病的概率，不对各科confidence做机械平均，不复制示例值。"
            "rag_guidance 是外部医学知识，不是患者病例事实，只能辅助解释和协调。"
            "consensus_matrix 是规则计算结果；cross_department_consensus 只能使用其中明确的 consensus_items，"
            "不得把待核实比较写成共识。输出必须是合法 JSON，stop=true，并包含 final_summary。"
        )
        final_summary_schema = {
            "answer_to_user_request": "直接回应原始请求；无法回答时说明缺失信息",
            "overall_risk_level": "high | medium | low | unknown",
            "confidence": "0到100的JSON数值，最终综合判断的自评把握度",
            "key_findings": ["关键发现"],
            "cross_department_consensus": ["规则矩阵确认的共识"],
            "conflicts": [
                {
                    "conflict_type": "risk_level_conflict | diagnosis_conflict | management_conflict | maternal_fetal_tradeoff | other",
                    "title": "冲突标题",
                    "agents_involved": ["agent_id"],
                    "description": "冲突内容",
                    "evidence_refs": ["证据ID"],
                    "resolution_strategy": "解决策略",
                    "arbiter_decision": "仲裁结论",
                    "follow_up_actions": ["后续动作"],
                }
            ],
            "evidence_gaps": ["缺失资料或结论限制，不作为意见冲突计数"],
            "recommendations": ["建议"],
        }
        target_tokens = max(8000, int(os.environ.get("MDT_FINALIZE_TARGET_INPUT_TOKENS", "12000")))
        max_tokens = max(target_tokens, int(os.environ.get("MDT_FINALIZE_MAX_INPUT_TOKENS", "16000")))
        messages = []
        compression_report: dict[str, Any] = {}
        for compression_level in range(4):
            finalize_context, compression_report = build_finalize_context(
                case_brief=case_brief,
                planner_output=planner_output,
                department_outputs=department_outputs,
                final_rag_evidence_items=final_rag_evidence_items,
                resolved_conflicts=resolved_conflicts,
                final_answer_rag_evidence_items=final_answer_rag_evidence_items,
                consensus_matrix=consensus_matrix,
                compression_level=compression_level,
            )
            finalize_context["context_usage_rules"] = {
                "patient_evidence_index": "患者证据索引；key_values、时间和证据ID可作为病例事实",
                "rag_guidance": "外部医学知识，不是本患者事实，不得覆盖工具预测或仲裁结论",
                "task_predictions": "工具原始预测，必须保持字段和值，不得改写",
                "resolved_conflicts": "规则仲裁结果，最终回答必须遵循",
            }
            if any(item.reflection is not None for item in department_outputs):
                finalize_context["department_reflections"] = [
                    {
                        "agent_id": item.agent_id,
                        **{
                            k: v
                            for k, v in item.reflection.items()
                            if k
                            in {
                                "status",
                                "decision",
                                "changed",
                                "reason",
                                "evidence_refs",
                                "conflict_ids",
                                "unresolved_conflict_ids",
                                "error",
                            }
                        },
                    }
                    for item in department_outputs
                    if item.reflection is not None
                ]
                finalize_context["context_usage_rules"]["department_reflections"] = (
                    "相关专科已各反思一次；department_outputs是更新后意见。继续按原协调机制处理剩余分歧，不再发起反思。"
                )
            if any(item.prediction_revisions for item in department_outputs):
                from .prediction_tools import collect_task_predictions

                finalize_context["revised_task_predictions"] = collect_task_predictions(department_outputs)
                finalize_context["prediction_revisions"] = [
                    revision for item in department_outputs for revision in item.prediction_revisions
                ]
                finalize_context["context_usage_rules"].update(
                    {
                        "rag_guidance": "外部知识不是患者事实，只能辅助基于证据的反思与协调",
                        "task_predictions": "工具原始预测仅用于追溯，不得回填覆盖专科反思后的预测",
                        "revised_task_predictions": "专科反思后的有效预测；最终回答须使用修订结果，剩余分歧由Coordinator综合证据处理",
                    }
                )
            finalize_context["final_summary_schema"] = final_summary_schema
            content = prompt_json(finalize_context, max_chars=MAIN_PROMPT_MAX_CHARS)
            messages = [
                {"role": "system", "content": system_content},
                {"role": "user", "content": content},
            ]
            estimated_tokens, exact_count = estimate_message_tokens(messages, "MDT_COORDINATOR")
            compression_report.update(
                {
                    "compressed_chars": len(content),
                    "estimated_prompt_tokens": estimated_tokens,
                    "token_count_exact": exact_count,
                    "target_input_tokens": target_tokens,
                    "maximum_desired_input_tokens": max_tokens,
                }
            )
            if estimated_tokens <= target_tokens:
                break
        compression_report["target_exceeded"] = compression_report.get("estimated_prompt_tokens", 0) > max_tokens
        finalize_max_tokens = int(os.environ.get("MDT_COORDINATOR_MAX_OUTPUT_TOKENS", "4096"))
        parsed = await ask_llm_json(
            messages,
            max_tokens=finalize_max_tokens,
            fallback=fallback.model_dump(),
            llm_role="coordinator",
            operation="coordinator.finalize",
            telemetry_metadata={"context_compression": compression_report},
        )
        from .opinion_validation import validate_coordinator

        output = validate_coordinator(parsed, fallback, require_final=True)
        output.stop = True
        output.final_summary = self._normalize_final_summary(
            case_brief,
            output.final_summary or parsed.get("final_summary") or parsed,
            fallback.final_summary,
            resolved_conflicts=resolved_conflicts,
        )
        if output.output_validation.get("fallback_used"):
            output.final_summary["confidence"] = None
        output.final_summary = apply_consensus_contract(output.final_summary, consensus_matrix)
        output.final_summary["output_validation"] = output.output_validation
        return CoordinatorOutput.model_validate(output)

    def _coerce_output(
        self,
        parsed: dict[str, Any],
        fallback: CoordinatorOutput,
        current_plan: list[DepartmentPlan],
    ) -> CoordinatorOutput:
        from .opinion_validation import validate_coordinator

        output = validate_coordinator(parsed, fallback)
        valid_agents = {item["agent_id"] for item in list_agents()}
        already = {item.agent_id for item in current_plan}
        actions: list[CoordinatorAction] = []
        for action in output.next_actions:
            if action.type != "schedule_agent":
                actions.append(action)
                continue
            if action.agent_id in valid_agents and action.agent_id not in already:
                actions.append(action)
        output.next_actions = actions
        if not actions and not output.stop:
            output.stop = True
        return CoordinatorOutput.model_validate(output)

    def _fallback_review(
        self,
        current_plan: list[DepartmentPlan],
        department_outputs: list[DepartmentOutput],
        round_index: int,
    ) -> CoordinatorOutput:
        if round_index >= self.max_rounds:
            return CoordinatorOutput(
                stop=True,
                next_actions=[CoordinatorAction(type="finish", reason="达到最大协作轮次")],
            )
        existing = {item.agent_id for item in current_plan}
        seen_pairs: set[tuple[str, str]] = set()
        actions: list[CoordinatorAction] = []
        accepted: list[ConsultRequest] = []
        valid_agents = {item["agent_id"] for item in list_agents()}
        for output in department_outputs:
            for request in output.consult_requests:
                key = (request.from_agent, request.to_agent)
                if key in seen_pairs or request.to_agent in existing or request.to_agent not in valid_agents:
                    continue
                seen_pairs.add(key)
                accepted.append(request)
                actions.append(
                    CoordinatorAction(
                        type="schedule_agent",
                        agent_id=request.to_agent,
                        reason=request.reason,
                        clinical_questions=request.clinical_questions,
                        evidence_refs=request.evidence_refs,
                    )
                )
        return CoordinatorOutput(
            stop=not actions,
            next_actions=actions or [CoordinatorAction(type="finish", reason="无新的有效协作请求")],
            accepted_consults=accepted,
        )

    def _normalize_final_summary(
        self,
        case_brief: CaseBrief,
        final_summary: dict[str, Any],
        fallback_summary: dict[str, Any],
        *,
        resolved_conflicts: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not isinstance(final_summary, dict):
            final_summary = {}

        key_findings = self._as_list(final_summary.get("key_findings"))
        recommendations = self._as_list(final_summary.get("recommendations"))
        consensus = self._as_list(final_summary.get("cross_department_consensus"))
        conflicts = self._as_conflict_list(final_summary.get("conflicts"))

        key_findings.extend(self._as_list(final_summary.get("discharge_diagnosis")))
        key_findings.extend(self._as_list(final_summary.get("diagnosis")))
        key_findings.extend(self._as_list(final_summary.get("assessment")))
        recommendations.extend(self._as_list(final_summary.get("treatment_recommendations")))
        recommendations.extend(self._as_list(final_summary.get("risk_management")))
        recommendations.extend(self._as_list(final_summary.get("management_advice")))

        answer_to_user_request = str(
            final_summary.get("answer_to_user_request")
            or fallback_summary.get("answer_to_user_request")
            or f"已围绕用户请求“{case_brief.user_request or '未提供明确请求'}”完成 MDT 汇总。"
        )
        if self._is_placeholder_answer(answer_to_user_request):
            answer_to_user_request = str(fallback_summary.get("answer_to_user_request") or answer_to_user_request)
        if self._has_unsupported_specific_advice(answer_to_user_request):
            answer_to_user_request = str(fallback_summary.get("answer_to_user_request") or answer_to_user_request)

        normalized = {
            "answer_to_user_request": answer_to_user_request,
            "confidence": self._normalize_confidence(final_summary.get("confidence"))
            if answer_to_user_request == str(final_summary.get("answer_to_user_request") or "")
            else None,
            "overall_risk_level": self._normalize_risk_level(
                final_summary.get("overall_risk_level")
                or final_summary.get("risk_level")
                or fallback_summary.get("overall_risk_level")
            ),
            "key_findings": key_findings or self._as_list(fallback_summary.get("key_findings")),
            "cross_department_consensus": consensus
            or self._as_list(fallback_summary.get("cross_department_consensus")),
            "conflicts": conflicts or self._as_conflict_list(fallback_summary.get("conflicts")),
            "recommendations": self._dedupe_list(
                self._filter_unsupported_specific_advice(
                    recommendations or self._as_list(fallback_summary.get("recommendations"))
                )
            ),
        }
        normalized = self._apply_conflict_implications_to_summary(normalized, resolved_conflicts or {})
        return normalized

    def _apply_conflict_implications_to_summary(
        self,
        final_summary: dict[str, Any],
        resolved_conflicts: dict[str, Any],
    ) -> dict[str, Any]:
        if not isinstance(final_summary, dict) or not isinstance(resolved_conflicts, dict):
            return final_summary
        resolved = [item for item in resolved_conflicts.get("resolved_conflicts") or [] if isinstance(item, dict)]
        implications = self._as_list(resolved_conflicts.get("answer_implications"))

        risk_rank = {"unknown": 0, "low": 1, "medium": 2, "high": 3}
        resolved_risk = "unknown"
        for item in resolved:
            risk = str(item.get("resolved_risk_level") or "").lower()
            if risk_rank.get(risk, 0) > risk_rank.get(resolved_risk, 0):
                resolved_risk = risk
        if resolved_risk != "unknown":
            final_summary["overall_risk_level"] = resolved_risk

        final_summary["conflicts"] = [
            item for item in resolved if item.get("conflict_type") != "evidence_insufficiency"
        ]
        final_summary["evidence_gaps"] = [
            item for item in resolved if item.get("conflict_type") == "evidence_insufficiency"
        ]
        final_summary["conflict_count"] = len(final_summary["conflicts"])
        final_summary["evidence_gap_count"] = len(final_summary["evidence_gaps"])
        final_summary["resolution_details"] = {
            "resolved_conflicts": resolved,
            "answer_implications": implications,
        }
        return final_summary

    @staticmethod
    def _is_placeholder_answer(value: str) -> bool:
        text = str(value or "")
        markers = ("各科室已完成", "完成分工评估", "完成 MDT 汇总", "流程完成")
        return any(marker in text for marker in markers)

    @staticmethod
    def _as_list(value: Any) -> list[str]:
        if value in (None, "", [], {}):
            return []
        if isinstance(value, list):
            return [str(item) for item in value if item not in (None, "", [], {})]
        if isinstance(value, dict):
            return [json_like for json_like in [str(value)] if json_like]
        return [str(value)]

    @classmethod
    def _as_conflict_list(cls, value: Any) -> list[dict[str, Any] | str]:
        if value in (None, "", [], {}):
            return []
        if not isinstance(value, list):
            value = [value]
        conflicts: list[dict[str, Any] | str] = []
        for item in value:
            if item in (None, "", [], {}):
                continue
            if isinstance(item, dict):
                try:
                    conflicts.append(MdtConflict.model_validate(item).model_dump())
                except Exception:
                    conflicts.append(item)
            else:
                conflicts.append(str(item))
        return conflicts

    @staticmethod
    def _has_unsupported_specific_advice(value: str) -> bool:
        text = str(value or "")
        patterns = (
            r"[<>]=?\s*\d+(?:\.\d+)?\s*(?:mg/dl|mmol/l|g/l|iu/l|mmhg)",
            r"(?:MRI|CT(?!G)).*",
        )
        return any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in patterns)

    def _filter_unsupported_specific_advice(self, values: list[str]) -> list[str]:
        return [value for value in values if not self._has_unsupported_specific_advice(value)]

    @staticmethod
    def _dedupe_list(values: list[str]) -> list[str]:
        deduped: list[str] = []
        seen: set[str] = set()
        for value in values:
            text = str(value or "").strip()
            if not text or text in seen:
                continue
            seen.add(text)
            deduped.append(text)
        return deduped

    @staticmethod
    def _normalize_confidence(value: Any) -> float | None:
        if type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 100:
            return float(value)
        return None

    @staticmethod
    def _normalize_risk_level(value: Any) -> str:
        text = str(value or "").strip().lower()
        if text in {"high", "medium", "low", "unknown"}:
            return text
        if any(term in text for term in ("高", "危急", "严重", "critical", "severe")):
            return "high"
        if any(term in text for term in ("中", "异常", "warning", "moderate")):
            return "medium"
        if any(term in text for term in ("低", "稳定", "normal", "low")):
            return "low"
        return "unknown"

    def _fallback_summary(self, case_brief: CaseBrief, department_outputs: list[DepartmentOutput]) -> dict[str, Any]:
        risk_order = {"high": 3, "medium": 2, "low": 1, "unknown": 0}
        overall = "unknown"
        for output in department_outputs:
            if risk_order.get(output.opinion.risk_level, 0) > risk_order.get(overall, 0):
                overall = output.opinion.risk_level
        answer_parts = []
        for output in department_outputs:
            for answer in output.opinion.answers:
                if answer.answer:
                    answer_parts.append(f"{output.department_name} - {answer.question}: {answer.answer}")
        direct_answer = self._build_direct_fallback_answer(case_brief, answer_parts)
        conflicts = self._detect_fallback_conflicts(department_outputs)
        return {
            "answer_to_user_request": direct_answer,
            "confidence": None,
            "overall_risk_level": overall,
            "key_findings": answer_parts
            or [output.opinion.summary for output in department_outputs if output.opinion.summary],
            "cross_department_consensus": [],
            "conflicts": conflicts,
            "recommendations": [
                recommendation for output in department_outputs for recommendation in output.opinion.recommendations
            ],
        }

    def _detect_fallback_conflicts(self, department_outputs: list[DepartmentOutput]) -> list[dict[str, Any]]:
        conflicts: list[MdtConflict] = []
        known_risks = {
            output.opinion.risk_level
            for output in department_outputs
            if output.opinion.risk_level != "unknown"
        }
        if len(known_risks) > 1:
            conflicts.append(
                MdtConflict(
                    conflict_type="risk_level_conflict",
                    title="科室风险等级判断不一致",
                    agents_involved=[output.agent_id for output in department_outputs],
                    description="不同科室给出的 risk_level 不一致："
                    + ", ".join(f"{output.agent_id}={output.opinion.risk_level}" for output in department_outputs),
                    resolution_strategy=CONFLICT_RESOLUTION_GUIDE["risk_level_conflict"]["strategy"],
                    arbiter_decision="按最高风险优先原则处理，并要求各科室回到病例证据、工具结果和 final_conflict_rag 参考证据进行对齐。",
                )
            )

        for output in department_outputs:
            missing = [
                item
                for item in output.opinion.limitations
                if any(marker in item.lower() for marker in ("缺", "missing", "不足", "未检索", "输入"))
            ]
            if missing:
                conflicts.append(
                    MdtConflict(
                        conflict_type="evidence_insufficiency",
                        title=f"{output.department_name} 证据不足",
                        agents_involved=[output.agent_id],
                        description="；".join(missing[:3]),
                        resolution_strategy=CONFLICT_RESOLUTION_GUIDE["evidence_insufficiency"]["strategy"],
                        arbiter_decision="不将缺失信息推断为阴性结果；最终建议中保留补充检查或资料复核要求。",
                        follow_up_actions=["补充缺失检查、原始报告或关键时序资料后复核 MDT 判断"],
                    )
                )

        management_markers = {
            "observe": ("观察", "随访", "复查", "保守", "继续妊娠"),
            "refer": ("转诊", "立即", "急诊", "终止妊娠", "住院", "干预"),
        }
        recommendation_text = {
            output.agent_id: " ".join(
                output.opinion.recommendations + [answer.answer for answer in output.opinion.answers]
            )
            for output in department_outputs
        }
        observe_agents = [
            agent_id
            for agent_id, text in recommendation_text.items()
            if any(marker in text for marker in management_markers["observe"])
        ]
        refer_agents = [
            agent_id
            for agent_id, text in recommendation_text.items()
            if any(marker in text for marker in management_markers["refer"])
        ]
        if observe_agents and refer_agents:
            conflicts.append(
                MdtConflict(
                    conflict_type="management_conflict",
                    title="处置建议存在观察与升级干预差异",
                    agents_involved=sorted(set(observe_agents + refer_agents)),
                    description="部分科室建议观察/随访，部分科室建议转诊、急诊或更积极干预。",
                    resolution_strategy=CONFLICT_RESOLUTION_GUIDE["management_conflict"]["strategy"],
                    arbiter_decision="最终处置应结合母体安全、胎儿风险、孕周/分娩阶段和可获得监测条件做风险收益评估。",
                )
            )

        return [item.model_dump() for item in conflicts]

    def _build_direct_fallback_answer(self, case_brief: CaseBrief, answer_parts: list[str]) -> str:
        request = case_brief.user_request or "病例评估"
        if self._looks_like_discharge_request(request) and answer_parts:
            return self._build_discharge_fallback_answer(request, answer_parts)
        if answer_parts:
            return f"针对用户请求“{request}”，综合各科室意见如下：" + "；".join(answer_parts[:6])
        findings = []
        profile = case_brief.patient_profile or {}
        if case_brief.chief_concern:
            findings.append(f"主要问题：{case_brief.chief_concern}")
        if profile:
            findings.append(f"患者概况：{profile}")
        if findings:
            return f"针对用户请求“{request}”，当前可基于病例摘要给出初步回答：" + "；".join(findings)
        return f"针对用户请求“{request}”，当前资料不足以形成明确回答。"

    def _build_discharge_fallback_answer(self, request: str, answer_parts: list[str]) -> str:
        text = "\n".join(answer_parts)
        diagnoses = self._present_terms(
            text,
            [
                ("重度子痫前期/妊娠期高血压疾病", ("重度子痫前期", "妊娠期高血压")),
                ("胎儿生长受限", ("胎儿生长受限", "FGR")),
                ("胎儿染色体异常/性染色体异常风险", ("胎儿染色体异常", "染色体异常", "NIPT", "CMA")),
                ("胎盘或脐血流异常风险", ("胎盘", "脐动脉", "S/D", "球拍状胎盘")),
                ("胎位异常", ("胎位异常", "臀位", "横位")),
                ("子宫下段剖宫产术后状态", ("子宫下段剖宫产", "剖宫产术后", "剖宫产")),
                ("早产儿/低出生体重儿", ("早产儿", "低出生体重", "1590")),
                ("新生儿呼吸窘迫或呼吸问题", ("新生儿呼吸窘迫", "呼吸窘迫", "RDS")),
                ("新生儿黄疸、贫血或颅内出血随访需求", ("黄疸", "胆红素", "贫血", "颅内出血")),
            ],
        )
        if not diagnoses:
            diagnoses = ["需结合原始病历人工复核后确定正式出院主诊断"]
        recommendations = [
            "产妇侧重血压、尿蛋白、血常规、肝肾功能和凝血功能复查，并按医嘱延续或调整降压等治疗",
            "剖宫产术后关注切口、恶露、感染、贫血和血栓风险，按产科门诊随访",
            "涉及胎儿生长受限、胎盘/脐血流或遗传筛查异常者，建议遗传咨询、影像/儿科随访并在出院记录中注明证据来源",
            "新生儿侧重呼吸、体重增长、喂养耐受、胆红素、贫血和神经系统随访，正式诊断以新生儿科出院小结为准",
        ]
        return (
            f"针对用户请求“{request}”，建议出院主诊断/问题重点考虑："
            + "、".join(diagnoses)
            + "。治疗和随访建议："
            + "；".join(recommendations)
            + "。以上为 MDT 流程基于已加载资料形成的建议，正式出院诊断仍需临床医师结合完整病历复核。"
        )

    @staticmethod
    def _looks_like_discharge_request(request: str) -> bool:
        text = str(request or "")
        return any(marker in text for marker in ("出院", "主诊断", "诊断", "治疗建议", "治疗"))

    @staticmethod
    def _present_terms(text: str, candidates: list[tuple[str, tuple[str, ...]]]) -> list[str]:
        present: list[str] = []
        for label, markers in candidates:
            if any(marker and marker in text for marker in markers):
                present.append(label)
        return present

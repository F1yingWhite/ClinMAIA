from __future__ import annotations

import json
from typing import Any, cast

from .agents import list_agents
from .clinical_context import brief_view
from .config import DEFAULT_AGENT_BY_PHASE, MAX_MDT_AGENTS, candidate_agents_for_phases, normalize_agent_id
from .coordinator_view import agent_capabilities
from .llm_utils import ask_llm_json, prompt_json
from .schemas import CaseBrief, DepartmentPlan, PlannerOutput


class PlannerAgent:
    def __init__(self, *, max_selected_agents: int = MAX_MDT_AGENTS) -> None:
        self.max_selected_agents = max_selected_agents

    async def plan(self, case_brief: CaseBrief, user_request: str = "") -> PlannerOutput:
        candidate_agent_ids = candidate_agents_for_phases(list(case_brief.detected_phases))
        from .prediction_tools import requested_prediction_plans

        candidate_agent_ids |= set(requested_prediction_plans(case_brief))
        fallback = self._fallback_plan(case_brief, user_request, candidate_agent_ids)
        department_capabilities = agent_capabilities(
            [item for item in list_agents() if item["agent_id"] in candidate_agent_ids]
        )
        messages = [
            {
                "role": "system",
                "content": (
                    "你是产科 MDT 初始分诊 Planner。你的职责是根据轻量病例摘要和用户请求，判断需要哪些科室 Agent 参与，"
                    "并为每个科室提出明确、可执行、互不重复的临床问题。"
                    "每个 clinical_question 都必须服务于 user_request，不能只写成该科室的泛化职责。"
                    "例如用户要求出院诊断和治疗建议时，问题应询问本科室对出院诊断、治疗、随访或风险管理的贡献。"
                    "你不能选择具体 tool，不能调用工具，不能输出最终诊断。"
                    "只允许从给定 department_capabilities 中选择科室。"
                    "如果信息不足，应说明缺失信息，不要编造。"
                    "输出必须是合法 JSON，字段为 case_phase、selected_agents、not_selected_agents、reasoning_summary。"
                ),
            },
            {
                "role": "user",
                "content": prompt_json(
                    {
                        "clinical_goal": "选择需要参与 MDT 的科室，并把 user_request 拆成各科室需要回答的目标导向问题。",
                        "user_request": user_request or case_brief.user_request,
                        "case_brief": brief_view(case_brief, stage="planner"),
                        "department_capabilities": department_capabilities,
                        "max_selected_agents": self.max_selected_agents,
                        "output_schema": {
                            "case_phase": "pregnancy | intrapartum | postpartum | neonatal | mixed | unclear",
                            "selected_agents": [
                                {
                                    "agent_id": "科室 agent_id",
                                    "priority": "high | medium | low",
                                    "reason": "为什么需要该科室",
                                    "clinical_questions": ["必须围绕 user_request 的本科室问题，不能是泛化职责描述"],
                                    "evidence_needs": ["labs/vitals/ultrasound/ctg/..."],
                                    "evidence_refs": ["可选，来自 case_brief.evidence_index 的 evidence_id"],
                                }
                            ],
                            "not_selected_agents": [{"agent_id": "未选择科室", "reason": "未选择原因"}],
                            "reasoning_summary": "简短分诊理由",
                        },
                    },
                    max_chars=24000,
                ),
            },
        ]
        parsed = await ask_llm_json(
            messages,
            max_tokens=3072,
            fallback=fallback.model_dump(),
            operation="planner.plan",
        )
        return self._coerce_output(parsed, fallback, candidate_agent_ids)

    def _coerce_output(
        self,
        parsed: dict[str, Any],
        fallback: PlannerOutput,
        candidate_agent_ids: set[str],
    ) -> PlannerOutput:
        try:
            output = PlannerOutput.model_validate(parsed)
        except Exception:
            return fallback
        selected: list[DepartmentPlan] = []
        seen: set[str] = set()
        for item in output.selected_agents:
            agent_id = normalize_agent_id(item.agent_id)
            if agent_id not in candidate_agent_ids or agent_id in seen:
                continue
            seen.add(agent_id)
            selected.append(item.model_copy(update={"agent_id": agent_id}))
            if len(selected) >= self.max_selected_agents:
                break
        return output.model_copy(
            update={
                "case_phase": fallback.case_phase,
                "selected_agents": self._align_questions_to_user_request(
                    selected or fallback.selected_agents,
                    fallback,
                ),
            }
        )

    def _align_questions_to_user_request(
        self,
        selected: list[DepartmentPlan],
        fallback: PlannerOutput,
    ) -> list[DepartmentPlan]:
        aligned: list[DepartmentPlan] = []
        user_request = self._request_from_fallback(fallback)
        for item in selected:
            questions = list(item.clinical_questions or [])
            user_request = self._extract_request_from_question_context(questions) or user_request
            if user_request:
                request_specific = self._request_specific_questions(item.agent_id, user_request)
                if request_specific and self._questions_are_generic(questions):
                    questions = request_specific
                else:
                    questions = [
                        question
                        if user_request in question
                        else f"围绕用户请求“{user_request}”，请从本科室角度回答：{question}"
                        for question in (questions or request_specific or ["请给出本科室对用户请求的判断。"])
                    ]
            aligned.append(item.model_copy(update={"clinical_questions": questions}))
        return aligned

    @staticmethod
    def _questions_are_generic(questions: list[str]) -> bool:
        if not questions:
            return True
        generic_markers = (
            "请给出本科室对用户请求的判断",
            "评估孕期",
            "评估母体",
            "解读产前影像",
            "评估 CTG",
            "评估产后母婴",
            "相关风险",
            "相关问题",
        )
        return all(any(marker in question for marker in generic_markers) for question in questions)

    @staticmethod
    def _request_specific_questions(agent_id: str, user_request: str) -> list[str]:
        request = user_request or ""
        if not any(term in request for term in ("出院", "主诊断", "诊断", "治疗建议", "治疗")):
            return []
        templates = {
            "maternal_medicine": [
                f"围绕用户请求“{request}”，请归纳孕产妇出院主诊断中应包含的母体医学相关诊断，并给出血压、血糖、感染免疫、血栓风险、用药和复查方面的治疗/随访建议。"
            ],
            "fetal_medicine": [
                f"围绕用户请求“{request}”，请说明产前影像、胎盘/脐动脉和遗传结果中哪些异常应写入出院诊断或出院记录，并给出复查、遗传咨询或影像随访建议。"
            ],
            "general_obstetrics": [
                f"围绕用户请求“{request}”，请归纳本次分娩方式、产时/产后急性问题和出血休克风险是否影响出院诊断与治疗建议。"
            ],
            "neonatology": [
                f"围绕用户请求“{request}”，请归纳产后和新生儿相关出院诊断，并给出新生儿呼吸、黄疸、贫血/颅内出血、喂养和生长随访建议。"
            ],
        }
        return templates.get(normalize_agent_id(agent_id), [])

    @staticmethod
    def _request_from_fallback(fallback: PlannerOutput) -> str:
        for item in fallback.selected_agents:
            for question in item.clinical_questions:
                marker = "用户请求“"
                if marker in question and "”" in question.split(marker, 1)[1]:
                    return question.split(marker, 1)[1].split("”", 1)[0]
        return ""

    @staticmethod
    def _extract_request_from_question_context(questions: list[str]) -> str:
        for question in questions:
            marker = "用户请求“"
            if marker in question and "”" in question.split(marker, 1)[1]:
                return question.split(marker, 1)[1].split("”", 1)[0]
        return ""

    def _fallback_plan(
        self,
        case_brief: CaseBrief,
        user_request: str,
        candidate_agent_ids: set[str],
    ) -> PlannerOutput:
        # This is a local keyword scan, not an LLM prompt; retain the whole brief.
        text = json.dumps(
            {
                "request": user_request or case_brief.user_request,
                "brief": case_brief.model_dump(),
            },
            ensure_ascii=False,
        ).lower()
        selected: list[DepartmentPlan] = []
        request_text = user_request or case_brief.user_request

        def add(agent_id: str, priority: str, reason: str, questions: list[str], needs: list[str]) -> None:
            if agent_id not in candidate_agent_ids or any(item.agent_id == agent_id for item in selected):
                return
            selected.append(
                DepartmentPlan(
                    agent_id=agent_id,
                    priority=cast(Any, priority),
                    reason=reason,
                    clinical_questions=[
                        f"围绕用户请求“{request_text}”，请从本科室角度回答：{question}" for question in questions
                    ]
                    if request_text
                    else questions,
                    evidence_needs=needs,
                )
            )

        if any(term in text for term in ("ogtt", "hba1c", "血糖", "血压", "尿蛋白", "营养", "孕期")):
            add(
                "maternal_medicine",
                "high",
                "摘要提示母体医学、血糖、血压或检验解读需求。",
                ["评估母体血糖、血压、营养和常规检验相关风险。"],
                ["labs", "vitals"],
            )
        if any(term in text for term in ("感染", "免疫", "血栓", "d-二聚体", "眼底")):
            add(
                "maternal_medicine",
                "high",
                "摘要提示母体感染免疫、血栓或血管相关高危因素。",
                ["评估母体并发症、感染免疫和血栓风险。"],
                ["labs", "vitals"],
            )
        if any(
            term in text
            for term in ("fgr", "胎儿生长", "脐动脉", "超声", "mri", "胎盘", "头围", "nipt", "cma", "染色体", "遗传")
        ):
            add(
                "fetal_medicine",
                "medium",
                "摘要包含胎儿医学、产前影像、胎盘脐血流或遗传报告信息。",
                ["解读胎儿、胎盘、产前影像和遗传报告相关风险。"],
                ["ultrasound", "mri", "genetics"],
            )
        if any(
            term in text
            for term in ("ctg", "胎监", "胎心", "宫缩", "宫口", "宫颈", "产程", "分娩", "出血", "休克", "酸中毒")
        ):
            add(
                "general_obstetrics",
                "high",
                "摘要提示普通产科、产程或产科急症信息。",
                ["评估 CTG、产程、胎儿缺氧酸中毒和出血休克风险。"],
                ["ctg", "delivery", "vitals"],
            )
        if any(term in text for term in ("新生儿", "黄疸", "胆红素", "呼吸", "apgar", "哺乳", "用药", "生长")):
            add(
                "neonatology",
                "medium",
                "摘要提示新生儿、喂养、黄疸或早期结局管理需求。",
                ["评估新生儿过渡期、喂养、黄疸、窒息和早期结局相关问题。"],
                ["neonate", "medication", "labs"],
            )
        if not selected:
            phase_questions = {
                "pregnancy": "基于现有资料进行孕期风险初筛，并指出缺失信息。",
                "intrapartum": "基于现有资料评估产程和产时风险，并指出缺失信息。",
                "postpartum": "基于现有资料评估产后母婴风险，并指出缺失信息。",
                "neonatal": "基于现有资料评估新生儿风险，并指出缺失信息。",
            }
            for phase in case_brief.detected_phases:
                default_agent_id = DEFAULT_AGENT_BY_PHASE.get(phase)
                if default_agent_id:
                    add(
                        default_agent_id,
                        "medium",
                        f"由 {phase} 阶段默认 Agent 完成基础分诊。",
                        [phase_questions[phase]],
                        [phase],
                    )
        if not selected:
            add(
                "maternal_medicine",
                "medium",
                "信息不足时先由母体医学 Agent 做常规孕产资料初筛。",
                ["基于现有资料进行母体医学风险初筛，并指出缺失信息。"],
                ["general", "labs", "vitals"],
            )
        return PlannerOutput(
            case_phase=case_brief.case_phase,
            selected_agents=selected[: self.max_selected_agents],
            not_selected_agents=[],
            reasoning_summary="规则 fallback 根据病例摘要中的阶段、模态和风险关键词完成初始分诊。",
        )

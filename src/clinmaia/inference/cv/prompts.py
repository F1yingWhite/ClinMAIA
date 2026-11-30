"""Prompt templates and output parsers for the ClinMAIA obstetric imaging VLM tasks."""

from __future__ import annotations

import os
import re
from typing import Any

from .parse_utils import extract_json, strip_model_output

SYSTEM_PROMPT = (
    "You are a medical vision-language assistant. Read the image carefully and "
    "answer the requested task accurately. Output only the final answer in the "
    "requested format."
)

TASK_SYSTEM_PROMPTS: dict[str, str] = {
    "amniotic_fluid_volume": "你是产科超声羊水量分类助手。只依据图像判断一个类别。",
    "umbilical_cord_abnormality": "你是产科超声脐带异常多标签分类助手。脐带绕颈和异常插入相互独立，可同时为阳性。",
    "postpartum_hemorrhage_risk": "你是产时大出血风险二分类助手。只依据分娩前超声预测失血量是否达到 1000 mL。",
}


def system_prompt_for_task(task: str) -> str:
    return TASK_SYSTEM_PROMPTS.get(task, SYSTEM_PROMPT)


ALL_TASKS = (
    "cervix_classification",
    "chest_xray_classification",
    "fetal_plane_classification",
    "fundus_multilabel",
    "fetal_segmentation",
    "fetal_segmentation_ellipse",
    "head_circumference_measurement",
    "nutrition_estimation",
    "ultrasound_report_generation",
    "mri_report_generation",
    "amniotic_fluid_volume",
    "umbilical_cord_abnormality",
    "postpartum_hemorrhage_risk",
)

CLASSIFICATION_TASKS = {
    "cervix_classification",
    "chest_xray_classification",
    "fetal_plane_classification",
    "fundus_multilabel",
    "fetal_segmentation",
    "amniotic_fluid_volume",
}

REPORT_TASKS = {"ultrasound_report_generation"}

PLACENTA_MRI_TYPE_CANDIDATES = "正常, 边缘性前置胎盘, 部分性前置胎盘, 中央性前置胎盘"

REGRESSION_FIELDS: dict[str, list[str]] = {
    "fetal_segmentation_ellipse": ["cx", "cy", "major_axis", "minor_axis", "angle"],
    "nutrition_estimation": ["mass_g", "calories", "fat_g", "carb_g", "protein_g"],
    "head_circumference_measurement": [
        "center_x_px",
        "center_y_px",
        "semi_axis_a_px",
        "semi_axis_b_px",
        "angle_deg",
        "head_circumference_mm",
    ],
    "mri_report_generation": [
        "placenta_type",
        "implant_probability",
        "hemorrhage_probability",
        "myoma_probability",
    ],
    "umbilical_cord_abnormality": ["nuchal_cord", "abnormal_insertion"],
    "postpartum_hemorrhage_risk": ["blood_loss_ge_1000ml"],
}

DEFAULT_CANDIDATES: dict[str, str] = {
    "cervix_classification": "Type_1, Type_2, Type_3",
    "chest_xray_classification": "NORMAL, PNEUMONIA",
    "fetal_plane_classification": (
        "Fetal abdomen, Fetal brain, Fetal femur, Fetal thorax, Maternal cervix, Other"
    ),
    "fundus_multilabel": "N, D, G, C, A, H, M, O",
    "fetal_segmentation": "normal, malignant",
    "amniotic_fluid_volume": "normal, polyhydramnios, oligohydramnios",
}

TASK_MAX_NEW_TOKENS: dict[str, int] = {
    "nutrition_estimation": 128,
    "fetal_segmentation": 64,
    "fetal_segmentation_ellipse": 128,
    "fetal_plane_classification": 64,
    "head_circumference_measurement": 128,
    "cervix_classification": 64,
    "fundus_multilabel": 64,
    "chest_xray_classification": 64,
    "ultrasound_report_generation": 1024,
    "mri_report_generation": 128,
    "amniotic_fluid_volume": 64,
    "umbilical_cord_abnormality": 64,
    "postpartum_hemorrhage_risk": 64,
}

OUTPUT_FORMATS: dict[str, str] = {
    "cervix_classification": '{"label": "<Type_1|Type_2|Type_3>"}',
    "chest_xray_classification": '{"label": "<NORMAL|PNEUMONIA>"}',
    "fetal_plane_classification": (
        '{"label": "<Fetal abdomen|Fetal brain|Fetal femur|Fetal thorax|Maternal cervix|Other>"}'
    ),
    "fundus_multilabel": '{"label": "<N|D|G|C|A|H|M|O>"}',
    "fetal_segmentation": '{"label": "<normal|malignant>"}',
    "fetal_segmentation_ellipse": (
        '{"cx": float, "cy": float, "major_axis": float, "minor_axis": float, "angle": float}'
    ),
    "head_circumference_measurement": (
        '{"center_x_px": float, "center_y_px": float, "semi_axis_a_px": float, '
        '"semi_axis_b_px": float, "angle_deg": float, "head_circumference_mm": float}'
    ),
    "nutrition_estimation": (
        '{"mass_g": float, "calories": float, "fat_g": float, "carb_g": float, "protein_g": float}'
    ),
    "ultrasound_report_generation": "Chinese report with sections:\n所见：...\n结论：...",
    "mri_report_generation": (
        '{"placenta_type": "<正常|边缘性前置胎盘|部分性前置胎盘|中央性前置胎盘>", '
        '"implant_probability": float, "hemorrhage_probability": float, "myoma_probability": float}'
    ),
    "amniotic_fluid_volume": '{"label": "<normal|polyhydramnios|oligohydramnios>"}',
    "umbilical_cord_abnormality": '{"nuchal_cord": <true|false>, "abnormal_insertion": <true|false>}',
    "postpartum_hemorrhage_risk": '{"blood_loss_ge_1000ml": <true|false>}',
}


def _extract_candidates_from_user_text(user_text: str) -> str | None:
    match = re.search(r"候选类别:\s*(.+)", user_text)
    return match.group(1).strip() if match else None


def build_user_prompt(task: str, candidates: str | None = None) -> str:
    if task not in ALL_TASKS:
        raise ValueError(f"Unknown task: {task}. Expected one of {ALL_TASKS}")

    if task == "cervix_classification":
        classes = candidates or DEFAULT_CANDIDATES[task]
        return (
            "任务: cervix_classification\n"
            "解剖/部位: cervix\n"
            "请完成宫颈图像分类：从候选类别中恰好选择一个标签，"
            '只输出 JSON：{"label": "..."}。\n'
            f"候选类别: {classes}"
        )
    if task == "chest_xray_classification":
        classes = candidates or DEFAULT_CANDIDATES[task]
        return (
            "任务: chest_xray_classification\n"
            "解剖/部位: chest\n"
            '请完成图像分类，只输出 JSON：{"label": "..."}。\n'
            f"候选类别: {classes}"
        )
    if task == "fetal_plane_classification":
        classes = candidates or DEFAULT_CANDIDATES[task]
        return (
            "任务: fetal_plane_classification\n"
            "解剖/部位: fetal ultrasound\n"
            "请完成胎儿超声标准切面分类：从候选类别中恰好选择一个标签，"
            '只输出 JSON：{"label": "..."}。\n'
            f"候选类别: {classes}"
        )
    if task == "fundus_multilabel":
        classes = candidates or DEFAULT_CANDIDATES[task]
        return (
            "任务: fundus_multilabel\n"
            "解剖/部位: fundus\n"
            "请完成眼底图像分类：从候选类别中恰好选择一个标签，"
            '只输出 JSON：{"label": "..."}。\n'
            f"候选类别: {classes}"
        )
    if task == "fetal_segmentation_ellipse":
        return (
            "任务: fetal_segmentation\n"
            "请定位胎儿区域，并输出一个紧致椭圆，只输出 JSON："
            '{"cx":...,"cy":...,"major_axis":...,"minor_axis":...,"angle":...}。'
            "cx/cy 为图像像素坐标，major_axis/minor_axis 为完整轴长（像素），"
            "angle 为旋转角度（度）。"
        )
    if task == "fetal_segmentation":
        classes = candidates or DEFAULT_CANDIDATES[task]
        return (
            "任务: fetal_segmentation\n"
            "解剖/部位: fetal ultrasound\n"
            "请根据这张胎儿超声图判断图像类别，从候选类别中恰好选择一个标签，"
            '只输出 JSON：{"label": "..."}。\n'
            f"候选类别: {classes}"
        )
    if task == "head_circumference_measurement":
        return (
            "任务: head_circumference_measurement\n"
            "请测量胎头椭圆，只输出 JSON："
            '{"center_x_px":...,"center_y_px":...,"semi_axis_a_px":...,'
            '"semi_axis_b_px":...,"angle_deg":...,"head_circumference_mm":...}。'
            "椭圆中心与半轴坐标均为图像像素；angle_deg 为角度（度）；"
            "head_circumference_mm 为头围毫米值。"
        )
    if task == "nutrition_estimation":
        return (
            "任务: nutrition_estimation\n"
            "请估计餐盘食物的营养数值，只输出 JSON，字段为 "
            '{"mass_g":...,"calories":...,"fat_g":...,"carb_g":...,"protein_g":...}。'
            "其中 mass_g/fat_g/carb_g/protein_g 单位为克，calories 单位为千卡。"
        )
    if task == "ultrasound_report_generation":
        return (
            "任务: ultrasound_report_generation\n"
            "你是一名母胎医学超声报告生成助手。请根据这张由同一次检查关键帧组成的超声 montage 图，"
            "生成中文超声报告。输出必须包含两个小节：\n"
            "所见：...\n"
            "结论：...\n"
            "不要编造图像中无法支持的内容。"
        )
    if task == "amniotic_fluid_volume":
        return (
            "判断羊水量类别，只能选择 normal、polyhydramnios 或 oligohydramnios。"
            '严格输出 {"label":"<类别>"}，例如 {"label":"normal"}，不要解释。'
        )
    if task == "umbilical_cord_abnormality":
        return (
            "分别判断脐带绕颈和异常插入。严格输出包含 nuchal_cord 和 abnormal_insertion "
            '两个布尔字段的 JSON，例如 {"nuchal_cord":true,"abnormal_insertion":false}，不要解释。'
        )
    if task == "postpartum_hemorrhage_risk":
        return (
            "判断是否存在产时大出血风险。严格输出 "
            '{"blood_loss_ge_1000ml":true} 或 {"blood_loss_ge_1000ml":false}，不要解释。'
        )
    if task == "mri_report_generation":
        mode = os.environ.get("CV_MRI_PROMPT_MODE", "report").strip().lower()
        if mode in {"report", "legacy_report", "text"}:
            return (
                "任务: mri_report_generation\n"
                "你是一名母胎医学 MRI 报告生成助手。请根据这张由同一次检查关键层面组成的 MRI montage 图，"
                "生成中文 MRI 报告。输出必须包含两个小节：\n"
                "所见：...\n"
                "诊断：...\n"
                "不要编造图像中无法支持的内容。"
            )
        return (
            "任务: mri_report_generation\n"
            "解剖/部位: placenta MRI montage\n"
            "请根据胎盘 MRI montage 图预测胎盘类型及表型风险，只输出 JSON："
            '{"placenta_type": "...", "implant_probability": 0.0, '
            '"hemorrhage_probability": 0.0, "myoma_probability": 0.0}。\n'
            f"placenta_type 候选: {PLACENTA_MRI_TYPE_CANDIDATES}。\n"
            "三个 probability 为 0 到 1 的小数，表示对应风险存在的可能性。"
        )
    raise ValueError(f"Unhandled task: {task}")


def build_messages(task: str, candidates: str | None = None) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(task, candidates=candidates)},
    ]


def user_prompt_from_row(row: dict[str, Any]) -> str:
    user = next(item["content"] for item in row["messages"] if item["role"] == "user")
    return str(user).replace("<image>", "").strip()


def candidates_from_row(row: dict[str, Any]) -> str | None:
    return _extract_candidates_from_user_text(user_prompt_from_row(row))


def max_new_tokens_for_task(task: str, default_cap: int = 2048) -> int:
    task_cap = TASK_MAX_NEW_TOKENS.get(task, default_cap)
    return min(task_cap, default_cap) if default_cap > 0 else task_cap


def parse_task_output(task: str, raw_text: str) -> dict[str, Any] | str | None:
    text = strip_model_output(raw_text)
    if not text:
        return None
    if task in REPORT_TASKS:
        return text
    if task == "mri_report_generation" and os.environ.get("CV_MRI_PROMPT_MODE", "report").strip().lower() in {
        "report",
        "legacy_report",
        "text",
    }:
        return text
    fields = REGRESSION_FIELDS.get(task)
    if task in CLASSIFICATION_TASKS:
        fields = ["label"]
    parsed = extract_json(text, fields=fields)
    return parsed if parsed is not None else text

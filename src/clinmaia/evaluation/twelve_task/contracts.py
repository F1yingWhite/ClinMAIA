"""Twelve-task names, generation guards and output fields.

PROMPT_VERSION distinguishes English guards from historical Chinese prompts."""

from __future__ import annotations

import re

PROMPT_VERSION = "clinmaia-twelve-task-guard-en-v2.0.0"

TASK_DISPLAY_NAMES = {
    "task1": "Blood pressure 24 hours after the first antihypertensive dose",
    "task2": "Insulin initiation prediction",
    "task3": "Fetal growth follow-up prediction",
    "task4": "Umbilical artery Doppler follow-up prediction",
    "task5": "CTG pattern classification",
    "task6": "Fetal acidosis risk prediction",
    "task7": "Delivery outcome prediction",
    "task8": "Bleeding progression prediction",
    "task9": "Apgar score prediction",
    "task10": "Neonatal asphyxia risk prediction",
    "task11": "Short-term total bilirubin trajectory prediction",
    "task12": "Joint prediction of three child growth measures",
}

TASK_TARGET_FIELDS = {
    "task1": ("target_sbp", "target_dbp"),
    "task2": ("predicted_glucose", "need_insulin_start"),
    "task3": ("target_bpd", "target_hc", "target_ac", "target_fl"),
    "task4": ("target_sd", "target_pi"),
    "task5": ("ctg_grade",),
    "task6": ("target_ph",),
    "task7": ("delivery_outcome_type",),
    "task8": ("next_bleeding_amount_ml",),
    "task9": ("apgar_1m",),
    "task10": ("asphyxia_risk_label",),
    "task11": ("next_bilirubin",),
    "task12": (
        "target_weight_kg",
        "target_length_height_cm",
        "target_head_circumference_cm",
    ),
}

TASK_EXTRA_INSTRUCTIONS = {
    "task1": (
        'Return exactly {"target_sbp": number, "target_dbp": number}.'
        "Both fields must contain JSON numbers. Do not return null, None, NaN, empty strings, numeric strings, extra fields or explanations. "
        "Even with limited information, estimate concrete values from the available temporal trends."
    ),
    "task2": (
        'Return exactly {"predicted_glucose": number, "need_insulin_start": 0 or 1}.'
        "Both fields must have values. Do not return null, None, NaN, empty strings, numeric strings, extra fields or explanations. "
        "Even with limited information, estimate concrete results from the available data."
    ),
    "task3": (
        'Return exactly {"target_bpd": number, "target_hc": number, "target_ac": number, "target_fl": number}.'
        "All four values are in centimetres (cm). "
        "All four fields must contain JSON numbers. Do not return null, None, NaN, empty strings, numeric strings, extra fields or explanations. "
        "Even with limited information, estimate concrete values from gestational age, historical measurements and trends."
    ),
    "task4": (
        'Return exactly {"target_sd": number, "target_pi": number}.'
        "Both fields must contain JSON numbers. Do not return null, None, NaN, empty strings, numeric strings, extra fields or explanations. "
        "Even with limited information, estimate concrete values from historical umbilical artery Doppler trends."
    ),
    "task5": "ctg_grade must be one of Category I, Category II or Category III.",
    "task6": (
        'Return exactly {"target_ph": number}. target_ph must be a number between 6.80 and 7.50. '
        "Do not return null, strings, extra fields, explanations, input features or out-of-range values. Estimate a concrete value from the input even under uncertainty."
    ),
    "task8": (
        'Return exactly {"next_bleeding_amount_ml": number}.'
        "The field must contain a JSON number. Do not return null, None, NaN, empty strings, numeric strings, extra fields or explanations. "
        "Even with limited information, estimate a concrete value from the available bleeding progression."
    ),
    "task9": (
        'Return exactly {"apgar_1m": number}. apgar_1m must be a number between 0 and 10. '
        "Do not return null, None, NaN, empty strings, numeric strings, extra fields, explanations, input features or out-of-range values."
    ),
    "task11": (
        'Return exactly {"next_bilirubin": number}.'
        "The field must contain a JSON number. Do not return null, None, NaN, empty strings, numeric strings, extra fields or explanations. "
        "Even with limited information, estimate a concrete value from the available bilirubin trajectory."
    ),
    "task12": (
        'Return exactly {"target_weight_kg": number, '
        '"target_length_height_cm": number, "target_head_circumference_cm": number}.'
        "All three fields must contain JSON numbers. Do not return null, None, NaN, empty strings, numeric strings, extra fields or explanations. "
        "This task predicts child growth at follow-up, rather than adult height. "
        "Use recent weight, length/height and head circumference measurements and the target age. For long histories, prioritise the latest three visits and the overall trend. "
        "Preserve input units: kg for weight and cm for length/height and head circumference."
    ),
}

TASK3_LEGACY_MM_EXTRA_INSTRUCTION = TASK_EXTRA_INSTRUCTIONS["task3"].replace("centimetres (cm)", "millimetres (mm)")

TASK3_STANDARD_UNIT_PATTERN = re.compile(
    r"""["']?standard_unit["']?\s*[:=]\s*["']?\s*"""
    r"""(millimeters?|centimeters?|毫米|厘米|mm|cm)(?=["'\s,;}])""",
    flags=re.IGNORECASE,
)

JSON_ONLY_SUFFIX = (
    "Return only the final JSON answer. The first character must be { and the last must be }. "
    "Do not include <think>, Markdown fences, explanations, analysis, raw input, the question or response_schema. "
    "Do not repeat task_key, task_id, task_name, prediction_type, instruction, input, target or schema fields. "
    "Do not return type placeholders such as float, int, number, string, null, NaN or None. "
    "Every numeric field must contain a concrete value estimated from the input, even under uncertainty. "
)

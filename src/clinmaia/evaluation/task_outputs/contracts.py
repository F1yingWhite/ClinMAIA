"""Task names, generation guards and output fields."""

from __future__ import annotations

import re

PROMPT_VERSION = "clinmaia-task-guard-en-v2.0.0"

TASK_DISPLAY_NAMES = {
    "M1-04": "Blood pressure 24 hours after the first antihypertensive dose",
    "M1-02": "Insulin initiation prediction",
    "M3-02": "Fetal growth follow-up prediction",
    "M3-03": "Umbilical artery Doppler follow-up prediction",
    "M4-03": "CTG pattern classification",
    "M4-04": "Fetal acidosis risk prediction",
    "M4-01": "Delivery outcome prediction",
    "M4-07": "Bleeding progression prediction",
    "M5-01": "Apgar score prediction",
    "M5-02": "Neonatal asphyxia risk prediction",
    "M5-04": "Short-term total bilirubin trajectory prediction",
}

TASK_TARGET_FIELDS = {
    "M1-04": ("target_sbp", "target_dbp"),
    "M1-02": ("predicted_glucose", "need_insulin_start"),
    "M3-02": ("target_bpd", "target_hc", "target_ac", "target_fl"),
    "M3-03": ("target_sd", "target_pi"),
    "M4-03": ("ctg_grade",),
    "M4-04": ("target_ph",),
    "M4-01": ("delivery_outcome_type",),
    "M4-07": ("next_bleeding_amount_ml",),
    "M5-01": ("apgar_1m",),
    "M5-02": ("asphyxia_risk_label",),
    "M5-04": ("next_bilirubin",),
}

TASK_EXTRA_INSTRUCTIONS = {
    "M1-04": (
        'Return exactly {"target_sbp": number, "target_dbp": number}.'
        "Both fields must contain JSON numbers. Do not return null, None, NaN, empty strings, numeric strings, extra fields or explanations. "
        "Even with limited information, estimate concrete values from the available temporal trends."
    ),
    "M1-02": (
        'Return exactly {"predicted_glucose": number, "need_insulin_start": 0 or 1}.'
        "Both fields must have values. Do not return null, None, NaN, empty strings, numeric strings, extra fields or explanations. "
        "Even with limited information, estimate concrete results from the available data."
    ),
    "M3-02": (
        'Return exactly {"target_bpd": number, "target_hc": number, "target_ac": number, "target_fl": number}.'
        "All four values are in centimetres (cm). "
        "All four fields must contain JSON numbers. Do not return null, None, NaN, empty strings, numeric strings, extra fields or explanations. "
        "Even with limited information, estimate concrete values from gestational age, historical measurements and trends."
    ),
    "M3-03": (
        'Return exactly {"target_sd": number, "target_pi": number}.'
        "Both fields must contain JSON numbers. Do not return null, None, NaN, empty strings, numeric strings, extra fields or explanations. "
        "Even with limited information, estimate concrete values from historical umbilical artery Doppler trends."
    ),
    "M4-03": "ctg_grade must be one of Category I, Category II or Category III.",
    "M4-04": (
        'Return exactly {"target_ph": number}. target_ph must be a number between 6.80 and 7.50. '
        "Do not return null, strings, extra fields, explanations, input features or out-of-range values. Estimate a concrete value from the input even under uncertainty."
    ),
    "M4-07": (
        'Return exactly {"next_bleeding_amount_ml": number}.'
        "The field must contain a JSON number. Do not return null, None, NaN, empty strings, numeric strings, extra fields or explanations. "
        "Even with limited information, estimate a concrete value from the available bleeding progression."
    ),
    "M5-01": (
        'Return exactly {"apgar_1m": number}. apgar_1m must be a number between 0 and 10. '
        "Do not return null, None, NaN, empty strings, numeric strings, extra fields, explanations, input features or out-of-range values."
    ),
    "M5-04": (
        'Return exactly {"next_bilirubin": number}.'
        "The field must contain a JSON number. Do not return null, None, NaN, empty strings, numeric strings, extra fields or explanations. "
        "Even with limited information, estimate a concrete value from the available bilirubin trajectory."
    ),
}

FETAL_GROWTH_MM_EXTRA_INSTRUCTION = TASK_EXTRA_INSTRUCTIONS["M3-02"].replace("centimetres (cm)", "millimetres (mm)")

FETAL_GROWTH_STANDARD_UNIT_PATTERN = re.compile(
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

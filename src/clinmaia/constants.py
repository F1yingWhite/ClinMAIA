from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class TaskSpec:
    """Unified specification for one of the 12 ClinMAIA clinical prediction tasks."""

    key: str
    task_id: str
    name: str
    prediction_type: Literal[
        "regression",
        "classification",
        "multi_target_regression",
        "regression_classification",
    ]
    instruction: str
    response_schema: dict[str, str]
    target_fields: tuple[str, ...]
    extra_instructions: str | None = None
    json_example: str | None = None


PROMPT_VERSION = "clinmaia-twelve-task-en-v2.0.0"

TEXT_SYSTEM_PROMPT = "You are an obstetric time-series and fetal monitoring prediction assistant. Complete the specified task using only the input and return only a JSON object."
IMAGE_SYSTEM_PROMPT = "You are an obstetric CTG image interpretation and risk prediction assistant. Complete the specified task using only the CTG image and return only a JSON object."
TIME_SERIES_IMAGE_SYSTEM_PROMPT = "You are an obstetric prediction assistant for time-series images and structured information. Complete the specified task using only the images and input summary and return only a JSON object."

JSON_ONLY_SUFFIX = (
    "Return only the final JSON answer. The first character must be { and the last must be }. "
    "Do not include <think>, Markdown fences, explanations, analysis, raw input, the question or response_schema. "
    "Do not repeat task_key, task_id, task_name, prediction_type, instruction, input, target or schema fields. "
    "Do not return type placeholders such as float, int, number, string, null, NaN or None. "
    "Every numeric field must contain a concrete value estimated from the input, even under uncertainty. "
)

# Current task-document IDs are authoritative. ``task1``--``task12`` remain
# accepted only as compatibility routing keys for immutable historical data.
LEGACY_TO_CANONICAL_TASK_ID: dict[str, str] = {
    "task1": "M1-04",
    "task2": "M1-02",
    "task3": "M3-02",
    "task4": "M3-03",
    "task5": "M4-03",
    "task6": "M4-04",
    "task7": "M4-01",
    "task8": "M4-07",
    "task9": "M5-01",
    "task10": "M5-02",
    "task11": "M5-04",
    "task12": "M5-07",
}
CANONICAL_TO_LEGACY_TASK_KEY: dict[str, str] = {
    canonical_id: legacy_key for legacy_key, canonical_id in LEGACY_TO_CANONICAL_TASK_ID.items()
}

TASKS: dict[str, TaskSpec] = {
    "task1": TaskSpec(
        key="task1",
        task_id="M1-04",
        name="Blood pressure 24 hours after the first antihypertensive dose",
        prediction_type="regression",
        instruction="Predict systolic and diastolic blood pressure 24 hours after the first antihypertensive dose from maternal blood-pressure and pulse time series around dosing. Both values are in mmHg. Return only JSON with target_sbp and target_dbp.",
        response_schema={"target_sbp": "float", "target_dbp": "float"},
        target_fields=("target_sbp", "target_dbp"),
        extra_instructions=(
            'Return exactly {"target_sbp": number, "target_dbp": number}.'
            "Both fields must contain JSON numbers. Do not return null, None, NaN, empty strings, numeric strings, extra fields or explanations. "
            "Even with limited information, estimate concrete values from the available temporal trends."
        ),
        json_example='{"target_sbp": 135.0, "target_dbp": 82.0}',
    ),
    "task2": TaskSpec(
        key="task2",
        task_id="M1-02",
        name="Insulin initiation prediction",
        prediction_type="regression_classification",
        instruction="Predict glucose at the next follow-up (mmol/L) and an insulin-resistance proxy label from cleaned longitudinal pregnancy glucose, OGTT and HbA1c records and summaries. need_insulin_start must be 0 or 1. Return only JSON.",
        response_schema={"predicted_glucose": "float|null", "need_insulin_start": "0_or_1"},
        target_fields=("predicted_glucose", "need_insulin_start"),
        extra_instructions=(
            'Return exactly {"predicted_glucose": number, "need_insulin_start": 0 or 1}.'
            "Both fields must have values. Do not return null, None, NaN, empty strings, numeric strings, extra fields or explanations. "
            "Even with limited information, estimate concrete results from the available data."
        ),
        json_example='{"predicted_glucose": 5.6, "need_insulin_start": 0}',
    ),
    "task3": TaskSpec(
        key="task3",
        task_id="M3-02",
        name="Fetal growth follow-up prediction",
        prediction_type="multi_target_regression",
        instruction=(
            "For the same fetus in the same pregnancy with at least three valid antenatal ultrasound examinations, predict the third from the first two. "
            "When a fourth examination exists, predict it from the first three. No fixed gestational age or follow-up interval is imposed. "
            "Predict biparietal diameter, head circumference, abdominal circumference and femur length, all in centimetres (cm). Return only JSON."
        ),
        response_schema={
            "target_bpd": "float|null",
            "target_hc": "float|null",
            "target_ac": "float|null",
            "target_fl": "float|null",
        },
        target_fields=("target_bpd", "target_hc", "target_ac", "target_fl"),
        extra_instructions=(
            'Return exactly {"target_bpd": number, "target_hc": number, "target_ac": number, "target_fl": number}.'
            "All four values are in centimetres (cm). "
            "All four fields must contain JSON numbers. Do not return null, None, NaN, empty strings, numeric strings, extra fields or explanations. "
            "Even with limited information, estimate concrete values from gestational age, historical measurements and trends."
        ),
        json_example='{"target_bpd": 8.2, "target_hc": 30.0, "target_ac": 28.5, "target_fl": 6.2}',
    ),
    "task4": TaskSpec(
        key="task4",
        task_id="M3-03",
        name="Umbilical artery Doppler follow-up prediction",
        prediction_type="multi_target_regression",
        instruction="Predict dimensionless umbilical artery Doppler S/D and PI at the next follow-up from previous antenatal ultrasound examinations and Doppler descriptions. Return only JSON.",
        response_schema={"target_sd": "float|null", "target_pi": "float|null"},
        target_fields=("target_sd", "target_pi"),
        extra_instructions=(
            'Return exactly {"target_sd": number, "target_pi": number}.'
            "Both fields must contain JSON numbers. Do not return null, None, NaN, empty strings, numeric strings, extra fields or explanations. "
            "Even with limited information, estimate concrete values from historical umbilical artery Doppler trends."
        ),
        json_example='{"target_sd": 2.8, "target_pi": 0.95}',
    ),
    "task5": TaskSpec(
        key="task5",
        task_id="M4-03",
        name="CTG pattern classification",
        prediction_type="classification",
        instruction="Classify the CTG pattern from the fetal monitoring image. FHR is in bpm and TOCO uses the original device scale of 0-100.",
        response_schema={"ctg_grade": "string"},
        target_fields=("ctg_grade",),
        extra_instructions="ctg_grade must be one of Category I, Category II or Category III.",
        json_example='{"ctg_grade": "Category II"}',
    ),
    "task6": TaskSpec(
        key="task6",
        task_id="M4-04",
        name="Fetal acidosis risk prediction",
        prediction_type="regression",
        instruction="Predict the next dimensionless blood-gas pH from historical pH trajectories and associated measurements from the same blood-gas examinations. Return only JSON.",
        response_schema={"target_ph": "float|null"},
        target_fields=("target_ph",),
        extra_instructions=(
            'Return exactly {"target_ph": number}. target_ph must be a number between 6.80 and 7.50. '
            "Do not return null, strings, extra fields, explanations, input features or out-of-range values. Estimate a concrete value from the input even under uncertainty."
        ),
        json_example='{"target_ph": 7.25}',
    ),
    "task7": TaskSpec(
        key="task7",
        task_id="M4-01",
        name="Delivery outcome prediction",
        prediction_type="classification",
        instruction="Predict the delivery outcome category from labour progression records, including cervical dilatation. Return only JSON with delivery_outcome_type.",
        response_schema={"delivery_outcome_type": "string"},
        target_fields=("delivery_outcome_type",),
        extra_instructions=None,
        json_example='{"delivery_outcome_type": "Vaginal delivery"}',
    ),
    "task8": TaskSpec(
        key="task8",
        task_id="M4-07",
        name="Bleeding progression prediction",
        prediction_type="regression",
        instruction="Predict the next blood-loss amount in mL from observed blood loss, cervical dilatation and maternal vital signs. Return only JSON.",
        response_schema={"next_bleeding_amount_ml": "float"},
        target_fields=("next_bleeding_amount_ml",),
        extra_instructions=(
            'Return exactly {"next_bleeding_amount_ml": number}.'
            "The field must contain a JSON number. Do not return null, None, NaN, empty strings, numeric strings, extra fields or explanations. "
            "Even with limited information, estimate a concrete value from the available bleeding progression."
        ),
        json_example='{"next_bleeding_amount_ml": 300.0}',
    ),
    "task9": TaskSpec(
        key="task9",
        task_id="M5-01",
        name="Apgar score prediction",
        prediction_type="regression",
        instruction="Predict the neonatal 1-minute Apgar score from predelivery CTG summaries, downsampled FHR/TOCO sequences and basic perinatal information. FHR is in bpm, TOCO uses the original device scale of 0-100, and Apgar is dimensionless from 0 to 10. Return only JSON.",
        response_schema={"apgar_1m": "float"},
        target_fields=("apgar_1m",),
        extra_instructions=(
            'Return exactly {"apgar_1m": number}. apgar_1m must be a number between 0 and 10. '
            "Do not return null, None, NaN, empty strings, numeric strings, extra fields, explanations, input features or out-of-range values."
        ),
        json_example='{"apgar_1m": 8.0}',
    ),
    "task10": TaskSpec(
        key="task10",
        task_id="M5-02",
        name="Neonatal asphyxia risk prediction",
        prediction_type="classification",
        instruction="Predict a neonatal asphyxia risk proxy label from cleaned maternal perinatal vital-sign time-series summaries and gestational age. asphyxia_risk_label must be positive or negative. Return only JSON.",
        response_schema={"asphyxia_risk_label": "positive_or_negative"},
        target_fields=("asphyxia_risk_label",),
        extra_instructions=None,
        json_example='{"asphyxia_risk_label": "negative"}',
    ),
    "task11": TaskSpec(
        key="task11",
        task_id="M5-04",
        name="Short-term total bilirubin trajectory prediction",
        prediction_type="regression",
        instruction="Predict total bilirubin at the next measurement in umol/L from previous neonatal total bilirubin trajectories. Return only JSON.",
        response_schema={"next_bilirubin": "float"},
        target_fields=("next_bilirubin",),
        extra_instructions=(
            'Return exactly {"next_bilirubin": number}.'
            "The field must contain a JSON number. Do not return null, None, NaN, empty strings, numeric strings, extra fields or explanations. "
            "Even with limited information, estimate a concrete value from the available bilirubin trajectory."
        ),
        json_example='{"next_bilirubin": 145.0}',
    ),
    "task12": TaskSpec(
        key="task12",
        task_id="M5-07",
        name="Joint prediction of three child growth measures",
        prediction_type="multi_target_regression",
        instruction="Predict weight, length/height and head circumference at the next follow-up from child growth histories and the target age. Return only JSON.",
        response_schema={
            "target_weight_kg": "float",
            "target_length_height_cm": "float",
            "target_head_circumference_cm": "float",
        },
        target_fields=(
            "target_weight_kg",
            "target_length_height_cm",
            "target_head_circumference_cm",
        ),
        extra_instructions=(
            'Return exactly {"target_weight_kg": number, '
            '"target_length_height_cm": number, "target_head_circumference_cm": number}.'
            "All three fields must contain JSON numbers. Do not return null, None, NaN, empty strings, numeric strings, extra fields or explanations. "
            "This task predicts child growth at follow-up, rather than adult height. "
            "Use recent weight, length/height and head circumference measurements and the target age. For long histories, prioritise the latest three visits and the overall trend. "
            "Preserve input units: kg for weight and cm for length/height and head circumference."
        ),
        json_example='{"target_weight_kg": 12.0, "target_length_height_cm": 85.0, "target_head_circumference_cm": 47.0}',
    ),
}

TASK_KEYS: tuple[str, ...] = tuple(TASKS.keys())
CANONICAL_TASK_IDS: tuple[str, ...] = tuple(LEGACY_TO_CANONICAL_TASK_ID[key] for key in TASK_KEYS)


def legacy_task_key(task_identifier: str) -> str:
    """Normalize a canonical task ID or historical alias to ``taskN``."""

    task_identifier = task_identifier.strip()
    if task_identifier in TASKS:
        return task_identifier
    try:
        return CANONICAL_TO_LEGACY_TASK_KEY[task_identifier.upper()]
    except KeyError as exc:
        raise KeyError(f"Unknown task identifier: {task_identifier!r}") from exc


def canonical_task_id(task_identifier: str) -> str:
    """Return the authoritative M-series ID for a task identifier."""

    return LEGACY_TO_CANONICAL_TASK_ID[legacy_task_key(task_identifier)]


def get_task_spec(task_identifier: str) -> TaskSpec:
    """Return the TaskSpec for a canonical ID or historical alias."""

    return TASKS[legacy_task_key(task_identifier)]


def task_display_name(task_key: str) -> str:
    """Return the English display name for a task."""
    return get_task_spec(task_key).name


def task_target_fields(task_key: str) -> tuple[str, ...]:
    """Return the target field names for a task."""
    return get_task_spec(task_key).target_fields


def task_extra_instruction(task_key: str) -> str:
    """Return the generation guard text for a task."""
    spec = get_task_spec(task_key)
    extra = JSON_ONLY_SUFFIX
    if spec.extra_instructions:
        extra = f"{extra}{spec.extra_instructions}"
    return extra


def task_json_example(task_key: str) -> str | None:
    """Return the canonical JSON output example for a task."""
    return get_task_spec(task_key).json_example


SOURCE_TASK_LABEL_ALIASES = {
    "task5": {"I类": "Category I", "II类": "Category II", "III类": "Category III"},
    "task7": {"阴道分娩": "Vaginal delivery", "剖宫产": "Caesarean delivery", "助产分娩": "Assisted vaginal delivery"},
    "task10": {"阳性": "positive", "阴性": "negative"},
}


def english_task_target(task_key: str, value):
    """Translate source categorical targets, preserving fields and numeric values."""
    aliases = SOURCE_TASK_LABEL_ALIASES.get(legacy_task_key(task_key), {})
    if isinstance(value, dict):
        return {key: aliases.get(item, item) if isinstance(item, str) else item for key, item in value.items()}
    return aliases.get(value, value) if isinstance(value, str) else value

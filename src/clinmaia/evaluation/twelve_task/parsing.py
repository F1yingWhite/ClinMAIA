"""Twelve-task output recovery, normalization and numeric bounds."""

from __future__ import annotations

import json
import math
import re
from typing import Any

from clinmaia.constants import english_task_target
from clinmaia.evaluation.structured_outputs import (
    SCHEMA_VERSION,
    canonical_schema_version,
    parse_strict_prediction,
    recover_bare_enum_prediction,
    validate_prediction_payload,
)
from clinmaia.evaluation.twelve_task.contracts import TASK_TARGET_FIELDS


def repair_json_candidate(candidate: str) -> str:
    repaired = candidate.replace("\\_", "_").replace("\\-", "-").replace("\\/", "/")
    return re.sub(r"\\([^\"\\\\/bfnrtu])", r"\1", repaired)


def extract_json_candidates(text: str) -> list[dict[str, Any]]:
    if "{" not in text or "}" not in text:
        raise ValueError(f"No JSON object found: {text[:300]}")
    decoder = json.JSONDecoder()
    candidates: list[dict[str, Any]] = []
    seen: set[str] = set()
    last_error: Exception | None = None
    for start, ch in enumerate(text):
        if ch != "{":
            continue
        for source in (text[start:], repair_json_candidate(text[start:])):
            try:
                value, _end = decoder.raw_decode(source)
            except json.JSONDecodeError as exc:
                last_error = exc
                continue
            if isinstance(value, dict):
                signature = json.dumps(value, ensure_ascii=False, sort_keys=True)
                if signature not in seen:
                    candidates.append(value)
                    seen.add(signature)
            break
    if not candidates:
        raise ValueError(f"Failed to parse JSON from model output: {text[:300]} | last_error={last_error!r}")
    return candidates


def prediction_has_signal(task_key: str, pred: dict[str, Any]) -> bool:
    values = [pred.get(key) for key in TASK_TARGET_FIELDS[task_key]]
    return any(value is not None and value != "" for value in values)


def validate_prediction(task_key: str, pred: dict[str, Any]) -> dict[str, Any]:
    if not prediction_has_signal(task_key, pred):
        raise ValueError(f"No usable prediction fields for {task_key}: {pred!r}")
    if task_key in {
        "task1",
        "task2",
        "task3",
        "task4",
        "task6",
        "task8",
        "task9",
        "task11",
        "task12",
    }:
        missing = [key for key in TASK_TARGET_FIELDS[task_key] if pred.get(key) is None or pred.get(key) == ""]
        if missing:
            raise ValueError(f"Missing required prediction fields for {task_key}: {missing}; pred={pred!r}")
    if task_key == "task6":
        value = pred.get("target_ph")
        if value is None:
            raise ValueError("Invalid target_ph null")
        if not 6.80 <= float(value) <= 7.50:
            raise ValueError(f"Invalid target_ph outside 6.80-7.50: {value!r}")
    if task_key == "task9":
        value = pred.get("apgar_1m")
        if value is not None and not 0 <= float(value) <= 10:
            raise ValueError(f"Invalid apgar_1m outside 0-10: {value!r}")
    return pred


def select_prediction_json(task_key: str, text: str) -> dict[str, Any]:
    candidates = extract_json_candidates(text)
    target_fields = set(TASK_TARGET_FIELDS[task_key])
    scored: list[tuple[int, int, dict[str, Any], dict[str, Any]]] = []
    first_error: Exception | None = None
    for index, candidate in enumerate(candidates):
        try:
            pred = validate_prediction(task_key, normalize_prediction(task_key, candidate))
        except (ValueError, TypeError, KeyError) as exc:
            first_error = first_error or exc
            continue
        field_hits = sum(1 for key in target_fields if key in candidate)
        metadata_penalty = sum(1 for key in ("task_key", "task_id", "task_name", "prediction_type") if key in candidate)
        schema_penalty = 2 if "response_schema" in candidate else 0
        score = field_hits * 10 - metadata_penalty - schema_penalty
        scored.append((score, index, candidate, pred))
    if not scored:
        raise ValueError(f"No valid prediction JSON for {task_key}: {first_error!r}; text={text[:300]}")
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return scored[0][2]


def safe_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError(f"Non-finite float value: {value!r}")
        return numeric
    text = str(value).strip()
    if not text or text.lower() == "null":
        return None
    numeric = float(text)
    if not math.isfinite(numeric):
        raise ValueError(f"Non-finite float value: {value!r}")
    return numeric


def safe_int_label(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    text = str(value).strip().lower()
    if text in {"0", "1"}:
        return int(text)
    if text in {"否", "negative", "阴性", "no", "false"}:
        return 0
    if text in {"是", "positive", "阳性", "yes", "true"}:
        return 1
    raise ValueError(f"Cannot coerce binary label from {value!r}")


def compact_label(value: Any) -> str:
    return re.sub(r"[\s_\-]+", "", str(value).strip())


def normalize_ctg_grade(value: Any) -> str:
    label = compact_label(value)
    upper_label = label.upper()
    label_map = {
        "NORMAL": "I类",
        "REACTIVE": "I类",
        "REASSURING": "I类",
        "正常": "I类",
        "反应型": "I类",
        "A": "I类",
        "A类": "I类",
        "CTG1": "I类",
        "CTG-1": "I类",
        "CTGI": "I类",
        "GRADEI": "I类",
        "GRADE1": "I类",
        "CATEGORYI": "I类",
        "CATEGORY1": "I类",
        "1": "I类",
        "1类": "I类",
        "1级": "I类",
        "一类": "I类",
        "一级": "I类",
        "I": "I类",
        "Ⅰ": "I类",
        "I类": "I类",
        "I级": "I类",
        "CLASSI": "I类",
        "CLASS1": "I类",
        "SUSPICIOUS": "II类",
        "INDETERMINATE": "II类",
        "INTERMEDIATE": "II类",
        "EQUIVOCAL": "II类",
        "可疑": "II类",
        "可疑型": "II类",
        "B": "II类",
        "B类": "II类",
        "CTG2": "II类",
        "CTG-2": "II类",
        "CTGII": "II类",
        "GRADEII": "II类",
        "GRADE2": "II类",
        "CATEGORYII": "II类",
        "CATEGORY2": "II类",
        "2": "II类",
        "2类": "II类",
        "2级": "II类",
        "二类": "II类",
        "二级": "II类",
        "II": "II类",
        "Ⅱ": "II类",
        "II类": "II类",
        "II级": "II类",
        "CLASSII": "II类",
        "CLASS2": "II类",
        "PATHOLOGICAL": "III类",
        "NONREASSURING": "III类",
        "NONREACTIVE": "III类",
        "ABNORMAL": "III类",
        "异常": "III类",
        "病理型": "III类",
        "C": "III类",
        "C类": "III类",
        "CTG3": "III类",
        "CTG-3": "III类",
        "CTGIII": "III类",
        "GRADEIII": "III类",
        "GRADE3": "III类",
        "CATEGORYIII": "III类",
        "CATEGORY3": "III类",
        "3": "III类",
        "3类": "III类",
        "3级": "III类",
        "三类": "III类",
        "三级": "III类",
        "III": "III类",
        "Ⅲ": "III类",
        "III类": "III类",
        "III级": "III类",
        "CLASSIII": "III类",
        "CLASS3": "III类",
    }
    normalized = label_map.get(label) or label_map.get(upper_label)
    if normalized is None:
        raise ValueError(f"Invalid CTG grade: {str(value).strip()!r}")
    return normalized


def normalize_delivery_outcome(value: Any) -> str:
    label = compact_label(value)
    lower_label = label.lower()
    label_map = {
        "cesareansection": "剖宫产",
        "caesareandelivery": "剖宫产",
        "cesareandelivery": "剖宫产",
        "csection": "剖宫产",
        "c-section": "剖宫产",
        "剖宫产": "剖宫产",
        "剖腹产": "剖宫产",
        "手术产": "剖宫产",
        "vaginaldelivery": "阴道分娩",
        "spontaneousvaginaldelivery": "阴道分娩",
        "阴道分娩": "阴道分娩",
        "正常分娩": "阴道分娩",
        "自然分娩": "阴道分娩",
        "顺产": "阴道分娩",
        "经阴道分娩": "阴道分娩",
        "assistedvaginaldelivery": "助产分娩",
        "operativevaginaldelivery": "助产分娩",
        "forcepsdelivery": "助产分娩",
        "vacuumdelivery": "助产分娩",
        "助产分娩": "助产分娩",
        "阴道助产": "助产分娩",
        "产钳助产": "助产分娩",
        "胎吸助产": "助产分娩",
        "产钳": "助产分娩",
        "胎吸": "助产分娩",
        "真空吸引": "助产分娩",
    }
    return label_map.get(label) or label_map.get(lower_label) or str(value).strip()


def normalize_risk_label(value: Any) -> str:
    label = compact_label(value)
    lower_label = label.lower()
    label_map = {
        "0": "阴性",
        "false": "阴性",
        "no": "阴性",
        "negative": "阴性",
        "neg": "阴性",
        "否": "阴性",
        "无": "阴性",
        "阴性": "阴性",
        "低风险": "阴性",
        "正常": "阴性",
        "1": "阳性",
        "true": "阳性",
        "yes": "阳性",
        "positive": "阳性",
        "pos": "阳性",
        "是": "阳性",
        "有": "阳性",
        "阳性": "阳性",
        "高风险": "阳性",
        "风险": "阳性",
    }
    return label_map.get(label) or label_map.get(lower_label) or str(value).strip()


def normalize_prediction(task_key: str, pred: dict[str, Any]) -> dict[str, Any]:
    if task_key == "task1":
        return {
            "target_sbp": safe_float(pred.get("target_sbp")),
            "target_dbp": safe_float(pred.get("target_dbp")),
        }
    if task_key == "task2":
        return {
            "predicted_glucose": safe_float(pred.get("predicted_glucose")),
            "need_insulin_start": safe_int_label(pred.get("need_insulin_start")),
        }
    if task_key == "task3":
        return {
            "target_bpd": safe_float(pred.get("target_bpd")),
            "target_hc": safe_float(pred.get("target_hc")),
            "target_ac": safe_float(pred.get("target_ac")),
            "target_fl": safe_float(pred.get("target_fl")),
        }
    if task_key == "task4":
        return {
            "target_sd": safe_float(pred.get("target_sd")),
            "target_pi": safe_float(pred.get("target_pi")),
        }
    if task_key == "task5":
        return {"ctg_grade": normalize_ctg_grade(pred.get("ctg_grade", pred.get("label", "")))}
    if task_key == "task6":
        return {"target_ph": safe_float(pred.get("target_ph"))}
    if task_key == "task7":
        return {"delivery_outcome_type": normalize_delivery_outcome(pred.get("delivery_outcome_type"))}
    if task_key == "task8":
        return {"next_bleeding_amount_ml": safe_float(pred.get("next_bleeding_amount_ml"))}
    if task_key == "task9":
        return {"apgar_1m": safe_float(pred.get("apgar_1m"))}
    if task_key == "task10":
        return {"asphyxia_risk_label": normalize_risk_label(pred.get("asphyxia_risk_label"))}
    if task_key == "task11":
        return {"next_bilirubin": safe_float(pred.get("next_bilirubin"))}
    if task_key == "task12":
        return {
            "target_weight_kg": safe_float(pred.get("target_weight_kg")),
            "target_length_height_cm": safe_float(pred.get("target_length_height_cm")),
            "target_head_circumference_cm": safe_float(pred.get("target_head_circumference_cm")),
        }
    raise ValueError(f"Unsupported task {task_key}")


def parse_model_prediction(task_key: str, raw_text: str) -> dict[str, Any]:
    return validate_prediction(
        task_key,
        normalize_prediction(task_key, select_prediction_json(task_key, raw_text)),
    )


def parse_model_prediction_with_provenance(
    task_key: str, raw_text: str, *, schema_version: str = SCHEMA_VERSION
) -> tuple[dict[str, Any], str]:
    """Parse one output while keeping strict-format compliance observable.

    Metrics may include unambiguous recoveries, but callers can distinguish them
    from exact schema-conformant JSON through the returned parse mode.  The
    narrow bare-enum repair runs before the historical tolerant parser so the
    known missing-quote failure has a stable, auditable reason.
    """
    parse_errors: list[tuple[str, Exception]] = []
    try:
        return normalize_prediction(
            task_key, parse_strict_prediction(task_key, raw_text, schema_version=schema_version)
        ), "strict_json"
    except (ValueError, TypeError, KeyError) as exc:
        parse_errors.append(("strict_json", exc))
    try:
        return normalize_prediction(
            task_key, recover_bare_enum_prediction(task_key, raw_text, schema_version=schema_version)
        ), "recovered_bare_enum"
    except (ValueError, TypeError, KeyError) as exc:
        parse_errors.append(("recovered_bare_enum", exc))
    try:
        prediction = parse_model_prediction(task_key, raw_text)
        validated = (
            english_task_target(task_key, prediction)
            if canonical_schema_version(schema_version) == SCHEMA_VERSION
            else prediction
        )
        validate_prediction_payload(task_key, validated, schema_version=schema_version)
        return prediction, "recovered_legacy_json"
    except (ValueError, TypeError, KeyError) as exc:
        parse_errors.append(("recovered_legacy_json", exc))
    detail = "; ".join(f"{mode}={error!r}" for mode, error in parse_errors)
    raise ValueError(f"No valid or safely recoverable prediction for {task_key}: {detail}")


def parse_truth(row: dict[str, Any]) -> dict[str, Any]:
    return normalize_prediction(row["task_key"], json.loads(row["messages"][-1]["content"]))

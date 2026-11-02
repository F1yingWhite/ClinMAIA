"""Validate complete JSON outputs against task schemas without value coercion.

Optional enum recovery for task5/task10 is recorded separately from strict parsing."""

from __future__ import annotations

import copy
import json
import math
import re
from typing import Any

LEGACY_SCHEMA_VERSION = "clinmaia-12task-output-v1"
SCHEMA_VERSION = "clinmaia-12task-output-en-v2"
JSON_SCHEMA_DRAFT = "https://json-schema.org/draft/2020-12/schema"
_OUTPUT_SCHEMA_VERSION_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*-12task-output-(v1|en-v2)")


def canonical_schema_version(schema_version: str) -> str:
    """Select an exact schema revision independently of its source namespace.

    This value is only for parsing; retain the source declaration in provenance.
    """
    match = _OUTPUT_SCHEMA_VERSION_PATTERN.fullmatch(schema_version) if isinstance(schema_version, str) else None
    if match is None:
        raise ValueError(f"Unsupported output schema version: {schema_version!r}")
    return LEGACY_SCHEMA_VERSION if match.group(1) == "v1" else SCHEMA_VERSION


def _object_schema(properties: dict[str, dict[str, Any]], required: list[str]) -> dict[str, Any]:
    return {
        "$schema": JSON_SCHEMA_DRAFT,
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


# get_task_json_schema returns a copy for backends that modify their schema.
TASK_JSON_SCHEMAS: dict[str, dict[str, Any]] = {
    "task1": _object_schema(
        {"target_sbp": {"type": "number"}, "target_dbp": {"type": "number"}},
        ["target_sbp", "target_dbp"],
    ),
    "task2": _object_schema(
        {
            "predicted_glucose": {"type": "number"},
            "need_insulin_start": {"type": "integer", "enum": [0, 1]},
        },
        ["predicted_glucose", "need_insulin_start"],
    ),
    "task3": _object_schema(
        {
            "target_bpd": {"type": "number"},
            "target_hc": {"type": "number"},
            "target_ac": {"type": "number"},
            "target_fl": {"type": "number"},
        },
        ["target_bpd", "target_hc", "target_ac", "target_fl"],
    ),
    "task4": _object_schema(
        {"target_sd": {"type": "number"}, "target_pi": {"type": "number"}},
        ["target_sd", "target_pi"],
    ),
    "task5": _object_schema(
        {"ctg_grade": {"type": "string", "enum": ["I类", "II类", "III类"]}},
        ["ctg_grade"],
    ),
    "task6": _object_schema(
        {"target_ph": {"type": "number", "minimum": 6.8, "maximum": 7.5}},
        ["target_ph"],
    ),
    "task7": _object_schema(
        {
            "delivery_outcome_type": {
                "type": "string",
                "enum": ["阴道分娩", "剖宫产", "助产分娩"],
            }
        },
        ["delivery_outcome_type"],
    ),
    "task8": _object_schema(
        {"next_bleeding_amount_ml": {"type": "number"}},
        ["next_bleeding_amount_ml"],
    ),
    "task9": _object_schema(
        {"apgar_1m": {"type": "number", "minimum": 0, "maximum": 10}},
        ["apgar_1m"],
    ),
    "task10": _object_schema(
        {"asphyxia_risk_label": {"type": "string", "enum": ["阴性", "阳性"]}},
        ["asphyxia_risk_label"],
    ),
    "task11": _object_schema(
        {"next_bilirubin": {"type": "number"}},
        ["next_bilirubin"],
    ),
    "task12": _object_schema(
        {
            "target_weight_kg": {"type": "number"},
            "target_length_height_cm": {"type": "number"},
            "target_head_circumference_cm": {"type": "number"},
        },
        ["target_weight_kg", "target_length_height_cm", "target_head_circumference_cm"],
    ),
}


LEGACY_TASK_JSON_SCHEMAS = copy.deepcopy(TASK_JSON_SCHEMAS)
for _task_key, _field, _values in (
    ("task5", "ctg_grade", ["Category I", "Category II", "Category III"]),
    ("task7", "delivery_outcome_type", ["Vaginal delivery", "Caesarean delivery", "Assisted vaginal delivery"]),
    ("task10", "asphyxia_risk_label", ["negative", "positive"]),
):
    TASK_JSON_SCHEMAS[_task_key]["properties"][_field]["enum"] = _values


def row_output_schema_version(row: dict[str, Any]) -> str:
    """Select the declared output version; unversioned frozen rows retain v1."""
    metadata = row.get("metadata") or {}
    declared = row.get("output_schema_version")
    if declared is None:
        declared = metadata.get("output_schema_version")
    if declared is not None:
        canonical_schema_version(declared)
        return declared
    prompt_version = str(row.get("prompt_version") or metadata.get("prompt_version") or "")
    return SCHEMA_VERSION if "-en-v2" in prompt_version else LEGACY_SCHEMA_VERSION


class StructuredOutputError(ValueError):
    """A stable, aggregate-safe structured-output failure."""

    def __init__(self, task_key: str, code: str, detail: str) -> None:
        self.task_key = task_key
        self.code = code
        self.detail = detail
        super().__init__(f"{task_key}: {code}: {detail}")


class _DuplicateKeyError(ValueError):
    pass


class _NonFiniteConstantError(ValueError):
    pass


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateKeyError(key)
        result[key] = value
    return result


def _reject_non_finite_constant(value: str) -> Any:
    raise _NonFiniteConstantError(value)


def get_task_json_schema(task_key: str, *, schema_version: str = SCHEMA_VERSION) -> dict[str, Any]:
    """Return an isolated JSON Schema copy for one task."""

    try:
        canonical_version = canonical_schema_version(schema_version)
    except ValueError as exc:
        raise StructuredOutputError(
            task_key, "unknown_schema_version", f"unsupported schema version: {schema_version}"
        ) from exc
    schemas = LEGACY_TASK_JSON_SCHEMAS if canonical_version == LEGACY_SCHEMA_VERSION else TASK_JSON_SCHEMAS
    try:
        return copy.deepcopy(schemas[task_key])
    except KeyError as exc:
        raise StructuredOutputError(task_key, "unknown_task", "no output schema is registered") from exc


def _validate_scalar(task_key: str, field: str, value: Any, field_schema: dict[str, Any]) -> None:
    expected_type = field_schema["type"]
    if expected_type == "number":
        if type(value) not in (int, float):
            raise StructuredOutputError(task_key, "wrong_type", f"{field} must be a JSON number")
        if isinstance(value, float) and not math.isfinite(value):
            raise StructuredOutputError(task_key, "non_finite_number", f"{field} must be finite")
    elif expected_type == "integer":
        # Reject bool and float values even when they compare equal to an integer label.
        if type(value) is not int:
            raise StructuredOutputError(task_key, "wrong_type", f"{field} must be a JSON integer")
    elif expected_type == "string":
        if type(value) is not str:
            raise StructuredOutputError(task_key, "wrong_type", f"{field} must be a JSON string")
    else:
        raise StructuredOutputError(task_key, "unsupported_schema", f"unsupported type for {field}")

    if "enum" in field_schema and value not in field_schema["enum"]:
        raise StructuredOutputError(task_key, "enum_mismatch", f"{field} is not a canonical enum value")
    if "minimum" in field_schema and value < field_schema["minimum"]:
        raise StructuredOutputError(task_key, "out_of_range", f"{field} is below its minimum")
    if "maximum" in field_schema and value > field_schema["maximum"]:
        raise StructuredOutputError(task_key, "out_of_range", f"{field} is above its maximum")


def validate_prediction_payload(task_key: str, pred: Any, *, schema_version: str = SCHEMA_VERSION) -> dict[str, Any]:
    schema = get_task_json_schema(task_key, schema_version=schema_version)
    if type(pred) is not dict:
        raise StructuredOutputError(task_key, "non_object", "the complete output must be one JSON object")

    required = schema["required"]
    missing = [field for field in required if field not in pred]
    if missing:
        raise StructuredOutputError(task_key, "missing_fields", f"missing required fields: {', '.join(missing)}")
    additional = sorted(str(field) for field in pred if field not in schema["properties"])
    if additional:
        raise StructuredOutputError(task_key, "additional_properties", f"unexpected fields: {', '.join(additional)}")

    for field in required:
        _validate_scalar(task_key, field, pred[field], schema["properties"][field])
    return dict(pred)


def parse_strict_prediction(task_key: str, raw_text: str, *, schema_version: str = SCHEMA_VERSION) -> dict[str, Any]:
    if not isinstance(raw_text, str):
        raise StructuredOutputError(task_key, "non_string_output", "raw model output must be text")
    if not raw_text.strip():
        raise StructuredOutputError(task_key, "empty_output", "raw model output is empty")
    # Unknown-task errors take precedence over malformed output.
    get_task_json_schema(task_key, schema_version=schema_version)
    try:
        value = json.loads(
            raw_text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_non_finite_constant,
        )
    except _DuplicateKeyError as exc:
        raise StructuredOutputError(task_key, "duplicate_key", f"duplicate field: {exc}") from exc
    except _NonFiniteConstantError as exc:
        raise StructuredOutputError(task_key, "non_finite_number", f"non-finite JSON token: {exc}") from exc
    except json.JSONDecodeError as exc:
        # Raw output may contain protected clinical content.
        raise StructuredOutputError(
            task_key,
            "invalid_json",
            f"JSON decoding failed at line {exc.lineno}, column {exc.colno}",
        ) from exc
    return validate_prediction_payload(task_key, value, schema_version=schema_version)


_BARE_ENUM_RECOVERY: dict[str, tuple[str, tuple[str, ...]]] = {
    "task5": ("ctg_grade", ("I类", "II类", "III类")),
    "task10": ("asphyxia_risk_label", ("阴性", "阳性")),
}

_UNQUOTED_OBJECT_ENUM_RECOVERY: dict[str, dict[str, str]] = {
    "task5": {
        "I类": "I类",
        "Ⅰ类": "I类",
        "II类": "II类",
        "Ⅱ类": "II类",
        "III类": "III类",
        "Ⅲ类": "III类",
    },
    "task10": {"阴性": "阴性", "阳性": "阳性"},
}


def _recover_complete_bare_enum(
    task_key: str, raw_text: str, *, schema_version: str = SCHEMA_VERSION
) -> dict[str, Any] | None:
    if task_key not in _BARE_ENUM_RECOVERY:
        return None
    field = _BARE_ENUM_RECOVERY[task_key][0]
    schema = get_task_json_schema(task_key, schema_version=schema_version)
    canonical_values = schema["properties"][field]["enum"]
    stripped = raw_text.strip()
    candidate: Any = stripped
    # A complete JSON string scalar is also eligible.
    if stripped.startswith('"'):
        try:
            candidate = json.loads(stripped, parse_constant=_reject_non_finite_constant)
        except (json.JSONDecodeError, _NonFiniteConstantError):
            return None
    if type(candidate) is str and candidate in canonical_values:
        return {field: candidate}

    # Accept an unquoted enum only in a complete single-field object,
    # e.g. {"ctg_grade": Category II}.
    accepted_object_values = (
        _UNQUOTED_OBJECT_ENUM_RECOVERY[task_key]
        if canonical_schema_version(schema_version) == LEGACY_SCHEMA_VERSION
        else {value: value for value in canonical_values}
    )
    alternatives = "|".join(re.escape(value) for value in accepted_object_values)
    object_pattern = rf'\{{\s*"{re.escape(field)}"\s*:\s*({alternatives})\s*\}}'
    match = re.fullmatch(object_pattern, stripped)
    if match is not None:
        return {field: accepted_object_values[match.group(1)]}
    return None


def recover_bare_enum_prediction(
    task_key: str, raw_text: str, *, schema_version: str = SCHEMA_VERSION
) -> dict[str, Any]:
    """Recover an exact enum; the caller records recovery provenance."""

    get_task_json_schema(task_key, schema_version=schema_version)
    if task_key not in _BARE_ENUM_RECOVERY:
        raise StructuredOutputError(
            task_key,
            "recovery_not_supported",
            "bare-enum recovery is available only for task5 and task10",
        )
    if not isinstance(raw_text, str):
        raise StructuredOutputError(task_key, "non_string_output", "raw model output must be text")
    prediction = _recover_complete_bare_enum(task_key, raw_text, schema_version=schema_version)
    if prediction is None:
        raise StructuredOutputError(
            task_key,
            "not_canonical_bare_enum",
            "the complete output is not an approved canonical enum literal",
        )
    return prediction


__all__ = [
    "JSON_SCHEMA_DRAFT",
    "SCHEMA_VERSION",
    "LEGACY_SCHEMA_VERSION",
    "LEGACY_TASK_JSON_SCHEMAS",
    "row_output_schema_version",
    "TASK_JSON_SCHEMAS",
    "StructuredOutputError",
    "canonical_schema_version",
    "get_task_json_schema",
    "parse_strict_prediction",
    "recover_bare_enum_prediction",
    "validate_prediction_payload",
]

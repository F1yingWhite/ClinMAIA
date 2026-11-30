"""JSON output contracts and one-shot examples for MDT model calls."""

from __future__ import annotations

import copy
import json
from typing import Any


def _type(schema: dict[str, Any]) -> str | None:
    value = schema.get("type")
    if isinstance(value, list):
        return next((item for item in value if item != "null"), "null")
    return value


def example_from_schema(schema: dict[str, Any]) -> Any:
    if "enum" in schema:
        return next((copy.deepcopy(value) for value in schema["enum"] if value is not None), None)
    kind = _type(schema)
    if kind == "object":
        properties = schema.get("properties", {})
        return {
            key: example_from_schema(properties[key])
            for key in schema.get("required", properties.keys())
            if key in properties
        }
    if kind == "array":
        return [example_from_schema(schema.get("items", {}))]
    if kind == "boolean":
        return False
    if kind == "integer":
        minimum = schema.get("minimum", 0)
        return int(max(minimum, 1))
    if kind == "number":
        minimum = schema.get("minimum", schema.get("exclusiveMinimum", 0))
        value = float(minimum)
        if "exclusiveMinimum" in schema:
            value += 1.0
        return value
    if kind == "string":
        return "示例值"
    if kind == "null":
        return None
    return None


def prediction_example(
    task: str,
    schema: dict[str, Any],
    task_input: dict[str, Any] | None = None,
) -> dict[str, Any]:
    example = example_from_schema(schema)
    if task == "M1-03":
        return {
            "early_onset_preeclampsia": False,
            "incident_gestational_hypertension": True,
            "confidence": 78,
        }
    if task in {"M1-05", "M4-02", "M4-06"}:
        return {"prediction": "yes", "confidence": 78}
    if task == "M2-09":
        example.update(
            structural_abnormality_status="normal", affected_organ_systems=[], specific_anomalies=[], confidence=78
        )
        return dict(example)
    if task == "M3-04":
        keys = {
            "bpd_percentile",
            "hc_percentile",
            "ac_percentile",
            "fl_percentile",
            "efw_g",
            "efw_percentile",
            "growth_category",
        }
        base = {
            "bpd_percentile": 48.0,
            "hc_percentile": 45.0,
            "ac_percentile": 40.0,
            "fl_percentile": 43.0,
            "efw_g": 1800.0,
            "efw_percentile": 42.0,
            "growth_category": "10to90",
            "confidence": 76,
        }
        if "unable_to_predict" in schema.get("properties", {}):
            base.update(unable_to_predict=False, overall_confidence=76, key_evidence=[])
        return {key: value for key, value in base.items() if key in schema.get("properties", keys)}
    if task == "M5-03":
        task_input = task_input or {}
        items = task_input.get("items") or []
        templates = task_input.get("templates") or {}
        replies = []
        for index, item in enumerate(items[:1] or [{}]):
            template = templates.get(item.get("template_ref"), {})
            replies.append(
                {
                    "question_id": item.get("question_id", f"q{index + 1}"),
                    "question": template.get("question", "请预测新生儿出生后结局"),
                    "answer": {
                        "apgar_1m": 8,
                        "apgar_5m": 9,
                        "apgar_10m": 10,
                        "asphyxia": "negative",
                        "positive_pressure_ventilation": "negative",
                        "postbirth_first_blood_gas_ph": 7.28,
                    },
                }
            )
        return {
            "request_id": task_input.get("request_id", "req-example"),
            "replies": replies,
            "confidence": 78,
        }
    return dict(example)


def json_contract(
    schema: dict[str, Any],
    example: Any,
    *,
    extra_rules: list[str] | None = None,
) -> str:
    rules = [
        "仅输出一个合法 JSON 对象；JSON 前后不得出现解释、Markdown、代码围栏或第二个对象。",
        "顶层结构、字段名、字段类型、必填字段和枚举值必须严格符合下列完整 JSON Schema；additionalProperties=false 时禁止增加字段。",
    ]
    rules.extend(extra_rules or [])
    return "\n".join(
        [
            "输出格式（完整约束）：",
            *[f"- {rule}" for rule in rules],
            "完整 JSON Schema：",
            json.dumps(schema, ensure_ascii=False, indent=2),
            "One-shot 合法输出示例（只学习结构，不照抄示例数值）：",
            json.dumps(example, ensure_ascii=False, indent=2),
        ]
    )

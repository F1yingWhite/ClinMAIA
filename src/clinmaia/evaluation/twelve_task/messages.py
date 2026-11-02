"""Prepare twelve-task messages using the historical units and compaction rules."""

from __future__ import annotations

import copy
import json
from typing import Any

from clinmaia.constants import SOURCE_TASK_LABEL_ALIASES
from clinmaia.evaluation.structured_outputs import LEGACY_SCHEMA_VERSION, SCHEMA_VERSION, canonical_schema_version
from clinmaia.evaluation.twelve_task.contracts import (
    JSON_ONLY_SUFFIX,
    TASK3_LEGACY_MM_EXTRA_INSTRUCTION,
    TASK3_STANDARD_UNIT_PATTERN,
    TASK_EXTRA_INSTRUCTIONS,
)


def normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized = copy.deepcopy(messages)
    for message in normalized:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for item in content:
            if not isinstance(item, dict) or item.get("type") != "image":
                continue
            image = item.get("image")
            if isinstance(image, str):
                from PIL import Image

                with Image.open(image) as img:
                    item["image"] = img.convert("RGB")
    return normalized


def message_content_text(content: Any) -> str:
    if isinstance(content, list):
        return "\n".join(
            str(item.get("text", "")) for item in content if isinstance(item, dict) and item.get("type") == "text"
        )
    return str(content)


def compact_task12_user_text(text: str) -> str | None:
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        payload = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    age_days = payload.get("age_days") or []
    weight_values = payload.get("weight_values") or []
    length_values = payload.get("length_height_values") or []
    head_values = payload.get("head_circumference_values") or []
    if not (
        isinstance(age_days, list)
        and isinstance(weight_values, list)
        and isinstance(length_values, list)
        and isinstance(head_values, list)
    ):
        return None
    if not (len(age_days) == len(weight_values) == len(length_values) == len(head_values) and len(age_days) > 0):
        return None
    keep = min(6, len(age_days))
    tail = slice(-keep, None)
    compact_lines = [
        "Child growth follow-up prediction.",
        f"Total historical visits: {len(age_days)}.",
        f"Latest {keep} visits: age_days: {age_days[tail]}.",
        f"Latest {keep} visits: weight_values(kg): {weight_values[tail]}.",
        f"Latest {keep} visits: length_height_values(cm): {length_values[tail]}.",
        f"Latest {keep} visits: head_circumference_values(cm): {head_values[tail]}.",
        f"target_age_days: {payload.get('target_age_days')}.",
        f"delta_days: {payload.get('delta_days')}.",
        'Return only {"target_weight_kg": number, "target_length_height_cm": number, "target_head_circumference_cm": number}.',
    ]
    return "\n".join(compact_lines)


def compact_task12_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    compacted = copy.deepcopy(messages)
    for message in compacted:
        if message.get("role") != "user":
            continue
        content = message.get("content", "")
        if isinstance(content, list):
            text = "\n".join(
                str(item.get("text", "")) for item in content if isinstance(item, dict) and item.get("type") == "text"
            )
        else:
            text = str(content)
        compacted_text = compact_task12_user_text(text)
        if compacted_text:
            message["content"] = compacted_text
            return compacted
    return compacted


def task3_standard_unit_from_messages(messages: list[dict[str, Any]]) -> str:
    """Resolve the prompt-declared unit without looking at the target answer."""
    text = "\n".join(
        message_content_text(message.get("content", "")) for message in messages if message.get("role") != "assistant"
    )
    units: set[str] = set()
    for match in TASK3_STANDARD_UNIT_PATTERN.finditer(text):
        value = match.group(1).lower()
        units.add("mm" if value in {"mm", "millimeter", "millimeters", "毫米"} else "cm")
    if len(units) > 1:
        raise ValueError("task3 prompt declares conflicting standard units")
    if units:
        return next(iter(units))
    # New exports use cm. Legacy sealed rows normally carry an explicit
    # standard_unit=millimeter marker, so absence must not silently select the
    # old contract.
    return "cm"


def generation_guard_text(
    task_key: str, messages: list[dict[str, Any]] | None = None, *, schema_version: str = SCHEMA_VERSION
) -> str:
    extra = JSON_ONLY_SUFFIX
    task_extra = TASK_EXTRA_INSTRUCTIONS.get(task_key)
    if task_key == "task3" and messages is not None and task3_standard_unit_from_messages(messages) == "mm":
        task_extra = TASK3_LEGACY_MM_EXTRA_INSTRUCTION
    if task_extra:
        extra = f"{extra}{task_extra}"
    if canonical_schema_version(schema_version) == LEGACY_SCHEMA_VERSION:
        # Legacy output tokens remain exact source values inside English guards.
        for source_label, english_label in sorted(
            SOURCE_TASK_LABEL_ALIASES.get(task_key, {}).items(), key=lambda pair: -len(pair[1])
        ):
            extra = extra.replace(english_label, source_label)
    return extra


def append_generation_guard(
    messages: list[dict[str, Any]], task_key: str, *, schema_version: str = SCHEMA_VERSION
) -> list[dict[str, Any]]:
    guarded = compact_task12_messages(messages) if task_key == "task12" else copy.deepcopy(messages)
    extra = generation_guard_text(task_key, guarded, schema_version=schema_version)
    if any(
        message.get("role") == "user" and extra in message_content_text(message.get("content", ""))
        for message in guarded
    ):
        return guarded
    guard_message = {"role": "user", "content": extra}
    if guarded and guarded[-1].get("role") == "user":
        content = guarded[-1].get("content", "")
        if isinstance(content, list):
            content.append({"type": "text", "text": f"\n{extra}"})
        else:
            guarded[-1]["content"] = f"{content}\n{extra}".strip()
    else:
        guarded.append(guard_message)
    return guarded

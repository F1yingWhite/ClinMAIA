"""Prepare task messages using declared units and output instructions."""

from __future__ import annotations

import copy
from typing import Any

from clinmaia.evaluation.structured_outputs import SCHEMA_VERSION, canonical_schema_version
from clinmaia.evaluation.task_outputs.contracts import (
    FETAL_GROWTH_MM_EXTRA_INSTRUCTION,
    FETAL_GROWTH_STANDARD_UNIT_PATTERN,
    JSON_ONLY_SUFFIX,
    TASK_EXTRA_INSTRUCTIONS,
    TASK_TARGET_FIELDS,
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


def fetal_growth_standard_unit_from_messages(messages: list[dict[str, Any]]) -> str:
    """Resolve the prompt-declared unit without looking at the target answer."""
    text = "\n".join(
        message_content_text(message.get("content", "")) for message in messages if message.get("role") != "assistant"
    )
    units: set[str] = set()
    for match in FETAL_GROWTH_STANDARD_UNIT_PATTERN.finditer(text):
        value = match.group(1).lower()
        units.add("mm" if value in {"mm", "millimeter", "millimeters", "毫米"} else "cm")
    if len(units) > 1:
        raise ValueError("M3-02 prompt declares conflicting standard units")
    if units:
        return next(iter(units))
    # Inputs without an explicit unit use centimetres.
    return "cm"


def generation_guard_text(
    task_key: str, messages: list[dict[str, Any]] | None = None, *, schema_version: str = SCHEMA_VERSION
) -> str:
    canonical_schema_version(schema_version)
    if task_key not in TASK_TARGET_FIELDS:
        raise ValueError(f"Unsupported task ID: {task_key!r}")
    extra = JSON_ONLY_SUFFIX
    task_extra = TASK_EXTRA_INSTRUCTIONS.get(task_key)
    if task_key == "M3-02" and messages is not None and fetal_growth_standard_unit_from_messages(messages) == "mm":
        task_extra = FETAL_GROWTH_MM_EXTRA_INSTRUCTION
    if task_extra:
        extra = f"{extra}{task_extra}"
    return extra


def append_generation_guard(
    messages: list[dict[str, Any]], task_key: str, *, schema_version: str = SCHEMA_VERSION
) -> list[dict[str, Any]]:
    guarded = copy.deepcopy(messages)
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

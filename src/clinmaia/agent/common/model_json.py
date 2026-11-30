"""Conservative model JSON parsing. Syntax repair never supplies domain values."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


class ModelJSONError(json.JSONDecodeError):
    def __init__(self, category: str, message: str, raw: str, repairs=()):
        super().__init__(message, raw, 0)
        self.category = category
        self.repairs = tuple(repairs)


@dataclass(frozen=True)
class JSONResult:
    value: Any
    raw: str
    normalized: str
    repairs: tuple[str, ...]
    warnings: tuple[str, ...]


def strip_leading_reasoning(text: str) -> str:
    """Only remove complete leading reasoning blocks, never text in JSON strings."""
    text = text.lstrip("\ufeff \t\r\n")
    while True:
        match = re.match(r"<(think|thinking)>.*?</\1>\s*", text, re.S | re.I)
        if not match:
            return text
        text = text[match.end() :]


def _loads(text: str) -> Any:
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate_key")
            result[key] = value
        return result

    def constant(value):
        raise ValueError("nonfinite_number")

    def number(value):
        result = float(value)
        if not __import__("math").isfinite(result):
            raise ValueError("nonfinite_number")
        return result

    return json.loads(text, object_pairs_hook=pairs, parse_constant=constant, parse_float=number)


def _scan(text: str):
    """Scan the FIRST outer container; never search its children as candidates."""
    stack = []
    quoted = escaped = False
    commas: list[int] = []
    for i, char in enumerate(text):
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
            continue
        if char == '"':
            quoted = True
        elif char in "{[":
            stack.append("}" if char == "{" else "]")
        elif char in "}]":
            if not stack or stack.pop() != char:
                raise ValueError("mismatched_brackets")
            if not stack:
                return i + 1, stack, quoted, commas
        elif char == ",":
            j = i + 1
            while j < len(text) and text[j].isspace():
                j += 1
            if j < len(text) and text[j] in "}]":
                commas.append(i)
    return len(text), stack, quoted, commas


def parse_model_json(
    raw: str,
    *,
    expected_type=None,
    validator: Callable[[Any], Any] | None = None,
    finish_reason: str | None = None,
    allow_terminal_closure: bool = False,
) -> JSONResult:
    """Repair wrappers/trailing commas. Closure requires explicit opt-in AND stop.

    validator must raise on invalid schema; its return value is ignored so model
    values are not replaced by a validator's coerced/default-filled representation.
    Unknown finish reasons never authorize closing incomplete containers.
    """
    repairs: list[str] = []
    warnings = ("generation_length_limit",) if finish_reason == "length" else ()

    def fail(category, message):
        raise ModelJSONError(category, message, raw, repairs)

    text = strip_leading_reasoning(raw).strip()
    if text != raw.strip():
        repairs.append("remove_bom_or_leading_reasoning")
    try:
        value = _loads(text)
    except ValueError as first:
        if not isinstance(first, json.JSONDecodeError):
            fail(str(first), str(first))
        start = re.search(r"[\[{]", text)
        if start is None:
            fail("syntax_error", "No JSON object or array")
            raise AssertionError("unreachable") from first
        prefix, candidate = text[: start.start()], text[start.start() :]
        try:
            end, stack, quoted, commas = _scan(candidate)
        except ValueError as exc:
            fail("syntax_error", str(exc))
        suffix = candidate[end:]
        # Ambiguous or malformed outer output is never reduced to a nested value.
        if any(c in suffix for c in "{}[]"):
            fail("ambiguous_output", "Multiple containers or stray brackets after JSON")
        if prefix or suffix:
            repairs.append("remove_outer_wrapper")
        text = candidate[:end]
        if stack:
            if quoted or not allow_terminal_closure or finish_reason != "stop":
                fail("incomplete_output", "Unclosed JSON; no safe terminal closure authorized")
            # Only accept a completed string or completed container at the end.
            # Numbers/literals may be cut off; do not guess their intended value.
            if text.rstrip()[-1:] not in ('"', "}", "]"):
                fail("incomplete_output", "Missing or potentially truncated terminal value")
            text += "".join(reversed(stack))
            repairs.append("close_terminal_containers")
        if commas:
            positions = set(commas)
            text = "".join(c for i, c in enumerate(text) if i not in positions)
            repairs.append("remove_trailing_commas")
        try:
            value = _loads(text)
        except ValueError as exc:
            fail("syntax_error" if isinstance(exc, json.JSONDecodeError) else str(exc), str(exc))
    if expected_type is not None and not isinstance(value, expected_type):
        fail("schema_error", "Unexpected JSON root type")
    if validator is not None:
        import copy

        try:
            validator(copy.deepcopy(value))
        except Exception as exc:
            fail("schema_error", str(exc))
    return JSONResult(value, raw, text, tuple(repairs), warnings)

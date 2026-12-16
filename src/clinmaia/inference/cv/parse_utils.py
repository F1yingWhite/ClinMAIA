"""Robust parsing of VLM outputs (JSON, markdown fences, thinking blocks, regex fallback)."""

from __future__ import annotations

import ast
import json
import re
from typing import Any

_CODE_FENCE_RE = re.compile(
    r"```(?:json|JSON|javascript|js)?\s*\n?(.*?)```",
    flags=re.DOTALL,
)
_THINKING_BLOCK_RE = re.compile(
    r"<think(?:ing)?>.*?</think(?:ing)?>",
    flags=re.DOTALL | re.IGNORECASE,
)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")


def strip_model_output(text: str) -> str:
    """Remove thinking blocks and leading boilerplate from raw model output."""
    text = (text or "").strip()
    if not text:
        return text

    if re.search(r"</think>", text, flags=re.IGNORECASE):
        text = re.split(r"</think>", text, flags=re.IGNORECASE)[-1].strip()
    if re.search(r"<think>", text, flags=re.IGNORECASE):
        text = re.sub(
            r"^.*?<think>\s*",
            "",
            text,
            count=1,
            flags=re.DOTALL | re.IGNORECASE,
        ).strip()

    text = _THINKING_BLOCK_RE.sub("", text).strip()
    text = re.sub(
        r"^(?:here(?:'s| is)|the answer is|output|response|result)\s*:\s*",
        "",
        text,
        count=1,
        flags=re.IGNORECASE,
    ).strip()
    return text


def _unwrap_code_fences(text: str) -> list[str]:
    matches = _CODE_FENCE_RE.findall(text)
    if matches:
        return [block.strip() for block in matches if block.strip()]
    return [text]


def _fix_trailing_commas(json_text: str) -> str:
    prev = None
    current = json_text
    while prev != current:
        prev = current
        current = _TRAILING_COMMA_RE.sub(r"\1", current)
    return current


def _balanced_brace_objects(text: str) -> list[str]:
    candidates: list[str] = []
    start = 0
    while True:
        start = text.find("{", start)
        if start < 0:
            break
        depth = 0
        in_string = False
        escape = False
        quote_char = ""
        for index in range(start, len(text)):
            ch = text[index]
            if in_string:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == quote_char:
                    in_string = False
                continue
            if ch in ('"', "'"):
                in_string = True
                quote_char = ch
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(text[start : index + 1])
                    start = index + 1
                    break
        else:
            start += 1
    return candidates


def _loads_dict(candidate: str) -> dict[str, Any] | None:
    candidate = candidate.strip()
    if not candidate:
        return None
    for text in (candidate, _fix_trailing_commas(candidate)):
        try:
            value = json.loads(text)
            if isinstance(value, dict):
                return value
        except json.JSONDecodeError:
            pass
        try:
            value = ast.literal_eval(text)
            if isinstance(value, dict):
                return value
        except (SyntaxError, ValueError):
            pass
    return None


def extract_fields_by_regex(text: str, fields: list[str]) -> dict[str, Any] | None:
    result: dict[str, Any] = {}
    for field in fields:
        match = re.search(
            rf'["\']?{re.escape(field)}["\']?\s*:\s*'
            r'("([^"\\]*(?:\\.[^"\\]*)*)"|\'([^\'\\]*(?:\\.[^\'\\]*)*)\'|([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)|\b(true|false)\b)',
            text,
            flags=re.IGNORECASE,
        )
        if not match:
            continue
        if match.group(5) is not None:
            result[field] = match.group(5).lower() == "true"
            continue
        raw = match.group(2) or match.group(3) or match.group(4)
        if raw is None:
            continue
        try:
            result[field] = float(raw)
        except ValueError:
            result[field] = raw.strip()
    return result if result else None


def extract_label_fallback(text: str) -> dict[str, Any] | None:
    patterns = [
        r'"label"\s*:\s*"([^"]+)"',
        r"'label'\s*:\s*'([^']+)'",
        r'"label"\s*:\s*\'([^\']+)\'',
        r"'label'\s*:\s*\"([^\"]+)\"",
        r"\blabel\s*[:=]\s*[\"']?([^\"'\n,}]+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            label = match.group(1).strip().rstrip(".,;")
            if label:
                return {"label": label}
    return None


def extract_json(text: str, fields: list[str] | None = None) -> dict[str, Any] | None:
    """Parse a model output string into a JSON dictionary."""
    text = strip_model_output(text)
    if not text:
        return None

    candidates: list[str] = []
    for segment in _unwrap_code_fences(text):
        candidates.append(segment)
        candidates.extend(_balanced_brace_objects(segment))

    if text not in candidates:
        candidates.insert(0, text)
        candidates.extend(_balanced_brace_objects(text))

    seen: set[str] = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        parsed = _loads_dict(candidate)
        if parsed is not None:
            return parsed

    label_obj = extract_label_fallback(text)
    if label_obj is not None:
        return label_obj

    if fields:
        return extract_fields_by_regex(text, fields)
    return None

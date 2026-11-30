from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

TOOL_REQUIREMENTS_PATH = Path(__file__).resolve().parents[1] / "config" / "tool_requirements.json"


@dataclass
class EvidenceEligibility:
    identifier: str
    eligible: bool
    required_missing: list[str] = field(default_factory=list)
    requirement: dict[str, Any] = field(default_factory=dict)

    @property
    def skip_reason(self) -> str | None:
        return None if self.eligible else "missing required evidence"


def _is_empty(value: Any) -> bool:
    if value in (None, "", [], {}):
        return True
    if isinstance(value, dict):
        return all(_is_empty(item) for item in value.values())
    if isinstance(value, list):
        return all(_is_empty(item) for item in value)
    return False


def path_exists(data: Any, path: str) -> bool:
    current = data
    parts = path.split(".")
    for index, part in enumerate(parts):
        if part == "*":
            if isinstance(current, list):
                return any(not _is_empty(item) for item in current)
            if isinstance(current, dict):
                return any(not _is_empty(item) for item in current.values())
            return False
        if isinstance(current, dict) and part in current:
            current = current[part]
            continue
        if isinstance(current, list):
            try:
                list_index = int(part)
            except ValueError:
                rest = ".".join(parts[index:])
                return any(path_exists(item, rest) for item in current)
            if 0 <= list_index < len(current):
                current = current[list_index]
                continue
        return False
    return not _is_empty(current)


@lru_cache(maxsize=1)
def load_tool_requirements() -> dict[str, dict[str, Any]]:
    try:
        payload = json.loads(TOOL_REQUIREMENTS_PATH.read_text(encoding="utf-8-sig"))
    except Exception:
        return {}
    tools = payload.get("tools", [])
    if not isinstance(tools, list):
        return {}
    return {str(item.get("toolName")): item for item in tools if isinstance(item, dict) and item.get("toolName")}


def evaluate_evidence_eligibility(identifier: str, evidence: dict[str, Any]) -> EvidenceEligibility:
    requirement = load_tool_requirements().get(str(identifier), {})
    missing: list[str] = []

    for path in requirement.get("requiredEvidence") or []:
        if not path_exists(evidence, str(path)):
            missing.append(str(path))

    for group in requirement.get("requiredAnyEvidence") or []:
        paths = [str(path) for path in group if path]
        if paths and not any(path_exists(evidence, path) for path in paths):
            missing.append(" OR ".join(paths))

    return EvidenceEligibility(
        identifier=str(identifier),
        eligible=not missing,
        required_missing=missing,
        requirement=requirement,
    )

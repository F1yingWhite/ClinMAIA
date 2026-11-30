"""Conservative object/time/condition checks; unknown context is not agreement."""

from __future__ import annotations

import re

from .state import ConflictClaim

GENERIC_TARGETS = {"", "overall_risk", "management_plan", "clinical_question", "department_summary"}


def normalized_horizon(value: str) -> str:
    value = value.strip().lower()
    return {"current_episode": "current_encounter"}.get(value, value)


def comparison_reason(left: ConflictClaim, right: ConflictClaim) -> str:
    if not left.agent_id or not right.agent_id or left.agent_id == right.agent_id:
        return "same_or_missing_agent"
    if left.target.strip() in GENERIC_TARGETS or right.target.strip() in GENERIC_TARGETS:
        return "unknown_target"
    if left.target.strip() != right.target.strip():
        return "different_target"
    if left.subject_id != right.subject_id:
        return "different_subject" if left.subject_id and right.subject_id else "unknown_subject"
    if left.subject_id == "ambiguous":
        return "unknown_subject"
    horizon = normalized_horizon(left.time_horizon)
    other = normalized_horizon(right.time_horizon)
    if horizon not in {"current_encounter", "follow_up", "next_step"} or other not in {
        "current_encounter",
        "follow_up",
        "next_step",
    }:
        return "unknown_time"
    if horizon != other:
        return "different_time"
    def normalize(value: str) -> str:
        return re.sub(r"\s+", "", value).strip("，,。;；")
    if normalize(left.condition) != normalize(right.condition):
        return "different_condition"
    return ""


def claims_comparable(left: ConflictClaim, right: ConflictClaim) -> bool:
    return not comparison_reason(left, right)

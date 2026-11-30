"""Genetics modality backend (M2-06, M2-07, M2-08) for ClinMAIA unified inference."""

from __future__ import annotations

from .service import DISPATCH_TASK, SERVICE_NAME, TASK_ALIASES, TASK_METADATA, health

__all__ = [
    "DISPATCH_TASK",
    "SERVICE_NAME",
    "TASK_ALIASES",
    "TASK_METADATA",
    "health",
]

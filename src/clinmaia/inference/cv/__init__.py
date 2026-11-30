"""Imaging / CV modality backend (13 obstetric & neonatal tasks) for ClinMAIA inference."""

from __future__ import annotations

from .service import SERVICE_NAME, TASK_ALIASES, TASK_METADATA, create_app

__all__ = [
    "SERVICE_NAME",
    "TASK_ALIASES",
    "TASK_METADATA",
    "create_app",
]

"""Time-series and CTG modality backend (11 active manuscript tasks) for ClinMAIA."""

from __future__ import annotations

from .ctg import align_ctg_series, generate_ctg_image
from .service import SERVICE_SOURCE, SUPPORTED_TASKS, TASK_ALIASES, create_app, get_service

__all__ = [
    "SERVICE_SOURCE",
    "SUPPORTED_TASKS",
    "TASK_ALIASES",
    "align_ctg_series",
    "create_app",
    "generate_ctg_image",
    "get_service",
]

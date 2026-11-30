"""Clinical text modality backend for ClinMAIA unified inference."""

from __future__ import annotations

from .service import SERVICE_NAME, TASK_ALIASES, TASK_METADATA, create_app, multitask_lora_status

__all__ = [
    "SERVICE_NAME",
    "TASK_ALIASES",
    "TASK_METADATA",
    "create_app",
    "multitask_lora_status",
]

"""Model and optional adapter selected for evaluation."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    name: str
    model_path: str
    adapter_path: str | None = None

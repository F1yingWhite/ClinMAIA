"""Adapters used by MDT agents to call external services."""

from .inference_8020_client import ModelTaskRegistry, RegistryInferenceClient

__all__ = ["ModelTaskRegistry", "RegistryInferenceClient"]

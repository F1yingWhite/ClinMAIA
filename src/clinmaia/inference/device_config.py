"""Device and base-model environment configuration for unified modality inference."""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_INFERENCE_DEVICE = "cuda"
DEFAULT_BASE_MODEL_RELPATH = Path("models") / "Qwen" / "Qwen3.5-9B"


def _env_first(*names: str) -> str | None:
    for name in names:
        value = os.environ.get(name)
        if value is not None and value.strip():
            return value.strip()
    return None


def configure_cuda_visible_devices() -> str:
    """Propagate an explicit GPU mask if configured without hardcoding a device index."""
    visible_devices = _env_first(
        "CLINMAIA_INFERENCE_CUDA_VISIBLE_DEVICES",
        "UNIFIED_INFERENCE_CUDA_VISIBLE_DEVICES",
        "CUDA_VISIBLE_DEVICES",
    )
    if visible_devices is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = visible_devices
        return visible_devices
    return ""


def inference_device() -> str:
    """Return the configured inference device (defaults to ``cuda``)."""
    return (
        _env_first("CLINMAIA_INFERENCE_DEVICE", "UNIFIED_INFERENCE_DEVICE", "INFERENCE_DEVICE")
        or DEFAULT_INFERENCE_DEVICE
    )


def unified_base_model_path() -> str:
    """Return the shared Qwen3.5-9B base model path from environment or default relative path."""
    configured = _env_first("CLINMAIA_BASE_MODEL_PATH", "UNIFIED_BASE_MODEL_PATH")
    if configured:
        return configured
    return str(Path.cwd() / DEFAULT_BASE_MODEL_RELPATH)


def base_model_path_for(modality: str, specific_env_var: str | None = None) -> str:
    """Resolve the base model path for a specific modality with unified fallback."""
    modality_upper = modality.upper()
    candidates: list[str] = []
    if specific_env_var:
        candidates.append(specific_env_var)
    candidates.extend([f"CLINMAIA_{modality_upper}_BASE_MODEL_PATH", f"{modality_upper}_BASE_MODEL_PATH"])
    return _env_first(*candidates) or unified_base_model_path()


def configure_base_model_environment() -> str:
    """Ensure modality base-model env vars default to the unified base model path."""
    base_model_path = unified_base_model_path()
    os.environ.setdefault("CLINMAIA_BASE_MODEL_PATH", base_model_path)
    os.environ.setdefault("UNIFIED_BASE_MODEL_PATH", base_model_path)
    os.environ.setdefault("TEXT_BASE_MODEL_PATH", base_model_path)
    os.environ.setdefault("TIME_SERIES_BASE_MODEL_PATH", base_model_path)
    os.environ.setdefault("CV_VLM_BASE_MODEL_PATH", base_model_path)
    os.environ.setdefault("GENEDIAG_BASE_MODEL", base_model_path)
    return base_model_path


def configure_inference_environment() -> tuple[str, str]:
    """Apply environment defaults for GPU visibility, device, and base model paths."""
    visible_devices = configure_cuda_visible_devices()
    device = inference_device()
    os.environ.setdefault("INFERENCE_DEVICE", device)
    configure_base_model_environment()
    return visible_devices, device

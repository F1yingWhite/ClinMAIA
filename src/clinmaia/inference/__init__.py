"""ClinMAIA Unified Modality Inference Service across CV, Genetics, Text, and Time-Series."""

from __future__ import annotations

from .device_config import (
    base_model_path_for,
    configure_base_model_environment,
    configure_cuda_visible_devices,
    configure_inference_environment,
    inference_device,
    unified_base_model_path,
)
from .shared_lora_runtime import (
    LoraTaskRuntimeConfig,
    SharedLoraHandle,
    clear_shared_lora_runtime_config_cache,
    get_shared_lora_handle,
    load_lora_runtime_config,
    model_family_for_path,
    read_adapter_base_model_path,
    run_with_shared_lora,
    service_lora_task_config,
    shared_lora_runtime_snapshot,
)

__all__ = [
    "LoraTaskRuntimeConfig",
    "SharedLoraHandle",
    "base_model_path_for",
    "clear_shared_lora_runtime_config_cache",
    "configure_base_model_environment",
    "configure_cuda_visible_devices",
    "configure_inference_environment",
    "get_shared_lora_handle",
    "inference_device",
    "load_lora_runtime_config",
    "model_family_for_path",
    "read_adapter_base_model_path",
    "run_with_shared_lora",
    "service_lora_task_config",
    "shared_lora_runtime_snapshot",
    "unified_base_model_path",
]

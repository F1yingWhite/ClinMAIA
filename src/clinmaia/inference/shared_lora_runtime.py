"""Shared base-model LoRA adapter runtime for ClinMAIA modality inference."""

from __future__ import annotations

import json
import logging
import os
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

SERVICE_ROOT = Path(__file__).resolve().parent
RUNTIME_CONFIG_PATH = SERVICE_ROOT / "lora_runtime_config.json"


def resolve_lora_root() -> Path:
    """Resolve the root directory containing modality LoRA adapters."""
    configured = os.environ.get("CLINMAIA_LORA_ROOT") or os.environ.get("LORA_ROOT")
    if configured and configured.strip():
        return Path(configured).expanduser()
    return Path.cwd() / "models" / "lora"


@dataclass(frozen=True)
class LoraTaskRuntimeConfig:
    """Declarative LoRA adapter configuration for one modality or task."""

    task_name: str
    adapter_path: Path
    runtime_mode: str = "per_task"
    runtime_group: str = "default"
    base_model_path: str | None = None
    base_model_env_var: str | None = None
    default_base_model_path: str | None = None
    model_family: str | None = None
    processor_path: Path | None = None
    dtype: str | None = None
    device_map: str | None = "auto"


@dataclass(frozen=True)
class SharedLoraHandle:
    """Active handle to a shared base model with a selected PEFT adapter."""

    model: Any
    tokenizer: Any
    processor: Any | None
    base_model_path: str
    adapter_name: str
    model_family: str


_dependencies: tuple[Any, Any, Any, Any, Any, Any] | None = None
_config_cache: dict[str, dict[str, LoraTaskRuntimeConfig]] | None = None
_shared_runtimes: dict[tuple[str, str, str, str | None, str], dict[str, Any]] = {}
_runtime_registry_lock = threading.RLock()


def _load_dependencies() -> tuple[Any, Any, Any, Any, Any, Any]:
    global _dependencies
    if _dependencies is None:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer

        auto_image_text: Any = None
        try:
            from transformers import AutoModelForImageTextToText

            auto_image_text = AutoModelForImageTextToText
        except ImportError:
            auto_image_text = None

        _dependencies = (
            torch,
            PeftModel,
            AutoModelForCausalLM,
            auto_image_text,
            AutoProcessor,
            AutoTokenizer,
        )
    return _dependencies


def _resolve_path(value: str | None, *, base_dir: Path = SERVICE_ROOT) -> Path | None:
    if value is None or not str(value).strip():
        return None
    raw = str(value).strip()
    lora_root = resolve_lora_root()
    replacements = {
        "{project_root}": str(Path.cwd()),
        "{lora_root}": str(lora_root),
        "{service_root}": str(SERVICE_ROOT),
        "{text_tools_root}": str(SERVICE_ROOT / "text"),
        "{time_series_root}": str(SERVICE_ROOT / "timeseries"),
        "{cv_tools_root}": str(SERVICE_ROOT / "cv"),
        "{cv_resources_root}": str(SERVICE_ROOT / "cv"),
    }
    for marker, replacement in replacements.items():
        raw = raw.replace(marker, replacement)
    path = Path(raw).expanduser()
    return path if path.is_absolute() else base_dir / path


def load_lora_runtime_config(
    config_path: Path | None = None,
) -> dict[str, dict[str, LoraTaskRuntimeConfig]]:
    """Load modality LoRA runtime mappings from JSON."""
    global _config_cache
    env_override = os.environ.get("CLINMAIA_LORA_RUNTIME_CONFIG")
    default_path = Path(env_override).expanduser() if env_override else RUNTIME_CONFIG_PATH
    path = config_path or default_path
    if _config_cache is not None and path == RUNTIME_CONFIG_PATH and not env_override:
        return _config_cache
    if not path.exists():
        empty: dict[str, dict[str, LoraTaskRuntimeConfig]] = {}
        if path == RUNTIME_CONFIG_PATH and not env_override:
            _config_cache = empty
        return empty

    raw = json.loads(path.read_text(encoding="utf-8"))
    services = raw.get("services", {}) if isinstance(raw, dict) else {}
    parsed: dict[str, dict[str, LoraTaskRuntimeConfig]] = {}
    for service_name, service_config in services.items():
        if not isinstance(service_config, dict):
            continue
        tasks = service_config.get("tasks", {})
        if not isinstance(tasks, dict):
            continue
        service_tasks: dict[str, LoraTaskRuntimeConfig] = {}
        for task_name, task_config in tasks.items():
            if not isinstance(task_config, dict):
                continue
            adapter_path = _resolve_path(task_config.get("adapter_path"))
            if adapter_path is None:
                continue
            processor_path = _resolve_path(task_config.get("processor_path"))
            service_tasks[str(task_name)] = LoraTaskRuntimeConfig(
                task_name=str(task_name),
                adapter_path=adapter_path,
                runtime_mode=str(task_config.get("runtime_mode", "per_task")),
                runtime_group=str(task_config.get("runtime_group", "default")),
                base_model_path=task_config.get("base_model_path"),
                base_model_env_var=task_config.get("base_model_env_var"),
                default_base_model_path=task_config.get("default_base_model_path"),
                model_family=task_config.get("model_family"),
                processor_path=processor_path,
                dtype=task_config.get("dtype"),
                device_map=task_config.get("device_map", "auto"),
            )
        parsed[str(service_name)] = service_tasks

    if path == RUNTIME_CONFIG_PATH and not env_override:
        _config_cache = parsed
    return parsed


def service_lora_task_config(service_name: str) -> dict[str, LoraTaskRuntimeConfig]:
    """Return LoRA task configurations registered under ``service_name``."""
    return load_lora_runtime_config().get(service_name, {})


def read_adapter_base_model_path(adapter_path: Path | None) -> str | None:
    """Read ``base_model_name_or_path`` from an adapter's ``adapter_config.json``."""
    if adapter_path is None:
        return None
    config_path = adapter_path / "adapter_config.json"
    if not config_path.exists():
        return None
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    value = config.get("base_model_name_or_path")
    return value.strip() if isinstance(value, str) and value.strip() else None


def model_family_for_path(base_model_path: str, configured: str | None = None) -> str:
    """Infer whether ``base_model_path`` is an ``image_text`` or ``causal_lm`` model."""
    if configured and configured.strip():
        return configured.strip().lower()
    model_path = Path(base_model_path)
    try:
        config = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        normalized = base_model_path.replace("\\", "/").lower()
        if any(marker in normalized for marker in ("vl", "vision", "qwen3.5", "qwen35", "3.5-")):
            return "image_text"
        return "causal_lm"
    markers = " ".join(
        [
            str(config.get("model_type", "")),
            " ".join(str(item) for item in config.get("architectures", [])),
            base_model_path,
        ]
    ).lower()
    if (
        config.get("vision_config")
        or config.get("vision_encoder_config")
        or config.get("image_token_id") is not None
        or config.get("image_token_index") is not None
        or any(marker in markers for marker in ("vl", "vision", "llava", "internvl", "qwen3vl", "qwen2_5_vl"))
    ):
        return "image_text"
    return "causal_lm"


def _dtype_from_name(dtype_name: str | None) -> Any:
    torch, *_ = _load_dependencies()
    normalized = (dtype_name or "auto").strip().lower()
    if normalized == "auto":
        return torch.bfloat16 if torch.cuda.is_available() else torch.float32
    dtype_map = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if normalized not in dtype_map:
        raise ValueError(f"unsupported LoRA runtime dtype: {dtype_name}")
    return dtype_map[normalized]


def _load_base_model(base_model_path: str, model_family: str, dtype: Any, device_map: str | None) -> Any:
    _, _, auto_causal_lm, auto_image_text, _, _ = _load_dependencies()
    load_kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
    }
    if device_map:
        load_kwargs["device_map"] = device_map
    if model_family == "image_text":
        config: Any = None
        auto_multimodal_cls: Any = None
        try:
            from transformers import AutoConfig, AutoModelForMultimodalLM

            config = AutoConfig.from_pretrained(base_model_path, trust_remote_code=True)
            auto_multimodal_cls = AutoModelForMultimodalLM
        except (ImportError, OSError, ValueError):
            config = None
            auto_multimodal_cls = None
        if getattr(config, "model_type", None) == "qwen3_5" and auto_multimodal_cls is not None:
            load_kwargs["torch_dtype"] = dtype
            return auto_multimodal_cls.from_pretrained(base_model_path, config=config, **load_kwargs)
        if auto_image_text is None:
            raise RuntimeError("transformers.AutoModelForImageTextToText is unavailable")
        load_kwargs["dtype"] = dtype
        return auto_image_text.from_pretrained(base_model_path, **load_kwargs)
    load_kwargs["torch_dtype"] = dtype
    return auto_causal_lm.from_pretrained(base_model_path, **load_kwargs)


def _load_processor_and_tokenizer(
    *,
    model_family: str,
    base_model_path: str,
    adapter_path: Path,
    processor_path: Path | None,
) -> tuple[Any | None, Any]:
    _, _, _, _, auto_processor, auto_tokenizer = _load_dependencies()
    preferred_path = processor_path or adapter_path
    if model_family == "image_text":
        try:
            processor = auto_processor.from_pretrained(str(preferred_path), trust_remote_code=True)
        except Exception:
            processor = auto_processor.from_pretrained(base_model_path, trust_remote_code=True)
        tokenizer = getattr(processor, "tokenizer", None)
        if tokenizer is None:
            tokenizer = auto_tokenizer.from_pretrained(base_model_path, trust_remote_code=True, use_fast=False)
    else:
        processor = None
        try:
            tokenizer = auto_tokenizer.from_pretrained(str(preferred_path), trust_remote_code=True, use_fast=False)
        except Exception:
            tokenizer = auto_tokenizer.from_pretrained(base_model_path, trust_remote_code=True, use_fast=False)

    if getattr(tokenizer, "pad_token_id", None) is None and getattr(tokenizer, "eos_token_id", None) is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    return processor, tokenizer


def _runtime_key(
    *,
    base_model_path: str,
    model_family: str,
    dtype_name: str | None,
    device_map: str | None,
    runtime_group: str,
) -> tuple[str, str, str, str | None, str]:
    dtype_key = (dtype_name or "auto").strip().lower()
    return (base_model_path, model_family, dtype_key, device_map, runtime_group)


def _get_or_create_runtime(
    *,
    base_model_path: str,
    model_family: str,
    dtype_name: str | None,
    device_map: str | None,
    runtime_group: str,
) -> dict[str, Any]:
    key = _runtime_key(
        base_model_path=base_model_path,
        model_family=model_family,
        dtype_name=dtype_name,
        device_map=device_map,
        runtime_group=runtime_group,
    )
    runtime = _shared_runtimes.get(key)
    if runtime is not None:
        return runtime

    with _runtime_registry_lock:
        runtime = _shared_runtimes.get(key)
        if runtime is not None:
            return runtime
        logger.info(
            "Loading shared LoRA base model: %s (%s, group=%s)",
            base_model_path,
            model_family,
            runtime_group,
        )
        base_model = _load_base_model(base_model_path, model_family, _dtype_from_name(dtype_name), device_map)
        runtime = {
            "model": None,
            "base_model": base_model,
            "model_family": model_family,
            "loaded_adapters": set(),
            "processors": {},
            "tokenizers": {},
            "lock": threading.RLock(),
            "key": key,
        }
        _shared_runtimes[key] = runtime
        return runtime


def get_shared_lora_handle(
    *,
    adapter_name: str,
    base_model_path: str,
    adapter_path: Path | str,
    model_family: str | None = None,
    processor_path: Path | str | None = None,
    dtype_name: str | None = None,
    device_map: str | None = "auto",
    runtime_group: str = "default",
) -> SharedLoraHandle:
    """Attach (if needed) and activate ``adapter_name`` on a shared base model."""
    _, peft_model_cls, *_ = _load_dependencies()
    adapter_dir = Path(adapter_path)
    processor_dir = Path(processor_path) if processor_path is not None else None
    resolved_family = model_family_for_path(base_model_path, model_family)
    runtime = _get_or_create_runtime(
        base_model_path=base_model_path,
        model_family=resolved_family,
        dtype_name=dtype_name,
        device_map=device_map,
        runtime_group=runtime_group,
    )

    with runtime["lock"]:
        if runtime["model"] is None:
            logger.info("Loading first shared LoRA adapter %s from %s", adapter_name, adapter_dir)
            loaded_model: Any = peft_model_cls.from_pretrained(
                runtime["base_model"],
                str(adapter_dir),
                adapter_name=adapter_name,
            )
            loaded_model.eval()
            runtime["model"] = loaded_model
            runtime["loaded_adapters"].add(adapter_name)
        elif adapter_name not in runtime["loaded_adapters"]:
            logger.info("Loading shared LoRA adapter %s from %s", adapter_name, adapter_dir)
            runtime["model"].load_adapter(str(adapter_dir), adapter_name=adapter_name)
            runtime["loaded_adapters"].add(adapter_name)

        if adapter_name not in runtime["tokenizers"]:
            processor, tokenizer = _load_processor_and_tokenizer(
                model_family=resolved_family,
                base_model_path=base_model_path,
                adapter_path=adapter_dir,
                processor_path=processor_dir,
            )
            runtime["processors"][adapter_name] = processor
            runtime["tokenizers"][adapter_name] = tokenizer

        model = runtime["model"]
        model.set_adapter(adapter_name)
        model.eval()
        return SharedLoraHandle(
            model=model,
            tokenizer=runtime["tokenizers"][adapter_name],
            processor=runtime["processors"].get(adapter_name),
            base_model_path=base_model_path,
            adapter_name=adapter_name,
            model_family=resolved_family,
        )


def run_with_shared_lora(
    *,
    adapter_name: str,
    base_model_path: str,
    adapter_path: Path | str,
    callback: Callable[[SharedLoraHandle], Any],
    model_family: str | None = None,
    processor_path: Path | str | None = None,
    dtype_name: str | None = None,
    device_map: str | None = "auto",
    runtime_group: str = "default",
) -> tuple[Any, SharedLoraHandle]:
    """Execute ``callback`` while holding the runtime lock for ``adapter_name``."""
    resolved_family = model_family_for_path(base_model_path, model_family)
    runtime = _get_or_create_runtime(
        base_model_path=base_model_path,
        model_family=resolved_family,
        dtype_name=dtype_name,
        device_map=device_map,
        runtime_group=runtime_group,
    )
    with runtime["lock"]:
        handle = get_shared_lora_handle(
            adapter_name=adapter_name,
            base_model_path=base_model_path,
            adapter_path=adapter_path,
            model_family=resolved_family,
            processor_path=processor_path,
            dtype_name=dtype_name,
            device_map=device_map,
            runtime_group=runtime_group,
        )
        return callback(handle), handle


def shared_lora_runtime_snapshot() -> dict[str, list[str]]:
    """Return a summary of currently loaded shared base models and attached adapters."""
    snapshot: dict[str, list[str]] = {}
    for key, runtime in _shared_runtimes.items():
        base_model_path, model_family, dtype_name, device_map, runtime_group = key
        label = f"{base_model_path}::{model_family}::{dtype_name}::{device_map or 'none'}::{runtime_group}"
        snapshot[label] = sorted(runtime["loaded_adapters"])
    return snapshot


def clear_shared_lora_runtime_config_cache() -> None:
    """Clear the parsed LoRA runtime JSON config cache."""
    global _config_cache
    _config_cache = None

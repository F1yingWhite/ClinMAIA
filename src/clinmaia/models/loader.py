from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    import torch
    from transformers import BitsAndBytesConfig

LLAVA_TEXT_ONLY_MODEL_TYPES = {"llava_qwen2", "llava_mistral", "llava_llama"}


def dtype_from_name(name: str) -> torch.dtype:
    import torch

    if name == "bfloat16":
        return torch.bfloat16
    if name == "float16":
        return torch.float16
    if name == "float32":
        return torch.float32
    raise ValueError(f"Unsupported torch dtype: {name}")


def world_size() -> int:
    import os

    return int(os.environ.get("WORLD_SIZE", "1"))


def normalize_device_map(model_cfg: dict[str, Any]) -> Any:
    device_map = model_cfg.get("device_map")
    if isinstance(device_map, str) and device_map.lower() in {"", "none", "null"}:
        device_map = None
    if world_size() > 1 and device_map == "auto":
        raise ValueError("DDP training cannot use device_map='auto'. Set model.device_map to null.")
    return device_map


def build_quant_config(model_cfg: dict[str, Any]) -> BitsAndBytesConfig | None:
    from transformers import BitsAndBytesConfig

    if not model_cfg.get("load_in_4bit", False):
        return None
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=dtype_from_name(model_cfg.get("torch_dtype", "bfloat16")),
        bnb_4bit_quant_type=model_cfg.get("bnb_4bit_quant_type", "nf4"),
        bnb_4bit_use_double_quant=bool(model_cfg.get("bnb_4bit_use_double_quant", True)),
    )


def read_model_config(model_path: str) -> dict[str, Any]:
    config_path = Path(model_path) / "config.json"
    with config_path.open("r", encoding="utf-8") as f:
        return cast(dict[str, Any], json.load(f))


def text_only_model_class(model_type: str) -> Any | None:
    from transformers import LlamaForCausalLM, MistralForCausalLM, Qwen2ForCausalLM

    if model_type == "llava_qwen2":
        return Qwen2ForCausalLM
    if model_type == "llava_mistral":
        return MistralForCausalLM
    if model_type == "llava_llama":
        return LlamaForCausalLM
    return None


def text_only_model_config(model_path: str, model_type: str) -> Any | None:
    from transformers import LlamaConfig, MistralConfig, Qwen2Config

    if model_type not in LLAVA_TEXT_ONLY_MODEL_TYPES:
        return None
    config = read_model_config(model_path)
    config["model_type"] = model_type.replace("llava_", "")
    config.pop("architectures", None)
    if model_type == "llava_qwen2":
        return Qwen2Config.from_dict(config)
    if model_type == "llava_mistral":
        return MistralConfig.from_dict(config)
    return LlamaConfig.from_dict(config)


def _resolve_remote_class(auto_map: dict[str, str], model_path: str) -> Any | None:
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    for auto_key in ("AutoModelForImageTextToText", "AutoModelForCausalLM", "AutoModel"):
        class_ref = auto_map.get(auto_key, "")
        if class_ref in ("", "AutoModelForCausalLM", "AutoModel", "AutoModelForImageTextToText"):
            continue
        return get_class_from_dynamic_module(class_ref, model_path, local_files_only=True)
    return None


def model_auto_class(model_path: str, model_type: str) -> Any:
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    text_model_cls = text_only_model_class(model_type)
    if text_model_cls is not None:
        return text_model_cls

    config = read_model_config(model_path)
    auto_map = config.get("auto_map") or {}

    resolved = _resolve_remote_class(auto_map, model_path)
    if resolved is not None:
        return resolved
    architectures = [str(item).lower() for item in config.get("architectures", [])]
    if (
        model_type.startswith(("qwen2_5_vl", "qwen3_vl"))
        or model_type in {"qwen3_5", "gemma3"}
        or any("forconditionalgeneration" in architecture for architecture in architectures)
    ):
        return AutoModelForImageTextToText
    return AutoModelForCausalLM


def build_model_load_kwargs(
    model_cfg: dict[str, Any],
    model_type: str,
    quant_config: BitsAndBytesConfig | None,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "trust_remote_code": bool(model_cfg.get("trust_remote_code", True)),
        "dtype": dtype_from_name(model_cfg.get("torch_dtype", "bfloat16")),
        "quantization_config": quant_config,
        "attn_implementation": model_cfg.get("attn_implementation", "sdpa"),
        "low_cpu_mem_usage": bool(model_cfg.get("low_cpu_mem_usage", True)),
    }
    config = text_only_model_config(model_cfg["model_path"], model_type)
    if config is not None:
        kwargs["config"] = config
    device_map = normalize_device_map(model_cfg)
    if device_map is not None:
        kwargs["device_map"] = device_map
    return kwargs

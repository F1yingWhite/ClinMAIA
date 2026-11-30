"""LoRA initialization, trainable-tower selection and gradient checkpointing."""

from __future__ import annotations

import copy
import json
import types
from pathlib import Path
from typing import Any, cast

from clinmaia.training.runtime_config import resolve_project_path


def _string_list(value: Any, *, field: str, allow_none: bool = False) -> list[str] | None:
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"{field} must be a list of strings")
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"{field} must be a list of strings")
    return cast(list[str], list(value))


def normalized_lora_signature(peft_cfg: dict[str, Any]) -> dict[str, Any]:
    """Return the normalized PEFT settings used to build the LoRA config."""
    rank_pattern = peft_cfg.get("rank_pattern") or {}
    alpha_pattern = peft_cfg.get("alpha_pattern") or {}
    if not isinstance(rank_pattern, dict):
        raise ValueError("peft.rank_pattern must be a mapping")
    if not isinstance(alpha_pattern, dict):
        raise ValueError("peft.alpha_pattern must be a mapping")
    return {
        "r": int(peft_cfg.get("lora_r", 16)),
        "lora_alpha": int(peft_cfg.get("lora_alpha", 32)),
        "lora_dropout": float(peft_cfg.get("lora_dropout", 0.05)),
        "bias": str(peft_cfg.get("bias", "none")),
        "target_modules": _string_list(peft_cfg.get("target_modules"), field="peft.target_modules"),
        "target_module_prefixes": _string_list(
            peft_cfg.get("target_module_prefixes"),
            field="peft.target_module_prefixes",
            allow_none=True,
        ),
        "forbidden_module_prefixes": _string_list(
            peft_cfg.get("forbidden_module_prefixes"),
            field="peft.forbidden_module_prefixes",
            allow_none=True,
        ),
        "fan_in_fan_out": bool(peft_cfg.get("fan_in_fan_out", False)),
        "use_rslora": bool(peft_cfg.get("use_rslora", False)),
        "use_dora": bool(peft_cfg.get("use_dora", False)),
        "modules_to_save": _string_list(peft_cfg.get("modules_to_save"), field="peft.modules_to_save", allow_none=True),
        "init_lora_weights": peft_cfg.get("init_lora_weights", True),
        "rank_pattern": copy.deepcopy(rank_pattern),
        "alpha_pattern": copy.deepcopy(alpha_pattern),
        "lora_bias": bool(peft_cfg.get("lora_bias", False)),
    }


def resolve_initial_adapter(
    peft_cfg: dict[str, Any],
    *,
    model_path: Path,
    output_dir: Path,
) -> Path | None:
    """Validate an optional LoRA adapter used to initialize continuation training."""
    configured = peft_cfg.get("initial_adapter_path")
    if configured is None or configured == "":
        peft_cfg["resolved_initialization_mode"] = "base_model_new_adapter"
        peft_cfg["resolved_init_adapter_artifacts"] = {}
        return None

    adapter_path = resolve_project_path(str(configured))
    if adapter_path == output_dir:
        raise ValueError("peft.initial_adapter_path must differ from training.output_dir")
    if not adapter_path.is_dir():
        raise FileNotFoundError(f"initial LoRA adapter directory is missing: {adapter_path}")
    config_path = adapter_path / "adapter_config.json"
    weight_candidates = [
        adapter_path / "adapter_model.safetensors",
        adapter_path / "adapter_model.bin",
    ]
    weights = [path for path in weight_candidates if path.is_file()]
    if not config_path.is_file() or len(weights) != 1:
        raise ValueError(
            "initial LoRA adapter requires adapter_config.json and exactly one supported adapter weight file"
        )

    adapter_config = json.loads(config_path.read_text(encoding="utf-8"))
    signature = normalized_lora_signature(peft_cfg)
    expected = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": signature["r"],
        "lora_alpha": signature["lora_alpha"],
        "lora_dropout": signature["lora_dropout"],
        "bias": signature["bias"],
        "fan_in_fan_out": signature["fan_in_fan_out"],
        "use_rslora": signature["use_rslora"],
        "use_dora": signature["use_dora"],
        "modules_to_save": signature["modules_to_save"],
        "rank_pattern": signature["rank_pattern"],
        "alpha_pattern": signature["alpha_pattern"],
        "lora_bias": signature["lora_bias"],
    }
    mismatches = {
        key: {"expected": value, "actual": adapter_config.get(key)}
        for key, value in expected.items()
        if adapter_config.get(key) != value
    }
    configured_targets = set(signature["target_modules"])
    adapter_targets = adapter_config.get("target_modules")
    if not isinstance(adapter_targets, list) or set(adapter_targets) != configured_targets:
        mismatches["target_modules"] = {
            "expected": sorted(configured_targets),
            "actual": sorted(adapter_targets) if isinstance(adapter_targets, list) else adapter_targets,
        }
    adapter_base = Path(str(adapter_config.get("base_model_name_or_path", ""))).expanduser()
    adapter_base = (adapter_path / adapter_base).resolve() if not adapter_base.is_absolute() else adapter_base.resolve()
    if adapter_base != model_path:
        mismatches["base_model_name_or_path"] = {
            "expected": str(model_path),
            "actual": str(adapter_base),
        }
    if mismatches:
        raise ValueError(
            "initial LoRA adapter is incompatible with the continuation config: "
            + json.dumps(mismatches, ensure_ascii=False, sort_keys=True)
        )

    artifacts = {}
    for path in (config_path, weights[0]):
        stat = path.stat()
        if stat.st_size == 0:
            raise ValueError(f"Empty initial adapter artifact: {path}")
        artifacts[path.name] = {
            "bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "inode": stat.st_ino,
            "device": stat.st_dev,
        }
    peft_cfg["initial_adapter_path"] = str(adapter_path)
    peft_cfg["resolved_initialization_mode"] = "existing_adapter_trainable"
    peft_cfg["resolved_init_adapter_artifacts"] = artifacts
    return adapter_path


def _is_within_module_prefix(name: str, prefix: str) -> bool:
    """Match a module prefix before or after wrappers added by PEFT."""
    normalized_name = name.strip(".")
    normalized_prefix = prefix.strip(".")
    return (
        normalized_name == normalized_prefix
        or normalized_name.startswith(f"{normalized_prefix}.")
        or normalized_name.endswith(f".{normalized_prefix}")
        or f".{normalized_prefix}." in normalized_name
    )


def resolve_lora_target_modules(
    model: Any,
    target_modules: list[str],
    *,
    target_module_prefixes: list[str] | None,
    forbidden_module_prefixes: list[str] | None,
) -> list[str]:
    """Resolve suffix targets to exact module names inside approved model towers."""
    if not target_module_prefixes:
        return list(target_modules)

    forbidden = forbidden_module_prefixes or []
    resolved: list[str] = []
    matched_targets: set[str] = set()
    for name, _module in model.named_modules():
        matching_targets = [target for target in target_modules if name == target or name.endswith(f".{target}")]
        if not matching_targets:
            continue
        if not any(_is_within_module_prefix(name, prefix) for prefix in target_module_prefixes):
            continue
        if any(_is_within_module_prefix(name, prefix) for prefix in forbidden):
            continue
        resolved.append(name)
        matched_targets.update(matching_targets)

    missing = sorted(set(target_modules) - matched_targets)
    if missing:
        raise ValueError("LoRA targets were not found under peft.target_module_prefixes: " + ", ".join(missing))
    if not resolved:
        raise ValueError("no LoRA target modules were resolved inside the approved module prefixes")
    return sorted(set(resolved))


def freeze_module_prefixes(model: Any, prefixes: list[str] | None) -> list[str]:
    """Explicitly freeze all parameters in protected model towers."""
    if not prefixes:
        return []
    frozen: list[str] = []
    for name, parameter in model.named_parameters():
        if any(_is_within_module_prefix(name, prefix) for prefix in prefixes):
            parameter.requires_grad_(False)
            frozen.append(name)
    return sorted(frozen)


def unfuse_frozen_bfloat16_linear_bias(
    model: Any,
    *,
    prefixes: list[str] | None,
) -> dict[str, Any]:
    """Avoid the CUDA 13 fused BF16 bias path inside protected frozen towers."""
    import torch

    if not prefixes:
        raise ValueError("unfused frozen BF16 linear bias requires protected module prefixes")

    def unfused_forward(module: Any, inputs: Any) -> Any:
        return torch.nn.functional.linear(inputs, module.weight, None) + module.bias

    patched: list[str] = []
    for name, module in model.named_modules():
        if not any(_is_within_module_prefix(name, prefix) for prefix in prefixes):
            continue
        if not isinstance(module, torch.nn.Linear) or module.bias is None:
            continue
        if module.weight.dtype != torch.bfloat16 or module.bias.dtype != torch.bfloat16:
            continue
        if any(parameter.requires_grad for parameter in module.parameters(recurse=False)):
            raise ValueError(f"refusing to alter a trainable linear module: {name}")
        cast(Any, module).forward = types.MethodType(unfused_forward, module)
        patched.append(name)
    if not patched:
        raise ValueError("unfused frozen BF16 linear bias matched no modules")
    return {
        "patched_module_count": len(patched),
        "protected_prefixes": list(prefixes),
        "patched_modules": patched,
    }


def enable_scoped_gradient_checkpointing(
    model: Any,
    *,
    excluded_prefixes: list[str] | None,
) -> dict[str, Any]:
    """Enable checkpointing while keeping frozen towers on ordinary forward."""
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    excluded: list[str] = []
    enabled: list[str] = []
    for name, module in model.named_modules():
        if not hasattr(module, "gradient_checkpointing"):
            continue
        if any(_is_within_module_prefix(name, prefix) for prefix in (excluded_prefixes or [])):
            module.gradient_checkpointing = False
            excluded.append(name)
        elif module.gradient_checkpointing:
            enabled.append(name)
    if not enabled:
        raise ValueError("scoped gradient checkpointing enabled no trainable-tower modules")
    return {
        "enabled_module_count": len(enabled),
        "excluded_frozen_module_count": len(excluded),
        "excluded_prefixes": list(excluded_prefixes or []),
    }


def audit_lora_trainable_parameters(
    model: Any,
    *,
    target_module_prefixes: list[str] | None,
    forbidden_module_prefixes: list[str] | None,
) -> dict[str, Any]:
    """Fail if PEFT made any parameter outside the approved model tower trainable."""
    trainable_names: list[str] = []
    trainable_parameter_count = 0
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        trainable_names.append(name)
        trainable_parameter_count += int(parameter.numel())

    if not trainable_names:
        raise ValueError("LoRA injection produced no trainable parameters")
    forbidden = forbidden_module_prefixes or []
    forbidden_trainable = [
        name for name in trainable_names if any(_is_within_module_prefix(name, prefix) for prefix in forbidden)
    ]
    if forbidden_trainable:
        raise ValueError("forbidden model tower contains trainable parameters: " + ", ".join(forbidden_trainable[:10]))
    if target_module_prefixes:
        outside_approved = [
            name
            for name in trainable_names
            if not any(_is_within_module_prefix(name, prefix) for prefix in target_module_prefixes)
        ]
        if outside_approved:
            raise ValueError(
                "trainable parameters exist outside peft.target_module_prefixes: " + ", ".join(outside_approved[:10])
            )

    return {
        "trainable_tensor_count": len(trainable_names),
        "trainable_parameter_count": trainable_parameter_count,
        "trainable_parameter_names": sorted(trainable_names),
        "forbidden_trainable_tensor_count": 0,
    }

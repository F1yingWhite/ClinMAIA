from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
from typing import Any, cast

from clinmaia.models.loader import build_model_load_kwargs, build_quant_config, text_only_model_class
from clinmaia.models.patches import patch_remote_model_class, prepare_quantized_model_for_lora
from clinmaia.models.tokenizer import align_model_token_config, get_tokenizer, load_processor
from clinmaia.training.adaptive_batch import (
    MacroBatchCollator,
    bind_local_cuda_device,
    create_adaptive_trainer_class,
)
from clinmaia.training.batch_config import AdaptiveBatchConfig
from clinmaia.training.error_logging import native_fault_log, record_training_exception
from clinmaia.training.image_loading import collect_image_paths, preload_image_bytes
from clinmaia.training.model_adapters import configure_processor
from clinmaia.training.run_config import read_run_config
from clinmaia.training.runtime_config import assert_path, configure_wandb, is_main_process
from clinmaia.training.sft_dataset import TarShardSFTDataset, load_sft_datasets

ROOT = Path(__file__).resolve().parents[3]

# Bound by load_training_dependencies after argument and configuration checks.
torch: Any
yaml: Any
LoraConfig: Any
get_peft_model: Any
load_peft_weights: Any
set_peft_model_state_dict: Any
Trainer: Any
TrainingArguments: Any
set_seed: Any
get_last_checkpoint: Any


def resolve_project_path(value: str | os.PathLike[str], *, root: Path = ROOT) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = root / path
    return path.resolve()


def _string_list(value: Any, *, field: str, allow_none: bool = False) -> list[str] | None:
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"{field} must be a list of strings")
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"{field} must be a list of strings")
    return list(value)


def _target_modules(value: Any) -> str | list[str]:
    if isinstance(value, str) and value:
        return value
    parsed = _string_list(value, field="peft.target_modules")
    assert parsed is not None
    return parsed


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
        "target_modules": _target_modules(peft_cfg.get("target_modules")),
        "fan_in_fan_out": bool(peft_cfg.get("fan_in_fan_out", False)),
        "use_rslora": bool(peft_cfg.get("use_rslora", False)),
        "use_dora": bool(peft_cfg.get("use_dora", False)),
        "modules_to_save": _string_list(peft_cfg.get("modules_to_save"), field="peft.modules_to_save", allow_none=True),
        "init_lora_weights": peft_cfg.get("init_lora_weights", True),
        "rank_pattern": copy.deepcopy(rank_pattern),
        "alpha_pattern": copy.deepcopy(alpha_pattern),
        "lora_bias": bool(peft_cfg.get("lora_bias", False)),
    }


def make_lora_config(lora_signature: dict[str, Any]) -> Any:
    return LoraConfig(
        r=lora_signature["r"],
        lora_alpha=lora_signature["lora_alpha"],
        lora_dropout=lora_signature["lora_dropout"],
        bias=lora_signature["bias"],
        task_type="CAUSAL_LM",
        target_modules=lora_signature["target_modules"],
        fan_in_fan_out=lora_signature["fan_in_fan_out"],
        use_rslora=lora_signature["use_rslora"],
        use_dora=lora_signature["use_dora"],
        modules_to_save=lora_signature["modules_to_save"],
        init_lora_weights=lora_signature["init_lora_weights"],
        rank_pattern=lora_signature["rank_pattern"],
        alpha_pattern=lora_signature["alpha_pattern"],
        lora_bias=lora_signature["lora_bias"],
    )


def load_training_dependencies() -> None:
    global torch, yaml, LoraConfig, get_peft_model, load_peft_weights, set_peft_model_state_dict
    global Trainer, TrainingArguments, set_seed, get_last_checkpoint

    try:
        import torch as torch_module
        import yaml as yaml_module
        from peft import (
            LoraConfig as LoraConfigClass,
            get_peft_model as get_peft_model_func,
            set_peft_model_state_dict as set_peft_model_state_dict_func,
        )
        from peft.utils.save_and_load import load_peft_weights as load_peft_weights_func
        from transformers import (
            Trainer as TrainerClass,
            TrainingArguments as TrainingArgumentsClass,
            set_seed as set_seed_func,
        )
        from transformers.trainer_utils import get_last_checkpoint as get_last_checkpoint_func
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "LoRA training requires torch, transformers, peft and yaml; install them with uv sync --locked."
        ) from exc

    torch = torch_module
    yaml = yaml_module
    LoraConfig = LoraConfigClass
    get_peft_model = get_peft_model_func
    load_peft_weights = load_peft_weights_func
    set_peft_model_state_dict = set_peft_model_state_dict_func
    Trainer = TrainerClass
    TrainingArguments = TrainingArgumentsClass
    set_seed = set_seed_func
    get_last_checkpoint = get_last_checkpoint_func


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PEFT LoRA SFT for text and CTG image data.")
    parser.add_argument(
        "--config", required=True, help="Reviewed YAML recipe, for example cfg/training/joint_lora_initial.yaml"
    )
    parser.add_argument("--max-steps", type=int, default=None, help="Override training.max_steps from YAML.")
    parser.add_argument("--output-dir", default=None, help="Override training.output_dir from YAML.")
    parser.add_argument(
        "--resume-from-checkpoint", default=None, help="Override training.resume_from_checkpoint from YAML."
    )
    parser.add_argument(
        "--no-auto-resume",
        action="store_true",
        help="Do not automatically resume from the latest checkpoint in training.output_dir.",
    )
    parser.add_argument("--no-eval", action="store_true", help="Disable evaluation for smoke tests.")
    parser.add_argument(
        "--length-bucket-filter",
        type=int,
        default=None,
        help="Restrict static-bucket training to one configured sequence boundary.",
    )
    parser.add_argument(
        "--bucket-micro-batch-size",
        type=int,
        default=None,
        help="Override the micro-batch size for --length-bucket-filter.",
    )
    parser.add_argument(
        "--bucket-vision-only",
        action="store_true",
        help="Use only samples with vision tokens while calibrating one static bucket.",
    )
    parser.add_argument(
        "--smoke-logical-batch-size",
        type=int,
        default=None,
        help="Reduce the static macro batch to one candidate micro-batch during smoke calibration.",
    )
    return parser.parse_args(argv)


def resolve_resume_checkpoint(output_dir: Path, train_cfg: dict[str, Any], no_auto_resume: bool) -> str | None:
    configured = train_cfg.get("resume_from_checkpoint")
    if configured:
        if str(configured).lower() == "auto":
            latest = get_last_checkpoint(str(output_dir))
            if latest is None:
                raise FileNotFoundError(f"resume_from_checkpoint=auto but no checkpoint exists in {output_dir}")
            return cast(str | None, latest)
        checkpoint = resolve_project_path(str(configured))
        if not checkpoint.is_dir():
            raise FileNotFoundError(f"Missing resume checkpoint: {checkpoint}")
        return str(checkpoint)

    auto_resume = bool(train_cfg.get("auto_resume_from_checkpoint", True))
    if no_auto_resume or not auto_resume:
        return None

    latest = get_last_checkpoint(str(output_dir))
    return cast(str | None, latest)


def warm_start_lora_adapter(
    model: Any,
    adapter_path: str | os.PathLike[str],
    adapter_name: str = "default",
) -> dict[str, Any]:
    path = resolve_project_path(adapter_path)
    if not (path / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Missing warm-start adapter_config.json: {path}")
    weights = load_peft_weights(str(path), device="cpu")
    if not weights:
        raise RuntimeError(f"Warm-start adapter has no weights: {path}")
    result = set_peft_model_state_dict(model, weights, adapter_name=adapter_name)
    unexpected = sorted(getattr(result, "unexpected_keys", ()))
    mismatched = sorted(getattr(result, "mismatched_keys", ()))
    if unexpected or mismatched:
        raise RuntimeError(f"Strict adapter warm-start failed: unexpected={unexpected[:5]} mismatched={mismatched[:5]}")

    def lora_component(key: str) -> str:
        if ".visual.merger." in key:
            return "merger"
        if ".visual.blocks." in key:
            return "vision"
        return "language"

    source_components = {lora_component(key) for key in weights if ".lora_" in key}
    missing_lora = sorted(
        key
        for key in getattr(result, "missing_keys", ())
        if ".lora_" in key and lora_component(key) in source_components
    )
    if missing_lora:
        raise RuntimeError(f"Strict adapter warm-start missed LoRA tensors: {missing_lora[:5]}")
    return {
        "path": str(path),
        "loaded_tensors": len(weights),
        "loaded_parameters": sum(int(value.numel()) for value in weights.values()),
        "loaded_components": sorted(source_components),
        "missing_new_adapter_keys": len(getattr(result, "missing_keys", ())),
        "adapter_name": adapter_name,
    }


def normalize_required_trainable_components(peft_cfg: dict[str, Any]) -> list[str]:
    raw = peft_cfg.get("required_trainable_components", ["language", "vision", "merger"])
    parsed = _string_list(raw, field="peft.required_trainable_components")
    assert parsed is not None
    allowed = {"language", "vision", "merger"}
    unknown = sorted(set(parsed) - allowed)
    if unknown:
        raise ValueError(f"peft.required_trainable_components has unknown values: {unknown}")
    if not parsed:
        raise ValueError("peft.required_trainable_components must not be empty")
    if len(parsed) != len(set(parsed)):
        raise ValueError("peft.required_trainable_components must not contain duplicates")
    return parsed


def audit_lora_trainables(
    model: Any,
    *,
    required_components: list[str] | None = None,
) -> dict[str, Any]:
    components = {
        "language": {"tensors": 0, "parameters": 0},
        "vision": {"tensors": 0, "parameters": 0},
        "merger": {"tensors": 0, "parameters": 0},
    }
    invalid: list[str] = []
    adapter_markers = (".lora_",)
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if not any(marker in name for marker in adapter_markers):
            invalid.append(name)
            continue
        if ".visual.merger." in name:
            component = "merger"
        elif ".visual.blocks." in name:
            component = "vision"
        else:
            component = "language"
        components[component]["tensors"] += 1
        components[component]["parameters"] += int(parameter.numel())
    if invalid:
        raise RuntimeError(f"Non-LoRA parameters are trainable: {invalid[:10]}")
    required_components = required_components or ["language", "vision", "merger"]
    empty = [name for name in required_components if components[name]["parameters"] == 0]
    if empty:
        raise RuntimeError(f"LoRA component audit found no trainable parameters for: {empty}")
    return {
        "components": components,
        "non_lora_trainable_tensors": 0,
        "routed_lora": False,
        "required_components": required_components,
    }


def read_model_config(model_path: str) -> dict[str, Any]:
    config_path = Path(model_path) / "config.json"
    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Model config must be a JSON object: {config_path}")
    return config


def model_auto_class(model_path: str, model_type: str):
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    text_model_cls = text_only_model_class(model_type)
    if text_model_cls is not None:
        return text_model_cls

    config = read_model_config(model_path)
    auto_map = config.get("auto_map") or {}

    resolved = _try_resolve_remote_class(auto_map, model_path)
    if resolved is not None:
        return resolved
    if model_type.startswith(("qwen2_5_vl", "qwen3_vl")) or model_type == "qwen3_5":
        return AutoModelForImageTextToText
    return AutoModelForCausalLM


def _try_resolve_remote_class(auto_map: dict[str, str], model_path: str):
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    for auto_key in ("AutoModelForCausalLM", "AutoModel", "AutoModelForImageTextToText"):
        class_ref = auto_map.get(auto_key, "")
        if class_ref in ("", "AutoModelForCausalLM", "AutoModel", "AutoModelForImageTextToText"):
            continue
        try:
            return get_class_from_dynamic_module(class_ref, model_path, local_files_only=True)
        except (ImportError, OSError, ValueError, AttributeError) as exc:
            raise RuntimeError(f"Cannot load configured model class {class_ref!r} from {model_path}") from exc
    return None


def patch_qwen35_vision_patch_embedding(model: Any) -> int:
    """Replace Qwen3.5's one-patch Conv3d with its equivalent linear projection."""
    patched = 0
    for module in model.modules():
        if module.__class__.__name__ != "Qwen3_5VisionPatchEmbed" or getattr(
            module, "_clinmaia_linear_patch_embed", False
        ):
            continue

        def linear_patch_forward(self, hidden_states):
            target_dtype = self.proj.weight.dtype
            flattened = hidden_states.reshape(hidden_states.shape[0], -1).to(dtype=target_dtype)
            weight = self.proj.weight.reshape(self.embed_dim, -1)
            return torch.nn.functional.linear(flattened, weight, self.proj.bias)

        module.forward = linear_patch_forward.__get__(module, module.__class__)
        module._clinmaia_linear_patch_embed = True
        patched += 1
    return patched


def build_training_arguments(
    model_cfg: dict[str, Any], train_cfg: dict[str, Any], adaptive_batch_config: AdaptiveBatchConfig
) -> Any:
    output_dir = Path(train_cfg["output_dir"])
    do_eval = bool(train_cfg.get("do_eval", True))
    return TrainingArguments(
        output_dir=str(output_dir),
        bf16=model_cfg.get("torch_dtype", "bfloat16") == "bfloat16",
        fp16=model_cfg.get("torch_dtype") == "float16",
        do_train=True,
        do_eval=do_eval,
        eval_strategy="steps" if do_eval else "no",
        save_strategy="steps",
        logging_strategy="steps",
        logging_steps=int(train_cfg.get("logging_steps", 10)),
        save_steps=int(train_cfg.get("save_steps", 100)),
        eval_steps=int(train_cfg.get("eval_steps", 100)),
        save_total_limit=int(train_cfg.get("save_total_limit", 3)),
        num_train_epochs=float(train_cfg.get("num_train_epochs", 1)),
        max_steps=int(train_cfg.get("max_steps", -1)),
        learning_rate=float(train_cfg.get("learning_rate", 2e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 0.0)),
        warmup_steps=int(train_cfg.get("warmup_steps", 0)),
        per_device_train_batch_size=(
            adaptive_batch_config.logical_batch_size
            if adaptive_batch_config.enabled
            else int(train_cfg.get("per_device_train_batch_size", 1))
        ),
        per_device_eval_batch_size=int(train_cfg.get("per_device_eval_batch_size", 1)),
        gradient_accumulation_steps=int(train_cfg.get("gradient_accumulation_steps", 8)),
        gradient_checkpointing=bool(train_cfg.get("gradient_checkpointing", True)),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_find_unused_parameters=bool(train_cfg.get("ddp_find_unused_parameters", False)),
        dataloader_num_workers=int(train_cfg.get("dataloader_num_workers", 2)),
        dataloader_prefetch_factor=(
            int(train_cfg.get("dataloader_prefetch_factor", 2))
            if int(train_cfg.get("dataloader_num_workers", 2)) > 0
            else None
        ),
        dataloader_persistent_workers=(
            bool(train_cfg.get("dataloader_persistent_workers", False))
            if int(train_cfg.get("dataloader_num_workers", 2)) > 0
            else False
        ),
        dataloader_pin_memory=bool(train_cfg.get("dataloader_pin_memory", True)),
        remove_unused_columns=bool(train_cfg.get("remove_unused_columns", False)),
        report_to=train_cfg.get("report_to", "none"),
        run_name=train_cfg.get("run_name") or train_cfg.get("wandb_run_name"),
        optim=train_cfg.get("optim", "adamw_torch"),
        save_only_model=bool(train_cfg.get("save_only_model", False)),
        seed=int(train_cfg.get("seed", 42)),
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config, adaptive_batch_config = read_run_config(args, root=ROOT)
    model_cfg, data_cfg = config["model"], config["data"]
    peft_cfg, train_cfg = config["peft"], config["training"]
    lora_signature = normalized_lora_signature(peft_cfg)

    model_path = resolve_project_path(model_cfg["model_path"])
    assert_path(str(model_path), "model_path")
    model_cfg["model_path"] = str(model_path)
    output_dir = resolve_project_path(train_cfg["output_dir"])
    train_cfg["output_dir"] = str(output_dir)
    peft_cfg["resolved_initialization_mode"] = "base_model_new_adapter"
    peft_cfg["resolved_init_adapter_artifacts"] = {}
    init_adapter_path = peft_cfg.get("init_adapter_path")
    if init_adapter_path:
        init_adapter_path = str(resolve_project_path(init_adapter_path))
        assert_path(init_adapter_path, "peft.init_adapter_path")
        peft_cfg["init_adapter_path"] = init_adapter_path
        peft_cfg["resolved_initialization_mode"] = "adapter_warm_start"

    load_training_dependencies()
    from clinmaia.training.sft_collator import MultimodalSFTCollator

    bind_local_cuda_device(torch)
    output_dir.mkdir(parents=True, exist_ok=True)
    resume_checkpoint = resolve_resume_checkpoint(output_dir, train_cfg, args.no_auto_resume)
    train_cfg["resolved_resume_from_checkpoint"] = resume_checkpoint
    if is_main_process():
        (output_dir / "resolved_config.yaml").write_text(
            yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8"
        )
        if resume_checkpoint:
            print(f"[resume] restoring Trainer state: {resume_checkpoint}", flush=True)
    configure_wandb(train_cfg)

    set_seed(int(train_cfg.get("seed", 42)))
    processor = load_processor(model_cfg)
    configure_processor(processor, data_cfg)
    if bool(train_cfg.get("assistant_only_loss", False)) and get_tokenizer(processor).truncation_side != "left":
        raise ValueError("assistant-only loss requires data.truncation_side=left so long completions are retained")

    quant_config = build_quant_config(model_cfg)
    model_type = read_model_config(model_cfg["model_path"]).get("model_type", "")
    model_cls = model_auto_class(model_cfg["model_path"], model_type)
    patch_remote_model_class(model_cls)
    model_load_kwargs = build_model_load_kwargs(model_cfg, model_type, quant_config)
    model = model_cls.from_pretrained(model_cfg["model_path"], **model_load_kwargs)
    patch_qwen35_vision_patch_embedding(model)
    align_model_token_config(model, processor)
    model.config.use_cache = False
    if quant_config is not None:
        model = prepare_quantized_model_for_lora(
            model,
            use_gradient_checkpointing=bool(train_cfg.get("gradient_checkpointing", True)),
        )

    lora_config = make_lora_config(lora_signature)
    do_eval = bool(train_cfg.get("do_eval", True))
    train_dataset, eval_dataset = load_sft_datasets(data_cfg, do_eval=do_eval)
    image_cache: dict[str, bytes] | None = None
    if bool(data_cfg.get("preload_images", False)):
        image_paths = collect_image_paths(train_dataset)
        image_cache = preload_image_bytes(
            image_paths,
            workers=int(data_cfg.get("image_preload_workers", 32)),
            filer_base_url=str(data_cfg.get("filer_base_url") or data_cfg.get("seaweed_filer_base_url") or ""),
            filer_mount_prefixes=data_cfg.get("filer_mount_prefixes"),
            timeout_seconds=float(data_cfg.get("image_preload_timeout_seconds", 30.0)),
            retries=int(data_cfg.get("image_preload_retries", 3)),
            allow_mount_fallback=bool(data_cfg.get("image_preload_allow_mount_fallback", True)),
        )
        if len(image_cache) != len(image_paths):
            raise RuntimeError(f"Preloaded {len(image_cache)} of {len(image_paths)} training images")
    collator = MultimodalSFTCollator(
        processor=processor,
        max_length=int(data_cfg.get("max_length", 4096)),
        add_token_type_ids=model_type == "gemma3",
        assistant_only_loss=bool(train_cfg.get("assistant_only_loss", False)),
        image_max_tokens=int(data_cfg.get("image_max_tokens", 1024)),
        image_processing_device=(
            str(data_cfg["image_processing_device"]) if data_cfg.get("image_processing_device") else None
        ),
        image_cache=image_cache,
        image_cache_strict=bool(data_cfg.get("preload_images", False)),
    )
    training_args = build_training_arguments(model_cfg, train_cfg, adaptive_batch_config)

    model = get_peft_model(model, lora_config)
    if init_adapter_path:
        peft_cfg["resolved_init_adapter_artifacts"] = warm_start_lora_adapter(model, init_adapter_path)
    trainable_audit = audit_lora_trainables(
        model,
        required_components=normalize_required_trainable_components(peft_cfg),
    )
    peft_cfg["resolved_trainable_audit"] = trainable_audit
    if is_main_process():
        model.print_trainable_parameters()
        print(f"[lora-audit] {json.dumps(trainable_audit, ensure_ascii=False)}", flush=True)
        if init_adapter_path:
            print(
                f"[adapter-warm-start] {json.dumps(peft_cfg['resolved_init_adapter_artifacts'], ensure_ascii=False)}",
                flush=True,
            )

    if is_main_process():
        (output_dir / "resolved_config.yaml").write_text(
            yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8"
        )

    trainer_class = create_adaptive_trainer_class(Trainer, torch) if adaptive_batch_config.enabled else Trainer
    trainer_kwargs: dict[str, Any] = {}
    if adaptive_batch_config.enabled:
        trainer_kwargs.update(
            adaptive_batch_config=adaptive_batch_config,
        )
    trainer = trainer_class(
        model=model,
        args=training_args,
        train_dataset=cast(Any, train_dataset),
        eval_dataset=cast(Any, eval_dataset if do_eval else None),
        data_collator=(
            MacroBatchCollator(
                collator,
                bucket_boundaries=(
                    adaptive_batch_config.length_bucket_boundaries
                    if adaptive_batch_config.mode == "static_bucket"
                    else ()
                ),
                prepare_full_batch=False,
            )
            if adaptive_batch_config.enabled
            else collator
        ),
        processing_class=processor,
        **trainer_kwargs,
    )

    with native_fault_log(output_dir):
        try:
            result = trainer.train(resume_from_checkpoint=resume_checkpoint)
        except BaseException as exc:
            record_training_exception(
                output_dir,
                exc,
                stage="trainer_train",
                context={
                    "config_path": str(Path(args.config).resolve()),
                    "run_name": train_cfg.get("run_name"),
                    "global_step": int(getattr(trainer.state, "global_step", 0)),
                    "resume_from_checkpoint": resume_checkpoint,
                    "train_samples": len(train_dataset),
                    "eval_samples": len(eval_dataset) if eval_dataset is not None else 0,
                },
                torch_module=torch,
            )
            raise
        finally:
            for dataset in (train_dataset, eval_dataset):
                if isinstance(dataset, TarShardSFTDataset):
                    dataset.close()
    trainer.save_model()
    trainer.save_state()
    metrics: dict[str, Any] = dict(result.metrics)
    metrics["train_samples"] = len(train_dataset)
    metrics["eval_samples"] = len(eval_dataset) if eval_dataset is not None else 0
    metrics["config_path"] = str(Path(args.config).resolve())
    metrics["resume_from_checkpoint"] = resume_checkpoint
    metrics["adapter_initialization_mode"] = peft_cfg["resolved_initialization_mode"]
    if adaptive_batch_config.enabled:
        trainer.save_adaptive_state()
        metrics["adaptive_micro_batch"] = trainer.adaptive_metrics()
    if is_main_process():
        (output_dir / "train_metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

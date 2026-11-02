"""Resolve one reviewed run configuration before loading models or writing outputs."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from clinmaia.config import load_config, resolve_path
from clinmaia.training.batch_config import AdaptiveBatchConfig


def apply_run_overrides(config: dict[str, Any], args: argparse.Namespace) -> None:
    training = config["training"]
    for argument, key in (
        (args.max_steps, "max_steps"),
        (args.output_dir, "output_dir"),
        (args.resume_from_checkpoint, "resume_from_checkpoint"),
    ):
        if argument is not None:
            training[key] = argument
    if args.no_eval:
        training["do_eval"] = False
    adaptive = config.setdefault("adaptive_micro_batch", {})
    if args.length_bucket_filter is not None:
        adaptive["length_bucket_filter"] = args.length_bucket_filter
    if args.bucket_vision_only:
        adaptive["length_bucket_vision_only"] = True
    if args.smoke_logical_batch_size is not None:
        size = args.smoke_logical_batch_size
        if size < 1:
            raise ValueError("--smoke-logical-batch-size must be positive")
        for key in ("logical_batch_size", "initial_micro_batch_size", "max_micro_batch_size"):
            adaptive[key] = size
        adaptive["min_micro_batch_size"] = min(int(adaptive.get("min_micro_batch_size", 2)), size)
        adaptive["length_bucket_micro_batch_sizes"] = [
            min(int(value), size) for value in adaptive.get("length_bucket_micro_batch_sizes", [])
        ]
    if args.bucket_micro_batch_size is not None:
        boundary = args.length_bucket_filter
        boundaries = list(adaptive.get("length_bucket_boundaries", []))
        sizes = list(adaptive.get("length_bucket_micro_batch_sizes", []))
        if boundary is None:
            raise ValueError("--bucket-micro-batch-size requires --length-bucket-filter")
        if boundary not in boundaries or len(boundaries) != len(sizes):
            raise ValueError("Bucket override requires a configured boundary and one size per boundary")
        if args.bucket_micro_batch_size < 1:
            raise ValueError("--bucket-micro-batch-size must be positive")
        sizes[boundaries.index(boundary)] = args.bucket_micro_batch_size
        adaptive["length_bucket_micro_batch_sizes"] = sizes


def validate_run_config(config: dict[str, Any]) -> AdaptiveBatchConfig:
    model, data, training = config["model"], config["data"], config["training"]
    obsolete_adapter_keys = {
        "multi_head_adapters",
        "routed_lora_heads",
        "lora_routing",
        "n_tasks",
        "n_skills",
        "n_splits",
        "lora_shared_stride_A",
        "lora_shared_num_heads",
        "lora_shared_scaling",
    }
    obsolete = sorted(obsolete_adapter_keys.intersection(config["peft"]))
    if obsolete or "class_auxiliary_loss" in training:
        raise ValueError(
            "The retained adaptive LoRA method uses one SFT adapter without routing or auxiliary class loss"
        )
    if training.get("loss_objective", "sft") != "sft":
        raise ValueError("The retained adaptive LoRA method requires training.loss_objective=sft")
    for section_name, key in (("model", "model_path"), ("training", "output_dir")):
        value = config[section_name].get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{section_name}.{key} must be a nonempty path")
    if model.get("torch_dtype", "bfloat16") not in {"bfloat16", "float16", "float32"}:
        raise ValueError("model.torch_dtype must be bfloat16, float16 or float32")
    if data.get("truncation_side", "right") not in {"left", "right"}:
        raise ValueError("data.truncation_side must be left or right")
    if training.get("assistant_only_loss", False) and data.get("truncation_side") != "left":
        raise ValueError("assistant-only loss requires data.truncation_side=left")
    for section, fields in (
        (data, ("max_length", "dataset_load_workers", "image_preload_workers", "image_preload_retries")),
        (training, ("per_device_train_batch_size", "per_device_eval_batch_size", "gradient_accumulation_steps")),
    ):
        for key in fields:
            if key in section and (
                isinstance(section[key], bool) or not isinstance(section[key], int) or section[key] < 1
            ):
                raise ValueError(f"{key} must be a positive integer")
    for key in ("max_train_samples", "max_eval_samples"):
        if int(data.get(key) or 0) < 0:
            raise ValueError(f"data.{key} must be nonnegative")
    do_eval = training.get("do_eval", True)
    source_key = "train_shards" if data.get("train_shards") or data.get("eval_shards") else "train_file"
    if not data.get(source_key):
        raise ValueError(f"data.{source_key} is required")
    eval_key = "eval_shards" if source_key == "train_shards" else "eval_file"
    if do_eval and not data.get(eval_key):
        raise ValueError(f"data.{eval_key} is required when evaluation is enabled")
    adaptive = AdaptiveBatchConfig.from_mapping(config.get("adaptive_micro_batch"))
    # The Trainer default below is eight accumulation steps. Require the explicit
    # setting for adaptive runs instead of validating against a different default.
    if adaptive.enabled and int(training.get("gradient_accumulation_steps", 8)) != 1:
        raise ValueError("adaptive micro-batching owns accumulation; set training.gradient_accumulation_steps=1")
    return adaptive


def read_run_config(args: argparse.Namespace, *, root: Path) -> tuple[dict[str, Any], AdaptiveBatchConfig]:
    config = load_config(args.config, root=root)
    for section in ("model", "data", "peft", "training"):
        if not isinstance(config.get(section), dict):
            raise ValueError(f"{args.config}: {section} must be a mapping")
    if "adaptive_micro_batch" in config and not isinstance(config["adaptive_micro_batch"], dict):
        raise ValueError(f"{args.config}: adaptive_micro_batch must be a mapping")
    apply_run_overrides(config, args)
    validate_run_config(config)
    for section, keys in (
        (config["model"], ("model_path",)),
        (config["training"], ("output_dir", "resume_from_checkpoint")),
        (config["data"], ("train_file", "eval_file")),
        (config["peft"], ("init_adapter_path",)),
        (config.get("adaptive_micro_batch", {}), ("cost_cache_path",)),
    ):
        for key in keys:
            value = section.get(key)
            if value and not (key == "resume_from_checkpoint" and str(value).lower() == "auto"):
                section[key] = str(resolve_path(value, root))
    for key in ("train_shards", "eval_shards"):
        patterns = config["data"].get(key)
        if isinstance(patterns, str):
            config["data"][key] = str(resolve_path(patterns, root))
        elif isinstance(patterns, list):
            config["data"][key] = [str(resolve_path(pattern, root)) for pattern in patterns]
        elif patterns is not None:
            raise ValueError(f"data.{key} must be a path pattern or list of patterns")
    # Rebuild so the controller receives the resolved cache path too.
    return config, AdaptiveBatchConfig.from_mapping(config.get("adaptive_micro_batch"))

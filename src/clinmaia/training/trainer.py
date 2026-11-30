"""Train assistant-token SFT with the reviewed LoRA and static-bucket settings."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, cast

from clinmaia.clinical.general_obstetrics import PROFILE
from clinmaia.models.loader import build_model_load_kwargs, build_quant_config, model_auto_class, read_model_config
from clinmaia.models.patches import patch_remote_model_class, prepare_quantized_model_for_lora
from clinmaia.models.tokenizer import align_model_token_config, get_tokenizer, load_processor
from clinmaia.training.collation import (
    MultimodalSFTCollator,
)
from clinmaia.training.datasets import (
    load_sft_datasets,
)
from clinmaia.training.model_adapters import configure_processor
from clinmaia.training.peft_policy import (
    audit_lora_trainable_parameters,
    enable_scoped_gradient_checkpointing,
    freeze_module_prefixes,
    normalized_lora_signature,
    resolve_initial_adapter,
    resolve_lora_target_modules,
    unfuse_frozen_bfloat16_linear_bias,
)
from clinmaia.training.runtime_config import (
    assert_path,
    configure_wandb,
    is_main_process,
    load_config,
    parse_args,
    require_sft_objective,
    resolve_project_path,
)


def resolve_resume_checkpoint(output_dir: Path, train_cfg: dict[str, Any], no_auto_resume: bool) -> str | None:
    from transformers.trainer_utils import get_last_checkpoint

    configured = train_cfg.get("resume_from_checkpoint")
    if configured:
        if str(configured).lower() == "auto":
            latest = get_last_checkpoint(str(output_dir))
            if latest is None:
                raise FileNotFoundError(f"resume_from_checkpoint=auto but no checkpoint exists in {output_dir}")
            return cast(str | None, latest)
        return str(configured)

    auto_resume = bool(train_cfg.get("auto_resume_from_checkpoint", True))
    if no_auto_resume or not auto_resume:
        return None

    latest = get_last_checkpoint(str(output_dir))
    return cast(str | None, latest)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config = load_config(args.config)
    model_cfg = config["model"]
    data_cfg = config["data"]
    peft_cfg = config["peft"]
    train_cfg = config["training"]
    from clinmaia.training.static_bucket import (
        MacroBatchCollator,
        StaticBucketConfig,
        create_static_bucket_trainer_class,
    )

    static_bucket_config = StaticBucketConfig.from_mapping(config.get("static_bucket"))
    if args.max_steps is not None:
        train_cfg["max_steps"] = args.max_steps
    if args.output_dir:
        train_cfg["output_dir"] = args.output_dir
    if args.resume_from_checkpoint:
        train_cfg["resume_from_checkpoint"] = args.resume_from_checkpoint
    if args.no_eval:
        train_cfg["do_eval"] = False

    require_sft_objective(config)
    numeric_input = data_cfg.get("input_format") == "qwen35_numeric_inputs_v1"
    if data_cfg.get("input_format") not in (None, "qwen35_numeric_inputs_v1"):
        raise ValueError("Unsupported data.input_format")
    if args.data_preflight_report and not numeric_input:
        raise ValueError("--data-preflight-report requires numeric input")
    if numeric_input:
        if train_cfg.get("assistant_only_loss") is not True or train_cfg.get("remove_unused_columns") is not False:
            raise ValueError("Numeric SFT requires assistant_only_loss=true and remove_unused_columns=false")
        if static_bucket_config.enabled:
            raise ValueError("Numeric SFT currently uses the standard Trainer, not static buckets")
        if peft_cfg.get("initial_adapter_path"):
            raise ValueError("This numeric release entry requires a new adapter from the base model")
    protocol_datasets: Any = None
    if numeric_input or data_cfg.get("dataset_profile") == PROFILE:
        if train_cfg.get("assistant_only_loss") is not True:
            raise ValueError("S3 protocol training requires assistant_only_loss=true")
        # Validate supervision before loading weights; public val/test are input-only.
        protocol_datasets = load_sft_datasets(data_cfg, do_eval=bool(train_cfg.get("do_eval", True)))

    model_path = resolve_project_path(model_cfg["model_path"])
    assert_path(str(model_path), "model_path")
    model_cfg["model_path"] = str(model_path)
    output_dir = resolve_project_path(train_cfg["output_dir"])
    train_cfg["output_dir"] = str(output_dir)
    initial_adapter_path = resolve_initial_adapter(
        peft_cfg,
        model_path=model_path,
        output_dir=output_dir,
    )

    try:
        import torch
        import yaml
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import Trainer, TrainingArguments, set_seed
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("LoRA training requires torch, transformers, peft and yaml.") from exc

    if args.data_preflight_report:
        from clinmaia.data.pretokenized import numeric_training_collator, numeric_training_preflight

        processor = load_processor(model_cfg)
        configure_processor(processor, data_cfg)
        dataset = protocol_datasets[0]
        numeric_training_preflight(
            dataset, numeric_training_collator(dataset, processor), resolve_project_path(args.data_preflight_report)
        )
        return
    memory_limit_gib = model_cfg.get("cuda_memory_limit_gib")
    if memory_limit_gib is not None:
        device_index = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(device_index)
        total_memory = torch.cuda.get_device_properties(device_index).total_memory
        fraction = float(memory_limit_gib) * (1024**3) / total_memory
        if not 0 < fraction < 1:
            raise ValueError("cuda_memory_limit_gib must be positive and smaller than device memory")
        torch.cuda.set_per_process_memory_fraction(fraction, device_index)
        train_cfg["resolved_cuda_memory_limit_gib"] = float(memory_limit_gib)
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

    numeric_collator = None
    if numeric_input:
        from clinmaia.data.pretokenized import numeric_training_collator

        numeric_collator = numeric_training_collator(protocol_datasets[0], processor)
    quant_config = build_quant_config(model_cfg)
    model_type = read_model_config(model_cfg["model_path"]).get("model_type", "")
    model_cls = model_auto_class(model_cfg["model_path"], model_type)
    patch_remote_model_class(model_cls)
    model_load_kwargs = build_model_load_kwargs(model_cfg, model_type, quant_config)
    model = model_cls.from_pretrained(model_cfg["model_path"], **model_load_kwargs)
    align_model_token_config(model, processor)
    model.config.use_cache = False
    if quant_config is not None:
        model = prepare_quantized_model_for_lora(
            model,
            use_gradient_checkpointing=bool(train_cfg.get("gradient_checkpointing", True)),
        )

    lora_signature = normalized_lora_signature(peft_cfg)
    resolved_target_modules = resolve_lora_target_modules(
        model,
        list(lora_signature["target_modules"]),
        target_module_prefixes=lora_signature["target_module_prefixes"],
        forbidden_module_prefixes=lora_signature["forbidden_module_prefixes"],
    )
    frozen_parameter_names = freeze_module_prefixes(
        model,
        lora_signature["forbidden_module_prefixes"],
    )
    unfused_linear_bias_audit: dict[str, Any] | None = None
    if bool(train_cfg.get("unfuse_frozen_bfloat16_linear_bias", False)):
        unfused_linear_bias_audit = unfuse_frozen_bfloat16_linear_bias(
            model,
            prefixes=lora_signature["forbidden_module_prefixes"],
        )
        train_cfg["resolved_unfused_frozen_bfloat16_linear_bias"] = unfused_linear_bias_audit
    peft_cfg["resolved_target_modules"] = resolved_target_modules
    peft_cfg["resolved_frozen_parameter_count"] = len(frozen_parameter_names)
    lora_config = LoraConfig(
        r=lora_signature["r"],
        lora_alpha=lora_signature["lora_alpha"],
        lora_dropout=lora_signature["lora_dropout"],
        bias=lora_signature["bias"],
        task_type="CAUSAL_LM",
        target_modules=resolved_target_modules,
        fan_in_fan_out=lora_signature["fan_in_fan_out"],
        use_rslora=lora_signature["use_rslora"],
        use_dora=lora_signature["use_dora"],
        modules_to_save=lora_signature["modules_to_save"],
        init_lora_weights=lora_signature["init_lora_weights"],
        rank_pattern=lora_signature["rank_pattern"],
        alpha_pattern=lora_signature["alpha_pattern"],
        lora_bias=lora_signature["lora_bias"],
    )

    do_eval = bool(train_cfg.get("do_eval", True))
    if static_bucket_config.enabled and int(train_cfg.get("gradient_accumulation_steps", 1)) != 1:
        raise ValueError("static-bucket training owns gradient accumulation; set gradient_accumulation_steps=1")
    train_dataset, eval_dataset = (
        protocol_datasets if protocol_datasets is not None else load_sft_datasets(data_cfg, do_eval=do_eval)
    )
    authority_record = getattr(train_dataset, "authority_record", None)
    if is_main_process() and callable(authority_record):
        (output_dir / "training_input_authority.json").write_text(
            json.dumps(authority_record(), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    collator = numeric_collator or MultimodalSFTCollator(
        processor=processor,
        max_length=int(data_cfg.get("max_length", 4096)),
        add_token_type_ids=model_type == "gemma3",
        assistant_only_loss=bool(train_cfg.get("assistant_only_loss", False)),
    )
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        bf16=model_cfg.get("torch_dtype", "bfloat16") == "bfloat16",
        fp16=model_cfg.get("torch_dtype") == "float16",
        do_train=True,
        do_eval=do_eval,
        eval_strategy="steps" if do_eval else "no",
        save_strategy=str(train_cfg.get("save_strategy", "steps")),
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
            static_bucket_config.logical_batch_size
            if static_bucket_config.enabled
            else int(train_cfg.get("per_device_train_batch_size", 1))
        ),
        per_device_eval_batch_size=int(train_cfg.get("per_device_eval_batch_size", 1)),
        gradient_accumulation_steps=int(train_cfg.get("gradient_accumulation_steps", 8)),
        gradient_checkpointing=bool(train_cfg.get("gradient_checkpointing", True)),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_find_unused_parameters=bool(train_cfg.get("ddp_find_unused_parameters", False)),
        # The static-bucket loop synchronizes OOM outcomes before gradients;
        # forward-time buffer collectives would violate that ordering.
        ddp_broadcast_buffers=False if static_bucket_config.distributed else None,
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
        train_sampling_strategy=str(train_cfg.get("train_sampling_strategy", "random")),
        report_to=train_cfg.get("report_to", "none"),
        run_name=train_cfg.get("run_name") or train_cfg.get("wandb_run_name"),
        optim=train_cfg.get("optim", "adamw_torch"),
        save_only_model=bool(train_cfg.get("save_only_model", False)),
        use_liger_kernel=bool(train_cfg.get("use_liger_kernel", False)),
        liger_kernel_config=train_cfg.get("liger_kernel_config"),
        torch_compile=bool(train_cfg.get("torch_compile", False)),
        torch_compile_backend=(
            str(train_cfg.get("torch_compile_backend", "inductor"))
            if bool(train_cfg.get("torch_compile", False))
            else None
        ),
        torch_compile_mode=(
            train_cfg.get("torch_compile_mode") if bool(train_cfg.get("torch_compile", False)) else None
        ),
        seed=int(train_cfg.get("seed", 42)),
    )

    gradient_checkpointing_audit: dict[str, Any] | None = None
    if training_args.gradient_checkpointing:
        gradient_checkpointing_audit = enable_scoped_gradient_checkpointing(
            model,
            excluded_prefixes=lora_signature["forbidden_module_prefixes"],
        )
        # The scope is already active. Prevent Trainer from re-enabling the
        # excluded frozen towers through the model-wide helper.
        training_args.gradient_checkpointing = False
        train_cfg["resolved_gradient_checkpointing_scope"] = gradient_checkpointing_audit

    if initial_adapter_path is None:
        model = get_peft_model(model, lora_config)
    else:
        model = PeftModel.from_pretrained(
            model,
            str(initial_adapter_path),
            is_trainable=True,
        )
    lora_trainable_audit = audit_lora_trainable_parameters(
        model,
        target_module_prefixes=lora_signature["target_module_prefixes"],
        forbidden_module_prefixes=lora_signature["forbidden_module_prefixes"],
    )
    if is_main_process():
        (output_dir / "resolved_config.yaml").write_text(
            yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8"
        )
        (output_dir / "lora_target_audit.json").write_text(
            json.dumps(
                {
                    "target_module_prefixes": lora_signature["target_module_prefixes"],
                    "forbidden_module_prefixes": lora_signature["forbidden_module_prefixes"],
                    "resolved_target_module_count": len(resolved_target_modules),
                    "resolved_target_modules": resolved_target_modules,
                    "explicitly_frozen_tensor_count": len(frozen_parameter_names),
                    "unfused_frozen_bfloat16_linear_bias": unfused_linear_bias_audit,
                    "gradient_checkpointing_scope": gradient_checkpointing_audit,
                    **lora_trainable_audit,
                },
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        model.print_trainable_parameters()

    trainer_class = Trainer
    trainer_kwargs: dict[str, Any] = {}
    if numeric_input:
        from clinmaia.data.pretokenized import numeric_sft_loss

        trainer_kwargs["compute_loss_func"] = numeric_sft_loss
    trainer_collator: Any = collator
    if static_bucket_config.enabled:
        trainer_class = create_static_bucket_trainer_class(Trainer, torch)
        trainer_kwargs["static_bucket_config"] = static_bucket_config
        trainer_kwargs["resume_topology"] = train_cfg.get("resume_topology")
        trainer_collator = MacroBatchCollator(collator, static_bucket_config.length_bucket_boundaries)
    elif training_args.train_sampling_strategy == "group_by_length" and hasattr(train_dataset, "length_hints"):
        from transformers.trainer_pt_utils import LengthGroupedSampler

        class LengthHintTrainer(Trainer):
            def _get_train_sampler(self, train_dataset: Any = None) -> Any:
                dataset = train_dataset if train_dataset is not None else self.train_dataset
                length_hints = getattr(dataset, "length_hints", None)
                if length_hints is None:
                    return super()._get_train_sampler(train_dataset)
                return LengthGroupedSampler(
                    self.args.train_batch_size * self.args.gradient_accumulation_steps,
                    lengths=length_hints,
                )

        trainer_class = LengthHintTrainer

    trainer = trainer_class(
        model=model,
        args=training_args,
        train_dataset=cast(Any, train_dataset),
        eval_dataset=cast(Any, eval_dataset if do_eval else None),
        data_collator=trainer_collator,
        processing_class=processor,
        **trainer_kwargs,
    )

    if train_cfg.get("stop_request_file"):
        from transformers import TrainerCallback

        stop_request = resolve_project_path(train_cfg["stop_request_file"])

        class RequestedCheckpointStop(TrainerCallback):
            def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
                requested = torch.tensor(int(stop_request.exists()), device=args.device)
                if torch.distributed.is_initialized():
                    torch.distributed.all_reduce(requested, op=torch.distributed.ReduceOp.MAX)
                if requested.item():
                    control.should_save = True
                    control.should_training_stop = True
                return control

        trainer.add_callback(RequestedCheckpointStop())

    result = trainer.train(resume_from_checkpoint=resume_checkpoint)
    trainer.save_model()
    trainer.save_state()
    metrics: dict[str, Any] = dict(result.metrics)
    metrics["train_samples"] = len(train_dataset)
    metrics["eval_samples"] = len(eval_dataset) if eval_dataset is not None else 0
    metrics["config_path"] = str(Path(args.config).resolve())
    metrics["resume_from_checkpoint"] = resume_checkpoint
    metrics["adapter_initialization_mode"] = peft_cfg["resolved_initialization_mode"]
    if static_bucket_config.enabled:
        if is_main_process():
            save_bucket_state = getattr(trainer, "save_static_bucket_state", None)
            if not callable(save_bucket_state):
                raise TypeError("Static-bucket trainer is missing save_static_bucket_state")
            save_bucket_state()
        metrics["static_bucket"] = {
            "distributed": static_bucket_config.distributed,
            "logical_batch_size": static_bucket_config.logical_batch_size,
            "length_bucket_boundaries": list(static_bucket_config.length_bucket_boundaries),
            "length_bucket_micro_batch_sizes": list(static_bucket_config.length_bucket_micro_batch_sizes),
        }
    if is_main_process():
        (output_dir / "train_metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

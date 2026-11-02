from __future__ import annotations

import argparse
import inspect
import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from torch import Tensor

from clinmaia.text.chat_templates import build_chat_messages, render_chat_template
from clinmaia.text.config import (
    BINARY_LABELS,
    PROMPT_VERSION,
    TASK_INSTRUCTIONS,
    english_source_labels,
    resolve_text_task,
)
from clinmaia.text.metrics import TASKS

TRAINING_INTERFACE_VERSION = "clinmaia-text-training-en-v2.0.0"


def _matches_training_interface(provenance: Any) -> bool:
    """Require the current prompt and target revisions under one source namespace."""
    if not isinstance(provenance, dict):
        return False
    prompt_version = provenance.get("prompt_version")
    if not isinstance(prompt_version, str):
        return False
    prompt_suffix = PROMPT_VERSION.partition("-")[2]
    match = re.fullmatch(rf"([A-Za-z_][A-Za-z0-9_]*)-{re.escape(prompt_suffix)}", prompt_version)
    if match is None:
        return False
    training_suffix = TRAINING_INTERFACE_VERSION.partition("-")[2]
    return provenance.get("training_interface_version") == f"{match.group(1)}-{training_suffix}"


def load_json_or_jsonl(path: str) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Training file does not exist: {path}")
    text = p.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.startswith("["):
        data = json.loads(text)
        if not isinstance(data, list):
            raise ValueError("The top-level JSON value must be a list")
        if any(not isinstance(row, dict) for row in data):
            raise ValueError("Every training row must be a JSON object")
        return data
    rows = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        if not isinstance(obj, dict):
            raise ValueError(f"Line {line_no} is not a JSON object")
        rows.append(obj)
    return rows


def build_user_prompt(sample: dict[str, Any]) -> str:
    instruction = TASK_INSTRUCTIONS[resolve_text_task(sample)]
    input_text = str(sample.get("input", "")).strip()
    if input_text:
        return f"Instruction: {instruction}\nInput: {input_text}\nAnswer: "
    return f"Instruction: {instruction}\nAnswer: "


def training_target(sample: dict[str, Any]) -> str:
    """Validate supervision and map source labels to the English task catalogue."""
    output = sample.get("output", "")
    task = resolve_text_task(sample)
    if task in BINARY_LABELS:
        target = english_source_labels(output.strip() if isinstance(output, str) else output)
        if target not in BINARY_LABELS[task]:
            raise ValueError(f"Unsupported binary supervision for {task}")
        return target
    if isinstance(output, str):
        try:
            output = json.loads(output)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Multilabel supervision for {task} must be a JSON object") from exc
    output = english_source_labels(output)
    groups = (
        {"lactation_management": TASKS[task]}
        if task == "task8_lactation"
        else {"preterm_feeding": TASKS[task][:3], "gut_microbiota": TASKS[task][3:]}
    )
    if not isinstance(output, dict) or set(output) != set(groups):
        raise ValueError(f"Unsupported multilabel supervision fields for {task}")
    for group, pairs in groups.items():
        values = output[group]
        if (
            not isinstance(values, list)
            or len(values) != len(pairs)
            or any(
                not isinstance(label, str) or label not in {item for pair in pairs for item in pair} for label in values
            )
        ):
            raise ValueError(f"Unsupported supervision in {task}/{group}")
        selected_group = set(values)
        if len(selected_group) != len(values) or any(
            sum(label in selected_group for label in pair) != 1 for pair in pairs
        ):
            raise ValueError(f"Supervision for {task}/{group} must select each outcome exactly once")
    selected = {label for values in output.values() for label in values}
    canonical = {
        group: [positive if positive in selected else negative for positive, negative in pairs]
        for group, pairs in groups.items()
    }
    return json.dumps(canonical, ensure_ascii=False, separators=(",", ":"))


def tokenize_example(sample: dict[str, Any], processor, tokenizer, max_length: int) -> dict[str, list[int]]:
    user_text = build_user_prompt(sample)
    assistant_text = training_target(sample)
    prompt_text = render_chat_template(processor, tokenizer, build_chat_messages(user_text), add_generation_prompt=True)
    full_text = render_chat_template(
        processor, tokenizer, build_chat_messages(user_text, assistant_text), add_generation_prompt=False
    )
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False, truncation=True, max_length=max_length)["input_ids"]
    full = tokenizer(full_text, add_special_tokens=False, truncation=True, max_length=max_length)
    input_ids = full["input_ids"]
    attention_mask = full["attention_mask"]
    labels = list(input_ids)
    prompt_len = min(len(prompt_ids), len(labels))
    labels[:prompt_len] = [-100] * prompt_len
    if not labels or all(x == -100 for x in labels):
        raise ValueError("No assistant tokens remain after truncation; review the context limit and source row")
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


class DataCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features):
        import torch

        max_len = max(len(x["input_ids"]) for x in features)
        batch = {"input_ids": [], "attention_mask": [], "labels": []}
        for f in features:
            pad_len = max_len - len(f["input_ids"])
            batch["input_ids"].append(f["input_ids"] + [self.pad_token_id] * pad_len)
            batch["attention_mask"].append(f["attention_mask"] + [0] * pad_len)
            batch["labels"].append(f["labels"] + [-100] * pad_len)
        return {k: torch.tensor(v, dtype=torch.long) for (k, v) in batch.items()}


def make_training_arguments(**kwargs):
    from transformers import TrainingArguments

    valid_params = set(inspect.signature(TrainingArguments.__init__).parameters)
    filtered = {k: v for (k, v) in kwargs.items() if k in valid_params}
    dropped = sorted(set(kwargs) - set(filtered))
    if dropped:
        raise ValueError(f"Installed Transformers does not accept training arguments: {dropped}")
    return TrainingArguments(**filtered)


def resolve_dtype(args):
    import torch

    if args.bf16 and args.fp16:
        raise ValueError("--bf16 and --fp16 cannot both be enabled.")
    if args.bf16:
        return torch.bfloat16
    if args.fp16:
        return torch.float16
    return torch.float32


def normalize_device_map(device_map: str):
    dm = str(device_map).strip()
    if not dm or dm.lower() in {"none", "null", "false"}:
        return None
    valid = {"auto", "balanced", "balanced_low_0", "sequential", "cpu", "meta", "cuda"}
    valid.update({f"cuda:{i}" for i in range(16)})
    if dm in valid:
        return dm
    raise ValueError(
        f"--device-map={device_map!r} is invalid. Available values: auto, balanced, balanced_low_0, sequential, cuda:0, cpu, none."
    )


def load_processor_and_tokenizer(model_path: str):
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    tokenizer = processor.tokenizer
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return processor, tokenizer


def choose_target_modules(target_modules: str):
    s = str(target_modules).strip()
    if s == "all-linear":
        return "all-linear"
    return [x.strip() for x in s.split(",") if x.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--train-file", "--train-json", dest="train_file", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--num-train-epochs", type=float, default=3.0)
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.0001)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-steps", type=int, default=200)
    parser.add_argument("--save-total-limit", type=int, default=3)
    parser.add_argument("--lora-rank", "--lora-r", dest="lora_rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--lora-target-modules", default="all-linear")
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--attn-implementation", default="auto", choices=["auto", "flash_attention_2", "sdpa", "eager"])
    parser.add_argument("--dataloader-num-workers", type=int, default=4)
    parser.add_argument("--dataloader-pin-memory", action="store_true")
    parser.add_argument("--torch-compile", action="store_true")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    args = parser.parse_args()
    from datasets import Dataset
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForImageTextToText, Trainer

    if args.max_length < 1 or args.per_device_train_batch_size < 1 or args.gradient_accumulation_steps < 1:
        parser.error("Context length and batch sizes must be positive")
    if args.max_samples is not None and args.max_samples < 1:
        parser.error("--max-samples must be positive")
    output = Path(args.output_dir)
    output_nonempty = output.exists() and any(output.iterdir())
    if output_nonempty and not args.resume_from_checkpoint:
        raise FileExistsError("Use a new output directory or an explicit resume checkpoint")
    output_provenance = output / "PROMPT_VERSION.json"
    if output_provenance.is_file():
        saved_output = json.loads(output_provenance.read_text())
        if not _matches_training_interface(saved_output):
            raise ValueError("The output directory belongs to a different prompt and target interface")
    resume_provenance = None
    if args.resume_from_checkpoint:
        checkpoint = Path(args.resume_from_checkpoint).resolve(strict=True)
        provenance_files = [checkpoint / "PROMPT_VERSION.json", checkpoint.parent / "PROMPT_VERSION.json"]
        provenance_file = next((path for path in provenance_files if path.is_file()), None)
        if provenance_file is None:
            raise ValueError("The checkpoint requires matching English prompt and target provenance")
        saved = json.loads(provenance_file.read_text())
        if not _matches_training_interface(saved):
            raise ValueError("The checkpoint instruction and target interface differs from the current version")
        checkpoint_run = checkpoint.parent if checkpoint.name.startswith("checkpoint-") else provenance_file.parent
        if output_nonempty and output.resolve() != checkpoint_run.resolve():
            raise FileExistsError(
                "A nonempty destination must be the checkpoint's own run directory; branch into a new directory"
            )
        resume_provenance = {
            "checkpoint": str(checkpoint),
            "provenance_file": str(provenance_file),
            "prompt_version": saved["prompt_version"],
            "training_interface_version": saved["training_interface_version"],
        }

    if not Path(args.model_path).exists():
        raise FileNotFoundError(f"Model path does not exist: {args.model_path}")
    if not Path(args.train_file).exists():
        raise FileNotFoundError(f"Training file does not exist: {args.train_file}")
    rows = load_json_or_jsonl(args.train_file)
    if args.max_samples is not None:
        rows = rows[: args.max_samples]
    if not rows:
        raise ValueError("The training dataset is empty.")
    for row in rows:
        build_user_prompt(row)
        training_target(row)
    output.mkdir(parents=True, exist_ok=True)
    if not output_provenance.exists():
        provenance: dict[str, Any] = {
            "prompt_version": PROMPT_VERSION,
            "training_interface_version": TRAINING_INTERFACE_VERSION,
            "wrapper_language": "en",
            "instruction_policy": "English task catalogue",
            "target_policy": "English catalogue labels",
            "clinical_input_policy": "preserved",
        }
        if resume_provenance is not None:
            provenance["resume_provenance"] = resume_provenance
        output_provenance.write_text(json.dumps(provenance, indent=2) + "\n")
    dtype = resolve_dtype(args)
    device_map = normalize_device_map(args.device_map)
    print("=" * 80, flush=True)
    print("[INFO] Qwen3.5 text-only LoRA SFT", flush=True)
    print(f"[INFO] model_path={args.model_path}", flush=True)
    print(f"[INFO] train_file={args.train_file}", flush=True)
    print(f"[INFO] output_dir={args.output_dir}", flush=True)
    print(f"[INFO] resume_from_checkpoint={args.resume_from_checkpoint}", flush=True)
    print(f"[INFO] dtype={dtype}", flush=True)
    print(f"[INFO] device_map={device_map}", flush=True)
    print(f"[INFO] max_length={args.max_length}", flush=True)
    print("=" * 80, flush=True)
    (processor, tokenizer) = load_processor_and_tokenizer(args.model_path)
    model_kwargs = {"trust_remote_code": True, "dtype": dtype}
    if device_map is not None:
        model_kwargs["device_map"] = device_map
    if args.attn_implementation != "auto":
        model_kwargs["attn_implementation"] = args.attn_implementation
    print("[INFO] loading model...", flush=True)
    model = AutoModelForImageTextToText.from_pretrained(args.model_path, **model_kwargs)
    embedding_weight = cast("Tensor", model.get_input_embeddings().weight)
    if embedding_weight.shape[0] != len(tokenizer):
        model.resize_token_embeddings(len(tokenizer))
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    lora_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=choose_target_modules(args.lora_target_modules),
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    print(f"[INFO] train samples: {len(rows)}", flush=True)
    print(f"[INFO] first sample keys: {list(rows[0].keys())}", flush=True)
    dataset = Dataset.from_list(rows).map(
        lambda x: tokenize_example(x, processor, tokenizer, args.max_length),
        remove_columns=list(rows[0].keys()),
        desc="Tokenizing",
    )
    training_args = make_training_arguments(
        output_dir=args.output_dir,
        overwrite_output_dir=False,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type="cosine",
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        bf16=args.bf16,
        fp16=args.fp16,
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=args.dataloader_num_workers,
        dataloader_pin_memory=args.dataloader_pin_memory,
        torch_compile=args.torch_compile,
        gradient_checkpointing=args.gradient_checkpointing,
    )
    trainer = Trainer(
        model=model, args=training_args, train_dataset=dataset, data_collator=DataCollator(tokenizer.pad_token_id)
    )
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    if processor is not None:
        processor.save_pretrained(args.output_dir)
    print(f"[DONE] saved LoRA adapter to: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()

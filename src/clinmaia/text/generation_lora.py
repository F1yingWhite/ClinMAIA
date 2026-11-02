from __future__ import annotations

import argparse
import gc
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

from clinmaia.text.chat_templates import build_chat_messages, render_chat_template
from clinmaia.text.config import PROMPT_VERSION, TASK_INSTRUCTIONS
from clinmaia.text.io import (
    append_jsonl,
    completed_indices,
    prepare_generation_run,
    read_jsonl as load_jsonl,
    validate_inference_rows,
)

DEFAULT_TASKS = ["task2_1", "task3_1", "task4_1", "task8_lactation", "task8_preterm_gut", "task17_1", "task20_1"]


def resolve_task_file(data_dir: Path, task: str) -> Path:
    candidates = [
        data_dir / task / "test.jsonl",
        data_dir / f"{task}.jsonl",
        data_dir / f"{task}_test.jsonl",
        data_dir / f"test_{task}.jsonl",
    ]
    for candidate_path in candidates:
        if candidate_path.exists():
            return candidate_path
    raise FileNotFoundError(f"cannot find test file for {task}; tried: " + ", ".join(str(x) for x in candidates))


def task_max_new_tokens(task: str, default: int) -> int:
    if task in {"task2_1", "task3_1", "task4_1", "task17_1", "task20_1"}:
        return min(default, 16)
    if task in {"task8_lactation", "task8_preterm_gut"}:
        return min(default, 96)
    return default


def build_user_prompt(sample: dict[str, Any]) -> str:
    instruction = str(sample["instruction"]).strip()
    input_text = str(sample.get("input", "")).strip()
    if input_text:
        return f"Input: {input_text}\nTask requirements: {instruction}\nAnswer: "
    return f"Task requirements: {instruction}\nAnswer: "


def clean_prediction(text: str) -> str:
    text = text.replace("<|im_end|>", "").replace("<|endoftext|>", "")
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    return text.strip()


def load_processor_tokenizer(processor_path: str, loader: str, trust_remote_code: bool):
    processor = None
    if loader == "vl":
        processor = AutoProcessor.from_pretrained(processor_path, trust_remote_code=trust_remote_code)
        tokenizer = processor.tokenizer
    else:
        tokenizer = AutoTokenizer.from_pretrained(processor_path, trust_remote_code=trust_remote_code, use_fast=False)
    if tokenizer is None:
        raise TypeError("Selected processor does not provide a tokenizer")
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return processor, tokenizer


def load_model(
    base_model: str,
    adapter_path: str,
    dtype: torch.dtype,
    attn_implementation: str,
    trust_remote_code: bool,
    loader: str,
):
    kwargs: dict[str, Any] = {"trust_remote_code": trust_remote_code, "dtype": dtype, "device_map": "auto"}
    if attn_implementation != "auto":
        kwargs["attn_implementation"] = attn_implementation
    model_class = {"vl": AutoModelForImageTextToText, "causal": AutoModelForCausalLM}[loader]
    model = model_class.from_pretrained(base_model, **kwargs)
    model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    model.config.use_cache = True
    return model


def get_input_device(model) -> torch.device:
    return model.get_input_embeddings().weight.device


def generate_batch(model, tokenizer, prompt_texts: Sequence[str], args, max_new_tokens: int) -> list[str]:
    device = get_input_device(model)
    model_inputs = tokenizer(
        list(prompt_texts),
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=args.max_input_length,
        add_special_tokens=False,
    )
    model_inputs = {name: tensor.to(device) for name, tensor in model_inputs.items()}
    prompt_width = model_inputs["input_ids"].shape[1]
    with torch.inference_mode():
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    new_tokens = generated_ids[:, prompt_width:]
    texts = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
    return [clean_prediction(x) for x in texts]


def eval_task(task: str, rows: list[dict[str, Any]], processor, tokenizer, model, args) -> None:
    validate_inference_rows(rows, task)
    prediction_path = Path(args.out_dir) / f"{task}_pred.jsonl"
    done = completed_indices(prediction_path, rows, task)
    todo: list[tuple[int, dict[str, Any], str]] = []
    for idx, sample in enumerate(rows):
        if idx in done:
            continue
        prompt_sample = dict(sample)
        prompt_sample["instruction"] = TASK_INSTRUCTIONS[task]
        user_prompt = build_user_prompt(prompt_sample)
        prompt_text = render_chat_template(
            processor, tokenizer, build_chat_messages(user_prompt), add_generation_prompt=True
        )
        todo.append((idx, sample, prompt_text))
    print(f"[TASK] {task}: total={len(rows)} done={len(done)} todo={len(todo)} pred={prediction_path}", flush=True)
    if not todo:
        return
    batch_size = max(1, int(args.batch_size))
    progress_bar = tqdm(total=len(todo), desc=task, dynamic_ncols=True)
    offset = 0
    while offset < len(todo):
        chunk = todo[offset : offset + batch_size]
        try:
            predictions = generate_batch(
                model, tokenizer, [x[2] for x in chunk], args, task_max_new_tokens(task, args.max_new_tokens)
            )
        except RuntimeError as error:
            message = str(error).lower()
            if "out of memory" in message or ("cuda" in message and "memory" in message):
                torch.cuda.empty_cache()
                gc.collect()
                if batch_size > 1:
                    previous_batch_size = batch_size
                    batch_size = max(1, batch_size // 2)
                    print(
                        f"[WARN] CUDA OOM at batch_size={previous_batch_size}; retry with batch_size={batch_size}",
                        flush=True,
                    )
                    continue
            raise
        for (idx, sample, _), prediction in zip(chunk, predictions, strict=True):
            append_jsonl(
                prediction_path,
                {
                    "task": task,
                    "idx": idx,
                    "prediction": prediction,
                    "original_idx": sample.get("original_idx", sample.get("idx", idx)),
                    "frozen_idx": sample.get("frozen_idx", sample.get("metadata", {}).get("frozen_idx")),
                    "input": sample.get("input", ""),
                    "instruction": sample.get("instruction", ""),
                    "prompt_version": PROMPT_VERSION,
                },
            )
        offset += len(chunk)
        progress_bar.update(len(chunk))
    progress_bar.close()


def parse_tasks(task_selection: str) -> list[str]:
    task_selection = (task_selection or "all").strip()
    if task_selection.lower() in {"all", "*"}:
        return DEFAULT_TASKS
    tasks = [task.strip() for task in task_selection.split(",") if task.strip()]
    if not tasks or any(task not in TASK_INSTRUCTIONS for task in tasks):
        raise ValueError("Select supported text task names from the English catalogue")
    return tasks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--adapter-path", required=True)
    parser.add_argument(
        "--processor-path", help="Processor/tokenizer directory; defaults to the saved adapter directory"
    )
    parser.add_argument("--loader", choices=["vl", "causal"], default="vl")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--tasks", default="all")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-input-length", type=int, default=1536)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--attn-implementation", default="sdpa", choices=["auto", "flash_attention_2", "sdpa", "eager"])
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Continue an existing run with unchanged settings")
    args = parser.parse_args()
    tasks = parse_tasks(args.tasks)
    settings = {key: value for key, value in vars(args).items() if key != "resume"}
    settings["prompt_version"] = PROMPT_VERSION
    settings["input_interface"] = "clinmaia-text-input-only-v1"
    prepare_generation_run(args.out_dir, settings, args.resume)
    os.makedirs(args.out_dir, exist_ok=True)
    dtype = torch.float16 if args.fp16 else torch.bfloat16
    print("=" * 88, flush=True)
    print("[INFO] Qwen3.5 multitask LoRA eval", flush=True)
    print(f"[INFO] CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}", flush=True)
    print(f"[INFO] model_path={args.model_path}", flush=True)
    print(f"[INFO] adapter_path={args.adapter_path}", flush=True)
    print(f"[INFO] data_dir={args.data_dir}", flush=True)
    print(f"[INFO] out_dir={args.out_dir}", flush=True)
    print(f"[INFO] tasks={tasks}", flush=True)
    print(
        f"[INFO] batch_size={args.batch_size} max_input_length={args.max_input_length} max_new_tokens={args.max_new_tokens}",
        flush=True,
    )
    print("=" * 88, flush=True)
    (processor, tokenizer) = load_processor_tokenizer(
        args.processor_path or args.adapter_path, args.loader, args.trust_remote_code
    )
    model = load_model(
        args.model_path, args.adapter_path, dtype, args.attn_implementation, args.trust_remote_code, args.loader
    )
    data_dir = Path(args.data_dir)
    for task in tasks:
        task_file = resolve_task_file(data_dir, task)
        rows = load_jsonl(task_file)
        if args.max_samples is not None:
            rows = rows[: args.max_samples]
        eval_task(task, rows, processor, tokenizer, model, args)
    print("[DONE] evaluation finished", flush=True)


if __name__ == "__main__":
    main()

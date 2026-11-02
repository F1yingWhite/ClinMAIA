from __future__ import annotations

import argparse
import gc
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm
from transformers import (
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoProcessor,
    AutoTokenizer,
)

from clinmaia.text.chat_templates import build_chat_messages, render_chat_template
from clinmaia.text.config import PROMPT_VERSION, TASK_INSTRUCTIONS
from clinmaia.text.io import (
    append_jsonl,
    completed_indices,
    prepare_generation_run,
    read_jsonl as load_jsonl,
    validate_inference_rows,
)


def resolve_task_file(data_dir: Path, task: str) -> Path:
    for candidate_path in [
        data_dir / task / "test.jsonl",
        data_dir / f"{task}.jsonl",
        data_dir / f"{task}_test.jsonl",
        data_dir / f"test_{task}.jsonl",
    ]:
        if candidate_path.exists():
            return candidate_path
    raise FileNotFoundError(f"cannot find test file for {task} under {data_dir}")


def build_user_prompt(sample: dict[str, Any]) -> str:
    instruction = str(sample["instruction"]).strip()
    input_text = str(sample.get("input", "")).strip()
    return (
        f"Input: {input_text}\nTask requirements: {instruction}\nAnswer: "
        if input_text
        else f"Task requirements: {instruction}\nAnswer: "
    )


def apply_template(tokenizer, processor, user_text: str) -> str:
    return render_chat_template(processor, tokenizer, build_chat_messages(user_text), add_generation_prompt=True)


def clean_pred(text: str) -> str:
    text = text.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
    if "</think>" in text:
        text = text.split("</think>", 1)[1].strip()
    return text


def input_device(model):
    return model.get_input_embeddings().weight.device


def generate_hf(model, tokenizer, prompts: Sequence[str], args) -> list[str]:
    device = input_device(model)
    model_inputs = tokenizer(
        list(prompts),
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=args.max_input_length,
        add_special_tokens=False,
    )
    model_inputs = {name: tensor.to(device) for name, tensor in model_inputs.items()}
    prompt_length = model_inputs["input_ids"].shape[1]
    with torch.inference_mode():
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    return [
        clean_pred(text) for text in tokenizer.batch_decode(generated_ids[:, prompt_length:], skip_special_tokens=True)
    ]


def generate_chat(model, tokenizer, prompts: Sequence[str], args) -> list[str]:
    predictions = []
    generation_config = {"max_new_tokens": args.max_new_tokens, "do_sample": False}
    for prompt in prompts:
        with torch.inference_mode():
            response = model.chat(tokenizer, None, prompt, generation_config)
        predictions.append(clean_pred(str(response)))
    return predictions


def eval_task(task, rows, processor, tokenizer, model, use_chat, args):
    validate_inference_rows(rows, task)
    prediction_path = Path(args.out_dir) / f"{task}_pred.jsonl"
    done = completed_indices(prediction_path, rows, task)
    todo = []
    for idx, sample in enumerate(rows):
        if idx in done:
            continue
        prompt_sample = dict(sample)
        prompt_sample["instruction"] = TASK_INSTRUCTIONS[task]
        raw_prompt = build_user_prompt(prompt_sample)
        model_prompt = apply_template(tokenizer, processor, raw_prompt) if args.loader == "vl" else raw_prompt
        todo.append((idx, sample, model_prompt))
    print(f"[TASK] {task} total={len(rows)} done={len(done)} todo={len(todo)} pred={prediction_path}", flush=True)
    batch_size = max(1, args.batch_size)
    offset = 0
    if use_chat:
        batch_size = 1
    progress_bar = tqdm(total=len(todo), desc=task, dynamic_ncols=True)
    while offset < len(todo):
        chunk = todo[offset : offset + batch_size]
        try:
            predictions = (
                generate_chat(model, tokenizer, [x[2] for x in chunk], args)
                if use_chat
                else generate_hf(model, tokenizer, [x[2] for x in chunk], args)
            )
        except RuntimeError as error:
            message = str(error).lower()
            if ("out of memory" in message or ("cuda" in message and "memory" in message)) and batch_size > 1:
                torch.cuda.empty_cache()
                gc.collect()
                previous_batch_size = batch_size
                batch_size = max(1, batch_size // 2)
                print(f"[WARN] OOM batch_size={previous_batch_size}; retry batch_size={batch_size}", flush=True)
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--tasks", default="task4_1")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-input-length", type=int, default=1536)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--loader", default="auto", choices=["auto", "causal", "vl", "automodel"])
    parser.add_argument("--attn-implementation", default="sdpa", choices=["auto", "sdpa", "flash_attention_2", "eager"])
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Continue an existing run with unchanged settings")
    args = parser.parse_args()
    tasks = [x.strip() for x in args.tasks.split(",") if x.strip()]
    if not tasks or any(task not in TASK_INSTRUCTIONS for task in tasks):
        parser.error("--tasks must contain supported text task names from the English catalogue")
    settings = {key: value for key, value in vars(args).items() if key != "resume"}
    settings["prompt_version"] = PROMPT_VERSION
    settings["input_interface"] = "clinmaia-text-input-only-v1"
    prepare_generation_run(args.out_dir, settings, args.resume)
    print("=" * 80)
    print(f"[INFO] CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")
    print(f"[INFO] model={args.model}")
    print(f"[INFO] tasks={tasks} loader={args.loader} batch={args.batch_size}")
    print("=" * 80, flush=True)
    processor = None
    if args.loader == "vl":
        processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
        tokenizer = processor.tokenizer
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code, use_fast=False)
    if tokenizer is None:
        raise TypeError("Selected processor does not provide a tokenizer")
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model_kwargs = {"trust_remote_code": args.trust_remote_code, "torch_dtype": torch.bfloat16, "device_map": "auto"}
    if args.attn_implementation != "auto":
        model_kwargs["attn_implementation"] = args.attn_implementation
    loader_name = args.loader
    model_class = {
        "auto": AutoModel,
        "automodel": AutoModel,
        "causal": AutoModelForCausalLM,
        "vl": AutoModelForImageTextToText,
    }[loader_name]
    model = model_class.from_pretrained(args.model, **model_kwargs)
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    model.config.use_cache = True
    use_chat = hasattr(model, "chat") and loader_name in {"auto", "automodel"}
    print(f"[INFO] loaded with {loader_name}; use_chat={use_chat}", flush=True)
    for task in tasks:
        rows = load_jsonl(resolve_task_file(Path(args.data_dir), task))
        eval_task(task, rows, processor, tokenizer, model, use_chat, args)
    print("[DONE] eval finished", flush=True)


if __name__ == "__main__":
    main()

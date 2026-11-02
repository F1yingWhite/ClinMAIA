import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from clinmaia.text.chat_templates import build_chat_messages, render_chat_template
from clinmaia.text.config import (
    BINARY_LABELS,
    PROMPT_VERSION,
    TASK_INSTRUCTIONS,
)
from clinmaia.text.io import identity, read_jsonl, source_record, validate_inference_rows, write_json, write_jsonl
from clinmaia.text.metrics import TASKS


def binary_probability(positive_logp, negative_logp):
    difference = np.asarray(positive_logp, dtype=float) - np.asarray(negative_logp, dtype=float)
    return np.exp(-np.logaddexp(0, -difference))


def structured_candidates(task):
    result = []
    for bits in itertools.product([0, 1], repeat=len(TASKS[task])):
        leaves = [pair[0] if bit else pair[1] for (bit, pair) in zip(bits, TASKS[task], strict=True)]
        answer = (
            {"lactation_management": leaves}
            if task == "task8_lactation"
            else {"preterm_feeding": leaves[:3], "gut_microbiota": [leaves[3]]}
        )
        result.append((bits, json.dumps(answer, ensure_ascii=False, separators=(",", ":"))))
    return result


def marginal_probabilities(logps, candidate_bits):
    values = np.asarray(logps, dtype=float)
    bits = np.asarray(candidate_bits, dtype=int)
    if values.ndim != 1 or len(values) != len(bits) or (not np.isfinite(values).all()):
        raise ValueError("Invalid candidate scores")
    weights = np.exp(values - values.max())
    weights /= weights.sum()
    return weights @ bits


def mean_continuation_logp(model, prompt_ids, answer_ids, max_length):
    import torch
    import torch.nn.functional as functional

    if not prompt_ids or not answer_ids or len(answer_ids) >= max_length:
        raise ValueError("Empty prompt/answer or answer exceeds context limit")
    prompt_ids = prompt_ids[-(max_length - len(answer_ids)) :]
    sequence = prompt_ids + answer_ids
    device = model.get_input_embeddings().weight.device
    tokens = torch.tensor([sequence], dtype=torch.long, device=device)
    with torch.inference_mode():
        logits = model(input_ids=tokens, attention_mask=torch.ones_like(tokens), use_cache=False).logits
        selected = logits[0, len(prompt_ids) - 1 : len(sequence) - 1].float()
        target = tokens[0, len(prompt_ids) :]
        return float(functional.log_softmax(selected, dim=-1).gather(1, target[:, None]).mean().item())


def prompt_ids(processor, tokenizer, row):
    value = row.get("input", "")
    if isinstance(value, (dict, list)):
        value = json.dumps(value, ensure_ascii=False)
    text = f"Instruction: {row['instruction']}\nInput: {value}\nAnswer: "
    rendered = render_chat_template(processor, tokenizer, build_chat_messages(text), add_generation_prompt=True)
    return tokenizer(rendered, add_special_tokens=False).input_ids


def load_model(model_path, adapter=None, loader="vl", dtype="bfloat16", gpu_memory_gib=None):
    import torch
    from transformers import AutoModel, AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

    processor = None
    tokenizer_path = adapter or model_path
    if loader == "vl":
        processor = AutoProcessor.from_pretrained(tokenizer_path, trust_remote_code=True)
        tokenizer = processor.tokenizer
    else:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True, use_fast=False)
    if tokenizer is None:
        raise TypeError("Selected processor does not provide a tokenizer")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    cls = {"vl": AutoModelForImageTextToText, "causal": AutoModelForCausalLM, "auto": AutoModel}[loader]
    placement = {}
    if gpu_memory_gib is not None:
        if gpu_memory_gib <= 0 or not torch.cuda.is_available():
            raise ValueError("A positive GPU memory limit and CUDA are required")
        placement["max_memory"] = {i: str(gpu_memory_gib) + "GiB" for i in range(torch.cuda.device_count())}
    model = cls.from_pretrained(
        model_path,
        trust_remote_code=True,
        dtype=getattr(torch, dtype),
        device_map="auto",
        attn_implementation="sdpa",
        **placement,
    )
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return (model, processor, tokenizer)


def score_rows(rows, task, model, processor, tokenizer, max_length=1536):
    validate_inference_rows(rows, task)
    choices = structured_candidates(task) if task in TASKS else None
    answers = [answer for (_, answer) in choices] if choices else list(BINARY_LABELS[task])
    tokens = [tokenizer(answer, add_special_tokens=False).input_ids for answer in answers]
    result = []
    for i, row in enumerate(rows):
        prompt_row = {**row, "instruction": TASK_INSTRUCTIONS[task]}
        encoded = prompt_ids(processor, tokenizer, prompt_row)
        logps = [mean_continuation_logp(model, encoded, answer, max_length) for answer in tokens]
        record = {"task": task, "idx": i, "original_idx": identity(row)}
        frozen = row.get("frozen_idx", row.get("metadata", {}).get("frozen_idx"))
        if frozen is not None:
            record["frozen_idx"] = frozen
        if choices:
            record.update(
                candidate_logprob_means=logps,
                positive_scores=marginal_probabilities(logps, [bits for (bits, _) in choices]).tolist(),
            )
        else:
            record.update(
                positive_logprob_mean=logps[0],
                negative_logprob_mean=logps[1],
                positive_score=float(binary_probability(*logps)),
            )
        result.append(record)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--task", choices=[*BINARY_LABELS, *TASKS], required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--loader", choices=["vl", "causal", "auto"], default="vl")
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--max-length", type=int, default=1536)
    parser.add_argument("--gpu-memory-gib", type=int)
    args = parser.parse_args()
    if args.max_length < 1 or (args.gpu_memory_gib is not None and args.gpu_memory_gib < 1):
        parser.error("Context length and GPU memory limit must be positive")
    if args.output.exists() or args.output.with_suffix(".metadata.json").exists():
        raise FileExistsError("Use a new score output path")
    inputs = read_jsonl(args.data)
    validate_inference_rows(inputs, args.task)
    (model, processor, tokenizer) = load_model(args.model, args.adapter, args.loader, args.dtype, args.gpu_memory_gib)
    rows = score_rows(inputs, args.task, model, processor, tokenizer, args.max_length)
    write_jsonl(args.output, rows)
    write_json(
        args.output.with_suffix(".metadata.json"),
        {
            "task": args.task,
            "n": len(rows),
            "dataset_source": source_record(args.data),
            "score_source": source_record(args.output),
            "candidate_order": [list(bits) for (bits, _) in structured_candidates(args.task)]
            if args.task in TASKS
            else list(BINARY_LABELS[args.task]),
            "max_length": args.max_length,
            "prompt_version": PROMPT_VERSION,
        },
    )


if __name__ == "__main__":
    main()

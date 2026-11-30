"""Multitask clinical text LoRA prompting, generation, and output parsing."""

from __future__ import annotations

import argparse
import json
import os
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

TASK_INSTRUCTIONS: dict[str, str] = {
    "task2_1": (
        "请根据孕妇检验数据和孕周信息判断是否存在妊娠期糖尿病。"
        "只输出“妊娠期糖尿病”或“无妊娠期糖尿病”。"
    ),
    "task3_1": (
        "请根据感染相关检验指标、血常规和免疫指标判断是否存在免疫感染。"
        "只输出“有免疫感染”或“无免疫感染”。"
    ),
    "task4_1": (
        "请根据凝血指标、血常规、BMI 和病历文本高危因素判断是否存在母体血栓风险。"
        "只输出“有血栓风险”或“无血栓风险”。"
    ),
    "task8_lactation": (
        "请根据母体信息、高危因素、新生儿信息和用药信息判断泌乳管理相关标签。"
        '只输出 JSON，格式为：{"泌乳管理":["无低血糖","无黄疸","无新生儿喂养问题"]}。'
        "每组标签必须二选一：低血糖/无低血糖，黄疸/无黄疸，新生儿喂养问题/无新生儿喂养问题。"
    ),
    "task8_preterm_gut": (
        "请根据孕周、出生体重、新生儿状态、高危因素和用药信息判断早产儿喂养及肠道微生态相关标签。"
        '只输出 JSON，格式为：{"早产儿喂养":["无早产儿","无低出生体重儿","无喂养不耐受"],'
        '"肠道微生态":["无坏死性小肠结肠炎"]}。每组标签必须二选一。'
    ),
    "task17_1": (
        "请根据孕妇基础信息、入院诊断和宫口扩张信息判断分娩结局。"
        "只输出“顺转剖”或“正常分娩”。"
    ),
    "task20_1": (
        "请根据产妇产前及产时风险因素判断是否发生产后出血 PPH。"
        "只输出“PPH发生”或“PPH未发生”。"
    ),
}

TASK_LABELS: dict[str, list[str]] = {
    "task2_1": ["无妊娠期糖尿病", "妊娠期糖尿病"],
    "task3_1": ["无免疫感染", "有免疫感染"],
    "task4_1": ["无血栓风险", "有血栓风险"],
    "task17_1": ["顺转剖", "正常分娩"],
    "task20_1": ["PPH未发生", "PPH发生"],
}


def build_prompt(task: str, input_text: str, prompt_style: str, tokenizer: Any) -> str:
    """Format a clinical text sample into an Alpaca or chat-template prompt."""
    instruction = TASK_INSTRUCTIONS[task]
    if prompt_style == "chat":
        user_text = f"{instruction}\n\n输入：\n{input_text}\n\n答案："
        messages = [
            {"role": "system", "content": "你是一个医学任务分类助手。请严格按照用户要求输出答案，不要解释。"},
            {"role": "user", "content": user_text},
        ]
        return str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        )
    return f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n"


def clean_output(text: str) -> str:
    cleaned = text.strip()
    cleaned = cleaned.replace("```json", "").replace("```JSON", "").replace("```", "")
    cleaned = cleaned.replace("<think>", "").replace("</think>", "")
    return cleaned.strip()


def extract_json(text: str) -> str | None:
    cleaned = clean_output(text)
    start = cleaned.find("{")
    if start < 0:
        return None
    depth = 0
    for idx in range(start, len(cleaned)):
        if cleaned[idx] == "{":
            depth += 1
        elif cleaned[idx] == "}":
            depth -= 1
            if depth == 0:
                candidate = cleaned[start : idx + 1]
                try:
                    return json.dumps(json.loads(candidate), ensure_ascii=False)
                except Exception:
                    return candidate
    return None


def parse_prediction(task: str, raw: str) -> str:
    raw_clean = clean_output(raw)
    if task in {"task8_lactation", "task8_preterm_gut"}:
        extracted = extract_json(raw_clean)
        return extracted if extracted else raw_clean
    labels = TASK_LABELS.get(task, [])
    compact = re.sub(r"\s+", "", raw_clean)
    for label in labels:
        if re.sub(r"\s+", "", label) in compact:
            return label
    return raw_clean


def _resolve_input_device(model: Any, fallback_device: str) -> Any:
    try:
        return model.get_input_embeddings().weight.device
    except Exception:
        try:
            return next(model.parameters()).device
        except Exception:
            return fallback_device


def generate(model: Any, tokenizer: Any, prompt: str, device: str, max_new_tokens: int) -> str:
    import torch

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=4096,
    ).to(_resolve_input_device(model, device))

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    gen_ids = output_ids[0][inputs["input_ids"].shape[1] :]
    return str(tokenizer.decode(gen_ids, skip_special_tokens=True)).strip()


def main(argv: Sequence[str] | None = None) -> int:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description="Run ClinMAIA multitask clinical text LoRA inference.")
    parser.add_argument(
        "--base-model",
        default=os.environ.get("TEXT_BASE_MODEL_PATH")
        or os.environ.get("CLINMAIA_BASE_MODEL_PATH")
        or os.environ.get("UNIFIED_BASE_MODEL_PATH")
        or "models/Qwen/Qwen3.5-9B",
    )
    parser.add_argument(
        "--adapter-path",
        default=os.environ.get("TEXT_MULTITASK_LORA_ADAPTER_PATH") or "models/lora/8020/text/qwen35-9b",
    )
    parser.add_argument("--task", required=True, choices=list(TASK_INSTRUCTIONS.keys()))
    parser.add_argument("--text", default=None, help="Inline clinical case text or JSON string.")
    parser.add_argument("--input-file", default=None, help="Path to a UTF-8 file containing clinical case input.")
    parser.add_argument("--prompt-style", default="alpaca", choices=["alpaca", "chat"])
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"])
    parser.add_argument("--raw", action="store_true", help="Print raw model output without post-processing.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.text:
        input_text = args.text.strip()
    elif args.input_file:
        input_text = Path(args.input_file).read_text(encoding="utf-8").strip()
    else:
        raise SystemExit("Provide either --text or --input-file.")

    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    tokenizer: Any = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True, use_fast=False)
    if getattr(tokenizer, "pad_token_id", None) is None and getattr(tokenizer, "eos_token_id", None) is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    base_model: Any = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=dtype,
        trust_remote_code=True,
        device_map=None,
    )
    model: Any = PeftModel.from_pretrained(base_model, args.adapter_path)
    model.eval()
    model.to(args.device)

    max_new_tokens = args.max_new_tokens or (160 if args.task.startswith("task8") else 32)
    prompt = build_prompt(args.task, input_text, args.prompt_style, tokenizer)
    raw_output = generate(model=model, tokenizer=tokenizer, prompt=prompt, device=args.device, max_new_tokens=max_new_tokens)

    if args.raw:
        print(raw_output)
    else:
        print(
            json.dumps(
                {"task": args.task, "prediction": parse_prediction(args.task, raw_output), "raw_output": raw_output},
                ensure_ascii=False,
                indent=2,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

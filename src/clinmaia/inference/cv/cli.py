"""Single-image and batch CLI inference for ClinMAIA Qwen3.5-VL imaging LoRA adapters."""

from __future__ import annotations

import argparse
import base64
import io
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from PIL import Image

from .parse_utils import strip_model_output
from .placenta_mri_montage import build_montage_from_dicom_urls
from .prompts import (
    ALL_TASKS,
    SYSTEM_PROMPT,
    build_messages,
    max_new_tokens_for_task,
    parse_task_output,
    user_prompt_from_row,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ClinMAIA Qwen3.5-VL obstetric imaging inference.")
    parser.add_argument("--model-path", required=True, help="LoRA adapter directory or full checkpoint directory.")
    parser.add_argument(
        "--base-model-path",
        default=None,
        help="Base model path when --model-path is a LoRA adapter.",
    )
    parser.add_argument("--image", default=None, help="Input image path for single-sample inference.")
    parser.add_argument(
        "--dicom-url",
        action="append",
        default=None,
        help="DICOM URL/path for mri_report_generation; assembles a 3x3 montage.",
    )
    parser.add_argument("--task", choices=ALL_TASKS, default=None, help="Task name for single-sample inference.")
    parser.add_argument("--candidates", default=None, help="Optional candidate labels for classification tasks.")
    parser.add_argument("--eval-jsonl", default=None, help="Batch inference input JSONL path.")
    parser.add_argument("--output-jsonl", default=None, help="Batch inference output JSONL path.")
    parser.add_argument("--max-image-size", type=int, default=1024)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--bf16", action="store_true", default=True)
    return parser.parse_args(list(argv) if argv is not None else None)


def load_image(path: str | Path, max_size: int = 1024) -> Image.Image:
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        if max(rgb.size) > max_size:
            rgb.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
        return rgb.copy()


def decode_image_b64(image_b64: str, max_size: int = 1024) -> Image.Image:
    raw = base64.b64decode(image_b64)
    with Image.open(io.BytesIO(raw)) as image:
        rgb = image.convert("RGB")
        if max(rgb.size) > max_size:
            rgb.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
        return rgb.copy()


def load_model(model_path: str, base_model_path: str | None, dtype: Any) -> Any:
    from transformers import AutoModelForImageTextToText

    model_dir = Path(model_path)
    adapter_config = model_dir / "adapter_config.json"
    if adapter_config.exists():
        from peft import PeftModel

        if base_model_path is None:
            config = json.loads(adapter_config.read_text(encoding="utf-8"))
            base_model_path = config.get("base_model_name_or_path")
        if not base_model_path:
            raise SystemExit("LoRA adapter detected but base model path is unknown. Pass --base-model-path.")
        base_model = AutoModelForImageTextToText.from_pretrained(
            base_model_path,
            dtype=dtype,
            trust_remote_code=True,
        )
        return PeftModel.from_pretrained(base_model, model_path)

    return AutoModelForImageTextToText.from_pretrained(model_path, dtype=dtype, trust_remote_code=True)


def render_prompt(processor: Any, system: str, user_text: str) -> str:
    messages: list[dict[str, Any]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append(
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": user_text}],
        }
    )
    return str(
        processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    )


def generate(
    model: Any,
    processor: Any,
    image: Image.Image,
    system: str,
    user_text: str,
    *,
    device: str,
    max_new_tokens: int,
) -> str:
    import torch

    text = render_prompt(processor, system, user_text)
    inputs = processor(text=[text], images=[image], return_tensors="pt")
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.inference_mode():
        generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    prompt_tokens = inputs["input_ids"].shape[1]
    raw = str(processor.batch_decode(generated[:, prompt_tokens:], skip_special_tokens=True)[0]).strip()
    return strip_model_output(raw)


def infer_one(
    model: Any,
    processor: Any,
    image: Image.Image,
    task: str,
    *,
    candidates: str | None = None,
    device: str = "cuda",
    max_new_tokens: int = 2048,
) -> dict[str, Any]:
    user_text = build_messages(task, candidates=candidates)[1]["content"]
    raw_prediction = generate(
        model,
        processor,
        image,
        SYSTEM_PROMPT,
        user_text,
        device=device,
        max_new_tokens=max_new_tokens_for_task(task, max_new_tokens),
    )
    return {"task": task, "prediction": raw_prediction, "parsed": parse_task_output(task, raw_prediction)}


def infer_row(
    model: Any,
    processor: Any,
    row: dict[str, Any],
    *,
    device: str = "cuda",
    max_new_tokens: int = 2048,
    max_image_size: int = 1024,
) -> dict[str, Any]:
    task = str(row["task"])
    image = decode_image_b64(str(row["image_b64"]), max_size=max_image_size)
    user_text = user_prompt_from_row(row)
    raw_prediction = generate(
        model,
        processor,
        image,
        SYSTEM_PROMPT,
        user_text,
        device=device,
        max_new_tokens=max_new_tokens_for_task(task, max_new_tokens),
    )
    return {
        "id": row.get("id", ""),
        "task": task,
        "dataset_name": row.get("dataset_name", ""),
        "patient_id": row.get("patient_id", ""),
        "prediction": raw_prediction,
        "parsed": parse_task_output(task, raw_prediction),
    }


def main(argv: Sequence[str] | None = None) -> int:
    import torch
    from transformers import AutoProcessor

    args = parse_args(argv)
    dicom_urls = [url for url in (args.dicom_url or []) if str(url).strip()]
    if args.task == "mri_report_generation" and dicom_urls and not args.image:
        args.image = None
    elif bool(args.image) ^ bool(args.task):
        raise SystemExit("Single-sample mode requires both --image and --task.")
    if not args.image and not args.eval_jsonl and not (args.task == "mri_report_generation" and dicom_urls):
        raise SystemExit("Provide --image/--task, --task mri_report_generation with --dicom-url, or --eval-jsonl.")

    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    dtype = torch.bfloat16 if args.bf16 else torch.float32
    model = load_model(args.model_path, args.base_model_path, dtype)
    model.to(args.device)
    model.eval()

    if args.image or (args.task == "mri_report_generation" and dicom_urls):
        if dicom_urls:
            image = build_montage_from_dicom_urls(dicom_urls)
        else:
            if not args.image:
                raise SystemExit("Expected --image when --dicom-url is not provided.")
            image = load_image(str(args.image), max_size=args.max_image_size)
        result = infer_one(
            model,
            processor,
            image,
            args.task,
            candidates=args.candidates,
            device=args.device,
            max_new_tokens=args.max_new_tokens,
        )
        if dicom_urls:
            result["dicom_series_urls"] = dicom_urls
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    output_path = Path(args.output_jsonl or "predictions.jsonl")
    with Path(args.eval_jsonl).open("r", encoding="utf-8") as handle, output_path.open("w", encoding="utf-8") as out:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            result = infer_row(
                model,
                processor,
                row,
                device=args.device,
                max_new_tokens=args.max_new_tokens,
                max_image_size=args.max_image_size,
            )
            out.write(json.dumps(result, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

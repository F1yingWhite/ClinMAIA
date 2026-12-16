"""ClinMAIA Time-Series & CTG modality inference service (11 active manuscript tasks)."""

from __future__ import annotations

import copy
import json
import math
import os
import re
import shutil
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from ..app import verify_inference_request_auth
from ..device_config import base_model_path_for
from ..media_security import materialize_media_uri
from ..shared_lora_runtime import (
    get_shared_lora_handle,
    run_with_shared_lora,
    service_lora_task_config,
    shared_lora_runtime_snapshot,
)
from .ctg import generate_ctg_image

DEFAULT_ADAPTER_PATH = Path("models") / "lora" / "8020" / "time" / "qwen35-9b"
IMAGE_PATH_ROOT_ENV_VARS = (
    "CLINMAIA_TIME_SERIES_IMAGE_ROOT",
    "TIME_SERIES_IMAGE_ROOT",
    "TIME_SERIES_DATASET_ROOT",
    "DATASET_ROOT",
)

SERVICE_SOURCE = "qwen35_lora_time_series_service"
TASK_ALIASES: dict[str, str] = {f"time_series_task{index}": f"task{index}" for index in range(1, 12)}
SUPPORTED_TASKS: tuple[str, ...] = tuple(TASK_ALIASES)

IMAGE_TASKS = {"task5", "task6", "task9"}
CTG_SEQUENCE_KEYS = {
    "fhr_sequence",
    "fhr_values",
    "fhr",
    "胎心率",
    "toco_sequence",
    "toco_values",
    "toco",
    "宫缩压力",
}

TASK_IDS: dict[str, str] = {f"task{index}": str(index) for index in range(1, 12)}

TASK_DISPLAY_NAMES: dict[str, str] = {
    "task1": "24h blood pressure forecast after first antihypertensive",
    "task2": "glucose and insulin-start forecast",
    "task3": "fetal growth follow-up forecast",
    "task4": "umbilical artery flow follow-up forecast",
    "task5": "CTG grade classification",
    "task6": "fetal acidosis pH forecast",
    "task7": "delivery outcome forecast",
    "task8": "next bleeding amount forecast",
    "task9": "1-minute Apgar forecast",
    "task10": "neonatal asphyxia risk forecast",
    "task11": "next bilirubin forecast",
}

TASK_TARGET_FIELDS: dict[str, tuple[str, ...]] = {
    "task1": ("target_sbp", "target_dbp"),
    "task2": ("predicted_glucose", "need_insulin_start"),
    "task3": ("target_bpd", "target_hc", "target_ac", "target_fl"),
    "task4": ("target_sd", "target_pi"),
    "task5": ("ctg_grade",),
    "task6": ("target_ph",),
    "task7": ("delivery_outcome_type",),
    "task8": ("next_bleeding_amount_ml",),
    "task9": ("apgar_1m",),
    "task10": ("asphyxia_risk_label",),
    "task11": ("next_bilirubin",),
}

TASK_JSON_EXAMPLES: dict[str, str] = {
    "task1": '{"target_sbp":135.0,"target_dbp":82.0}',
    "task2": '{"predicted_glucose":5.6,"need_insulin_start":0}',
    "task3": '{"target_bpd":6.1,"target_hc":22.4,"target_ac":20.2,"target_fl":4.1}',
    "task4": '{"target_sd":2.8,"target_pi":0.95}',
    "task5": '{"ctg_grade":"II类"}',
    "task6": '{"target_ph":7.25}',
    "task7": '{"delivery_outcome_type":"阴道分娩"}',
    "task8": '{"next_bleeding_amount_ml":5.0}',
    "task9": '{"apgar_1m":8.0}',
    "task10": '{"asphyxia_risk_label":"阴性"}',
    "task11": '{"next_bilirubin":8.5}',
}

JSON_ONLY_SUFFIX = (
    "Only output the final JSON object. The first character must be { and the last character must be }. "
    "Do not output markdown, explanation, analysis, schema, input fields, placeholders, null, None, or NaN. "
    "All numeric fields must be JSON numbers, not quoted strings."
)

TASK_EXTRA_INSTRUCTIONS: dict[str, str] = {
    "task5": "ctg_grade must be one of I, II, III, 1, 2, or 3.",
    "task6": "target_ph must be a JSON number between 6.80 and 7.50.",
    "task9": "apgar_1m must be a JSON number between 0 and 10. Estimate from the CTG image and perinatal context.",
    "task10": "asphyxia_risk_label must be one of 0, 1, negative, positive, 阴性, or 阳性.",
    "task11": "next_bilirubin must be a JSON number. Do not quote it as a string.",
}

TASK_INSTRUCTIONS: dict[str, str] = {
    "task1": "根据首次降压药给药前后的母体血压与脉搏时序，预测给药后24小时的收缩压和舒张压。只输出 JSON。",
    "task2": "根据清洗后的孕期血糖、OGTT 和 HbA1c 时序及摘要，预测下一次随访葡萄糖，并给出胰岛素启动标签。只输出 JSON。",
    "task3": "根据既往超声时序，预测下一次随访的双顶径、头围、腹围和股骨长。只输出 JSON。",
    "task4": "根据既往产检超声和脐动脉血流相关描述，预测下一次随访的脐动脉 S/D、PI。只输出 JSON。",
    "task5": "根据胎心监护 CTG 图像判读图形分级。只输出 JSON。",
    "task6": "根据胎心监护 CTG 图像预测胎儿末次 pH。只输出 JSON。",
    "task7": "根据产程中宫口扩张等进展记录，预测分娩结局类型。只输出 JSON。",
    "task8": "根据已观察到的出血量、宫口扩张和母体生命体征历史，预测下一次出血量。只输出 JSON。",
    "task9": "根据分娩前 CTG 监护摘要、降采样胎心/宫缩序列和围产基础信息，预测新生儿 1 分钟 Apgar 评分。只输出 JSON。",
    "task10": "根据清洗后的母体围产期生命体征时序摘要、孕周和出生体重，预测新生儿窒息风险标签。只输出 JSON。",
    "task11": "根据新生儿既往总胆红素检测轨迹，预测下一次检测时点的总胆红素结果。只输出 JSON。",
}


def _format_field_guide(task_key: str) -> str:
    schema = dict.fromkeys(TASK_TARGET_FIELDS[task_key], "number_or_label")
    return json.dumps(schema, ensure_ascii=False, separators=(",", ":"))


@dataclass(frozen=True)
class TimeSeriesConfig:
    base_model_path: str
    adapter_path: str
    processor_path: str
    dtype_name: str
    device: str
    device_map: str | None
    max_new_tokens: int
    temperature: float
    max_prompt_tokens: int | None
    ctg_retention_dir: Path | None = None


def _optional_torch() -> Any:
    import torch

    return torch


def _load_lora_dependencies() -> tuple[Any, Any, Any, Any, Any, Any]:
    torch = _optional_torch()
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer

    auto_image_text: Any = None
    try:
        from transformers import AutoModelForImageTextToText

        auto_image_text = AutoModelForImageTextToText
    except ImportError:
        auto_image_text = None
    return torch, PeftModel, AutoModelForCausalLM, AutoProcessor, AutoTokenizer, auto_image_text


def _torch_dtype(dtype_name: str) -> Any:
    torch = _optional_torch()
    normalized = dtype_name.strip().lower()
    dtype_map: dict[str, Any] = {
        "auto": "auto",
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if normalized not in dtype_map:
        raise ValueError(f"unsupported TIME_SERIES_MODEL_DTYPE: {dtype_name}")
    return dtype_map[normalized]


def get_tokenizer(processor: Any) -> Any:
    return getattr(processor, "tokenizer", processor)


def load_processor(processor_path: str) -> Any:
    _, _, _, auto_processor, auto_tokenizer, _ = _load_lora_dependencies()
    try:
        processor = auto_processor.from_pretrained(processor_path, trust_remote_code=True)
    except Exception:
        processor = auto_tokenizer.from_pretrained(processor_path, trust_remote_code=True, use_fast=False)
    tokenizer = get_tokenizer(processor)
    if getattr(tokenizer, "pad_token_id", None) is None and getattr(tokenizer, "eos_token", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token
    return processor


def _model_supports_image_text(model_path: str) -> bool:
    config_path = Path(model_path) / "config.json"
    if not config_path.is_file():
        return False
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        return False
    markers = " ".join(
        [
            str(config.get("model_type", "")),
            " ".join(str(item) for item in config.get("architectures", [])),
            model_path,
        ]
    ).lower()
    return bool(
        config.get("vision_config")
        or config.get("vision_encoder_config")
        or config.get("image_token_id") is not None
        or config.get("image_token_index") is not None
        or any(marker in markers for marker in ("vl", "vision", "llava", "internvl", "qwen3vl", "qwen2_5_vl"))
    )


def load_model(
    model_path: str,
    adapter_path: str | None,
    dtype_name: str,
    device: str,
    device_map: str | None = None,
    *,
    runtime_mode: str = "dedicated",
    adapter_name: str = "time_series_all",
    processor_path: str | None = None,
) -> Any:
    if runtime_mode.strip().lower() in {"shared", "shared_base", "shared_base_model"}:
        if not adapter_path:
            raise RuntimeError("adapter_path is required for shared time-series LoRA runtime")
        shared_config = service_lora_task_config("time_series_service").get(adapter_name)
        handle = get_shared_lora_handle(
            adapter_name=adapter_name,
            base_model_path=model_path,
            adapter_path=adapter_path,
            model_family=shared_config.model_family if shared_config is not None else None,
            processor_path=processor_path,
            dtype_name=dtype_name,
            device_map=device_map or (shared_config.device_map if shared_config is not None else "auto"),
            runtime_group=shared_config.runtime_group if shared_config is not None else "time_series",
        )
        return handle.model

    torch, peft_model_cls, auto_causal_lm, _, _, auto_image_text = _load_lora_dependencies()
    model_cls = (
        auto_image_text if _model_supports_image_text(model_path) and auto_image_text is not None else auto_causal_lm
    )
    load_kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "torch_dtype": _torch_dtype(dtype_name),
        "low_cpu_mem_usage": True,
    }
    if device_map:
        load_kwargs["device_map"] = device_map
    model = model_cls.from_pretrained(model_path, **load_kwargs)
    if adapter_path:
        model = peft_model_cls.from_pretrained(model, adapter_path)
    model.eval()
    if device_map:
        return model
    return model.to(device if device.startswith("cuda") and torch.cuda.is_available() else "cpu")


def configure_model_for_generation(model: Any, processor: Any) -> None:
    if hasattr(model, "img_context_token_id") and getattr(model, "img_context_token_id", None) is None:
        tokenizer = get_tokenizer(processor)
        if hasattr(tokenizer, "convert_tokens_to_ids"):
            token_id = tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
            if token_id is not None and token_id != getattr(tokenizer, "unk_token_id", None):
                model.img_context_token_id = token_id


def image_path_roots() -> list[Path]:
    roots: list[Path] = []
    for name in IMAGE_PATH_ROOT_ENV_VARS:
        value = os.environ.get(name)
        if value and value.strip():
            roots.append(Path(value).expanduser())
    roots.append(Path.cwd())
    unique: list[Path] = []
    seen: set[str] = set()
    for root in roots:
        key = str(root)
        if key not in seen:
            seen.add(key)
            unique.append(root)
    return unique


def resolve_image_path(image: str) -> str:
    if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", image):
        return image
    path = Path(image).expanduser()
    if path.is_absolute():
        return image
    for root in image_path_roots():
        candidate = root / path
        if candidate.exists():
            return str(candidate)
    return image


def normalize_messages(
    messages: list[dict[str, Any]],
    *,
    internal_image_paths: set[str] | None = None,
) -> list[dict[str, Any]]:
    from PIL import Image

    trusted_paths = internal_image_paths or set()
    normalized = copy.deepcopy(messages)
    for message in normalized:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for item in content:
            if not isinstance(item, dict) or item.get("type") != "image":
                continue
            image = item.get("image")
            if isinstance(image, str):
                if image in trusted_paths:
                    with Image.open(image) as img:
                        item["image"] = img.convert("RGB").copy()
                else:
                    resolved_candidate = resolve_image_path(image)
                    with materialize_media_uri(resolved_candidate) as safe_path, Image.open(safe_path) as img:
                        item["image"] = img.convert("RGB").copy()
    return normalized


def text_only_messages(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    result: list[dict[str, str]] = []
    for message in messages:
        content = message.get("content", "")
        if isinstance(content, list):
            parts = [
                str(item.get("text", ""))
                for item in content
                if isinstance(item, dict) and item.get("type") == "text"
            ]
            content = "\n".join(part for part in parts if part)
        result.append({"role": str(message.get("role", "user")), "content": str(content)})
    return result


def simple_messages_to_prompt(messages: list[dict[str, Any]]) -> str:
    chunks: list[str] = []
    for message in messages:
        content = message.get("content", "")
        if isinstance(content, list):
            content = "\n".join(
                str(item.get("text", "")) for item in content if isinstance(item, dict) and item.get("type") == "text"
            )
        chunks.append(f"{message.get('role', 'user')}: {content}")
    chunks.append("assistant:")
    return "\n".join(chunks)


def messages_to_prompt(processor: Any, messages: list[dict[str, Any]]) -> str:
    if hasattr(processor, "apply_chat_template"):
        for kwargs in (
            {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False},
            {"tokenize": False, "add_generation_prompt": True},
        ):
            try:
                return str(processor.apply_chat_template(messages, **kwargs))
            except (TypeError, ValueError):
                continue
    tokenizer = get_tokenizer(processor)
    if hasattr(tokenizer, "apply_chat_template"):
        text_msgs = text_only_messages(messages)
        for kwargs in (
            {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False},
            {"tokenize": False, "add_generation_prompt": True},
        ):
            try:
                return str(tokenizer.apply_chat_template(text_msgs, **kwargs))
            except (TypeError, ValueError):
                continue
    return simple_messages_to_prompt(text_only_messages(messages))


def extract_images(messages: list[dict[str, Any]]) -> list[Any]:
    images: list[Any] = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for item in content:
            if isinstance(item, dict) and item.get("type") == "image" and item.get("image") is not None:
                images.append(item["image"])
    return images


def truncate_prompt(processor: Any, prompt: str, max_prompt_tokens: int | None) -> str:
    if max_prompt_tokens is None or max_prompt_tokens <= 0:
        return prompt
    tokenizer = get_tokenizer(processor)
    if not hasattr(tokenizer, "encode") or not hasattr(tokenizer, "decode"):
        return prompt
    token_ids = tokenizer.encode(prompt, add_special_tokens=False)
    if len(token_ids) <= max_prompt_tokens:
        return prompt
    head_tokens = min(max(1024, max_prompt_tokens // 4), max_prompt_tokens // 2)
    tail_tokens = max_prompt_tokens - head_tokens
    head = tokenizer.decode(token_ids[:head_tokens], skip_special_tokens=False)
    tail = tokenizer.decode(token_ids[-tail_tokens:], skip_special_tokens=False)
    return f"{head}\n\n[...truncated...]\n\n{tail}"


def move_inputs_to_model_device(inputs: dict[str, Any], model: Any, device: str) -> dict[str, Any]:
    torch = _optional_torch()
    model_device = next(model.parameters()).device if device.startswith("cuda") else torch.device("cpu")
    return {key: value.to(model_device) if isinstance(value, torch.Tensor) else value for key, value in inputs.items()}


def _generation_guard(task_key: str) -> str:
    fields = ", ".join(TASK_TARGET_FIELDS[task_key])
    example = TASK_JSON_EXAMPLES[task_key]
    example_clause = f"Output example: {example}. " if task_key in {"task5", "task7", "task10"} else ""
    extra = TASK_EXTRA_INSTRUCTIONS.get(task_key, "")
    return (
        f"{JSON_ONLY_SUFFIX} "
        f"The JSON object for this task may only contain these fields: {fields}. "
        f"{example_clause}"
        f"Use this field guide without copying placeholder values: {_format_field_guide(task_key)} "
        f"{extra}"
    )


def append_generation_guard(messages: list[dict[str, Any]], task_key: str) -> list[dict[str, Any]]:
    guarded = copy.deepcopy(messages)
    guard = _generation_guard(task_key)
    if guarded and guarded[-1].get("role") == "user":
        content = guarded[-1].get("content", "")
        if isinstance(content, list):
            content.append({"type": "text", "text": f"\n{guard}"})
        else:
            guarded[-1]["content"] = f"{content}\n{guard}".strip()
    else:
        guarded.append({"role": "user", "content": guard})
    return guarded


def row_has_image(row: dict[str, Any]) -> bool:
    return bool(extract_images(row.get("messages", [])))


def prompt_messages_for_generation(row: dict[str, Any]) -> list[dict[str, Any]]:
    messages = row.get("messages", [])
    if not isinstance(messages, list):
        return []
    if messages and isinstance(messages[-1], dict) and str(messages[-1].get("role") or "").lower() == "assistant":
        return messages[:-1]
    return messages


def messages_for_generation(row: dict[str, Any]) -> list[dict[str, Any]]:
    messages = prompt_messages_for_generation(row)
    if row.get("messages_from_request"):
        return copy.deepcopy(messages)
    return append_generation_guard(messages, str(row["task_key"]))


def run_generation_batch(
    model: Any,
    processor: Any,
    rows: list[dict[str, Any]],
    max_new_tokens: int,
    temperature: float,
    device: str,
    max_prompt_tokens: int | None = None,
) -> list[str]:
    torch = _optional_torch()
    tokenizer = get_tokenizer(processor)
    if getattr(tokenizer, "pad_token_id", None) is None and getattr(tokenizer, "eos_token", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token

    if any(row_has_image(row) for row in rows):
        outputs: list[str] = []
        for row in rows:
            trusted = set(row.get("_internal_image_paths", ()))
            messages = normalize_messages(messages_for_generation(row), internal_image_paths=trusted)
            prompt = truncate_prompt(processor, messages_to_prompt(processor, messages), max_prompt_tokens)
            images = extract_images(messages)
            if images and callable(processor):
                inputs = processor(text=[prompt], images=images, return_tensors="pt", padding=True)
            else:
                inputs = tokenizer(prompt, return_tensors="pt")
            moved_inputs = move_inputs_to_model_device(dict(inputs), model, device)
            prompt_length = moved_inputs["input_ids"].shape[1]
            with torch.inference_mode():
                output_ids = model.generate(
                    **moved_inputs,
                    do_sample=temperature > 0,
                    temperature=temperature,
                    max_new_tokens=max_new_tokens,
                    use_cache=True,
                    pad_token_id=tokenizer.pad_token_id,
                )
            generated_ids = output_ids[:, prompt_length:] if output_ids.shape[1] > prompt_length else output_ids
            outputs.append(str(tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]).strip())
        return outputs

    prompts = [
        truncate_prompt(processor, messages_to_prompt(processor, text_only_messages(messages_for_generation(row))), max_prompt_tokens)
        for row in rows
    ]
    tokenizer.padding_side = "left"
    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=max_prompt_tokens is not None,
        max_length=max_prompt_tokens,
    )
    moved_inputs = move_inputs_to_model_device(dict(inputs), model, device)
    prompt_length = moved_inputs["input_ids"].shape[1]
    with torch.inference_mode():
        output_ids = model.generate(
            **moved_inputs,
            do_sample=temperature > 0,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
        )
    return [
        str(tokenizer.decode(output[prompt_length:] if output.shape[0] > prompt_length else output, skip_special_tokens=True)).strip()
        for output in output_ids
    ]


def safe_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        numeric = float(value)
    else:
        text = str(value).strip()
        if not text or text.lower() in {"null", "none", "nan"}:
            return None
        numeric = float(text)
    if not math.isfinite(numeric):
        raise ValueError(f"non-finite float value: {value!r}")
    return numeric


def safe_int_label(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "positive"}:
        return 1
    if text in {"0", "false", "no", "negative"}:
        return 0
    numeric = safe_float(value)
    return int(numeric) if numeric is not None else None


def normalize_binary_label(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(int(value))
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return str(int(round(float(value))))
    text = str(value).strip()
    lowered = text.lower()
    if lowered in {"0", "0.0", "false", "no", "negative", "neg", "yin", "阴性", "陰性"}:
        return "0"
    if lowered in {"1", "1.0", "true", "yes", "positive", "pos", "yang", "阳性", "陽性"}:
        return "1"
    return text


def normalize_prediction(task_key: str, pred: dict[str, Any]) -> dict[str, Any]:
    if task_key == "task1":
        return {"target_sbp": safe_float(pred.get("target_sbp")), "target_dbp": safe_float(pred.get("target_dbp"))}
    if task_key == "task2":
        return {"predicted_glucose": safe_float(pred.get("predicted_glucose")), "need_insulin_start": safe_int_label(pred.get("need_insulin_start"))}
    if task_key == "task3":
        return {
            "target_bpd": safe_float(pred.get("target_bpd")),
            "target_hc": safe_float(pred.get("target_hc")),
            "target_ac": safe_float(pred.get("target_ac")),
            "target_fl": safe_float(pred.get("target_fl")),
        }
    if task_key == "task4":
        return {"target_sd": safe_float(pred.get("target_sd")), "target_pi": safe_float(pred.get("target_pi"))}
    if task_key == "task5":
        return {"ctg_grade": str(pred.get("ctg_grade", pred.get("label", ""))).strip()}
    if task_key == "task6":
        return {"target_ph": safe_float(pred.get("target_ph"))}
    if task_key == "task7":
        return {"delivery_outcome_type": str(pred.get("delivery_outcome_type", "")).strip()}
    if task_key == "task8":
        return {"next_bleeding_amount_ml": safe_float(pred.get("next_bleeding_amount_ml"))}
    if task_key == "task9":
        return {"apgar_1m": safe_float(pred.get("apgar_1m"))}
    if task_key == "task10":
        return {"asphyxia_risk_label": normalize_binary_label(pred.get("asphyxia_risk_label"))}
    if task_key == "task11":
        return {"next_bilirubin": safe_float(pred.get("next_bilirubin"))}
    raise ValueError(f"unsupported time-series task: {task_key}")


def validate_prediction(task_key: str, pred: dict[str, Any]) -> dict[str, Any]:
    if not any(pred.get(field) not in (None, "") for field in TASK_TARGET_FIELDS[task_key]):
        raise ValueError(f"no usable prediction fields for {task_key}: {pred!r}")
    required_numeric_tasks = {"task1", "task2", "task3", "task4", "task6", "task8", "task9", "task11"}
    if task_key in required_numeric_tasks:
        missing = [field for field in TASK_TARGET_FIELDS[task_key] if pred.get(field) in (None, "")]
        if missing:
            raise ValueError(f"missing required prediction fields for {task_key}: {missing}")
    if task_key == "task6" and pred.get("target_ph") is not None and not 6.8 <= float(pred["target_ph"]) <= 7.5:
        raise ValueError(f"target_ph outside 6.80-7.50: {pred['target_ph']!r}")
    if task_key == "task9" and pred.get("apgar_1m") is not None and not 0 <= float(pred["apgar_1m"]) <= 10:
        raise ValueError(f"apgar_1m outside 0-10: {pred['apgar_1m']!r}")
    return pred


def repair_json_candidate(candidate: str) -> str:
    repaired = candidate.replace("\\_", "_").replace("\\-", "-").replace("\\/", "/")
    return re.sub(r"\\([^\"\\\\/bfnrtu])", r"\1", repaired)


def repair_truncated_json_candidate(candidate: str) -> str:
    repaired = repair_json_candidate(candidate.strip())
    if not repaired.startswith("{"):
        return repaired
    if not repaired.endswith("}"):
        repaired = f"{repaired}}}"
    repaired = re.sub(r'(":\s*)"(-?\d+(?:\.\d+)?)\s*}', r'":\2}', repaired)
    repaired = re.sub(r'(":\s*)"([^"}]+)\s*}', r'":"\2"}', repaired)
    return repaired


def extract_json_candidates(text: str) -> list[dict[str, Any]]:
    if "{" not in text or "}" not in text:
        raise ValueError(f"no JSON object found: {text[:300]}")
    decoder = json.JSONDecoder()
    candidates: list[dict[str, Any]] = []
    seen: set[str] = set()
    last_error: Exception | None = None
    for start, ch in enumerate(text):
        if ch != "{":
            continue
        for source in (text[start:], repair_json_candidate(text[start:]), repair_truncated_json_candidate(text[start:])):
            try:
                value, _end = decoder.raw_decode(source)
            except json.JSONDecodeError as exc:
                last_error = exc
                continue
            if isinstance(value, dict):
                signature = json.dumps(value, ensure_ascii=False, sort_keys=True)
                if signature not in seen:
                    candidates.append(value)
                    seen.add(signature)
            break
    if not candidates:
        raise ValueError(f"failed to parse JSON from model output: {text[:300]} | last_error={last_error!r}")
    return candidates


def parse_model_prediction(task_key: str, raw_text: str) -> dict[str, Any]:
    target_fields = set(TASK_TARGET_FIELDS[task_key])
    best: tuple[int, int, dict[str, Any]] | None = None
    first_error: Exception | None = None
    for index, candidate in enumerate(extract_json_candidates(raw_text)):
        try:
            normalized = validate_prediction(task_key, normalize_prediction(task_key, candidate))
        except Exception as exc:
            first_error = first_error or exc
            continue
        score = sum(1 for field in target_fields if field in candidate) * 10
        if best is None or (score, index) > (best[0], best[1]):
            best = (score, index, normalized)
    if best is None:
        raise ValueError(f"no valid prediction JSON for {task_key}: {first_error!r}; text={raw_text[:300]}")
    return best[2]


def _empty_cuda_cache() -> None:
    try:
        torch = _optional_torch()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        return


def resolve_task_key(task_name: str) -> str:
    task_key = TASK_ALIASES.get(task_name)
    if task_key is None:
        raise HTTPException(status_code=404, detail=f"unsupported task_name: {task_name}")
    return task_key


def _strip_request_only_keys(sample: dict[str, Any]) -> dict[str, Any]:
    excluded = {"image_path", "ctg_image_path", "image_url", "messages", "task_name", "task_key", "sample"}
    return {key: value for key, value in sample.items() if key not in excluded}


def _strip_rendered_ctg_sequences(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _strip_rendered_ctg_sequences(v) for k, v in value.items() if k not in CTG_SEQUENCE_KEYS}
    if isinstance(value, list):
        return [_strip_rendered_ctg_sequences(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_strip_rendered_ctg_sequences(v) for v in value)
    return value


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _sequence_from_sample(sample: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if sample.get(key) is not None:
            return sample[key]
    return None


def prepare_ctg_image(
    task_key: str,
    sample: dict[str, Any],
    output_dir: Path,
) -> tuple[str | None, bool]:
    """Return ``(image_path, is_generated)`` using opaque UUID names for rendered CTG PNGs."""
    image_path = sample.get("image_path") or sample.get("ctg_image_path")
    if isinstance(image_path, str) and image_path.strip():
        return image_path.strip(), False
    if task_key not in IMAGE_TASKS:
        return None, False

    fhr = _sequence_from_sample(sample, "fhr_sequence", "fhr_values", "fhr", "胎心率")
    toco = _sequence_from_sample(sample, "toco_sequence", "toco_values", "toco", "宫缩压力")
    if fhr is None or toco is None:
        visits = sample.get("visits")
        if isinstance(visits, list) and visits and isinstance(visits[-1], dict):
            latest = visits[-1]
            fhr = fhr if fhr is not None else _sequence_from_sample(latest, "fhr_sequence", "fhr_values", "fhr")
            toco = toco if toco is not None else _sequence_from_sample(latest, "toco_sequence", "toco_values", "toco")
    if fhr is None or toco is None:
        return None, False

    task_dir = output_dir / task_key
    task_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(task_dir, 0o700)
    output_path = task_dir / f"{uuid4().hex}.png"
    status = generate_ctg_image(fhr, toco, output_path)
    if status.get("status") != "rendered":
        raise HTTPException(status_code=400, detail=f"failed to render CTG image for {task_key}: {status}")
    return str(output_path), True


def build_messages(task_key: str, sample: dict[str, Any], image_path: str | None) -> list[dict[str, Any]]:
    raw_messages = sample.get("messages")
    if isinstance(raw_messages, list):
        return [dict(item) for item in raw_messages if isinstance(item, dict)]
    sample_payload = _strip_request_only_keys(sample)
    if image_path and task_key in IMAGE_TASKS:
        sample_payload = _strip_rendered_ctg_sequences(sample_payload)

    input_payload = {
        "task_key": task_key,
        "task_id": TASK_IDS[task_key],
        "task_name": TASK_DISPLAY_NAMES.get(task_key, task_key),
        "instruction": TASK_INSTRUCTIONS[task_key],
        "response_schema": dict.fromkeys(TASK_TARGET_FIELDS[task_key], "number"),
        "output_fields": list(TASK_TARGET_FIELDS[task_key]),
        "output_format": _format_field_guide(task_key),
        **_json_safe(sample_payload),
    }
    text = (
        "请完成下面的产科时序预测任务。只输出符合 response_schema 的 JSON，不要解释。\n"
        f"{json.dumps(input_payload, ensure_ascii=False, allow_nan=False, separators=(',', ':'))}"
    )
    if image_path:
        system_text = "你是产科 CTG 图像判读与风险预测助手。你必须严格根据输入和图像完成指定任务，并且只输出 JSON 对象。"
        user_content: Any = [{"type": "image", "image": image_path}, {"type": "text", "text": text}]
    else:
        system_text = "你是产科时间序列与胎心监护预测助手。你必须严格根据输入完成指定任务，并且只输出 JSON 对象。"
        user_content = text
    return [{"role": "system", "content": system_text}, {"role": "user", "content": user_content}]


def build_model_row(
    task_key: str,
    external_task_name: str,
    sample: dict[str, Any],
    ctg_output_dir: Path,
) -> tuple[dict[str, Any], str | None, bool]:
    image_path, is_generated = prepare_ctg_image(task_key, sample, ctg_output_dir)
    row: dict[str, Any] = {
        "task_key": task_key,
        "task_name": external_task_name,
        "sample_id": sample.get("sample_id"),
        "patient_id": sample.get("patient_id"),
        "messages": build_messages(task_key, sample, image_path),
        "messages_from_request": isinstance(sample.get("messages"), list),
        "modality": "image" if image_path else "text",
    }
    if image_path:
        row["image_path"] = image_path
        if is_generated:
            row["_internal_image_paths"] = (image_path,)
    return row, image_path, is_generated


class TimeSeriesLoraService:
    """Singleton Qwen3.5-VL LoRA inference service for the 11 active time-series/CTG tasks."""

    def __init__(self, config: TimeSeriesConfig) -> None:
        self.config = config
        shared_config = service_lora_task_config("time_series_service").get("time_series_all")
        configured_mode = shared_config.runtime_mode if shared_config is not None else "dedicated"
        self.runtime_mode = os.environ.get("TIME_SERIES_LORA_RUNTIME", configured_mode).strip().lower()
        self.adapter_name = "time_series_all"
        self.processor = load_processor(config.processor_path)
        self.model = load_model(
            config.base_model_path,
            adapter_path=config.adapter_path,
            dtype_name=config.dtype_name,
            device=config.device,
            device_map=config.device_map,
            runtime_mode=self.runtime_mode,
            adapter_name=self.adapter_name,
            processor_path=config.processor_path,
        )
        configure_model_for_generation(self.model, self.processor)
        self._lock = threading.Lock()

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "loaded": True,
            "source": SERVICE_SOURCE,
            "task_count": len(SUPPORTED_TASKS),
            "base_model_path": self.config.base_model_path,
            "adapter_path": self.config.adapter_path,
            "processor_path": self.config.processor_path,
            "device": self.config.device,
            "device_map": self.config.device_map,
            "dtype": self.config.dtype_name,
            "lora_runtime": self.runtime_mode,
            "shared_lora_runtimes": shared_lora_runtime_snapshot(),
        }

    def _run_row(self, row: dict[str, Any], *, max_new_tokens: int) -> str:
        with self._lock:
            try:
                if self.runtime_mode in {"shared", "shared_base", "shared_base_model"}:
                    shared_config = service_lora_task_config("time_series_service").get(self.adapter_name)

                    def callback(handle: Any) -> str:
                        active_processor = handle.processor or self.processor
                        configure_model_for_generation(handle.model, active_processor)
                        return run_generation_batch(
                            handle.model,
                            active_processor,
                            [row],
                            max_new_tokens=max_new_tokens,
                            temperature=self.config.temperature,
                            device=self.config.device,
                            max_prompt_tokens=self.config.max_prompt_tokens,
                        )[0]

                    raw_output, _ = run_with_shared_lora(
                        adapter_name=self.adapter_name,
                        base_model_path=self.config.base_model_path,
                        adapter_path=self.config.adapter_path,
                        callback=callback,
                        model_family=shared_config.model_family if shared_config is not None else None,
                        processor_path=self.config.processor_path,
                        dtype_name=self.config.dtype_name,
                        device_map=self.config.device_map or (shared_config.device_map if shared_config is not None else "auto"),
                        runtime_group=shared_config.runtime_group if shared_config is not None else "time_series",
                    )
                    return str(raw_output)

                return run_generation_batch(
                    self.model,
                    self.processor,
                    [row],
                    max_new_tokens=max_new_tokens,
                    temperature=self.config.temperature,
                    device=self.config.device,
                    max_prompt_tokens=self.config.max_prompt_tokens,
                )[0]
            finally:
                _empty_cuda_cache()

    def generate_messages(self, messages: list[dict[str, Any]], max_new_tokens: int) -> dict[str, Any]:
        if not messages:
            raise HTTPException(status_code=400, detail="messages must not be empty")
        if not 1 <= max_new_tokens <= self.config.max_new_tokens:
            raise HTTPException(
                status_code=400,
                detail=f"max_new_tokens must be between 1 and {self.config.max_new_tokens}",
            )
        row = {"task_key": "task3", "messages": messages, "messages_from_request": True}
        prompt = truncate_prompt(
            self.processor,
            messages_to_prompt(self.processor, text_only_messages(messages)),
            self.config.max_prompt_tokens,
        )
        tokenizer = get_tokenizer(self.processor)
        input_tokens = len(tokenizer(prompt, add_special_tokens=False).input_ids)
        raw_output = self._run_row(row, max_new_tokens=max_new_tokens)
        output_tokens = len(tokenizer(raw_output, add_special_tokens=False).input_ids)
        return {"raw_output": raw_output, "input_tokens": input_tokens, "output_tokens": output_tokens}

    def predict(self, external_task_name: str, sample: dict[str, Any]) -> dict[str, Any]:
        task_key = resolve_task_key(external_task_name)
        retention_dir = self.config.ctg_retention_dir
        ephemeral_dir: Path | None = None
        if retention_dir is not None:
            retention_dir.mkdir(parents=True, exist_ok=True)
            os.chmod(retention_dir, 0o700)
            target_dir = retention_dir
        else:
            ephemeral_dir = Path(tempfile.mkdtemp(prefix="clinmaia_ctg_"))
            os.chmod(ephemeral_dir, 0o700)
            target_dir = ephemeral_dir

        try:
            row, generated_image, is_generated = build_model_row(task_key, external_task_name, sample, target_dir)
            try:
                raw_output = self._run_row(row, max_new_tokens=self.config.max_new_tokens)
            except PermissionError as exc:
                raise HTTPException(status_code=403, detail=str(exc)) from exc
        finally:
            if ephemeral_dir is not None:
                shutil.rmtree(ephemeral_dir, ignore_errors=True)

        reported_image = generated_image if (not is_generated or retention_dir is not None) else None
        try:
            prediction = parse_model_prediction(task_key, raw_output)
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail={
                    "message": f"failed to parse model output for {external_task_name}: {exc}",
                    "raw_model_output": raw_output,
                },
            ) from exc
        return {
            "task_name": external_task_name,
            "task_key": task_key,
            "prediction": prediction,
            "predicted_values": prediction,
            "raw_model_output": raw_output,
            "generated_image": reported_image,
            "model": {
                "source": SERVICE_SOURCE,
                "base_model_path": self.config.base_model_path,
                "adapter_path": self.config.adapter_path,
                "lora_runtime": self.runtime_mode,
            },
            **prediction,
        }


_service: TimeSeriesLoraService | None = None
_service_error: str | None = None
_service_init_lock = threading.Lock()


def _env_path(name: str, default: Path | None = None) -> str | None:
    value = os.environ.get(name)
    if value and value.strip():
        return str(Path(value).expanduser())
    return str(default) if default is not None else None


def load_service_config() -> TimeSeriesConfig:
    base_model_path = _env_path("TIME_SERIES_BASE_MODEL_PATH") or base_model_path_for(
        "time_series",
        "TIME_SERIES_BASE_MODEL_PATH",
    )
    runtime_config = service_lora_task_config("time_series_service").get("time_series_all")
    adapter_path = _env_path("TIME_SERIES_LORA_ADAPTER_PATH") or str(
        runtime_config.adapter_path if runtime_config is not None else DEFAULT_ADAPTER_PATH
    )
    processor_path = _env_path("TIME_SERIES_PROCESSOR_PATH") or str(
        runtime_config.processor_path
        if runtime_config is not None and runtime_config.processor_path is not None
        else adapter_path
    )
    device = (
        os.environ.get("TIME_SERIES_DEVICE")
        or os.environ.get("CLINMAIA_INFERENCE_DEVICE")
        or os.environ.get("UNIFIED_INFERENCE_DEVICE")
        or os.environ.get("INFERENCE_DEVICE")
    )
    if not device:
        torch = _optional_torch()
        device = "cuda" if torch.cuda.is_available() else "cpu"
    max_prompt_tokens_env = os.environ.get("TIME_SERIES_MAX_PROMPT_TOKENS")
    retention_raw = (
        os.environ.get("CLINMAIA_TIME_SERIES_GENERATED_CTG_DIR")
        or os.environ.get("TIME_SERIES_GENERATED_CTG_DIR")
        or ""
    ).strip()
    return TimeSeriesConfig(
        base_model_path=base_model_path,
        adapter_path=adapter_path,
        processor_path=processor_path,
        dtype_name=os.environ.get("TIME_SERIES_MODEL_DTYPE", "bfloat16"),
        device=device,
        device_map=os.environ.get("TIME_SERIES_DEVICE_MAP") or None,
        max_new_tokens=int(os.environ.get("TIME_SERIES_MAX_NEW_TOKENS", "192")),
        temperature=float(os.environ.get("TIME_SERIES_TEMPERATURE", "0")),
        max_prompt_tokens=int(max_prompt_tokens_env) if max_prompt_tokens_env else None,
        ctg_retention_dir=Path(retention_raw).expanduser() if retention_raw else None,
    )


def get_service() -> TimeSeriesLoraService:
    global _service
    global _service_error
    if _service is not None:
        return _service
    with _service_init_lock:
        if _service is not None:
            return _service
        if _service_error is not None:
            raise HTTPException(status_code=503, detail=_service_error)
        try:
            _service = TimeSeriesLoraService(load_service_config())
            return _service
        except Exception as exc:
            _service_error = f"failed to initialize {SERVICE_SOURCE}: {exc}"
            raise HTTPException(status_code=503, detail=_service_error) from exc


def _task_entries() -> list[dict[str, Any]]:
    return [
        {
            "task_name": external_name,
            "task_key": task_key,
            "source": SERVICE_SOURCE,
            "route_aliases": [],
            "loaded": _service is not None,
            "load_strategy": "lazy_singleton_lora",
            "requires_image": task_key in IMAGE_TASKS,
            "target_fields": list(TASK_TARGET_FIELDS[task_key]),
            "description": TASK_INSTRUCTIONS[task_key],
        }
        for external_name, task_key in TASK_ALIASES.items()
    ]


def create_app(*, api_key: str | None = None) -> FastAPI:
    app = FastAPI(title="ClinMAIA Time-Series Inference Service", version="2.0.0")

    @app.exception_handler(HTTPException)
    async def handle_http_exception(_: Request, error: HTTPException) -> JSONResponse:
        return JSONResponse(status_code=error.status_code, content={"detail": error.detail})

    @app.get("/health")
    def health(request: Request) -> dict[str, Any]:
        verify_inference_request_auth(request, api_key_override=api_key)
        service_health = (
            _service.health()
            if _service is not None
            else {"status": "error" if _service_error else "not_loaded", "loaded": False, "error": _service_error}
        )
        return {
            "status": "ok" if service_health.get("loaded") else "degraded",
            "unified_service": True,
            "task_count": len(SUPPORTED_TASKS),
            "services": {SERVICE_SOURCE: service_health},
        }

    @app.get("/tasks")
    def tasks(request: Request) -> dict[str, Any]:
        verify_inference_request_auth(request, api_key_override=api_key)
        return {"task_count": len(SUPPORTED_TASKS), "supported_tasks": _task_entries()}

    @app.post("/predict")
    async def predict(request: Request) -> dict[str, Any]:
        verify_inference_request_auth(request, api_key_override=api_key)
        try:
            payload = await request.json()
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail="request body must be valid JSON") from exc
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="request body must be a JSON object")
        task_name = payload.get("task_name")
        if not isinstance(task_name, str) or not task_name.strip():
            raise HTTPException(status_code=400, detail="task_name must be a non-empty string")
        sample = payload.get("sample", {})
        if not isinstance(sample, dict):
            raise HTTPException(status_code=400, detail="sample must be a JSON object")
        return get_service().predict(task_name, sample)

    @app.post("/predict/{task_name}")
    async def predict_by_path(task_name: str, request: Request) -> dict[str, Any]:
        verify_inference_request_auth(request, api_key_override=api_key)
        try:
            payload = await request.json()
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail="request body must be valid JSON") from exc
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="request body must be a JSON object")
        sample = payload.get("sample", payload)
        if not isinstance(sample, dict):
            raise HTTPException(status_code=400, detail="sample must be a JSON object")
        return get_service().predict(task_name, sample)

    return app

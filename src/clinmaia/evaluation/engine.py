from __future__ import annotations

import argparse
import importlib
import json
import os
import random
import sys
from collections import defaultdict
from datetime import timedelta
from pathlib import Path
from typing import Any

from clinmaia.config import (
    find_repository_root as find_repo_root,
    load_config,
)
from clinmaia.evaluation.model_spec import ModelSpec
from clinmaia.evaluation.structured_outputs import get_task_json_schema, row_output_schema_version
from clinmaia.evaluation.task_outputs.contracts import (
    PROMPT_VERSION as GENERATION_GUARD_VERSION,
    TASK_DISPLAY_NAMES,
)
from clinmaia.evaluation.task_outputs.messages import (
    append_generation_guard,
    normalize_messages,
)
from clinmaia.evaluation.task_outputs.metrics import (
    build_model_comparison,
    compute_task_metrics,
    metric_round,
)
from clinmaia.evaluation.task_outputs.parsing import (
    parse_model_prediction_with_provenance,
    parse_truth,
)

ROOT = find_repo_root(Path(__file__))


def ensure_python_script_dir_on_path(executable: Path | str | None = None) -> Path | None:
    """Expose venv console scripts to spawned vLLM workers.

    ``uv`` creates the environment's Python as a symlink. Resolving that
    symlink points at uv's managed interpreter directory, while console
    scripts such as ``ninja`` remain in ``.venv/bin``.
    """
    python_bin_dir = Path(executable or sys.executable).parent
    if not (python_bin_dir / "ninja").is_file():
        return None
    path_entries = os.environ.get("PATH", "").split(os.pathsep)
    if str(python_bin_dir) not in path_entries:
        os.environ["PATH"] = os.pathsep.join((str(python_bin_dir), *path_entries))
    return python_bin_dir


PYTHON_BIN_DIR = ensure_python_script_dir_on_path()

DEFAULT_OUTPUT = ROOT / "outputs" / "eval" / "model_task_compare.json"
IGNORE_TASKS: set[str] = set()
LLAVA_TEXT_ONLY_MODEL_TYPES = {"llava_qwen2", "llava_mistral", "llava_llama"}

torch: Any
dist: Any
PeftModel: Any
build_model_load_kwargs: Any
model_auto_class: Any
read_model_config: Any
patch_remote_model_class: Any
apply_chat_template: Any
get_tokenizer: Any
load_training_processor: Any
extract_vision_inputs: Any
processor_accepts_conversation: Any
processor_accepts_videos: Any


def cuda_available() -> bool:
    try:
        import torch as torch_module
    except ModuleNotFoundError:
        return False
    return bool(torch_module.cuda.is_available())


def load_evaluation_dependencies() -> None:
    """Import heavyweight evaluation dependencies only when evaluation actually runs."""
    global torch, dist, PeftModel
    global LLAVA_TEXT_ONLY_MODEL_TYPES, build_model_load_kwargs, model_auto_class, read_model_config
    global patch_remote_model_class, apply_chat_template, get_tokenizer, load_training_processor
    global extract_vision_inputs, processor_accepts_conversation, processor_accepts_videos

    try:
        import torch as torch_module
        import torch.distributed as dist_module
        from peft import PeftModel as PeftModelClass

        import clinmaia.models.loader as model_loader
        from clinmaia.models.loader import (
            build_model_load_kwargs as build_model_load_kwargs_func,
            model_auto_class as model_auto_class_func,
            read_model_config as read_model_config_func,
        )
        from clinmaia.models.patches import patch_remote_model_class as patch_remote_model_class_func
        from clinmaia.models.tokenizer import (
            apply_chat_template as apply_chat_template_func,
            get_tokenizer as get_tokenizer_func,
            load_processor as load_training_processor_func,
        )
        from clinmaia.models.vision import (
            extract_vision_inputs as extract_vision_inputs_func,
            processor_accepts_conversation as processor_accepts_conversation_func,
            processor_accepts_videos as processor_accepts_videos_func,
        )
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Model evaluation requires the evaluation dependencies (torch, peft, transformers, scikit-learn). "
            "Install the new package evaluation/training dependencies before running this command."
        ) from exc

    torch = torch_module
    dist = dist_module
    PeftModel = PeftModelClass
    LLAVA_TEXT_ONLY_MODEL_TYPES = model_loader.LLAVA_TEXT_ONLY_MODEL_TYPES
    build_model_load_kwargs = build_model_load_kwargs_func
    model_auto_class = model_auto_class_func
    read_model_config = read_model_config_func
    patch_remote_model_class = patch_remote_model_class_func
    apply_chat_template = apply_chat_template_func
    get_tokenizer = get_tokenizer_func
    load_training_processor = load_training_processor_func
    extract_vision_inputs = extract_vision_inputs_func
    processor_accepts_conversation = processor_accepts_conversation_func
    processor_accepts_videos = processor_accepts_videos_func


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate one or more base/LoRA models on the clinical task SFT test set."
    )
    parser.add_argument("--config", required=True, help="Explicit YAML configuration for this evaluation run.")
    parser.add_argument(
        "--model",
        action="append",
        default=[],
        help=(
            "Model spec. Repeatable. Formats: name=MODEL_PATH, "
            "name=MODEL_PATH,adapter=ADAPTER_PATH, or MODEL_PATH. "
            "When omitted, evaluates base and the configured LoRA adapter."
        ),
    )
    parser.add_argument("--base-model-path", default=None)
    parser.add_argument("--adapter-path", default=None)
    parser.add_argument("--test-file", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--tasks", nargs="+", choices=sorted(TASK_DISPLAY_NAMES), default=sorted(TASK_DISPLAY_NAMES))
    parser.add_argument(
        "--max-samples-per-task",
        type=int,
        default=None,
        help="0 means all available test samples.",
    )
    parser.add_argument("--sample-strategy", choices=["random", "head"], default="random")
    parser.add_argument(
        "--sample-shard-index",
        type=int,
        default=0,
        help="0-based shard index within selected samples.",
    )
    parser.add_argument(
        "--sample-shard-count",
        type=int,
        default=1,
        help="Number of sample shards. Use with --sample-shard-index.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument(
        "--log-predictions-per-batch",
        type=int,
        default=int(os.environ.get("LOG_PREDICTIONS_PER_BATCH", "2")),
        help="Print this many parsed predictions per vLLM batch to the log. 0 disables preview logging.",
    )
    parser.add_argument(
        "--log-raw-chars",
        type=int,
        default=int(os.environ.get("LOG_RAW_CHARS", "800")),
        help="Maximum raw model output characters to print for each previewed sample.",
    )
    parser.add_argument("--backend", choices=["vllm", "transformers", "transformers_ddp"], default=None)
    parser.add_argument("--tensor-parallel-size", type=int, default=None)
    parser.add_argument("--gpu-memory-utilization", type=float, default=None)
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--vllm-dtype", default="auto")
    parser.add_argument(
        "--structured-output",
        choices=["off", "json-schema"],
        default="off",
        help=(
            "Constrain vLLM generation with the exact per-task JSON Schema. "
            "Disabled by default; the vLLM shell workflows enable json-schema."
        ),
    )
    parser.add_argument("--device", default="cuda" if cuda_available() else "cpu")
    parser.add_argument(
        "--device-map",
        default=None,
        help="Optional model device_map, e.g. 'auto' for single-process model parallel evaluation.",
    )
    parser.add_argument(
        "--skip-base",
        action="store_true",
        help="Skip base model evaluation and only run the LoRA adapter.",
    )
    parser.add_argument(
        "--skip-lora",
        action="store_true",
        help="Skip LoRA adapter evaluation and only run the base model.",
    )
    parser.add_argument(
        "--save-all-predictions",
        action="store_true",
        help="Store every parsed prediction and raw model output in the result JSON.",
    )
    parser.add_argument(
        "--ddp-timeout-minutes",
        type=int,
        default=int(os.environ.get("TRANSFORMERS_DDP_TIMEOUT_MINUTES", "180")),
        help="Process-group timeout for transformers_ddp evaluation.",
    )
    return parser.parse_args(argv)


def parse_model_spec(spec: str) -> ModelSpec:
    parts = [part.strip() for part in spec.split(",") if part.strip()]
    if not parts:
        raise ValueError("Empty --model spec.")
    adapter_path: str | None = None
    first = parts[0]
    if "=" in first:
        name, model_path = first.split("=", 1)
        name = name.strip()
        model_path = model_path.strip()
    else:
        model_path = first
        name = Path(model_path.rstrip("/")).name or "model"
    for part in parts[1:]:
        key, sep, value = part.partition("=")
        if not sep:
            raise ValueError(f"Invalid --model item {part!r}; expected key=value.")
        if key.strip() == "adapter":
            adapter_path = value.strip()
        else:
            raise ValueError(f"Unsupported --model option {key!r}.")
    if not name or not model_path:
        raise ValueError(f"Invalid --model spec: {spec!r}")
    return ModelSpec(name=name, model_path=model_path, adapter_path=adapter_path)


def default_model_specs(args: argparse.Namespace, config: dict[str, Any]) -> list[ModelSpec]:
    if args.model:
        return [parse_model_spec(spec) for spec in args.model]
    eval_models = config.get("eval", {}).get("models", [])
    if eval_models:
        return [
            ModelSpec(
                name=str(item["name"]),
                model_path=str(item["model_path"]),
                adapter_path=str(item["adapter_path"]) if item.get("adapter_path") else None,
            )
            for item in eval_models
        ]
    base_model_path = args.base_model_path or config["model"]["model_path"]
    adapter_path = args.adapter_path or config["training"].get("output_dir")
    specs: list[ModelSpec] = []
    if not args.skip_base:
        specs.append(ModelSpec("base", base_model_path))
    if not args.skip_lora and adapter_path:
        specs.append(ModelSpec("lora", base_model_path, adapter_path))
    return specs


def load_processor(model_path: str) -> Any:
    return load_training_processor({"model_path": model_path, "trust_remote_code": True})


def load_model(
    model_path: str,
    adapter_path: str | None,
    dtype_name: str,
    device: str,
    device_map: str | None = None,
) -> Any:
    raw_config = read_model_config(model_path)
    model_type = raw_config.get("model_type", "")
    architectures = " ".join(str(item).lower() for item in raw_config.get("architectures", []))
    config_markers = f"{model_type} {architectures} {model_path}".lower()
    model_cfg: dict[str, Any] = {
        "model_path": model_path,
        "trust_remote_code": True,
        "torch_dtype": dtype_name,
        "low_cpu_mem_usage": True,
        "attn_implementation": "eager" if "internvl" in config_markers else "sdpa",
    }
    if device_map:
        model_cfg["device_map"] = device_map
    model_cls = model_auto_class(model_path, model_type)
    patch_remote_model_class(model_cls)
    load_kwargs = build_model_load_kwargs(model_cfg, model_type, quant_config=None)
    model = model_cls.from_pretrained(model_path, **load_kwargs)
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)
    model._clinmaia_vision_input_mode = model_vision_input_mode(model_path)
    model.eval()
    if "device_map" in load_kwargs:
        return model
    model = model.to(device)
    return model


def configure_model_for_generation(model: Any, processor: Any) -> None:
    if hasattr(model, "img_context_token_id") and getattr(model, "img_context_token_id", None) is None:
        tokenizer = get_tokenizer(processor)
        if hasattr(tokenizer, "convert_tokens_to_ids"):
            token_id = tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
            if token_id is not None and token_id != getattr(tokenizer, "unk_token_id", None):
                model.img_context_token_id = token_id


def load_rows(
    path: Path,
    tasks: list[str],
    max_samples_per_task: int,
    sample_strategy: str,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    for task in tasks:
        if task not in TASK_DISPLAY_NAMES:
            raise ValueError(f"Unsupported task ID: {task!r}; use the paper's M-series IDs")
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected a JSON object")
                task_key = row.get("task_key")
                if not isinstance(task_key, str) or task_key not in TASK_DISPLAY_NAMES:
                    raise ValueError(f"Unsupported task ID: {task_key!r}; use the paper's M-series IDs")
                if row.get("metadata") is not None and not isinstance(row["metadata"], dict):
                    raise ValueError("metadata must be an object")
                metadata = row.get("metadata") or {}
                for declared in (
                    row.get("task"),
                    row.get("task_id"),
                    metadata.get("task"),
                    metadata.get("task_id"),
                    metadata.get("task_key"),
                ):
                    if declared is not None and declared != task_key:
                        raise ValueError(f"Task ID declaration {declared!r} disagrees with task_key {task_key!r}")
                if task_key not in tasks:
                    continue
                row_output_schema_version(row)
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number}: invalid task input: {exc}") from exc
            buckets[task_key].append(row)

    selected: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for task_key in tasks:
        rows = buckets.get(task_key, [])
        counts[task_key] = len(rows)
        if max_samples_per_task > 0 and len(rows) > max_samples_per_task:
            if sample_strategy == "head":
                rows = rows[:max_samples_per_task]
            else:
                rng = random.Random(f"{seed}:{task_key}")
                idx = sorted(rng.sample(range(len(rows)), max_samples_per_task))
                rows = [rows[i] for i in idx]
        selected.extend(rows)
    return selected, counts


def apply_sample_shard(rows: list[dict[str, Any]], shard_index: int, shard_count: int) -> list[dict[str, Any]]:
    if shard_count < 1:
        raise ValueError("--sample-shard-count must be >= 1")
    if shard_index < 0 or shard_index >= shard_count:
        raise ValueError("--sample-shard-index must satisfy 0 <= index < count")
    if shard_count == 1:
        return rows
    return [row for idx, row in enumerate(rows) if idx % shard_count == shard_index]


def row_has_image(row: dict[str, Any]) -> bool:
    for message in row.get("messages", []):
        content = message.get("content")
        if not isinstance(content, list):
            continue
        if any(isinstance(item, dict) and item.get("type") == "image" for item in content):
            return True
    return False


def move_inputs_to_model_device(inputs: dict[str, Any], model: Any, device: str) -> dict[str, Any]:
    model_device = next(model.parameters()).device if device.startswith("cuda") else torch.device("cpu")
    model_dtype = getattr(model, "dtype", None)
    if not getattr(model_dtype, "is_floating_point", False):
        model_dtype = next(
            (parameter.dtype for parameter in model.parameters() if parameter.is_floating_point()),
            None,
        )
    moved_inputs: dict[str, Any] = {}
    for key, value in inputs.items():
        if isinstance(value, torch.Tensor):
            if key == "pixel_values" and value.is_floating_point() and model_dtype is not None:
                moved_inputs[key] = value.to(model_device, dtype=model_dtype)
            else:
                moved_inputs[key] = value.to(model_device)
        else:
            moved_inputs[key] = value
    return moved_inputs


def run_generation_batch(
    model: Any,
    processor: Any,
    rows: list[dict[str, Any]],
    max_new_tokens: int,
    temperature: float,
    device: str,
    max_prompt_tokens: int | None = None,
) -> list[str]:
    supports_vision = model._clinmaia_vision_input_mode == "native"
    if not supports_vision and any(row_has_image(row) for row in rows):
        raise ValueError("Model does not support the image inputs in this batch")
    if supports_vision and len(rows) == 1 and row_has_image(rows[0]):
        messages = normalize_messages(
            append_generation_guard(
                rows[0]["messages"][:-1], rows[0]["task_key"], schema_version=row_output_schema_version(rows[0])
            )
        )
        tokenizer = get_tokenizer(processor)
        if processor_accepts_conversation(processor):
            inputs = processor(
                conversation=messages,
                add_generation_prompt=True,
                return_tensors="pt",
            )
        elif processor_accepts_videos(processor) and hasattr(processor, "apply_chat_template"):
            prompt = messages_to_prompt(processor, messages)
            if max_prompt_tokens is not None:
                prompt = truncate_prompt(processor, prompt, max_prompt_tokens)
            images, videos = extract_vision_inputs([messages])
            inputs = processor(
                text=[prompt],
                images=images,
                videos=videos,
                padding=True,
                truncation=max_prompt_tokens is not None,
                max_length=max_prompt_tokens,
                return_tensors="pt",
            )
        else:
            prompt = messages_to_prompt(processor, messages)
            if max_prompt_tokens is not None:
                prompt = truncate_prompt(processor, prompt, max_prompt_tokens)
            images, _ = extract_vision_inputs([messages])
            inputs = processor(
                text=[prompt],
                images=images,
                padding=True,
                truncation=max_prompt_tokens is not None,
                max_length=max_prompt_tokens,
                return_tensors="pt",
            )
        moved_inputs = move_inputs_to_model_device(dict(inputs), model, device)
        with torch.inference_mode():
            output_ids = model.generate(
                **moved_inputs,
                do_sample=temperature > 0,
                temperature=temperature,
                max_new_tokens=max_new_tokens,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
            )
        prompt_length = moved_inputs["input_ids"].shape[1]
        generated_ids = output_ids[:, prompt_length:]
        return [tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()]

    if supports_vision and any(row_has_image(row) for row in rows):
        outputs: list[str] = []
        for row in rows:
            outputs.extend(
                run_generation_batch(
                    model,
                    processor,
                    [row],
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    device=device,
                    max_prompt_tokens=max_prompt_tokens,
                )
            )
        return outputs

    tokenizer = get_tokenizer(processor)
    if getattr(tokenizer, "pad_token_id", None) is None and getattr(tokenizer, "eos_token", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token
    prompts = []
    for row in rows:
        messages = normalize_messages(
            append_generation_guard(
                row["messages"][:-1], row["task_key"], schema_version=row_output_schema_version(row)
            )
        )
        if processor_accepts_conversation(processor):
            prompt = messages_to_prompt(processor, text_only_messages(messages))
        else:
            prompt = apply_chat_template(tokenizer, text_only_messages(messages), add_generation_prompt=True)
        if max_prompt_tokens is not None:
            prompt = truncate_prompt(processor, prompt, max_prompt_tokens)
        prompts.append(prompt)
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
    raw_outputs = []
    for output in output_ids:
        generated_ids = output[prompt_length:]
        raw_outputs.append(tokenizer.decode(generated_ids, skip_special_tokens=True).strip())
    return raw_outputs


def chunk_transformers_rows(rows: list[dict[str, Any]], batch_size: int) -> list[list[dict[str, Any]]]:
    chunks: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for row in rows:
        has_image = row_has_image(row)
        if has_image:
            if current:
                chunks.append(current)
                current = []
            chunks.append([row])
            continue
        if len(current) >= batch_size:
            chunks.append(current)
            current = []
        current.append(row)
    if current:
        chunks.append(current)
    return chunks


def messages_to_prompt(processor: Any, messages: list[dict[str, Any]]) -> str:
    return str(
        processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    )


def text_only_messages(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    normalized: list[dict[str, str]] = []
    for message in messages:
        role = str(message.get("role", "user"))
        content = message.get("content", "")
        if isinstance(content, list):
            parts = [
                str(item.get("text", "")) for item in content if isinstance(item, dict) and item.get("type") == "text"
            ]
            content_text = "\n".join(part for part in parts if part)
        else:
            content_text = str(content)
        normalized.append({"role": role, "content": content_text})
    return normalized


def model_supports_vision(model_path: str) -> bool:
    config_path = Path(model_path) / "config.json"
    with config_path.open("r", encoding="utf-8") as f:
        config = json.load(f)
    model_type = str(config.get("model_type", "")).lower()
    if model_type in LLAVA_TEXT_ONLY_MODEL_TYPES:
        return False
    if (
        config.get("vision_encoder_config")
        or config.get("vision_config")
        or config.get("image_token_index") is not None
        or config.get("image_token_id") is not None
        or config.get("use_mm_proj")
    ):
        return True
    architectures = [str(item).lower() for item in config.get("architectures", [])]
    joined = " ".join([model_type, *architectures])
    return (
        model_type.startswith(("qwen2_5_vl", "qwen3_vl"))
        or model_type in {"qwen3_5", "gemma3"}
        or any("forconditionalgeneration" in architecture for architecture in architectures)
        or any(marker in joined for marker in ("vision", "internvl", "hulumed"))
    )


def model_vision_input_mode(model_path: str) -> str:
    return "native" if model_supports_vision(model_path) else "text_only"


def has_image_placeholder(prompt: str) -> bool:
    placeholders = (
        "<image>",
        "<img>",
        "<IMG_CONTEXT>",
        "<|image_pad|>",
        "<|vision_start|>",
        "<|vision_pad|>",
        "<start_of_image>",
        "<image_soft_token>",
    )
    return any(token in prompt for token in placeholders)


def image_placeholder_for_model(model_path: str, image_count: int) -> str:
    config = read_model_config(model_path)
    model_type = str(config.get("model_type", "")).lower()
    architectures = " ".join(str(item).lower() for item in config.get("architectures", []))
    joined = f"{model_type} {architectures} {model_path.lower()}"
    if "internvl" in joined or "llava" in joined or "hulumed" in joined:
        return "".join("<image>\n" for _ in range(max(1, image_count)))
    if (
        "qwen2_5_vl" in joined
        or "qwen2.5-vl" in joined
        or "qwen3_vl" in joined
        or "qwen3-vl" in joined
        or "qwen3_5" in joined
    ):
        return "".join("<|vision_start|><|image_pad|><|vision_end|>\n" for _ in range(max(1, image_count)))
    return "".join("<image>\n" for _ in range(max(1, image_count)))


def truncate_prompt(processor: Any, prompt: str, max_prompt_tokens: int) -> str:
    tokenizer = getattr(processor, "tokenizer", processor)
    if max_prompt_tokens <= 0 or not hasattr(tokenizer, "encode"):
        return prompt
    token_ids = tokenizer.encode(prompt, add_special_tokens=False)
    if len(token_ids) <= max_prompt_tokens:
        return prompt
    if hasattr(tokenizer, "decode"):
        # Preserve the task instruction/schema at the head and the latest data at
        # the tail. Keeping only the tail can drop the JSON schema for long CTG
        # sequences and make the model answer a different task.
        head_tokens = min(max(1024, max_prompt_tokens // 4), max_prompt_tokens // 2)
        tail_tokens = max_prompt_tokens - head_tokens
        head = tokenizer.decode(token_ids[:head_tokens], skip_special_tokens=False)
        tail = tokenizer.decode(token_ids[-tail_tokens:], skip_special_tokens=False)
        return f"{head}\n\n[...truncated...]\n\n{tail}"
    return prompt


def collect_images(messages: list[dict[str, Any]]) -> list[Any]:
    images: list[Any] = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for item in content:
            if not isinstance(item, dict) or item.get("type") != "image":
                continue
            image = item.get("image")
            if image is None:
                continue
            if isinstance(image, str):
                from PIL import Image

                with Image.open(image) as img:
                    images.append(img.convert("RGB"))
            else:
                images.append(image)
    return images


def build_vllm_inputs(
    processor: Any,
    rows: list[dict[str, Any]],
    supports_vision: bool,
    max_prompt_tokens: int,
    model_path: str,
) -> list[Any]:
    inputs: list[Any] = []
    for row in rows:
        messages = append_generation_guard(
            row["messages"][:-1], row["task_key"], schema_version=row_output_schema_version(row)
        )
        if not supports_vision and row_has_image(row):
            raise ValueError("Model does not support the image inputs in this row")
        prompt_messages = messages if supports_vision else text_only_messages(messages)
        prompt = messages_to_prompt(processor, prompt_messages)
        images = collect_images(messages) if supports_vision else []
        if images and not has_image_placeholder(prompt):
            prompt = image_placeholder_for_model(model_path, len(images)) + prompt
        prompt = truncate_prompt(processor, prompt, max_prompt_tokens)
        if images:
            inputs.append(
                {
                    "prompt": prompt,
                    "multi_modal_data": {"image": images if len(images) > 1 else images[0]},
                }
            )
        else:
            inputs.append(prompt)
    return inputs


def write_result(output_path: Path, result: dict[str, Any]) -> None:
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


def distributed_world_size() -> int:
    return int(os.environ.get("WORLD_SIZE", "1"))


def distributed_rank() -> int:
    if dist.is_available() and dist.is_initialized():
        return int(dist.get_rank())
    return int(os.environ.get("RANK", "0"))


def distributed_local_rank() -> int:
    return int(os.environ.get("LOCAL_RANK", "0"))


def setup_transformers_ddp(timeout_minutes: int) -> tuple[int, int, int, str]:
    world_size = distributed_world_size()
    rank = distributed_rank()
    local_rank = distributed_local_rank()
    if world_size <= 1:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        return rank, world_size, local_rank, device
    if not dist.is_available():
        raise RuntimeError("torch.distributed is not available for transformers_ddp backend.")
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        backend = "nccl"
        device = f"cuda:{local_rank}"
    else:
        backend = "gloo"
        device = "cpu"
    if not dist.is_initialized():
        dist.init_process_group(backend=backend, timeout=timedelta(minutes=timeout_minutes))
    return dist.get_rank(), dist.get_world_size(), local_rank, device


def compact_text(text: str, max_chars: int) -> str:
    text = text.replace("\r", "\\r").replace("\n", "\\n")
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    return f"{text[:max_chars]}...<truncated {len(text) - max_chars} chars>"


def log_prediction_previews(
    model_name: str,
    rows: list[dict[str, Any]],
    raw_outputs: list[str],
    global_start_index: int,
    limit: int,
    raw_chars: int,
) -> None:
    if limit <= 0:
        return
    for offset, (row, raw_text) in enumerate(zip(rows[:limit], raw_outputs[:limit], strict=True), start=0):
        task_key = row["task_key"]
        sample_id = row.get("sample_id")
        preview: dict[str, Any] = {
            "model": model_name,
            "index": global_start_index + offset,
            "task_key": task_key,
            "sample_id": sample_id,
            "raw_preview": compact_text(raw_text, raw_chars),
        }
        try:
            preview["parsed_pred"], preview["parse_mode"] = parse_model_prediction_with_provenance(
                task_key, raw_text, schema_version=row_output_schema_version(row)
            )
            preview["parse_ok"] = True
        except ValueError as exc:
            preview["parse_ok"] = False
            preview["error"] = repr(exc)
        print(
            f"[{model_name}] preview {json.dumps(preview, ensure_ascii=False)}",
            flush=True,
        )


def generate_transformers_records(
    name: str,
    model: Any,
    processor: Any,
    rows: list[dict[str, Any]],
    max_new_tokens: int,
    temperature: float,
    device: str,
    batch_size: int | None = None,
    max_prompt_tokens: int | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    per_task_records: dict[str, list[dict[str, Any]]] = defaultdict(list)
    errors: dict[str, list[dict[str, Any]]] = defaultdict(list)
    effective_batch_size = batch_size if batch_size and batch_size > 0 else 1
    batches = chunk_transformers_rows(rows, effective_batch_size)
    cursor = 0
    print(
        f"[{name}] transformers generating {len(rows)} samples batch_size={effective_batch_size}",
        flush=True,
    )
    for batch_rows in batches:
        start = cursor + 1
        end = cursor + len(batch_rows)
        cursor = end
        task_keys = sorted({row["task_key"] for row in batch_rows})
        print(
            f"[{name}] transformers batch {start}-{end}/{len(rows)} tasks={','.join(task_keys)}",
            flush=True,
        )
        raw_outputs = None
        try:
            raw_outputs = run_generation_batch(
                model,
                processor,
                batch_rows,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                device=device,
                max_prompt_tokens=max_prompt_tokens,
            )
        except (RuntimeError, OSError, ValueError) as exc:
            for row in batch_rows:
                errors[row["task_key"]].append(
                    {
                        "sample_id": row.get("sample_id"),
                        "error": repr(exc),
                        "raw_model_output": None,
                    }
                )
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if raw_outputs is None:
            continue
        for row, raw_text in zip(batch_rows, raw_outputs, strict=True):
            task_key = row["task_key"]
            sample_id = row.get("sample_id")
            try:
                pred, parse_mode = parse_model_prediction_with_provenance(
                    task_key, raw_text, schema_version=row_output_schema_version(row)
                )
                per_task_records[task_key].append(
                    {
                        "sample_id": sample_id,
                        "pred": pred,
                        "true": parse_truth(row),
                        "raw_model_output": raw_text,
                        "parse_mode": parse_mode,
                        "output_schema_version": row_output_schema_version(row),
                        "generation_guard_version": GENERATION_GUARD_VERSION,
                    }
                )
            except ValueError as exc:
                errors[task_key].append(
                    {
                        "sample_id": sample_id,
                        "error": repr(exc),
                        "raw_model_output": raw_text,
                    }
                )
    return per_task_records, errors


def build_task_evaluation_summary(
    task_key: str,
    requested_samples: int,
    records: list[dict[str, Any]],
    errors: list[dict[str, Any]],
    *,
    save_all_predictions: bool = False,
) -> dict[str, Any]:
    parse_mode_counts: dict[str, int] = defaultdict(int)
    for record in records:
        parse_mode_counts[str(record.get("parse_mode") or "unknown")] += 1
    strict_samples = int(parse_mode_counts.get("strict_json", 0))
    recovered_samples = len(records) - strict_samples
    execution_errors = sum(error.get("raw_model_output") is None for error in errors)
    unresolved_format_errors = len(errors) - execution_errors
    summary: dict[str, Any] = {
        "task_name": TASK_DISPLAY_NAMES[task_key],
        "requested_samples": requested_samples,
        "successful_samples": len(records),
        "failed_samples": len(errors),
        "strict_successful_samples": strict_samples,
        "recovered_successful_samples": recovered_samples,
        "execution_error_samples": execution_errors,
        "unresolved_format_error_samples": unresolved_format_errors,
        "strict_parse_coverage": metric_round(strict_samples / requested_samples) if requested_samples else None,
        "semantic_parse_coverage": metric_round(len(records) / requested_samples) if requested_samples else None,
        "parse_mode_counts": dict(sorted(parse_mode_counts.items())),
        "metrics": compute_task_metrics(task_key, records) if records else {},
        "errors": errors,
        "sample_predictions": records[:10],
    }
    if save_all_predictions:
        summary["all_predictions"] = records
    return summary


def build_transformers_summary(
    name: str,
    rows: list[dict[str, Any]],
    per_task_records: dict[str, list[dict[str, Any]]],
    errors: dict[str, list[dict[str, Any]]],
    save_all_predictions: bool = False,
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "model_name": name,
        "tasks": {},
        "total_errors": sum(len(v) for v in errors.values()),
    }
    for task_key in sorted({row["task_key"] for row in rows}):
        records = per_task_records.get(task_key, [])
        summary["tasks"][task_key] = build_task_evaluation_summary(
            task_key,
            sum(1 for row in rows if row["task_key"] == task_key),
            records,
            errors.get(task_key, []),
            save_all_predictions=save_all_predictions,
        )
    summary["total_recovered_samples"] = sum(
        int(task["recovered_successful_samples"]) for task in summary["tasks"].values()
    )
    summary["total_execution_errors"] = sum(int(task["execution_error_samples"]) for task in summary["tasks"].values())
    return summary


def evaluate_model(
    name: str,
    model: Any,
    processor: Any,
    rows: list[dict[str, Any]],
    max_new_tokens: int,
    temperature: float,
    device: str,
    batch_size: int | None = None,
    max_prompt_tokens: int | None = None,
    save_all_predictions: bool = False,
) -> dict[str, Any]:
    per_task_records, errors = generate_transformers_records(
        name,
        model,
        processor,
        rows,
        max_new_tokens,
        temperature,
        device,
        batch_size=batch_size,
        max_prompt_tokens=max_prompt_tokens,
    )
    return build_transformers_summary(
        name,
        rows,
        per_task_records,
        errors,
        save_all_predictions=save_all_predictions,
    )


def summarize_predictions(
    name: str,
    rows: list[dict[str, Any]],
    raw_outputs: list[str],
    save_all_predictions: bool = False,
) -> dict[str, Any]:
    per_task_records: dict[str, list[dict[str, Any]]] = defaultdict(list)
    errors: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row, raw_text in zip(rows, raw_outputs, strict=True):
        task_key = row["task_key"]
        sample_id = row.get("sample_id")
        try:
            pred, parse_mode = parse_model_prediction_with_provenance(
                task_key, raw_text, schema_version=row_output_schema_version(row)
            )
            per_task_records[task_key].append(
                {
                    "sample_id": sample_id,
                    "pred": pred,
                    "true": parse_truth(row),
                    "raw_model_output": raw_text,
                    "parse_mode": parse_mode,
                    "output_schema_version": row_output_schema_version(row),
                    "generation_guard_version": GENERATION_GUARD_VERSION,
                }
            )
        except ValueError as exc:
            errors[task_key].append(
                {
                    "sample_id": sample_id,
                    "error": repr(exc),
                    "raw_model_output": raw_text,
                }
            )

    summary: dict[str, Any] = {
        "model_name": name,
        "tasks": {},
        "total_errors": sum(len(v) for v in errors.values()),
    }
    for task_key in sorted({row["task_key"] for row in rows}):
        records = per_task_records.get(task_key, [])
        summary["tasks"][task_key] = build_task_evaluation_summary(
            task_key,
            sum(1 for row in rows if row["task_key"] == task_key),
            records,
            errors.get(task_key, []),
            save_all_predictions=save_all_predictions,
        )
    summary["total_recovered_samples"] = sum(
        int(task["recovered_successful_samples"]) for task in summary["tasks"].values()
    )
    summary["total_execution_errors"] = sum(int(task["execution_error_samples"]) for task in summary["tasks"].values())
    return summary


def build_vllm_sampling_params(
    sampling_params_cls: Any,
    structured_outputs_cls: Any,
    rows: list[dict[str, Any]],
    *,
    temperature: float,
    max_new_tokens: int,
    structured_output_mode: str,
) -> Any:
    common = {
        "temperature": temperature,
        "max_tokens": max_new_tokens,
        "top_p": 1.0,
    }
    if structured_output_mode == "off":
        return sampling_params_cls(**common)
    if structured_output_mode != "json-schema":
        raise ValueError(f"Unsupported structured-output mode: {structured_output_mode!r}")
    return [
        sampling_params_cls(
            **common,
            structured_outputs=structured_outputs_cls(
                json=get_task_json_schema(row["task_key"], schema_version=row_output_schema_version(row)),
                disable_additional_properties=True,
            ),
        )
        for row in rows
    ]


def safetensors_load_strategy_for_model(model_path: str) -> str | None:
    """Resolve an optional safetensors loading strategy for networked filesystems.

    Set ``CLINMAIA_SAFETENSORS_LOAD_STRATEGY`` (for example ``prefetch``) to force
    a strategy unconditionally, or set ``CLINMAIA_PREFETCH_PREFIXES`` to a
    ``os.pathsep``-separated list of mount prefixes that should use sequential
    ``prefetch`` instead of lazy mmap.
    """
    explicit = os.environ.get("CLINMAIA_SAFETENSORS_LOAD_STRATEGY", "").strip()
    if explicit:
        return explicit
    prefixes_raw = os.environ.get("CLINMAIA_PREFETCH_PREFIXES", "").strip()
    if not prefixes_raw:
        return None
    resolved = Path(model_path).resolve()
    for raw_prefix in prefixes_raw.split(os.pathsep):
        prefix = raw_prefix.strip()
        if prefix and resolved.is_relative_to(Path(prefix).resolve()):
            return "prefetch"
    return None


def evaluate_model_vllm(
    spec: ModelSpec,
    processor: Any,
    rows: list[dict[str, Any]],
    max_new_tokens: int,
    temperature: float,
    tensor_parallel_size: int,
    gpu_memory_utilization: float,
    max_model_len: int | None,
    dtype: str,
    enforce_eager: bool,
    batch_size: int | None = None,
    log_predictions_per_batch: int = 0,
    log_raw_chars: int = 800,
    save_all_predictions: bool = False,
    structured_output_mode: str = "off",
) -> dict[str, Any]:
    try:
        vllm_module = importlib.import_module("vllm")
        lora_module = importlib.import_module("vllm.lora.request")
        sampling_module = importlib.import_module("vllm.sampling_params")
    except ImportError as exc:
        raise RuntimeError("vLLM is required for --backend vllm. Install vllm or use --backend transformers.") from exc
    llm_cls = vllm_module.LLM
    sampling_params_cls = vllm_module.SamplingParams
    structured_outputs_cls = sampling_module.StructuredOutputsParams
    lora_request_cls = lora_module.LoRARequest

    if structured_output_mode not in {"off", "json-schema"}:
        raise ValueError(f"Unsupported structured-output mode: {structured_output_mode!r}")

    llm_kwargs: dict[str, Any] = {
        "model": spec.model_path,
        "trust_remote_code": True,
        "tensor_parallel_size": tensor_parallel_size,
        "gpu_memory_utilization": gpu_memory_utilization,
        "dtype": dtype,
        "enable_lora": spec.adapter_path is not None,
        "enforce_eager": enforce_eager,
    }
    safetensors_load_strategy = safetensors_load_strategy_for_model(spec.model_path)
    if safetensors_load_strategy is not None:
        llm_kwargs["safetensors_load_strategy"] = safetensors_load_strategy
    if structured_output_mode == "json-schema":
        llm_kwargs["structured_outputs_config"] = {"backend": "xgrammar"}
    if max_model_len is not None:
        llm_kwargs["max_model_len"] = max_model_len
    llm = llm_cls(**llm_kwargs)
    max_prompt_tokens = (max_model_len or 32768) - max_new_tokens
    lora_request = None
    if spec.adapter_path:
        lora_request = lora_request_cls(spec.name, 1, spec.adapter_path)

    raw_outputs: list[str] = []
    effective_batch_size = batch_size if batch_size and batch_size > 0 else len(rows)
    vision_input_mode = model_vision_input_mode(spec.model_path)
    supports_vision = vision_input_mode == "native"
    if not supports_vision and any(row_has_image(row) for row in rows):
        raise ValueError(f"{spec.name} does not support the image inputs in this evaluation")
    print(
        f"[{spec.name}] vLLM generating {len(rows)} samples batch_size={effective_batch_size}",
        flush=True,
    )
    for start in range(0, len(rows), effective_batch_size):
        end = min(start + effective_batch_size, len(rows))
        batch_rows = rows[start:end]
        print(f"[{spec.name}] vLLM batch {start + 1}-{end}/{len(rows)}", flush=True)
        prompts = build_vllm_inputs(
            processor,
            batch_rows,
            supports_vision=supports_vision,
            max_prompt_tokens=max_prompt_tokens,
            model_path=spec.model_path,
        )
        sampling_params = build_vllm_sampling_params(
            sampling_params_cls,
            structured_outputs_cls,
            batch_rows,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            structured_output_mode=structured_output_mode,
        )
        outputs = llm.generate(prompts, sampling_params, lora_request=lora_request)
        batch_raw_outputs = [output.outputs[0].text.strip() if output.outputs else "" for output in outputs]
        log_prediction_previews(
            spec.name,
            batch_rows,
            batch_raw_outputs,
            global_start_index=start + 1,
            limit=log_predictions_per_batch,
            raw_chars=log_raw_chars,
        )
        raw_outputs.extend(batch_raw_outputs)
    result = summarize_predictions(spec.name, rows, raw_outputs, save_all_predictions=save_all_predictions)
    result["vision_input_mode"] = vision_input_mode
    result["structured_output_mode"] = structured_output_mode
    result["safetensors_load_strategy"] = safetensors_load_strategy or "default"
    return result


def evaluate_model_transformers(
    spec: ModelSpec,
    processor: Any,
    rows: list[dict[str, Any]],
    dtype_name: str,
    device: str,
    device_map: str | None,
    max_new_tokens: int,
    temperature: float,
    max_prompt_tokens: int | None = None,
    batch_size: int | None = None,
    save_all_predictions: bool = False,
) -> dict[str, Any]:
    model = load_model(
        spec.model_path,
        adapter_path=spec.adapter_path,
        dtype_name=dtype_name,
        device=device,
        device_map=device_map,
    )
    configure_model_for_generation(model, processor)
    vision_input_mode = model_vision_input_mode(spec.model_path)
    if vision_input_mode == "text_only" and any(row_has_image(row) for row in rows):
        print(f"[{spec.name}] image samples are recorded as unsupported for this model", flush=True)
    try:
        result = evaluate_model(
            spec.name,
            model,
            processor,
            rows,
            max_new_tokens,
            temperature,
            device,
            batch_size=batch_size,
            max_prompt_tokens=max_prompt_tokens,
            save_all_predictions=save_all_predictions,
        )
        result["vision_input_mode"] = vision_input_mode
        return result
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def evaluate_model_transformers_ddp(
    spec: ModelSpec,
    processor: Any,
    rows_by_task: dict[str, list[dict[str, Any]]],
    task_order: list[str],
    dtype_name: str,
    device: str,
    max_new_tokens: int,
    temperature: float,
    max_prompt_tokens: int | None = None,
    batch_size: int | None = None,
    save_all_predictions: bool = False,
) -> dict[str, Any]:
    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError("transformers_ddp backend must be launched with torchrun.")

    rank = dist.get_rank()
    world_size = dist.get_world_size()
    model = load_model(
        spec.model_path,
        adapter_path=spec.adapter_path,
        dtype_name=dtype_name,
        device=device,
        device_map=None,
    )
    configure_model_for_generation(model, processor)
    vision_input_mode = model_vision_input_mode(spec.model_path)
    if (
        rank == 0
        and vision_input_mode == "text_only"
        and any(row_has_image(row) for task_rows in rows_by_task.values() for row in task_rows)
    ):
        print(f"[{spec.name}] image samples are recorded as unsupported for this model", flush=True)
    summary: dict[str, Any] = {
        "model_name": spec.name,
        "tasks": {},
        "total_errors": 0,
        "vision_input_mode": vision_input_mode,
    }
    try:
        for task_key in task_order:
            task_rows = rows_by_task.get(task_key, [])
            local_rows = apply_sample_shard(task_rows, rank, world_size)
            print(
                f"[{spec.name}] transformers_ddp task {task_key} rank {rank}/{world_size} "
                f"samples={len(local_rows)}/{len(task_rows)} device={device}",
                flush=True,
            )
            local_records, local_errors = generate_transformers_records(
                f"{spec.name}/rank{rank}",
                model,
                processor,
                local_rows,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                device=device,
                batch_size=batch_size,
                max_prompt_tokens=max_prompt_tokens,
            )
            local_payload = {
                "records": dict(local_records),
                "errors": dict(local_errors),
            }
            gathered: list[dict[str, Any] | None] | None = [None for _ in range(world_size)] if rank == 0 else None
            dist.gather_object(local_payload, gathered, dst=0)
            if rank == 0:
                merged_records: dict[str, list[dict[str, Any]]] = defaultdict(list)
                merged_errors: dict[str, list[dict[str, Any]]] = defaultdict(list)
                assert gathered is not None
                for payload in gathered:
                    if not payload:
                        continue
                    for key, records in payload.get("records", {}).items():
                        merged_records[key].extend(records)
                    for key, error_items in payload.get("errors", {}).items():
                        merged_errors[key].extend(error_items)
                task_records = merged_records.get(task_key, [])
                task_errors = merged_errors.get(task_key, [])
                summary["tasks"][task_key] = build_task_evaluation_summary(
                    task_key,
                    len(task_rows),
                    task_records,
                    task_errors,
                    save_all_predictions=save_all_predictions,
                )
                summary["total_errors"] = sum(
                    int(task_result.get("failed_samples", 0)) for task_result in summary["tasks"].values()
                )
                summary["total_recovered_samples"] = sum(
                    int(task_result.get("recovered_successful_samples", 0)) for task_result in summary["tasks"].values()
                )
                summary["total_execution_errors"] = sum(
                    int(task_result.get("execution_error_samples", 0)) for task_result in summary["tasks"].values()
                )
                print(
                    f"[{spec.name}] transformers_ddp task {task_key} merged "
                    f"success={len(task_records)} failed={len(task_errors)}",
                    flush=True,
                )
            dist.barrier()
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return summary


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    load_evaluation_dependencies()
    config = load_config(args.config)
    model_cfg = config["model"]
    data_cfg = config["data"]
    eval_cfg = config.get("eval", {})
    model_specs = default_model_specs(args, config)
    if not model_specs:
        raise ValueError("No models selected for evaluation.")
    test_file = Path(args.test_file or data_cfg["eval_file"])
    output_path = Path(args.output or eval_cfg.get("output") or DEFAULT_OUTPUT)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    backend = args.backend or eval_cfg.get("backend", "vllm")
    if backend != "vllm" and args.structured_output != "off":
        raise ValueError(
            "--structured-output json-schema is supported only with --backend vllm; use off for transformers backends."
        )
    ddp_enabled = backend == "transformers_ddp"
    ddp_rank = 0
    if ddp_enabled:
        ddp_rank, _ddp_world_size, _ddp_local_rank, ddp_device = setup_transformers_ddp(args.ddp_timeout_minutes)
        args.device = ddp_device
        args.device_map = None
    max_samples_per_task = (
        args.max_samples_per_task
        if args.max_samples_per_task is not None
        else int(eval_cfg.get("max_samples_per_task", 64))
    )
    max_new_tokens = (
        args.max_new_tokens if args.max_new_tokens is not None else int(eval_cfg.get("max_new_tokens", 192))
    )
    max_model_len = (
        args.max_model_len
        if args.max_model_len is not None
        else int(eval_cfg["max_model_len"])
        if "max_model_len" in eval_cfg
        else None
    )
    max_prompt_tokens = None
    if max_model_len is not None:
        max_prompt_tokens = max(1, max_model_len - max_new_tokens)
    tensor_parallel_size = (
        args.tensor_parallel_size
        if args.tensor_parallel_size is not None
        else int(eval_cfg.get("tensor_parallel_size", 1))
    )
    gpu_memory_utilization = (
        args.gpu_memory_utilization
        if args.gpu_memory_utilization is not None
        else float(eval_cfg.get("gpu_memory_utilization", 0.9))
    )

    requested_tasks = args.tasks
    selected_rows, available_counts = load_rows(
        test_file,
        requested_tasks,
        max_samples_per_task=max_samples_per_task,
        sample_strategy=args.sample_strategy,
        seed=args.seed,
    )
    selected_rows = apply_sample_shard(selected_rows, args.sample_shard_index, args.sample_shard_count)
    unavailable_tasks = [
        {
            "task_key": task_key,
            "task_name": TASK_DISPLAY_NAMES[task_key],
            "reason": "no_labeled_samples_in_current_test_jsonl"
            if available_counts.get(task_key, 0) == 0
            else "evaluation_not_supported",
        }
        for task_key in requested_tasks
        if available_counts.get(task_key, 0) == 0 or task_key in IGNORE_TASKS
    ]
    eval_rows = [row for row in selected_rows if row["task_key"] not in IGNORE_TASKS]
    task_order = [task for task in requested_tasks if available_counts.get(task, 0) > 0 and task not in IGNORE_TASKS]
    rows_by_task = {task: [row for row in eval_rows if row["task_key"] == task] for task in task_order}
    ordered_rows = [row for task in task_order for row in rows_by_task[task]]

    result = {
        "inference_interface_version": "clinmaia-task-inference-v2.0.0",
        "models": [
            {
                "name": spec.name,
                "model_path": spec.model_path,
                "adapter_path": spec.adapter_path,
            }
            for spec in model_specs
        ],
        "backend": backend,
        "structured_output_mode": args.structured_output,
        "test_file": str(test_file),
        "seed": args.seed,
        "max_samples_per_task": max_samples_per_task,
        "sample_strategy": args.sample_strategy,
        "sample_shard_index": args.sample_shard_index,
        "sample_shard_count": args.sample_shard_count,
        "requested_tasks": requested_tasks,
        "available_task_counts": available_counts,
        "unavailable_tasks": unavailable_tasks,
        "evaluated_task_count": 0,
        "model_results": {},
        "comparison": {},
    }

    try:
        for spec in model_specs:
            processor = load_processor(spec.model_path)
            if backend == "vllm":
                model_result = evaluate_model_vllm(
                    spec,
                    processor,
                    ordered_rows,
                    max_new_tokens=max_new_tokens,
                    temperature=args.temperature,
                    tensor_parallel_size=tensor_parallel_size,
                    gpu_memory_utilization=gpu_memory_utilization,
                    max_model_len=max_model_len,
                    dtype=args.vllm_dtype,
                    enforce_eager=args.enforce_eager,
                    batch_size=args.batch_size,
                    log_predictions_per_batch=args.log_predictions_per_batch,
                    log_raw_chars=args.log_raw_chars,
                    save_all_predictions=args.save_all_predictions,
                    structured_output_mode=args.structured_output,
                )
                model_result["backend"] = "vllm"
            elif backend == "transformers_ddp":
                model_result = evaluate_model_transformers_ddp(
                    spec,
                    processor,
                    rows_by_task,
                    task_order,
                    dtype_name=model_cfg.get("torch_dtype", "bfloat16"),
                    device=args.device,
                    max_new_tokens=max_new_tokens,
                    temperature=args.temperature,
                    max_prompt_tokens=max_prompt_tokens,
                    batch_size=args.batch_size,
                    save_all_predictions=args.save_all_predictions,
                )
                if ddp_rank != 0:
                    continue
                model_result["backend"] = "transformers_ddp"
                model_result["structured_output_mode"] = "off"
            else:
                model_result = evaluate_model_transformers(
                    spec,
                    processor,
                    ordered_rows,
                    dtype_name=model_cfg.get("torch_dtype", "bfloat16"),
                    device=args.device,
                    device_map=args.device_map,
                    max_new_tokens=max_new_tokens,
                    temperature=args.temperature,
                    max_prompt_tokens=max_prompt_tokens,
                    batch_size=args.batch_size,
                    save_all_predictions=args.save_all_predictions,
                )
                model_result["backend"] = "transformers"
                model_result["structured_output_mode"] = "off"
            result["model_results"][spec.name] = model_result
            result["comparison"] = build_model_comparison(result["model_results"])
            result["evaluated_task_count"] = sum(
                len(model.get("tasks", {})) for model in result["model_results"].values()
            )
            if not ddp_enabled or ddp_rank == 0:
                write_result(output_path, result)

        if not ddp_enabled or ddp_rank == 0:
            write_result(output_path, result)
            print(f"[done] wrote {output_path}")
    finally:
        if ddp_enabled and dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()

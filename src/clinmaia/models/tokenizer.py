from __future__ import annotations

import inspect
from typing import Any, cast


class _EmptyCommonKwargs:
    __annotations__: dict[str, Any] = {}


def get_tokenizer(processor: Any) -> Any:
    return getattr(processor, "tokenizer", processor)


def text_only_messages(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    normalized: list[dict[str, str]] = []
    for message in messages:
        role = message["role"]
        content = message["content"]
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(item["text"])
                elif isinstance(item, str):
                    parts.append(item)
            content_text = "\n".join(part for part in parts if part)
        else:
            content_text = str(content)
        normalized.append({"role": role, "content": content_text})
    return normalized


def apply_chat_template(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    add_generation_prompt: bool = False,
) -> str:
    """Render the model's declared template, preserving invalid-template errors."""
    return str(
        tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )
    )


def configure_processor(processor: Any, data_cfg: dict[str, Any]) -> None:
    tokenizer = get_tokenizer(processor)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    image_processor = getattr(processor, "image_processor", None)
    if image_processor is not None:
        if data_cfg.get("image_min_tokens"):
            image_processor.min_tokens = int(data_cfg["image_min_tokens"])
        if data_cfg.get("image_max_tokens"):
            image_processor.max_tokens = int(data_cfg["image_max_tokens"])


def align_model_token_config(model: Any, processor: Any) -> None:
    tokenizer = get_tokenizer(processor)
    for config in (model.config, model.generation_config):
        if config is None:
            continue
        config.pad_token_id = tokenizer.pad_token_id
        config.eos_token_id = tokenizer.eos_token_id
        config.bos_token_id = tokenizer.bos_token_id


def patch_transformers_video_input_compat() -> None:
    """Restore the pre-5.x VideoInput import used by local Hulu processors."""
    from transformers import image_utils, video_utils

    if not hasattr(image_utils, "VideoInput"):
        vars(image_utils)["VideoInput"] = video_utils.VideoInput


def load_processor(model_cfg: dict[str, Any]) -> Any:
    from transformers import AutoProcessor
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    model_path = model_cfg["model_path"]
    trust_remote_code = bool(model_cfg.get("trust_remote_code", True))
    patch_transformers_video_input_compat()
    try:
        return AutoProcessor.from_pretrained(
            model_path,
            trust_remote_code=trust_remote_code,
            fix_mistral_regex=True,
        )
    except TypeError as exc:
        message = str(exc)
        if "_get_arguments_from_pretrained" not in message or "positional arguments" not in message:
            raise

    # Current ProcessorMixin passes an extra processor_dict argument to Hulu-Med.
    processor_cls = cast(
        Any,
        get_class_from_dynamic_module(
            "processing_hulumed.HulumedProcessor",
            model_path,
            local_files_only=True,
        ),
    )
    processor_module = inspect.getmodule(processor_cls)
    if processor_module is not None and hasattr(processor_module, "HulumedProcessorKwargs"):
        kwargs_cls = processor_module.HulumedProcessorKwargs
        kwargs_cls.__annotations__.setdefault("common_kwargs", _EmptyCommonKwargs)

    original_get_args = processor_cls._get_arguments_from_pretrained

    def compat_get_args(cls: Any, pretrained_model_name_or_path: Any, processor_dict: Any = None, **kwargs: Any) -> Any:
        return original_get_args(pretrained_model_name_or_path, **kwargs)

    processor_cls._get_arguments_from_pretrained = classmethod(compat_get_args)
    return processor_cls.from_pretrained(
        model_path,
        trust_remote_code=trust_remote_code,
        fix_mistral_regex=True,
    )

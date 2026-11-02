"""Configure training truncation and visual token budgets."""

from __future__ import annotations

from typing import Any

from clinmaia.models.tokenizer import get_tokenizer


def configure_processor(processor: Any, data_cfg: dict[str, Any]) -> None:
    tokenizer = get_tokenizer(processor)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    truncation_side = str(data_cfg.get("truncation_side") or "right")
    if truncation_side not in {"left", "right"}:
        raise ValueError(f"Unsupported tokenizer truncation side: {truncation_side}")
    tokenizer.truncation_side = truncation_side

    image_processor = getattr(processor, "image_processor", None)
    if image_processor is not None:
        min_tokens = int(data_cfg.get("image_min_tokens") or 0)
        max_tokens = int(data_cfg.get("image_max_tokens") or 0)
        if min_tokens:
            image_processor.min_tokens = min_tokens
        if max_tokens:
            image_processor.max_tokens = max_tokens

        # A merged Qwen visual token covers (patch_size * merge_size)^2 pixels.
        patch_size = getattr(image_processor, "patch_size", None)
        merge_size = getattr(image_processor, "merge_size", None)
        size = getattr(image_processor, "size", None)
        if patch_size and merge_size and size is not None:
            pixels_per_token = int(patch_size * merge_size) ** 2
            if min_tokens:
                size["shortest_edge"] = min_tokens * pixels_per_token
            if max_tokens:
                size["longest_edge"] = max_tokens * pixels_per_token

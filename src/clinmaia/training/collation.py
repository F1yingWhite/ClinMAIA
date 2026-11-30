"""Prepare training messages, multimodal tensors and assistant supervision masks."""

from __future__ import annotations

import copy
import importlib
import inspect
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from clinmaia.models.tokenizer import apply_chat_template, get_tokenizer, text_only_messages

if TYPE_CHECKING:
    import torch

IGNORE_INDEX = -100


def extract_vision_inputs(
    messages_batch: list[list[dict[str, Any]]],
    *,
    image_patch_size: int = 14,
    min_pixels: int | None = None,
    max_pixels: int | None = None,
) -> tuple[list[Any] | None, list[Any] | None]:
    if not messages_contain_vision(messages_batch):
        return None, None
    try:
        process_vision_info = importlib.import_module("qwen_vl_utils").process_vision_info
    except ImportError as exc:
        raise RuntimeError("qwen_vl_utils is required for CTG image samples.") from exc

    image_inputs: list[Any] = []
    video_inputs: list[Any] = []
    for messages in messages_batch:
        for message in messages:
            content = message.get("content")
            if not isinstance(content, list):
                continue
            for item in content:
                if not isinstance(item, dict):
                    continue
                is_image = item.get("type") in {"image", "image_url"} or "image" in item or "image_url" in item
                if not is_image:
                    continue
                if min_pixels is not None:
                    item.setdefault("min_pixels", min_pixels)
                if max_pixels is not None:
                    item.setdefault("max_pixels", max_pixels)
        vision_info = process_vision_info(messages, image_patch_size=image_patch_size)
        images, videos = vision_info[:2]
        if images:
            image_inputs.extend(images)
        if videos:
            video_inputs.extend(videos)
    return image_inputs or None, video_inputs or None


def messages_contain_vision(messages_batch: list[list[dict[str, Any]]]) -> bool:
    """Return whether a batch contains an actual image or video content item."""
    for messages in messages_batch:
        for message in messages:
            content = message.get("content")
            if not isinstance(content, list):
                continue
            for item in content:
                if not isinstance(item, dict):
                    continue
                if item.get("type") in {"image", "image_url", "video", "video_url"}:
                    return True
                if any(key in item for key in ("image", "image_url", "video", "video_url")):
                    return True
    return False


def processor_accepts_videos(processor: Any) -> bool:
    return "videos" in inspect.signature(processor.__call__).parameters


def processor_accepts_conversation(processor: Any) -> bool:
    return "conversation" in inspect.signature(processor.__call__).parameters


def as_tensor(value: Any) -> torch.Tensor:
    import torch

    if isinstance(value, torch.Tensor):
        return value
    return torch.as_tensor(value)


def normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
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
                from PIL import Image

                with Image.open(image) as img:
                    item["image"] = img.convert("RGB")
    return normalized


def build_assistant_only_labels(
    processor: Any,
    batch: dict[str, torch.Tensor],
) -> torch.Tensor:
    import torch

    tokenizer = get_tokenizer(processor)
    assistant_header_ids = tokenizer(
        "<|im_start|>assistant\n",
        add_special_tokens=False,
    )["input_ids"]
    if not assistant_header_ids:
        raise ValueError("the tokenizer produced no IDs for the assistant header")

    labels = torch.full_like(batch["input_ids"], IGNORE_INDEX)
    header_length = len(assistant_header_ids)
    for row_index in range(len(batch["input_ids"])):
        valid_length = int(batch["attention_mask"][row_index].sum().item())
        full_ids = batch["input_ids"][row_index, :valid_length].tolist()
        header_start = -1
        for candidate in range(valid_length - header_length + 1):
            if full_ids[candidate : candidate + header_length] == assistant_header_ids:
                header_start = candidate
        if header_start < 0:
            raise ValueError(
                "assistant-only loss could not find the final assistant header after truncation; "
                "use left truncation or reduce the sample length"
            )
        completion_start = header_start + header_length
        labels[row_index, completion_start:valid_length] = batch["input_ids"][row_index, completion_start:valid_length]
    return labels


def pad_legacy_processor_features(features: list[dict[str, Any]], pad_token_id: int) -> dict[str, Any]:
    import torch

    input_ids = [as_tensor(feature["input_ids"]).long().view(-1) for feature in features]
    labels = [as_tensor(feature["labels"]).long().view(-1) for feature in features]
    attention_mask = [as_tensor(feature["attention_mask"]).long().view(-1) for feature in features]
    batch: dict[str, Any] = {
        "input_ids": torch.nn.utils.rnn.pad_sequence(input_ids, batch_first=True, padding_value=pad_token_id),
        "attention_mask": torch.nn.utils.rnn.pad_sequence(attention_mask, batch_first=True, padding_value=0),
        "labels": torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=IGNORE_INDEX),
    }
    for pad_key in ("token_type_ids",):
        values = [
            as_tensor(feature[pad_key]).long().view(-1)
            for feature in features
            if pad_key in feature and feature[pad_key] is not None
        ]
        if values:
            batch[pad_key] = torch.nn.utils.rnn.pad_sequence(values, batch_first=True, padding_value=0)
    for key in ("pixel_values", "grid_sizes", "merge_sizes"):
        values = [feature[key] for feature in features if key in feature and feature[key] is not None]
        if values:
            batch[key] = torch.cat([as_tensor(value) for value in values], dim=0)
    modals: list[str] = []
    for feature in features:
        value = feature.get("modals")
        if isinstance(value, list):
            modals.extend(value)
        elif value is not None:
            modals.append(str(value))
    if modals:
        batch["modals"] = modals
    return batch


@dataclass
class MultimodalSFTCollator:
    processor: Any
    max_length: int
    add_token_type_ids: bool = False
    assistant_only_loss: bool = False

    def estimate_lengths(self, examples: list[dict[str, Any]]) -> list[int]:
        """Return exact lengths or trusted conservative upper bounds."""
        messages_batch = [normalize_messages(example["messages"]) for example in examples]
        tokenizer = get_tokenizer(self.processor)
        if processor_accepts_conversation(self.processor):
            raise ValueError("static-bucket length estimation does not support the legacy conversation processor")
        lengths = [0] * len(examples)
        precomputed_indices: set[int] = set()
        for index, example in enumerate(examples):
            value = example.get("__token_length")
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= self.max_length:
                raise ValueError("precomputed token length must be a positive integer within max_length")
            lengths[index] = value
            precomputed_indices.add(index)
        vision_indices = {
            index
            for index, messages in enumerate(messages_batch)
            if index not in precomputed_indices and messages_contain_vision([messages])
        }
        text_indices = [
            index for index in range(len(examples)) if index not in precomputed_indices and index not in vision_indices
        ]
        if text_indices:
            text_messages = [messages_batch[index] for index in text_indices]
            if processor_accepts_videos(self.processor):
                texts = [
                    self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
                    for messages in text_messages
                ]
            else:
                texts = [apply_chat_template(tokenizer, text_only_messages(messages)) for messages in text_messages]
            encoded = tokenizer(
                texts,
                padding=False,
                truncation=True,
                max_length=self.max_length,
                return_attention_mask=False,
                verbose=False,
            )["input_ids"]
            for index, token_ids in zip(text_indices, encoded, strict=True):
                lengths[index] = len(token_ids)
        for index in sorted(vision_indices):
            feature = self.collate_examples([examples[index]])
            input_ids = feature.get("input_ids")
            if input_ids is None or input_ids.ndim != 2 or input_ids.shape[0] != 1:
                raise ValueError("vision length estimation produced invalid input_ids")
            lengths[index] = int(input_ids.shape[1])
        if any(length < 1 for length in lengths):
            raise ValueError("static-bucket length estimation produced an empty sequence")
        return lengths

    def collate_examples(
        self,
        examples: list[dict[str, Any]],
        *,
        pad_to_length: int | None = None,
    ) -> dict[str, torch.Tensor]:
        import torch

        messages_batch = [normalize_messages(example["messages"]) for example in examples]
        tokenizer = get_tokenizer(self.processor)
        padding: bool | str = "max_length" if pad_to_length is not None else True
        batch_max_length = pad_to_length if pad_to_length is not None else self.max_length
        if batch_max_length > self.max_length:
            raise ValueError("static bucket padding cannot exceed the configured maximum length")
        if processor_accepts_conversation(self.processor):
            if self.assistant_only_loss:
                raise ValueError("assistant-only loss is not supported by the legacy conversation processor")
            features = [
                self.processor(
                    conversation=messages,
                    return_labels=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                for messages in messages_batch
            ]
            return pad_legacy_processor_features(features, tokenizer.pad_token_id)

        if not processor_accepts_videos(self.processor):
            texts = [apply_chat_template(tokenizer, text_only_messages(messages)) for messages in messages_batch]
            batch = tokenizer(
                texts,
                padding=padding,
                truncation=True,
                max_length=batch_max_length,
                return_tensors="pt",
            )
            if self.assistant_only_loss:
                labels = build_assistant_only_labels(
                    self.processor,
                    batch,
                )
            else:
                labels = batch["input_ids"].clone()
                labels[batch["attention_mask"] == 0] = IGNORE_INDEX
                pad_token_id = getattr(tokenizer, "pad_token_id", None)
                if pad_token_id is not None:
                    labels[labels == pad_token_id] = IGNORE_INDEX
            batch["labels"] = labels
            if self.add_token_type_ids and "token_type_ids" not in batch:
                batch["token_type_ids"] = torch.zeros_like(batch["input_ids"])
            return cast("dict[str, torch.Tensor]", batch)

        texts = [
            self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            for messages in messages_batch
        ]
        image_processor = self.processor.image_processor
        image_size = image_processor.size
        images, videos = extract_vision_inputs(
            messages_batch,
            image_patch_size=int(image_processor.patch_size),
            min_pixels=int(image_size["shortest_edge"]),
            max_pixels=int(image_size["longest_edge"]),
        )
        batch = self.processor(
            text=texts,
            images=images,
            videos=videos,
            padding=padding,
            truncation=True,
            max_length=batch_max_length,
            return_tensors="pt",
        )
        if self.assistant_only_loss:
            labels = build_assistant_only_labels(
                self.processor,
                batch,
            )
        else:
            labels = batch["input_ids"].clone()
            labels[batch["attention_mask"] == 0] = IGNORE_INDEX
            for token_id in (
                getattr(tokenizer, "pad_token_id", None),
                getattr(self.processor, "image_token_id", None),
                getattr(self.processor, "video_token_id", None),
            ):
                if token_id is not None:
                    labels[labels == token_id] = IGNORE_INDEX
        batch["labels"] = labels
        return cast("dict[str, torch.Tensor]", batch)

    def __call__(self, examples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        return self.collate_examples(examples)

"""Prepare text/image tensors while keeping assistant-only and missing-target masks."""

from __future__ import annotations

import copy
import importlib
import inspect
import io
import time
from dataclasses import dataclass
from typing import Any, cast

import torch

from clinmaia.models.tokenizer import apply_chat_template, get_tokenizer, text_only_messages
from clinmaia.read_paths import rewrite_read_path
from clinmaia.training.supervision import supervised_token_count

IGNORE_INDEX = -100


def extract_vision_inputs(
    messages_batch: list[list[dict[str, Any]]],
    *,
    image_patch_size: int = 14,
    min_pixels: int | None = None,
    max_pixels: int | None = None,
) -> tuple[list[Any] | None, list[Any] | None]:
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


def processor_accepts_videos(processor: Any) -> bool:
    return "videos" in inspect.signature(processor.__call__).parameters


def processor_accepts_conversation(processor: Any) -> bool:
    return "conversation" in inspect.signature(processor.__call__).parameters


def as_tensor(value: Any) -> torch.Tensor:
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

                with Image.open(rewrite_read_path(image)) as img:
                    item["image"] = img.convert("RGB")
    return normalized


def build_assistant_only_labels(
    processor: Any,
    batch: dict[str, torch.Tensor],
) -> torch.Tensor:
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
        if completion_start >= valid_length:
            raise ValueError(f"No assistant completion tokens remain after truncation at batch row {row_index}")
        labels[row_index, completion_start:valid_length] = batch["input_ids"][row_index, completion_start:valid_length]
    return labels


def _validate_supervision_format(examples: list[dict[str, Any]]) -> None:
    for example in examples:
        supervision = example.get("supervision")
        if supervision is None:
            continue
        if not isinstance(supervision, dict):
            raise ValueError("supervision must be an object")
        if "masked_json_null_fields" in supervision:
            raise ValueError("masked_json_null_fields is not supported; use masked_json_value_spans")


def mask_declared_json_value_spans(
    processor: Any,
    batch: dict[str, torch.Tensor],
    examples: list[dict[str, Any]],
) -> None:
    """Mask declared JSON value spans from SFT loss.

    Fixed-shape outputs may replace an unknown numeric target with a random
    in-range value. ``masked_json_value_spans`` identifies those exact value
    character spans so no placeholder token contributes to loss.
    """
    _validate_supervision_format(examples)
    tokenizer = get_tokenizer(processor)
    for row_index, example in enumerate(examples):
        supervision = example.get("supervision") or {}
        declared_spans = supervision.get("masked_json_value_spans") or []
        if not declared_spans:
            continue
        messages = example.get("messages") or []
        if not messages or not isinstance(messages[-1], dict):
            raise ValueError("missing assistant message for masked JSON value spans")
        response = messages[-1].get("content")
        if not isinstance(response, str):
            raise ValueError("masked JSON value spans require a text assistant message")

        spans: list[tuple[int, int]] = []
        for item in declared_spans:
            if not isinstance(item, dict):
                raise ValueError("masked_json_value_spans entries must be objects")
            start, end = item.get("start"), item.get("end")
            if not isinstance(start, int) or not isinstance(end, int) or not (0 <= start < end <= len(response)):
                raise ValueError(f"invalid masked JSON value span: {item!r}")
            expected = item.get("text")
            if expected is not None and response[start:end] != expected:
                raise ValueError(f"masked JSON value span text mismatch: {item!r}")
            spans.append((start, end))
        encoded_response = tokenizer(response, add_special_tokens=False, return_offsets_mapping=True)
        response_ids = list(encoded_response["input_ids"])
        offsets = list(encoded_response["offset_mapping"])
        valid_positions = batch["labels"][row_index].ne(IGNORE_INDEX).nonzero(as_tuple=False).view(-1).tolist()
        valid_ids = batch["input_ids"][row_index, valid_positions].tolist()
        start = -1
        for candidate in range(len(valid_ids) - len(response_ids) + 1):
            if valid_ids[candidate : candidate + len(response_ids)] == response_ids:
                start = candidate
        if start < 0:
            raise ValueError("assistant response tokens not found while masking declared JSON value spans")
        for token_index, (char_start, char_end) in enumerate(offsets):
            if any(char_end > span_start and char_start < span_end for span_start, span_end in spans):
                batch["labels"][row_index, valid_positions[start + token_index]] = IGNORE_INDEX


def pad_legacy_processor_features(features: list[dict[str, Any]], pad_token_id: int) -> dict[str, Any]:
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
    image_max_tokens: int = 1024
    image_processing_device: str | None = None
    image_cache: dict[str, Any] | None = None
    image_cache_strict: bool = False
    preprocessed_cache: dict[int, dict[str, Any]] | None = None
    preprocessed_cache_strict: bool = False

    _PREPROCESSED_CACHE_KEY = "_clinmaia_preprocessed_cache_key"

    def __post_init__(self) -> None:
        if self.max_length < 1 or self.image_max_tokens < 1:
            raise ValueError("Collator max_length and image_max_tokens must be positive")
        if self.image_cache_strict and self.image_cache is None:
            raise ValueError("Strict image caching requires a preloaded cache")

    def _preprocessed_key(self, example: dict[str, Any]) -> int | None:
        value = example.get(self._PREPROCESSED_CACHE_KEY)
        return int(value) if value is not None else None

    def has_preprocessed(self, example: dict[str, Any]) -> bool:
        key = self._preprocessed_key(example)
        return self.preprocessed_cache is not None and key is not None and key in self.preprocessed_cache

    def _cached_features(self, examples: list[dict[str, Any]]) -> list[dict[str, Any]]:
        _validate_supervision_format(examples)
        if self.preprocessed_cache is None:
            raise RuntimeError("Preprocessed feature cache is not initialized")
        features = []
        for example in examples:
            key = self._preprocessed_key(example)
            if key is None:
                raise KeyError("Example has no preprocessed cache key")
            features.append(self.preprocessed_cache[key])
        return features

    def preprocessed_costs(self, examples: list[dict[str, Any]]) -> tuple[list[int], list[int]]:
        features = self._cached_features(examples)
        return (
            [int(feature["_sequence_length"]) for feature in features],
            [int(feature["_vision_tokens"]) for feature in features],
        )

    @staticmethod
    def _compact_cached_tensor(key: str, value: torch.Tensor) -> torch.Tensor:
        value = value.detach().cpu().contiguous()
        if key in {"input_ids", "labels"}:
            return value.to(torch.int32)
        if key in {"attention_mask"}:
            return value.to(torch.bool)
        if key in {"token_type_ids", "mm_token_type_ids"}:
            return value.to(torch.int8)
        if key.startswith("pixel_values") and value.is_floating_point():
            return value.to(torch.bfloat16)
        return value

    def _cache_feature(
        self,
        example: dict[str, Any],
        batch: dict[str, Any],
        *,
        batch_index: int,
        batch_size: int,
        sequence_length: int,
        vision_tokens: int,
    ) -> None:
        if self.preprocessed_cache is None:
            raise RuntimeError("Preprocessed feature cache is not initialized")
        sequence_mask = batch["attention_mask"][batch_index].bool()
        actual_sequence_length = int(sequence_mask.sum().item())
        if actual_sequence_length <= 0:
            raise RuntimeError("Central preprocessing produced an empty token sequence")
        feature: dict[str, Any] = {
            # The text+image estimate is only a preprocessing planning hint. Qwen3.5
            # may insert extra multimodal control tokens, so static bucketing must use
            # the length of the tensors that will actually enter the model.
            "_sequence_length": actual_sequence_length,
            "_estimated_sequence_length": int(sequence_length),
            "_vision_tokens": int(vision_tokens),
        }
        for key, value in batch.items():
            if not isinstance(value, torch.Tensor):
                continue
            if key in {
                "input_ids",
                "attention_mask",
                "labels",
                "token_type_ids",
                "mm_token_type_ids",
            }:
                sample_value = value[batch_index][sequence_mask].unsqueeze(0)
            elif batch_size == 1:
                sample_value = value
            else:
                continue
            feature[key] = self._compact_cached_tensor(key, sample_value)
        cache_key = self._preprocessed_key(example)
        if cache_key is None:
            raise RuntimeError("Training row has no centralized preprocessing cache key")
        self.preprocessed_cache[cache_key] = feature

    def preprocess_epoch_in_memory(
        self,
        dataset: Any,
        indices: list[int],
        sequence_lengths: Any,
        vision_tokens: Any,
        *,
        text_batch_size: int = 512,
        vision_batch_size: int = 16,
        vision_token_budget: int = 16384,
    ) -> None:
        """Materialize this rank's complete epoch features before training starts."""
        started = time.monotonic()
        unique: dict[int, tuple[dict[str, Any], int, int]] = {}
        for index in indices:
            example = dataset[index]
            object_key = id(example)
            if object_key not in unique:
                example[self._PREPROCESSED_CACHE_KEY] = len(unique)
                unique[object_key] = (
                    example,
                    int(sequence_lengths[index]),
                    int(vision_tokens[index]),
                )
        text_items = [item for item in unique.values() if item[2] <= 0]
        vision_items = [item for item in unique.values() if item[2] > 0]
        self.preprocessed_cache = {}
        self.preprocessed_cache_strict = False
        print(
            f"[central-preprocess] begin local_indices={len(indices)} unique_rows={len(unique)} "
            f"text={len(text_items)} vision={len(vision_items)}",
            flush=True,
        )

        text_items.sort(key=lambda item: item[1])
        for start in range(0, len(text_items), text_batch_size):
            chunk = text_items[start : start + text_batch_size]
            examples = [item[0] for item in chunk]
            batch = self.collate_examples(examples)
            for batch_index, (example, sequence_length, media_tokens) in enumerate(chunk):
                self._cache_feature(
                    example,
                    batch,
                    batch_index=batch_index,
                    batch_size=len(chunk),
                    sequence_length=sequence_length,
                    vision_tokens=media_tokens,
                )
            if start and start % (text_batch_size * 100) == 0:
                print(f"[central-preprocess] text={start}/{len(text_items)}", flush=True)

        vision_items.sort(key=lambda item: item[2])
        vision_batches: list[list[tuple[dict[str, Any], int, int]]] = []
        current: list[tuple[dict[str, Any], int, int]] = []
        current_tokens = 0
        for item in vision_items:
            if current and (len(current) >= vision_batch_size or current_tokens + item[2] > vision_token_budget):
                vision_batches.append(current)
                current = []
                current_tokens = 0
            current.append(item)
            current_tokens += item[2]
        if current:
            vision_batches.append(current)

        completed = 0
        for chunk in vision_batches:
            original_examples = [item[0] for item in chunk]
            prepared_examples = self.prepare_examples(original_examples)
            batch = self.collate_examples(prepared_examples)
            for batch_index, (example, sequence_length, media_tokens) in enumerate(chunk):
                self._cache_feature(
                    example,
                    batch,
                    batch_index=batch_index,
                    batch_size=len(chunk),
                    sequence_length=sequence_length,
                    vision_tokens=media_tokens,
                )

            image_counts = [
                sum(
                    isinstance(part, dict) and part.get("type") == "image"
                    for message in example.get("messages") or []
                    for part in (message.get("content") if isinstance(message.get("content"), list) else [])
                )
                for example in original_examples
            ]
            grids = batch.get("image_grid_thw")
            pixels = batch.get("pixel_values")
            if not isinstance(grids, torch.Tensor) or not isinstance(pixels, torch.Tensor):
                raise RuntimeError("Vision preprocessing did not return pixel_values and image_grid_thw")
            if sum(image_counts) != grids.shape[0]:
                raise RuntimeError("Vision preprocessing grid count does not match source image count")
            grid_offset = 0
            pixel_offset = 0
            for example, image_count in zip(original_examples, image_counts, strict=True):
                sample_grids = grids[grid_offset : grid_offset + image_count]
                pixel_count = int(sample_grids.to(torch.int64).prod(dim=1).sum().item())
                sample_pixels = pixels[pixel_offset : pixel_offset + pixel_count]
                if sample_pixels.shape[0] != pixel_count:
                    raise RuntimeError("Vision preprocessing pixel rows do not match image grids")
                key = self._preprocessed_key(example)
                if key is None:
                    raise RuntimeError("Vision row has no centralized preprocessing cache key")
                feature = self.preprocessed_cache[key]
                feature["image_grid_thw"] = self._compact_cached_tensor("image_grid_thw", sample_grids)
                feature["pixel_values"] = self._compact_cached_tensor("pixel_values", sample_pixels)
                grid_offset += image_count
                pixel_offset += pixel_count
            if pixel_offset != pixels.shape[0]:
                raise RuntimeError("Vision preprocessing left unassigned pixel rows")
            completed += len(chunk)
            if completed % 500 < len(chunk) or completed == len(vision_items):
                print(f"[central-preprocess] vision={completed}/{len(vision_items)}", flush=True)

        self.preprocessed_cache_strict = True
        if self.image_cache is not None:
            self.image_cache.clear()
        tensor_bytes = sum(
            value.numel() * value.element_size()
            for feature in self.preprocessed_cache.values()
            for value in feature.values()
            if isinstance(value, torch.Tensor)
        )
        print(
            f"[central-preprocess] ready rows={len(self.preprocessed_cache)} "
            f"tensor_gib={tensor_bytes / 2**30:.3f} seconds={time.monotonic() - started:.1f}",
            flush=True,
        )

    def collate_preprocessed(
        self,
        examples: list[dict[str, Any]],
        *,
        pad_to_length: int | None,
    ) -> dict[str, torch.Tensor]:
        features = self._cached_features(examples)
        target_length = pad_to_length or max(int(feature["_sequence_length"]) for feature in features)
        tokenizer = get_tokenizer(self.processor)
        batch: dict[str, torch.Tensor] = {}
        sequence_keys = {
            "input_ids",
            "attention_mask",
            "labels",
            "token_type_ids",
            "mm_token_type_ids",
        }
        padding_values = {
            "input_ids": int(tokenizer.pad_token_id),
            "attention_mask": 0,
            "labels": IGNORE_INDEX,
            "token_type_ids": 0,
            "mm_token_type_ids": 0,
        }
        for key in sequence_keys:
            if not all(key in feature for feature in features):
                continue
            rows = []
            for feature in features:
                row = feature[key].view(-1)
                if row.numel() > target_length:
                    raise RuntimeError(f"Cached {key} length {row.numel()} exceeds static bucket {target_length}")
                row = torch.nn.functional.pad(
                    row,
                    (0, target_length - row.numel()),
                    value=padding_values[key],
                )
                rows.append(row)
            value = torch.stack(rows)
            batch[key] = value.bool() if key in {"attention_mask"} else value.long()

        media_keys = {"pixel_values", "pixel_values_videos", "image_grid_thw", "video_grid_thw"}
        all_keys = {key for feature in features for key in feature if not key.startswith("_")}
        for key in sorted(all_keys - sequence_keys):
            values = [feature[key] for feature in features if key in feature]
            if not values or not all(isinstance(value, torch.Tensor) for value in values):
                continue
            if key in media_keys:
                batch[key] = torch.cat(values, dim=0)
        return batch

    def _replace_media_items(
        self,
        messages: list[dict[str, Any]],
        *,
        return_copy: bool = False,
    ) -> list[dict[str, Any]]:
        if return_copy:
            messages = copy.deepcopy(messages)
        for message in messages:
            content = message.get("content")
            if not isinstance(content, list):
                continue
            for item in content:
                if not isinstance(item, dict):
                    continue
                if item.get("type") != "image":
                    continue
                image = item.get("image")
                if isinstance(image, str):
                    resolved = self._load_media_path(image)
                    if resolved is not None:
                        item["image"] = resolved
        return messages

    def _load_media_path(self, path: str) -> Any | None:
        if self.image_cache is not None and path in self.image_cache:
            cached = self.image_cache[path]
            if isinstance(cached, bytes):
                from PIL import Image

                with Image.open(io.BytesIO(cached)) as source_image:
                    return source_image.convert("RGB")
            return cached
        if self.image_cache_strict:
            raise KeyError(f"Image was not preloaded: {path}")
        try:
            from PIL import Image

            with Image.open(rewrite_read_path(path)) as source_image:
                image = source_image.convert("RGB")
        except FileNotFoundError:
            return None
        if self.image_cache is not None:
            self.image_cache[path] = image
        return image

    def prepare_examples(self, examples: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not self.image_cache:
            self.image_cache = {}
        prepared = []
        for example in examples:
            item = dict(example)
            item["messages"] = self._replace_media_items(
                example.get("messages") or [],
                return_copy=True,
            )
            prepared.append(item)
        return prepared

    def image_token_caps(
        self,
        texts: list[str],
        messages_batch: list[list[dict[str, Any]]],
        *,
        text_lengths: list[int] | None = None,
    ) -> list[int]:
        if text_lengths is None:
            tokenizer = get_tokenizer(self.processor)
            encoded = tokenizer(texts, padding=False, truncation=False, add_special_tokens=True)
            text_lengths = [len(input_ids) for input_ids in encoded["input_ids"]]
        caps: list[int] = []
        for text_length, messages in zip(text_lengths, messages_batch, strict=True):
            image_count = sum(
                isinstance(item, dict) and item.get("type") == "image"
                for message in messages
                for content in (message.get("content"),)
                if isinstance(content, list)
                for item in content
            )
            if image_count == 0:
                caps.append(0)
                continue
            # Each placeholder already occupies one text token. Replace those
            # placeholders with an equal per-image budget while retaining every image.
            available = self.max_length - text_length + image_count
            cap = min(self.image_max_tokens, available // image_count)
            if cap < 64:
                raise ValueError(
                    f"All-image encoding needs at least {64 * image_count} vision tokens, "
                    f"but only {available} remain in max_length={self.max_length}"
                )
            caps.append(cap)
        return caps

    def processor_device(self) -> str | None:
        if not self.image_processing_device:
            return None
        if torch.utils.data.get_worker_info() is not None:
            return None
        if self.image_processing_device != "cuda":
            return self.image_processing_device
        if not torch.cuda.is_available():
            raise RuntimeError("data.image_processing_device=cuda requires CUDA")
        return f"cuda:{torch.cuda.current_device()}"

    def estimate_costs(self, examples: list[dict[str, Any]]) -> tuple[list[int], list[int]]:
        tokenizer = get_tokenizer(self.processor)
        messages_batch = [example["messages"] for example in examples]
        if processor_accepts_videos(self.processor):
            texts = [
                self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
                for messages in messages_batch
            ]
        else:
            texts = [apply_chat_template(tokenizer, text_only_messages(messages)) for messages in messages_batch]
        encoded = tokenizer(texts, padding=False, truncation=False, add_special_tokens=True)
        sequence_lengths = [len(input_ids) for input_ids in encoded["input_ids"]]
        image_caps = self.image_token_caps(texts, messages_batch, text_lengths=sequence_lengths)
        vision_tokens: list[int] = []
        for messages, image_cap in zip(messages_batch, image_caps, strict=True):
            media_count = 0
            for message in messages:
                content = message.get("content") if isinstance(message, dict) else None
                if not isinstance(content, list):
                    continue
                media_count += sum(
                    isinstance(item, dict) and item.get("type") in {"image", "video"} for item in content
                )
            vision_tokens.append(media_count * image_cap)
        sequence_lengths = [
            min(self.max_length, text_length + media_tokens)
            for text_length, media_tokens in zip(sequence_lengths, vision_tokens, strict=True)
        ]
        return sequence_lengths, vision_tokens

    def prepare_deferred(self, examples: list[dict[str, Any]]) -> dict[str, Any] | None:
        if not processor_accepts_videos(self.processor):
            return None
        messages_batch = [normalize_messages(example["messages"]) for example in examples]
        texts = [
            self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            for messages in messages_batch
        ]
        image_caps = self.image_token_caps(texts, messages_batch)
        images: list[Any] = []
        videos: list[Any] = []
        image_counts: list[int] = []
        video_counts: list[int] = []
        image_processor = self.processor.image_processor
        patch_size = int(image_processor.patch_size)
        merge_size = int(image_processor.merge_size)
        pixels_per_token = (patch_size * merge_size) ** 2
        for messages, image_cap in zip(messages_batch, image_caps, strict=True):
            image_start = len(images)
            video_start = len(videos)
            sample_images, sample_videos = extract_vision_inputs(
                [messages],
                image_patch_size=patch_size,
                min_pixels=min(64, image_cap) * pixels_per_token if image_cap else None,
                max_pixels=image_cap * pixels_per_token if image_cap else None,
            )
            images.extend(sample_images or [])
            videos.extend(sample_videos or [])
            image_counts.append(len(images) - image_start)
            video_counts.append(len(videos) - video_start)
        return {
            "texts": texts,
            "images": images or None,
            "videos": videos or None,
            "image_counts": image_counts,
            "video_counts": video_counts,
        }

    @staticmethod
    def subset_deferred(deferred: dict[str, Any], indices: list[int]) -> dict[str, Any]:
        result: dict[str, Any] = {"texts": [deferred["texts"][index] for index in indices]}
        for media_key, count_key in (("images", "image_counts"), ("videos", "video_counts")):
            media = deferred.get(media_key) or []
            counts = deferred.get(count_key) or [0] * len(deferred["texts"])
            offsets = [0]
            for count in counts:
                offsets.append(offsets[-1] + int(count))
            selected = [item for index in indices for item in media[offsets[index] : offsets[index + 1]]]
            result[media_key] = selected or None
            result[count_key] = [counts[index] for index in indices]
        return result

    def collate_deferred(
        self,
        deferred: dict[str, Any],
        *,
        pad_to_length: int | None = None,
    ) -> dict[str, torch.Tensor]:
        tokenizer = get_tokenizer(self.processor)
        effective_max_length = pad_to_length or self.max_length
        padding: bool | str = "max_length" if pad_to_length else True
        if deferred.get("images") is None and deferred.get("videos") is None:
            batch = tokenizer(
                deferred["texts"],
                padding=padding,
                truncation=True,
                max_length=effective_max_length,
                return_tensors="pt",
            )
            if self.assistant_only_loss:
                labels = build_assistant_only_labels(self.processor, batch)
            else:
                labels = batch["input_ids"].clone()
                labels[batch["attention_mask"] == 0] = IGNORE_INDEX
                if tokenizer.pad_token_id is not None:
                    labels[labels == tokenizer.pad_token_id] = IGNORE_INDEX
            batch["labels"] = labels
            return cast(dict[str, torch.Tensor], batch)
        processor_kwargs: dict[str, Any] = {}
        processor_device = self.processor_device()
        if processor_device is not None:
            processor_kwargs["device"] = processor_device
        batch = self.processor(
            text=deferred["texts"],
            images=deferred.get("images"),
            videos=deferred.get("videos"),
            padding=padding,
            truncation=True,
            max_length=effective_max_length,
            return_tensors="pt",
            **processor_kwargs,
        )
        if self.assistant_only_loss:
            labels = build_assistant_only_labels(self.processor, batch)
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
        return cast(dict[str, torch.Tensor], batch)

    def _finalize_labels(
        self, batch: dict[str, torch.Tensor], examples: list[dict[str, Any]]
    ) -> dict[str, torch.Tensor]:
        # Static micro-batches and centralized preprocessing call collate_examples
        # directly, so declared missing-target spans must be masked here too.
        mask_declared_json_value_spans(self.processor, batch, examples)
        supervised_token_count(batch)
        return batch

    def collate_examples(
        self,
        examples: list[dict[str, Any]],
        *,
        pad_to_length: int | None = None,
    ) -> dict[str, torch.Tensor]:
        _validate_supervision_format(examples)
        cached = self.preprocessed_cache is not None and all(self.has_preprocessed(example) for example in examples)
        if cached:
            batch = self.collate_preprocessed(examples, pad_to_length=pad_to_length)
            supervised_token_count(batch)
            return batch
        if self.preprocessed_cache_strict:
            missing = sum(not self.has_preprocessed(example) for example in examples)
            raise KeyError(f"Central preprocessing cache missed {missing}/{len(examples)} training rows")
        messages_batch = [normalize_messages(example["messages"]) for example in examples]
        tokenizer = get_tokenizer(self.processor)
        effective_max_length = pad_to_length or self.max_length
        padding: bool | str = "max_length" if pad_to_length else True
        if processor_accepts_conversation(self.processor):
            if self.assistant_only_loss:
                raise ValueError("assistant-only loss is not supported by the legacy conversation processor")
            features = [
                self.processor(
                    conversation=messages,
                    return_labels=True,
                    truncation=True,
                    max_length=effective_max_length,
                    return_tensors="pt",
                )
                for messages in messages_batch
            ]
            batch = pad_legacy_processor_features(features, tokenizer.pad_token_id)
            return self._finalize_labels(batch, examples)

        if not processor_accepts_videos(self.processor):
            texts = [apply_chat_template(tokenizer, text_only_messages(messages)) for messages in messages_batch]
            batch = tokenizer(
                texts,
                padding=padding,
                truncation=True,
                max_length=effective_max_length,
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
            return self._finalize_labels(batch, examples)

        deferred = self.prepare_deferred(examples)
        if deferred is None:
            raise RuntimeError("multimodal processor did not produce a deferred batch")
        batch = self.collate_deferred(deferred, pad_to_length=pad_to_length)
        return self._finalize_labels(batch, examples)

    def __call__(self, examples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        return self.collate_examples(examples)

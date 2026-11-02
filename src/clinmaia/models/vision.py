from __future__ import annotations

import importlib
import inspect
from typing import Any


def extract_vision_inputs(messages_batch: list[list[dict[str, Any]]]) -> tuple[list[Any] | None, list[Any] | None]:
    try:
        process_vision_info = importlib.import_module("qwen_vl_utils").process_vision_info
    except ImportError as exc:
        raise RuntimeError("qwen_vl_utils is required for CTG image samples.") from exc

    image_inputs: list[Any] = []
    video_inputs: list[Any] = []
    for messages in messages_batch:
        vision_info = process_vision_info(messages)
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

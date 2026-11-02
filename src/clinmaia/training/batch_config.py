"""Configuration checks shared by micro-batch planning and execution."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class AdaptiveBatchConfig:
    enabled: bool = False
    mode: str = "adaptive"
    logical_batch_size: int = 16
    initial_micro_batch_size: int = 4
    max_micro_batch_size: int = 16
    min_micro_batch_size: int = 2
    target_utilization: float = 0.82
    min_utilization: float = 0.70
    hard_utilization: float = 0.92
    history_window: int = 64
    growth_factor: float = 1.10
    oom_backoff: float = 0.65
    oom_cooldown_steps: int = 32
    max_retries: int = 4
    gradient_bucket_mb: int = 64
    balance_across_ranks: bool = True
    vision_token_weight: float = 4.0
    cost_estimation_batch_size: int = 512
    cost_estimation_workers: int = 1
    cost_cache_path: str = ""
    token_budget_per_rank: int = 0
    initial_token_budget_per_rank: int = 0
    dynamic_token_budget: bool = False
    token_budget_growth_factor: float = 1.50
    max_samples_per_rank: int = 64
    planning_window_size: int = 4096
    online_vision_weight: bool = False
    online_vision_weight_interval: int = 50
    online_vision_weight_memory: int = 400
    online_vision_weight_min_samples: int = 40
    online_vision_weight_min_vision: int = 8
    online_vision_weight_min: float = 0.0
    online_vision_weight_max: float = 64.0
    online_vision_weight_adopt: float = 0.4
    length_bucket_boundaries: tuple[int, ...] = (512, 768, 1024)
    length_bucket_micro_batch_sizes: tuple[int, ...] = (32, 16, 8)
    static_safety_probe_ratio: float = 0.75
    length_bucket_filter: int = 0
    length_bucket_vision_only: bool = False
    pad_to_bucket_boundary: bool = True

    @classmethod
    def from_mapping(cls, value: dict[str, Any] | None) -> AdaptiveBatchConfig:
        if value is not None and not isinstance(value, dict):
            raise ValueError("adaptive_micro_batch must be a mapping")
        raw = dict(value or {})
        defaults = cls()
        for key, item in raw.items():
            if key not in cls.__dataclass_fields__:
                continue
            expected = getattr(defaults, key)
            if isinstance(expected, bool):
                valid = isinstance(item, bool)
            elif isinstance(expected, int):
                valid = isinstance(item, int) and not isinstance(item, bool)
            elif isinstance(expected, float):
                valid = isinstance(item, (int, float)) and not isinstance(item, bool) and math.isfinite(item)
            elif isinstance(expected, tuple):
                valid = isinstance(item, (list, tuple)) and all(
                    isinstance(part, int) and not isinstance(part, bool) for part in item
                )
            else:
                valid = isinstance(item, str)
            if not valid:
                raise ValueError(f"adaptive_micro_batch.{key} has an invalid type or nonfinite value")
        for key in (
            "length_bucket_boundaries",
            "length_bucket_micro_batch_sizes",
        ):
            if key in raw:
                raw[key] = tuple(int(item) for item in raw[key])
        known = set(cls.__dataclass_fields__)
        unknown = sorted(set(raw) - known)
        if unknown:
            raise ValueError(f"Unknown adaptive_micro_batch settings: {', '.join(unknown)}")
        config = cls(**raw)
        config.validate()
        return config

    def validate(self) -> None:
        if self.mode not in {"adaptive", "static_bucket"}:
            raise ValueError("adaptive_micro_batch.mode must be adaptive or static_bucket")
        if self.logical_batch_size < 1:
            raise ValueError("adaptive_micro_batch.logical_batch_size must be positive")
        if not 1 <= self.min_micro_batch_size <= self.initial_micro_batch_size <= self.max_micro_batch_size:
            raise ValueError("adaptive micro-batch sizes must satisfy min <= initial <= max")
        if self.min_micro_batch_size != 1 and self.min_micro_batch_size % 2:
            raise ValueError("min_micro_batch_size must be 1 or a multiple of 2")
        if self.initial_micro_batch_size % 2 or self.max_micro_batch_size % 2:
            raise ValueError("initial and max micro-batch sizes must be multiples of 2")
        if self.max_micro_batch_size > self.logical_batch_size:
            raise ValueError("max_micro_batch_size cannot exceed logical_batch_size")
        if not 0 < self.min_utilization < self.target_utilization < self.hard_utilization < 1:
            raise ValueError("memory utilization thresholds must satisfy 0 < min < target < hard < 1")
        if (
            self.history_window < 1
            or self.max_retries < 0
            or self.gradient_bucket_mb < 1
            or self.cost_estimation_batch_size < 1
            or self.cost_estimation_workers < 1
            or self.max_samples_per_rank < 1
            or self.planning_window_size < 1
        ):
            raise ValueError("adaptive history, retries and gradient bucket size must be positive")
        if not 0 < self.oom_backoff < 1 or self.growth_factor <= 1:
            raise ValueError("oom_backoff must be below 1 and growth_factor must exceed 1")
        if self.vision_token_weight < 0:
            raise ValueError("vision_token_weight must be non-negative")
        if self.token_budget_per_rank < 0 or self.initial_token_budget_per_rank < 0:
            raise ValueError("token budgets must be non-negative")
        if self.dynamic_token_budget and (
            self.token_budget_per_rank < 1
            or self.initial_token_budget_per_rank < 1
            or self.initial_token_budget_per_rank > self.token_budget_per_rank
            or self.token_budget_growth_factor <= 1
        ):
            raise ValueError("dynamic token budget requires 0 < initial <= maximum and growth_factor > 1")
        if self.online_vision_weight and (
            self.online_vision_weight_memory < 1
            or self.online_vision_weight_interval < 1
            or self.online_vision_weight_min_samples < 1
            or self.online_vision_weight_min_vision < 1
        ):
            raise ValueError("online vision weight calibration counters must be positive")
        if not (0 <= self.online_vision_weight_min <= self.online_vision_weight_max) or not (
            0 < self.online_vision_weight_adopt <= 1
        ):
            raise ValueError("online vision weight bounds/smoothing are invalid")
        if not self.length_bucket_boundaries or any(boundary < 1 for boundary in self.length_bucket_boundaries):
            raise ValueError("length_bucket_boundaries must contain positive lengths")
        if tuple(sorted(set(self.length_bucket_boundaries))) != self.length_bucket_boundaries:
            raise ValueError("length_bucket_boundaries must be strictly increasing")
        if len(self.length_bucket_boundaries) != len(self.length_bucket_micro_batch_sizes):
            raise ValueError("each length bucket must have one micro-batch size")
        if any(size < 1 or size > self.logical_batch_size for size in self.length_bucket_micro_batch_sizes):
            raise ValueError("bucket micro-batch sizes must be between 1 and logical_batch_size")
        if not 0 < self.static_safety_probe_ratio < 1:
            raise ValueError("static_safety_probe_ratio must be between 0 and 1")
        if self.length_bucket_filter and self.length_bucket_filter not in self.length_bucket_boundaries:
            raise ValueError("length_bucket_filter must name a configured boundary")

    def length_bucket(self, sequence_length: int) -> tuple[int, int]:
        for boundary, micro_batch_size in zip(
            self.length_bucket_boundaries,
            self.length_bucket_micro_batch_sizes,
            strict=True,
        ):
            if sequence_length <= boundary:
                return boundary, micro_batch_size
        return self.length_bucket_boundaries[-1], self.length_bucket_micro_batch_sizes[-1]

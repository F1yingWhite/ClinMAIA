from __future__ import annotations

import gc
import json
import math
import os
import pickle
import random
import re
import time
import traceback
from collections import deque
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, TypedDict

from clinmaia.training.batch_config import AdaptiveBatchConfig
from clinmaia.training.batch_planning import (
    CostBalancedBatchSampler,
    StaticBucketBatchSampler,
    VisionWeightEstimator,
    balanced_micro_batch_indices,
    planned_micro_batch_compute,
)
from clinmaia.training.error_logging import (
    batch_trace as _batch_trace,
    exception_summary,
    format_failure_summaries,
    record_training_exception,
)
from clinmaia.training.supervision import supervised_token_count


@dataclass(frozen=True)
class AdaptiveBatchObservation:
    step: int
    micro_batch_size: int
    peak_allocated_bytes: int
    peak_reserved_bytes: int
    utilization: float
    oom: bool
    retry: int
    max_sequence_length: int
    padded_tokens: int
    vision_tokens: int


STATIC_TEXT = "text"
STATIC_VISION = "vision"


class BatchDecision(TypedDict):
    modality: str
    padded_length: int
    boundary: int
    initial_bs: int
    safe_bs: int | None
    failed_bs: int | None
    selected_bs: int
    reason: str


@dataclass
class StaticSafetyNode:
    padded_length: int
    initial_bs: int
    successful_bs: list[int] = field(default_factory=list)
    failed_bs: int | None = None
    success_count: int = 0
    oom_count: int = 0
    peak_allocated_bytes: int = 0
    peak_reserved_bytes: int = 0
    oom_requested_bytes: int = 0
    last_updated_step: int = -1

    @property
    def safe_bs(self) -> int | None:
        candidates = [size for size in self.successful_bs if self.failed_bs is None or size < self.failed_bs]
        return max(candidates, default=None)

    def record_success(self, batch_size: int, *, step: int, peak_allocated: int, peak_reserved: int) -> None:
        if batch_size not in self.successful_bs:
            self.successful_bs.append(batch_size)
            self.successful_bs.sort()
        self.success_count += 1
        self.peak_allocated_bytes = max(self.peak_allocated_bytes, peak_allocated)
        self.peak_reserved_bytes = max(self.peak_reserved_bytes, peak_reserved)
        self.last_updated_step = max(self.last_updated_step, step)

    def record_oom(self, batch_size: int, *, step: int, requested_bytes: int) -> None:
        self.failed_bs = batch_size if self.failed_bs is None else min(self.failed_bs, batch_size)
        self.successful_bs = [size for size in self.successful_bs if size < batch_size]
        self.oom_count += 1
        self.oom_requested_bytes = max(self.oom_requested_bytes, requested_bytes)
        self.last_updated_step = max(self.last_updated_step, step)


class StaticSafetyTrees:
    """Empirical text/vision safe-batch frontiers indexed by padded sequence length."""

    modalities = (STATIC_TEXT, STATIC_VISION)

    def __init__(self, boundaries: Sequence[int], initial_sizes: Sequence[int], *, probe_ratio: float = 0.75) -> None:
        self.boundaries = tuple(int(value) for value in boundaries)
        self.initial_sizes = tuple(int(value) for value in initial_sizes)
        self.probe_ratio = float(probe_ratio)
        self.nodes = {
            modality: {
                boundary: StaticSafetyNode(padded_length=boundary, initial_bs=initial)
                for boundary, initial in zip(self.boundaries, self.initial_sizes, strict=True)
            }
            for modality in self.modalities
        }

    def boundary(self, padded_length: int) -> int:
        return next((value for value in self.boundaries if padded_length <= value), self.boundaries[-1])

    def _safe_bound(self, modality: str, padded_length: int) -> int | None:
        values = [
            node.safe_bs
            for length, node in self.nodes[modality].items()
            if length >= padded_length and node.safe_bs is not None
        ]
        return max(values, default=None)

    def _failed_bound(self, modality: str, padded_length: int) -> int | None:
        modalities = (modality, STATIC_TEXT) if modality == STATIC_VISION else (modality,)
        values = [
            node.failed_bs
            for candidate_modality in modalities
            for length, node in self.nodes[candidate_modality].items()
            if length <= padded_length and node.failed_bs is not None
        ]
        return min(values, default=None)

    @staticmethod
    def _rounded_probe(safe_bs: int, failed_bs: int, ratio: float) -> int:
        if failed_bs - safe_bs <= 2:
            return safe_bs
        candidate = math.floor(safe_bs + ratio * (failed_bs - safe_bs))
        if candidate > 1:
            candidate -= candidate % 2
        candidate = min(candidate, failed_bs - 1)
        return max(safe_bs, candidate)

    def decision(self, modality: str, padded_length: int) -> BatchDecision:
        boundary = self.boundary(padded_length)
        node = self.nodes[modality][boundary]
        safe_bs = self._safe_bound(modality, boundary)
        failed_bs = self._failed_bound(modality, boundary)
        if failed_bs is None:
            selected_bs = node.initial_bs
            reason = "initial"
        elif safe_bs is None:
            selected_bs = max(1, min(node.initial_bs, failed_bs - 1))
            reason = "failed_upper_without_safe_lower"
        else:
            selected_bs = min(node.initial_bs, self._rounded_probe(safe_bs, failed_bs, self.probe_ratio))
            reason = "converged_safe" if failed_bs - safe_bs <= 2 else "high_probe"
        if failed_bs is not None:
            selected_bs = min(selected_bs, max(1, failed_bs - 1))
        return {
            "modality": modality,
            "padded_length": padded_length,
            "boundary": boundary,
            "initial_bs": node.initial_bs,
            "safe_bs": safe_bs,
            "failed_bs": failed_bs,
            "selected_bs": selected_bs,
            "reason": reason,
        }

    def select(self, modality: str, padded_length: int) -> int:
        return self.decision(modality, padded_length)["selected_bs"]

    def update(self, observations: Sequence[dict[str, Any]]) -> None:
        failed_keys = {
            (
                str(item["modality"]),
                self.boundary(int(item["padded_length"])),
                int(item["batch_size"]),
            )
            for item in observations
            if item["oom"]
        }
        ordered = sorted(observations, key=lambda item: (not item["oom"], item["batch_size"]))
        for item in ordered:
            modality = str(item["modality"])
            boundary = self.boundary(int(item["padded_length"]))
            node = self.nodes[modality][boundary]
            if item["oom"]:
                node.record_oom(
                    int(item["batch_size"]),
                    step=int(item["step"]),
                    requested_bytes=int(item.get("requested_bytes", 0)),
                )
            else:
                if (modality, boundary, int(item["batch_size"])) in failed_keys:
                    continue
                node.record_success(
                    int(item["batch_size"]),
                    step=int(item["step"]),
                    peak_allocated=int(item.get("peak_allocated", 0)),
                    peak_reserved=int(item.get("peak_reserved", 0)),
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "boundaries": list(self.boundaries),
            "initial_sizes": list(self.initial_sizes),
            "probe_ratio": self.probe_ratio,
            "nodes": {
                modality: {str(length): asdict(node) for length, node in nodes.items()}
                for modality, nodes in self.nodes.items()
            },
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> StaticSafetyTrees:
        trees = cls(payload["boundaries"], payload["initial_sizes"], probe_ratio=payload["probe_ratio"])
        for modality in cls.modalities:
            for length, node_payload in payload["nodes"][modality].items():
                trees.nodes[modality][int(length)] = StaticSafetyNode(**node_payload)
        return trees


def split_static_indices(indices: Sequence[int]) -> tuple[list[int], list[int]]:
    midpoint = (len(indices) + 1) // 2
    return list(indices[:midpoint]), list(indices[midpoint:])


def chunk_static_indices(indices: Sequence[int], batch_size: int) -> list[list[int]]:
    return [list(indices[start : start + batch_size]) for start in range(0, len(indices), batch_size)]


def oom_requested_bytes(exc: BaseException) -> int:
    match = re.search(r"Tried to allocate ([0-9.]+) (KiB|MiB|GiB)", str(exc))
    if match is None:
        return 0
    multiplier = {"KiB": 2**10, "MiB": 2**20, "GiB": 2**30}[match.group(2)]
    return round(float(match.group(1)) * multiplier)


def detach_exception_traceback(exc: BaseException) -> RuntimeError:
    """Keep an exception message without retaining frames and their tensors."""

    message = f"{type(exc).__name__}: {exc}"
    exception_traceback = exc.__traceback__
    if exception_traceback is not None:
        with suppress(RuntimeError):
            traceback.clear_frames(exception_traceback)
    exc.__traceback__ = None
    exc.__cause__ = None
    exc.__context__ = None
    return RuntimeError(message)


class AdaptiveBatchController:
    def __init__(self, config: AdaptiveBatchConfig) -> None:
        self.config = config
        self.micro_batch_size = config.initial_micro_batch_size
        self.cooldown_remaining = 0
        self.successes_below_target = 0
        self.total_attempts = 0
        self.total_ooms = 0
        self.history: deque[AdaptiveBatchObservation] = deque(maxlen=config.history_window)
        self.current_vision_weight = config.vision_token_weight
        self.current_token_budget = (
            config.initial_token_budget_per_rank if config.dynamic_token_budget else config.token_budget_per_rank
        )
        self._token_budget_estimates: deque[float] = deque(maxlen=config.history_window)
        self._vision_estimator = (
            VisionWeightEstimator(
                memory=config.online_vision_weight_memory,
                min_samples=config.online_vision_weight_min_samples,
                min_vision=config.online_vision_weight_min_vision,
                min_weight=config.online_vision_weight_min,
                max_weight=config.online_vision_weight_max,
                adopt=config.online_vision_weight_adopt,
            )
            if config.online_vision_weight
            else None
        )

    def chunk_ranges(self, batch_size: int) -> list[tuple[int, int]]:
        size = max(self.config.min_micro_batch_size, min(self.micro_batch_size, batch_size))
        return [(start, min(start + size, batch_size)) for start in range(0, batch_size, size)]

    @staticmethod
    def _plan_cost(
        sequence_lengths: list[int], vision_tokens: list[int], micro_batch_size: int
    ) -> tuple[int, int, int]:
        max_sequence_length = 0
        max_padded_tokens = 0
        max_vision_tokens = 0
        for start in range(0, len(sequence_lengths), micro_batch_size):
            lengths = sequence_lengths[start : start + micro_batch_size]
            visions = vision_tokens[start : start + micro_batch_size]
            max_sequence_length = max(max_sequence_length, max(lengths, default=0))
            max_padded_tokens = max(max_padded_tokens, len(lengths) * max(lengths, default=0))
            max_vision_tokens = max(max_vision_tokens, sum(visions))
        return max_sequence_length, max_padded_tokens, max_vision_tokens

    def select_micro_batch(
        self,
        sequence_lengths: list[int],
        vision_tokens: list[int],
        *,
        total_bytes: int,
    ) -> int:
        successes = [item for item in self.history if not item.oom and item.padded_tokens > 0]
        if len(successes) < 3:
            return self.micro_batch_size

        def observation_cost(item: AdaptiveBatchObservation) -> float:
            return float(item.padded_tokens + 4 * item.vision_tokens)

        xs = [observation_cost(item) for item in successes]
        ys = [float(item.peak_allocated_bytes) for item in successes]
        mean_x = sum(xs) / len(xs)
        mean_y = sum(ys) / len(ys)
        variance = sum((value - mean_x) ** 2 for value in xs)
        slope = (
            max(0.0, sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True)) / variance)
            if variance > 0
            else 0.0
        )
        if slope == 0:
            slope = max(y / max(x, 1.0) for x, y in zip(xs, ys, strict=True))
            intercept = 0.0
        else:
            intercept = max(0.0, mean_y - slope * mean_x)

        failed_costs = [observation_cost(item) for item in self.history if item.oom and item.padded_tokens > 0]
        target_bytes = self.config.target_utilization * total_bytes
        candidates = range(
            self.config.max_micro_batch_size,
            self.config.min_micro_batch_size - 1,
            -2,
        )
        selected = self.config.min_micro_batch_size
        for candidate in candidates:
            _, padded_tokens, candidate_vision_tokens = self._plan_cost(sequence_lengths, vision_tokens, candidate)
            cost = float(padded_tokens + 4 * candidate_vision_tokens)
            predicted = (intercept + slope * cost) * 1.10
            repeats_known_oom = any(cost >= failed_cost * 0.95 for failed_cost in failed_costs)
            if predicted <= target_bytes and not repeats_known_oom:
                selected = candidate
                break
        if self.cooldown_remaining > 0:
            selected = min(selected, self.micro_batch_size)
        self.micro_batch_size = selected
        return selected

    def record_success(
        self,
        *,
        step: int,
        peak_allocated_bytes: int,
        peak_reserved_bytes: int,
        total_bytes: int,
        retry: int,
        max_sequence_length: int,
        padded_tokens: int,
        vision_tokens: int,
    ) -> None:
        self.total_attempts += 1
        utilization = peak_allocated_bytes / max(total_bytes, 1)
        self.history.append(
            AdaptiveBatchObservation(
                step=step,
                micro_batch_size=self.micro_batch_size,
                peak_allocated_bytes=peak_allocated_bytes,
                peak_reserved_bytes=peak_reserved_bytes,
                utilization=utilization,
                oom=False,
                retry=retry,
                max_sequence_length=max_sequence_length,
                padded_tokens=padded_tokens,
                vision_tokens=vision_tokens,
            )
        )
        if self.cooldown_remaining > 0:
            self.cooldown_remaining -= 1
        recent_oom_rate = self.recent_oom_rate()
        if utilization < self.config.min_utilization and self.cooldown_remaining == 0 and recent_oom_rate <= 0.005:
            self.successes_below_target += 1
            if self.successes_below_target >= 2:
                grown = max(self.micro_batch_size + 2, math.ceil(self.micro_batch_size * self.config.growth_factor))
                grown = math.ceil(grown / 2) * 2
                self.micro_batch_size = min(self.config.max_micro_batch_size, grown)
                self.successes_below_target = 0
        else:
            self.successes_below_target = 0
        if utilization > self.config.hard_utilization:
            self.micro_batch_size = max(self.config.min_micro_batch_size, self.micro_batch_size - 2)

    def record_oom(
        self,
        *,
        step: int,
        retry: int,
        max_sequence_length: int,
        padded_tokens: int,
        vision_tokens: int,
    ) -> None:
        self.total_attempts += 1
        self.total_ooms += 1
        self.history.append(
            AdaptiveBatchObservation(
                step=step,
                micro_batch_size=self.micro_batch_size,
                peak_allocated_bytes=0,
                peak_reserved_bytes=0,
                utilization=1.0,
                oom=True,
                retry=retry,
                max_sequence_length=max_sequence_length,
                padded_tokens=padded_tokens,
                vision_tokens=vision_tokens,
            )
        )
        reduced = min(self.micro_batch_size - 2, math.floor(self.micro_batch_size * self.config.oom_backoff))
        reduced = math.floor(reduced / 2) * 2
        self.micro_batch_size = max(self.config.min_micro_batch_size, reduced)
        self.cooldown_remaining = self.config.oom_cooldown_steps
        self.successes_below_target = 0

    def recent_oom_rate(self) -> float:
        if not self.history:
            return 0.0
        return sum(item.oom for item in self.history) / len(self.history)

    def update_token_budget_success(self, *, planned_compute: float, utilization: float) -> int | None:
        if not self.config.dynamic_token_budget or planned_compute <= 0 or utilization <= 0:
            return None
        projected = planned_compute * self.config.target_utilization / max(utilization, 0.05)
        self._token_budget_estimates.append(projected)
        ordered = sorted(self._token_budget_estimates)
        experience_estimate = ordered[min(len(ordered) - 1, math.floor(0.75 * len(ordered)))]
        growth_limit = max(
            self.current_token_budget + 1,
            math.ceil(self.current_token_budget * self.config.token_budget_growth_factor),
        )
        candidate = min(self.config.token_budget_per_rank, growth_limit, math.ceil(experience_estimate))
        if utilization > self.config.hard_utilization:
            candidate = min(candidate, max(1, math.floor(projected * 0.95)))
        self.current_token_budget = max(1, candidate)
        return self.current_token_budget

    def update_token_budget_oom(self, *, failed_compute: float) -> int | None:
        if not self.config.dynamic_token_budget:
            return None
        failed_limit = math.floor(max(failed_compute, 1.0) * self.config.oom_backoff)
        current_limit = math.floor(self.current_token_budget * self.config.oom_backoff)
        self.current_token_budget = max(1, min(failed_limit, current_limit))
        self._token_budget_estimates.clear()
        return self.current_token_budget

    def record_compute_time(
        self,
        *,
        text_tokens: int,
        vision_tokens: int,
        compute_ms: float,
    ) -> None:
        if self._vision_estimator is not None:
            self._vision_estimator.record(
                text_tokens=text_tokens,
                vision_tokens=vision_tokens,
                compute_ms=compute_ms,
            )

    def vision_estimator_moments(self) -> list[float] | None:
        if self._vision_estimator is None:
            return None
        return self._vision_estimator.moments()

    def update_vision_weight(self, moments: Sequence[float]) -> float | None:
        if self._vision_estimator is None:
            return None
        candidate = self._vision_estimator.fit_global(
            moments,
            min_samples=self.config.online_vision_weight_min_samples,
            min_vision=self.config.online_vision_weight_min_vision,
            min_weight=self.config.online_vision_weight_min,
            max_weight=self.config.online_vision_weight_max,
        )
        if candidate is None:
            return None
        self.current_vision_weight = self._vision_estimator.smooth(
            self.current_vision_weight,
            candidate,
            adopt=self.config.online_vision_weight_adopt,
        )
        return self.current_vision_weight

    def state_dict(self) -> dict[str, Any]:
        return {
            "micro_batch_size": self.micro_batch_size,
            "cooldown_remaining": self.cooldown_remaining,
            "successes_below_target": self.successes_below_target,
            "total_attempts": self.total_attempts,
            "total_ooms": self.total_ooms,
            "recent_oom_rate": self.recent_oom_rate(),
            "vision_token_weight": self.current_vision_weight,
            "token_budget_per_rank": self.current_token_budget,
            "token_budget_estimates": list(self._token_budget_estimates),
            "history": [asdict(item) for item in self.history],
        }


@dataclass
class MacroBatchCollator:
    collator: Any
    bucket_boundaries: tuple[int, ...] = ()
    prepare_full_batch: bool = True

    def __call__(self, examples: list[dict[str, Any]]) -> dict[str, Any]:
        _batch_trace(f"collator begin samples={len(examples)}")
        cached = hasattr(self.collator, "has_preprocessed") and all(
            self.collator.has_preprocessed(example) for example in examples
        )
        if not cached and hasattr(self.collator, "prepare_examples"):
            examples = self.collator.prepare_examples(examples)
        if cached:
            sequence_lengths, vision_tokens = self.collator.preprocessed_costs(examples)
        else:
            sequence_lengths, vision_tokens = self.collator.estimate_costs(examples)
        order = sorted(
            range(len(examples)),
            key=lambda index: (sequence_lengths[index], vision_tokens[index]),
        )
        ordered_examples = [examples[index] for index in order]
        result: dict[str, Any] = {
            "examples": ordered_examples,
            "sequence_lengths": [sequence_lengths[index] for index in order],
            "vision_tokens": [vision_tokens[index] for index in order],
        }
        if self.bucket_boundaries:
            longest = max(result["sequence_lengths"], default=0)
            result["bucket_max_length"] = next(
                (boundary for boundary in self.bucket_boundaries if longest <= boundary),
                self.bucket_boundaries[-1],
            )
        if self.prepare_full_batch:
            result["prepared_batch"] = self.collator(ordered_examples)
        _batch_trace(f"collator end samples={len(examples)}")
        return result


def bind_local_cuda_device(torch_module: Any) -> int:
    if not torch_module.cuda.is_available():
        return 0
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch_module.cuda.set_device(local_rank)
    torch_module.cuda.init()
    return local_rank


def create_adaptive_trainer_class(base_trainer: Any, torch_module: Any) -> Any:
    torch = torch_module

    class AdaptiveMicroBatchTrainer(base_trainer):
        data_collator: Any

        def __init__(
            self,
            *args: Any,
            adaptive_batch_config: AdaptiveBatchConfig,
            **kwargs: Any,
        ) -> None:
            self.adaptive_batch_config = adaptive_batch_config
            self.adaptive_controller = AdaptiveBatchController(adaptive_batch_config)
            self._adaptive_control_group = None
            self._adaptive_output_dir = Path(kwargs["args"].output_dir)
            self._adaptive_costs: tuple[Any, Any] | None = None
            self._adaptive_costs_exact = False
            self._adaptive_sampler: CostBalancedBatchSampler | StaticBucketBatchSampler | None = None
            self._static_gradient_parameters: list[Any] = []
            self._static_gradient_backups: list[Any] = []
            self._static_safety_path = self._adaptive_output_dir / "static_safety_trees.json"
            self._static_safety_events_path = self._adaptive_output_dir / (
                f"static_safety_events_rank{os.environ.get('RANK', '0')}.jsonl"
            )
            self._static_safety_trees = StaticSafetyTrees(
                adaptive_batch_config.length_bucket_boundaries,
                adaptive_batch_config.length_bucket_micro_batch_sizes,
                probe_ratio=adaptive_batch_config.static_safety_probe_ratio,
            )
            if adaptive_batch_config.mode == "static_bucket" and self._static_safety_path.is_file():
                payload = json.loads(self._static_safety_path.read_text(encoding="utf-8"))
                loaded = StaticSafetyTrees.from_dict(payload)
                if (
                    loaded.boundaries == self._static_safety_trees.boundaries
                    and loaded.initial_sizes == self._static_safety_trees.initial_sizes
                    and loaded.probe_ratio == self._static_safety_trees.probe_ratio
                ):
                    self._static_safety_trees = loaded
                else:
                    print("[static-safety] ignored incompatible persisted trees", flush=True)
            super().__init__(*args, **kwargs)

        def _control_group(self) -> Any:
            if not torch.distributed.is_available() or not torch.distributed.is_initialized():
                return None
            if self._adaptive_control_group is None:
                self._adaptive_control_group = torch.distributed.new_group(backend="gloo")
            return self._adaptive_control_group

        def _load_callback_state(self) -> None:
            super()._load_callback_state()
            # A resumed TrainerState contains the old interval values. Current run configuration is authoritative.
            if int(self.args.max_steps) > 0:
                self.state.max_steps = int(self.args.max_steps)
            self.state.compute_steps(self.args, self.state.max_steps)
            print(
                f"[resume-state] logging_steps={self.state.logging_steps} "
                f"save_steps={self.state.save_steps} eval_steps={self.state.eval_steps} "
                f"max_steps={self.state.max_steps}",
                flush=True,
            )

        def _control_max(self, value: int) -> int:
            group = self._control_group()
            if group is None:
                return value
            tensor = torch.tensor([value], dtype=torch.int64, device="cpu")
            torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.MAX, group=group)
            return int(tensor.item())

        def _control_min(self, value: int) -> int:
            group = self._control_group()
            if group is None:
                return value
            tensor = torch.tensor([value], dtype=torch.int64, device="cpu")
            torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.MIN, group=group)
            return int(tensor.item())

        def _control_sum(self, value: int | float, *, dtype: Any) -> int | float:
            group = self._control_group()
            if group is None:
                return value
            tensor = torch.tensor([value], dtype=dtype, device="cpu")
            torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.SUM, group=group)
            result = tensor.item()
            return int(result) if dtype == torch.int64 else float(result)

        def _control_all_gather_object(self, value: Any) -> list[Any]:
            group = self._control_group()
            if group is None:
                return [value]
            gathered = [None] * torch.distributed.get_world_size(group=group)
            torch.distributed.all_gather_object(gathered, value, group=group)
            return gathered

        def _raise_coordinated_failure(
            self,
            message: str,
            *,
            local_error: BaseException | None,
            local_record: dict[str, Any] | None,
        ) -> None:
            summaries = self._control_all_gather_object(exception_summary(local_record))
            details = format_failure_summaries(summaries)
            raise RuntimeError(f"{message}; {details}") from local_error

        def _reduce_float_list(self, values: Sequence[float]) -> list[float]:
            group = self._control_group()
            if group is None:
                return list(values)
            tensor = torch.tensor(list(values), dtype=torch.float64, device="cpu")
            torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.SUM, group=group)
            return [float(x) for x in tensor.tolist()]

        def _refresh_vision_weight(self) -> None:
            local = self.adaptive_controller.vision_estimator_moments()
            if local is None:
                return
            reduced = self._reduce_float_list(local)
            new_weight = self.adaptive_controller.update_vision_weight(reduced)
            if new_weight is None:
                return
            if isinstance(self._adaptive_sampler, CostBalancedBatchSampler):
                self._adaptive_sampler.set_vision_token_weight(new_weight)
            print(
                f"[adaptive][rank={os.environ.get('RANK', '0')}] "
                f"vision_token_weight online-calibrated to {new_weight:.4f}",
                flush=True,
            )
            self._write_adaptive_state()

        def _load_or_estimate_train_costs(self) -> tuple[Any, Any]:
            if self._adaptive_costs is not None:
                return self._adaptive_costs
            if not isinstance(self.data_collator, MacroBatchCollator):
                raise TypeError("cost-balanced training requires MacroBatchCollator")
            if self.train_dataset is None:
                raise ValueError("cost-balanced training requires a train dataset")

            sample_count = len(self.train_dataset)
            rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
            world_size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
            cache_value = str(self.adaptive_batch_config.cost_cache_path).strip()
            cache_path = Path(cache_value) if cache_value else None
            if cache_path is not None and cache_path.is_file():
                try:
                    payload = torch_module.load(cache_path, map_location="cpu", weights_only=True)
                    if not isinstance(payload, dict) or payload.get("schema_version") != 3:
                        raise ValueError("cost cache does not use exact preprocessed-length schema v3")
                    if payload.get("preprocess_contract") != "central_preprocessed_sequence_lengths:v1":
                        raise ValueError("cost cache preprocessing contract does not match training")
                    cached_costs = payload.get("costs") if isinstance(payload, dict) else None
                    if not isinstance(cached_costs, torch_module.Tensor) or tuple(cached_costs.shape) != (
                        sample_count,
                        2,
                    ):
                        raise ValueError("cost tensor shape does not match the current training dataset")
                    costs = cached_costs.to(dtype=torch_module.int32, device="cpu")
                    self._adaptive_costs = costs[:, 0], costs[:, 1]
                    self._adaptive_costs_exact = True
                    print(
                        f"[adaptive][rank={rank}] loaded cached costs for {sample_count} training samples: {cache_path}",
                        flush=True,
                    )
                    return self._adaptive_costs
                except (OSError, ValueError, RuntimeError, EOFError, pickle.UnpicklingError) as exc:
                    print(
                        f"[adaptive][rank={rank}] ignoring unreadable cost cache {cache_path}: {type(exc).__name__}: {exc}",
                        flush=True,
                    )
            # Each distributed rank writes only its strided shard before SUM.
            # Zero initialization is required so untouched rows do not inject
            # arbitrary memory into the shared cost plan.
            costs = torch.zeros((sample_count, 2), dtype=torch.int32)
            chunk_size = self.adaptive_batch_config.cost_estimation_batch_size
            windows_per_pass = max(self.adaptive_batch_config.cost_estimation_workers, 1)
            shard_indices = list(range(rank, sample_count, world_size))
            for window_start in range(0, len(shard_indices), chunk_size * windows_per_pass):
                index_chunks = [
                    shard_indices[start : start + chunk_size]
                    for start in range(
                        window_start, min(len(shard_indices), window_start + chunk_size * windows_per_pass), chunk_size
                    )
                ]
                example_chunks = [[self.train_dataset[index] for index in indices] for indices in index_chunks]
                with ThreadPoolExecutor(max_workers=len(example_chunks)) as executor:
                    estimates = list(executor.map(self.data_collator.collator.estimate_costs, example_chunks))
                for indices, (lengths, visions) in zip(index_chunks, estimates, strict=True):
                    costs[indices, 0] = torch.tensor(lengths, dtype=torch.int32)
                    costs[indices, 1] = torch.tensor(visions, dtype=torch.int32)
            if torch.distributed.is_initialized():
                device_costs = costs.to(self.args.device)
                torch.distributed.all_reduce(device_costs, op=torch.distributed.ReduceOp.SUM)
                costs = device_costs.cpu()
            print(f"[adaptive] estimated costs in memory for {sample_count} training samples", flush=True)
            self._adaptive_costs = costs[:, 0], costs[:, 1]
            self._adaptive_costs_exact = False
            return self._adaptive_costs

        def _replace_estimates_with_preprocessed_costs(
            self,
            local_indices: list[int],
            estimated_vision_tokens: Any,
        ) -> tuple[Any, Any]:
            if self.train_dataset is None or not isinstance(self.data_collator, MacroBatchCollator):
                raise RuntimeError("Exact preprocessing costs require the adaptive training dataset")
            collator = self.data_collator.collator
            sample_count = len(self.train_dataset)
            exact_lengths = torch.zeros(sample_count, dtype=torch.int32)
            examples = [self.train_dataset[index] for index in local_indices]
            local_lengths, _ = collator.preprocessed_costs(examples)
            exact_lengths[local_indices] = torch.tensor(local_lengths, dtype=torch.int32)
            if torch.distributed.is_initialized():
                device_lengths = exact_lengths.to(self.args.device)
                # Sampler padding can expose the same row on multiple ranks. MAX
                # preserves its length, whereas SUM would corrupt duplicated rows.
                torch.distributed.all_reduce(device_lengths, op=torch.distributed.ReduceOp.MAX)
                exact_lengths = device_lengths.cpu()
            if bool((exact_lengths <= 0).any().item()):
                missing = int((exact_lengths <= 0).sum().item())
                raise RuntimeError(f"Central preprocessing did not cover {missing} sampler rows")
            vision_tokens = torch.as_tensor(estimated_vision_tokens, dtype=torch.int32).cpu()
            costs = torch.stack((exact_lengths, vision_tokens), dim=1)
            rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
            cache_value = str(self.adaptive_batch_config.cost_cache_path).strip()
            cache_path = Path(cache_value) if cache_value else None
            if cache_path is not None and rank == 0:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                temporary_path = cache_path.with_name(f".{cache_path.name}.{os.getpid()}.tmp")
                torch_module.save(
                    {
                        "schema_version": 3,
                        "preprocess_contract": "central_preprocessed_sequence_lengths:v1",
                        "sample_count": sample_count,
                        "costs": costs,
                    },
                    temporary_path,
                )
                os.replace(temporary_path, cache_path)
            if cache_path is not None and torch.distributed.is_initialized():
                torch.distributed.barrier()
            self._adaptive_costs = costs[:, 0], costs[:, 1]
            self._adaptive_costs_exact = True
            print(
                f"[adaptive][rank={rank}] rebuilt sampler costs from exact central preprocessing "
                f"for {sample_count} samples",
                flush=True,
            )
            return self._adaptive_costs

        @staticmethod
        def _capture_rng_state() -> tuple[Any, Any, tuple[Any, ...]]:
            cpu_state = torch.get_rng_state()
            cuda_state = torch.cuda.get_rng_state() if torch.cuda.is_available() else None
            return cpu_state, cuda_state, random.getstate()

        @staticmethod
        def _restore_rng_state(state: tuple[Any, Any, tuple[Any, ...]]) -> None:
            cpu_state, cuda_state, python_state = state
            torch.set_rng_state(cpu_state)
            if cuda_state is not None:
                torch.cuda.set_rng_state(cuda_state)
            random.setstate(python_state)

        def _sync_trainable_gradients(self, model: Any, denominator: int) -> None:
            parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
            for parameter in parameters:
                if parameter.grad is None:
                    parameter.grad = torch.zeros_like(parameter)
            if not torch.distributed.is_available() or not torch.distributed.is_initialized():
                for parameter in parameters:
                    parameter.grad.div_(denominator)
                return

            bucket_limit = self.adaptive_batch_config.gradient_bucket_mb * 1024 * 1024
            bucket: list[Any] = []
            bucket_bytes = 0

            def flush() -> None:
                nonlocal bucket, bucket_bytes
                if not bucket:
                    return
                flat = torch._utils._flatten_dense_tensors([parameter.grad for parameter in bucket])
                torch.distributed.all_reduce(flat, op=torch.distributed.ReduceOp.SUM)
                flat.div_(denominator)
                for parameter, synced in zip(
                    bucket,
                    torch._utils._unflatten_dense_tensors(flat, [parameter.grad for parameter in bucket]),
                    strict=True,
                ):
                    parameter.grad.copy_(synced)
                bucket = []
                bucket_bytes = 0

            for parameter in parameters:
                gradient_bytes = parameter.grad.numel() * parameter.grad.element_size()
                if bucket and bucket_bytes + gradient_bytes > bucket_limit:
                    flush()
                bucket.append(parameter)
                bucket_bytes += gradient_bytes
            flush()

        def _initialize_static_gradient_transaction(self, model: Any) -> None:
            model.zero_grad(set_to_none=True)
            parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
            if not self._static_gradient_parameters:
                self._static_gradient_parameters = parameters
                self._static_gradient_backups = [torch.empty_like(parameter) for parameter in parameters]
            elif len(parameters) != len(self._static_gradient_parameters) or any(
                left is not right for left, right in zip(parameters, self._static_gradient_parameters, strict=True)
            ):
                raise RuntimeError("Trainable parameters changed after static gradient buffers were initialized")
            for parameter in parameters:
                parameter.grad = torch.zeros_like(parameter)

        def _snapshot_static_gradients(self) -> None:
            gradients = [parameter.grad for parameter in self._static_gradient_parameters]
            if any(gradient is None for gradient in gradients):
                raise RuntimeError("Static gradient transaction requires materialized gradients")
            torch._foreach_copy_(self._static_gradient_backups, gradients)

        def _restore_static_gradients(self) -> None:
            gradients = [parameter.grad for parameter in self._static_gradient_parameters]
            if any(gradient is None for gradient in gradients):
                raise RuntimeError("OOM removed a materialized gradient buffer")
            torch._foreach_copy_(gradients, self._static_gradient_backups)

        @staticmethod
        def _cuda_memory_state() -> dict[str, int]:
            if not torch.cuda.is_available():
                return {
                    "allocated_bytes": 0,
                    "reserved_bytes": 0,
                    "free_bytes": 0,
                    "device_total_bytes": 0,
                    "inactive_split_bytes": 0,
                }
            free_bytes, total_bytes = torch.cuda.mem_get_info()
            memory_stats = torch.cuda.memory_stats()
            return {
                "allocated_bytes": int(torch.cuda.memory_allocated()),
                "reserved_bytes": int(torch.cuda.memory_reserved()),
                "free_bytes": int(free_bytes),
                "device_total_bytes": int(total_bytes),
                "inactive_split_bytes": int(memory_stats.get("inactive_split_bytes.all.current", 0)),
            }

        def _recover_cuda_after_oom(self, baseline: dict[str, int]) -> dict[str, int | bool]:
            if not torch.cuda.is_available():
                return {
                    **self._cuda_memory_state(),
                    "baseline_allocated_bytes": int(baseline.get("allocated_bytes", 0)),
                    "active_delta_bytes": 0,
                    "cleanup_tolerance_bytes": 0,
                    "cleanup_recovered": True,
                    "cleanup_passes": 0,
                }

            after = self._cuda_memory_state()
            cleanup_passes = 0
            tolerance = max(64 * 2**20, int(baseline.get("allocated_bytes", 0) * 0.005))
            for cleanup_pass in range(1, 3):
                cleanup_passes = cleanup_pass
                with suppress(torch.OutOfMemoryError):
                    torch.cuda.synchronize()
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                after = self._cuda_memory_state()
                if after["allocated_bytes"] <= int(baseline.get("allocated_bytes", 0)) + tolerance:
                    break
            active_delta = max(0, after["allocated_bytes"] - int(baseline.get("allocated_bytes", 0)))
            return {
                **after,
                "baseline_allocated_bytes": int(baseline.get("allocated_bytes", 0)),
                "active_delta_bytes": active_delta,
                "cleanup_tolerance_bytes": tolerance,
                "cleanup_recovered": active_delta <= tolerance,
                "cleanup_passes": cleanup_passes,
            }

        def _write_static_safety_trees(self) -> None:
            if int(os.environ.get("RANK", "0")) != 0:
                return
            self._static_safety_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self._static_safety_path.with_suffix(f".json.{os.getpid()}.tmp")
            temporary.write_text(json.dumps(self._static_safety_trees.to_dict(), indent=2), encoding="utf-8")
            temporary.replace(self._static_safety_path)

        def _log_static_safety_event(self, event: str, **payload: Any) -> None:
            record = {
                "timestamp": time.time(),
                "rank": int(os.environ.get("RANK", "0")),
                "event": event,
                "global_step": int(self.state.global_step),
                **payload,
            }
            self._static_safety_events_path.parent.mkdir(parents=True, exist_ok=True)
            with self._static_safety_events_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=True) + "\n")

        def _write_adaptive_state(self) -> None:
            rank = int(os.environ.get("RANK", "0"))
            path = self._adaptive_output_dir / f"adaptive_batch_rank{rank}.json"
            payload = {
                "rank": rank,
                "global_step": self.state.global_step,
                **self.adaptive_controller.state_dict(),
            }
            path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        def adaptive_metrics(self) -> dict[str, Any]:
            return self.adaptive_controller.state_dict()

        def save_adaptive_state(self) -> None:
            self._write_adaptive_state()
            if self.adaptive_batch_config.mode == "static_bucket":
                self._write_static_safety_trees()

        def get_eval_dataloader(self, eval_dataset: Any = None) -> Any:
            macro_collator = self.data_collator
            if not isinstance(macro_collator, MacroBatchCollator):
                return super().get_eval_dataloader(eval_dataset)
            self.data_collator = macro_collator.collator
            try:
                return super().get_eval_dataloader(eval_dataset)
            finally:
                self.data_collator = macro_collator

        def get_train_dataloader(self) -> Any:
            if not self.adaptive_batch_config.balance_across_ranks:
                return super().get_train_dataloader()
            sequence_lengths, vision_tokens = self._load_or_estimate_train_costs()

            def make_sampler(lengths: Any, visions: Any) -> Any:
                if self.adaptive_batch_config.mode == "static_bucket":
                    return StaticBucketBatchSampler(
                        lengths,
                        per_rank_sample_target=self.adaptive_batch_config.logical_batch_size,
                        num_processes=max(int(self.args.world_size), 1),
                        seed=int(self.args.seed),
                        boundaries=self.adaptive_batch_config.length_bucket_boundaries,
                        vision_tokens=visions,
                        selected_boundary=self.adaptive_batch_config.length_bucket_filter,
                        vision_only=self.adaptive_batch_config.length_bucket_vision_only,
                        process_index=int(self.accelerator.process_index),
                        drop_last=bool(self.args.dataloader_drop_last),
                    )
                return CostBalancedBatchSampler(
                    lengths,
                    visions,
                    per_rank_sample_target=self.adaptive_batch_config.logical_batch_size,
                    num_processes=max(int(self.args.world_size), 1),
                    seed=int(self.args.seed),
                    micro_batch_size=self.adaptive_batch_config.initial_micro_batch_size,
                    vision_token_weight=self.adaptive_batch_config.vision_token_weight,
                    token_budget_per_rank=self.adaptive_controller.current_token_budget,
                    max_samples_per_rank=self.adaptive_batch_config.max_samples_per_rank,
                    planning_window_size=self.adaptive_batch_config.planning_window_size,
                    drop_last=bool(self.args.dataloader_drop_last),
                )

            batch_sampler = make_sampler(sequence_lengths, vision_tokens)
            self._adaptive_sampler = batch_sampler
            if self.adaptive_batch_config.mode == "static_bucket" and hasattr(
                self.data_collator.collator, "preprocess_epoch_in_memory"
            ):
                local_indices = sorted({index for batch in batch_sampler for index in batch})
                self.data_collator.collator.preprocess_epoch_in_memory(
                    self.train_dataset,
                    local_indices,
                    sequence_lengths,
                    vision_tokens,
                )
                if not self._adaptive_costs_exact:
                    sequence_lengths, vision_tokens = self._replace_estimates_with_preprocessed_costs(
                        local_indices,
                        vision_tokens,
                    )
                    batch_sampler = make_sampler(sequence_lengths, vision_tokens)
                    self._adaptive_sampler = batch_sampler
                    exact_local_indices = sorted({index for batch in batch_sampler for index in batch})
                    self.data_collator.collator.preprocess_epoch_in_memory(
                        self.train_dataset,
                        exact_local_indices,
                        sequence_lengths,
                        vision_tokens,
                    )
            dataloader_kwargs: dict[str, Any] = {
                "batch_sampler": batch_sampler,
                "collate_fn": self.data_collator,
                "num_workers": int(self.args.dataloader_num_workers),
                "pin_memory": bool(self.args.dataloader_pin_memory),
            }
            if self.args.dataloader_num_workers > 0:
                dataloader_kwargs.update(
                    prefetch_factor=int(self.args.dataloader_prefetch_factor),
                    persistent_workers=bool(self.args.dataloader_persistent_workers),
                    # The model and NCCL process group are already initialized when
                    # this loader is created. Forking here can deadlock workers that
                    # inherit the CUDA runtime, even when worker-side collation stays
                    # on CPU.
                    multiprocessing_context="spawn",
                )
            dataloader = torch.utils.data.DataLoader(self.train_dataset, **dataloader_kwargs)
            if self.adaptive_batch_config.mode == "static_bucket":
                return dataloader
            return self.accelerator.prepare(dataloader)

        def _static_bucket_training_step(self, model: Any, inputs: dict[str, Any]) -> Any:
            examples = list(inputs["examples"])
            sequence_lengths = [int(value) for value in inputs["sequence_lengths"]]
            vision_tokens = [int(value) for value in inputs["vision_tokens"]]
            bucket_max_length = int(inputs.pop("bucket_max_length", 0) or 0)
            expected_boundary, _ = self.adaptive_batch_config.length_bucket(max(sequence_lengths, default=0))
            if bucket_max_length and bucket_max_length != expected_boundary:
                raise RuntimeError(f"static bucket collator selected {bucket_max_length}, expected {expected_boundary}")
            bucket_max_length = expected_boundary
            model.train()
            if hasattr(self.optimizer, "train") and callable(self.optimizer.train):
                self.optimizer.train()
            self._initialize_static_gradient_transaction(model)
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()

            by_modality = {
                modality: [
                    index for index, value in enumerate(vision_tokens) if (value <= 0) == (modality == STATIC_TEXT)
                ]
                for modality in StaticSafetyTrees.modalities
            }
            decisions = {
                modality: self._static_safety_trees.decision(modality, bucket_max_length)
                for modality in StaticSafetyTrees.modalities
            }
            selected = {modality: int(decision["selected_bs"]) for modality, decision in decisions.items()}
            caps = dict(selected)
            self._log_static_safety_event(
                "macro_plan",
                padded_length=bucket_max_length,
                macro_samples=len(examples),
                adapters=[],
                text_samples=len(by_modality[STATIC_TEXT]),
                vision_samples=len(by_modality[STATIC_VISION]),
                decisions=decisions,
                trees=self._static_safety_trees.to_dict(),
            )
            pending: deque[tuple[list[int], str]] = deque()
            for modality in StaticSafetyTrees.modalities:
                indices = by_modality[modality]
                pending.extend((chunk, modality) for chunk in chunk_static_indices(indices, selected[modality]))

            local_tokens = 0
            local_loss_numerator = 0.0
            observations: list[dict[str, Any]] = []
            local_split_count = 0
            last_error: BaseException | None = None
            while self._control_max(int(bool(pending))):
                while pending and len(pending[0][0]) > caps[pending[0][1]]:
                    indices, modality = pending.popleft()
                    pieces = chunk_static_indices(indices, caps[modality])
                    pending.extendleft((piece, modality) for piece in reversed(pieces))
                work = pending.popleft() if pending else None
                indices = work[0] if work is not None else []
                modality = work[1] if work is not None else STATIC_TEXT
                rng_state = self._capture_rng_state() if work is not None else None
                if work is not None:
                    self._snapshot_static_gradients()

                cpu_batch = None
                token_count = 0
                local_fatal = 0
                local_record = None
                try:
                    if work is not None:
                        chunk_examples = [examples[index] for index in indices]
                        cpu_batch = self.data_collator.collator.collate_examples(
                            chunk_examples,
                            pad_to_length=(
                                bucket_max_length if self.adaptive_batch_config.pad_to_bucket_boundary else None
                            ),
                        )
                        token_count = supervised_token_count(cpu_batch)
                except BaseException as exc:
                    local_fatal = 1
                    last_error = exc
                    local_record = record_training_exception(
                        self._adaptive_output_dir,
                        exc,
                        stage="static_micro_batch_prepare",
                        context={
                            "global_step": int(self.state.global_step),
                            "modality": modality,
                            "adapter": "",
                            "chunk_size": len(indices),
                            "padded_length": bucket_max_length,
                        },
                        samples=[examples[index] for index in indices],
                        torch_module=torch,
                    )
                if self._control_max(local_fatal):
                    self._raise_coordinated_failure(
                        "A distributed rank failed while preparing a static micro batch",
                        local_error=last_error,
                        local_record=local_record,
                    )

                local_oom = 0
                local_cleanup_failed = 0
                oom_memory: dict[str, int] = {}
                attempt_memory = self._cuda_memory_state()
                device_batch = None
                loss = None
                loss_value = 0.0
                weighted_loss = None
                try:
                    if work is not None:
                        device_batch = self._prepare_inputs(cpu_batch)
                        with self.accelerator.no_sync(model):
                            with self.compute_loss_context_manager():
                                loss = self.compute_loss(model, device_batch)
                            weighted_loss = loss * token_count
                            self.accelerator.backward(weighted_loss)
                        loss_value = float(loss.detach().float().item())
                except torch.OutOfMemoryError as exc:
                    local_oom = 1
                    requested_bytes = oom_requested_bytes(exc)
                    if torch.cuda.is_available():
                        free_bytes, device_total_bytes = torch.cuda.mem_get_info()
                        oom_memory = {
                            "requested_bytes": requested_bytes,
                            "allocated_bytes": int(torch.cuda.memory_allocated()),
                            "reserved_bytes": int(torch.cuda.memory_reserved()),
                            "free_bytes": int(free_bytes),
                            "device_total_bytes": int(device_total_bytes),
                        }
                    last_error = detach_exception_traceback(exc)
                except BaseException as exc:
                    local_fatal = 1
                    last_error = exc
                    local_record = record_training_exception(
                        self._adaptive_output_dir,
                        exc,
                        stage="static_micro_batch_forward_backward",
                        context={
                            "global_step": int(self.state.global_step),
                            "modality": modality,
                            "adapter": "",
                            "chunk_size": len(indices),
                            "padded_length": bucket_max_length,
                        },
                        samples=[examples[index] for index in indices],
                        torch_module=torch,
                    )
                finally:
                    del loss, weighted_loss, device_batch, cpu_batch
                status = self._control_max(2 if local_fatal else local_oom)
                if status == 2:
                    self._raise_coordinated_failure(
                        "A distributed rank failed during static forward/backward",
                        local_error=last_error,
                        local_record=local_record,
                    )

                if work is not None and not local_oom:
                    local_tokens += token_count
                    local_loss_numerator += loss_value * token_count
                    if os.environ.get("CLINMAIA_BATCH_TRACE") == "1":
                        print(
                            f"[batch-trace][rank={os.environ.get('RANK', '0')}] "
                            f"static micro loss={loss_value:.4f} tokens={token_count} "
                            f"chunk={len(indices)} step={self.state.global_step}",
                            flush=True,
                        )
                    observations.append(
                        {
                            "modality": modality,
                            "adapter": "",
                            "padded_length": bucket_max_length,
                            "batch_size": len(indices),
                            "oom": False,
                            "step": int(self.state.global_step),
                        }
                    )
                if local_oom:
                    self._restore_static_gradients()
                    if rng_state is not None:
                        self._restore_rng_state(rng_state)
                    cleanup_memory = self._recover_cuda_after_oom(attempt_memory)
                    requested_bytes = int(oom_memory.get("requested_bytes", 0))
                    observations.append(
                        {
                            "modality": modality,
                            "adapter": "",
                            "padded_length": bucket_max_length,
                            "batch_size": len(indices),
                            "oom": True,
                            "requested_bytes": requested_bytes,
                            "step": int(self.state.global_step),
                        }
                    )
                    if len(indices) == 1:
                        local_record = record_training_exception(
                            self._adaptive_output_dir,
                            last_error or RuntimeError("unknown CUDA OOM"),
                            stage="static_micro_batch_oom_bs1",
                            context={
                                "global_step": int(self.state.global_step),
                                "modality": modality,
                                "adapter": "",
                                "padded_length": bucket_max_length,
                                "requested_bytes": requested_bytes,
                            },
                            samples=[examples[indices[0]]],
                            torch_module=torch,
                        )
                    else:
                        left, right = split_static_indices(indices)
                        pending.appendleft((right, modality))
                        pending.appendleft((left, modality))
                        local_split_count += 1
                    self._log_static_safety_event(
                        "micro_oom",
                        modality=modality,
                        padded_length=bucket_max_length,
                        failed_bs=len(indices),
                        split_sizes=([len(left), len(right)] if len(indices) > 1 else []),
                        text_cap_before=caps[STATIC_TEXT],
                        vision_cap_before=caps[STATIC_VISION],
                        pending_micro_batches=len(pending),
                        retained_gradient_buffers=len(self._static_gradient_backups),
                        sample_indices=indices,
                        cleanup=cleanup_memory,
                        **oom_memory,
                    )
                    print(
                        f"[static-safety][rank={os.environ.get('RANK', '0')}] OOM "
                        f"step={self.state.global_step} modality={modality} "
                        f"length={bucket_max_length} failed_bs={len(indices)} "
                        f"split={([len(left), len(right)] if len(indices) > 1 else [])} "
                        f"requested={requested_bytes / 2**30:.2f}GiB "
                        f"allocated={oom_memory.get('allocated_bytes', 0) / 2**30:.2f}GiB "
                        f"reserved={oom_memory.get('reserved_bytes', 0) / 2**30:.2f}GiB "
                        f"free={oom_memory.get('free_bytes', 0) / 2**30:.2f}GiB "
                        f"cleanup_allocated={cleanup_memory['allocated_bytes'] / 2**30:.2f}GiB "
                        f"cleanup_reserved={cleanup_memory['reserved_bytes'] / 2**30:.2f}GiB "
                        f"cleanup_recovered={cleanup_memory['cleanup_recovered']}",
                        flush=True,
                    )

                    local_cleanup_failed = int(not cleanup_memory["cleanup_recovered"])
                    if local_cleanup_failed:
                        local_record = record_training_exception(
                            self._adaptive_output_dir,
                            RuntimeError("CUDA active memory did not return to the pre-attempt baseline after OOM"),
                            stage="static_micro_batch_oom_cleanup",
                            context={
                                "global_step": int(self.state.global_step),
                                "modality": modality,
                                "padded_length": bucket_max_length,
                                "failed_bs": len(indices),
                                "attempt_memory": attempt_memory,
                                "oom_memory": oom_memory,
                                "cleanup_memory": cleanup_memory,
                            },
                            samples=[examples[index] for index in indices],
                            torch_module=torch,
                        )

                if status == 1:
                    if self._control_max(local_cleanup_failed):
                        self._raise_coordinated_failure(
                            "CUDA memory cleanup failed after static micro-batch OOM",
                            local_error=last_error,
                            local_record=local_record,
                        )

                    if self._control_max(int(local_oom and len(indices) == 1)):
                        self._raise_coordinated_failure(
                            "Static micro-batching OOM at batch size 1",
                            local_error=last_error,
                            local_record=local_record,
                        )

                    sentinel = len(examples) + 1
                    local_text_cap = sentinel
                    local_vision_cap = sentinel
                    if local_oom and len(indices) > 1:
                        split_cap = (len(indices) + 1) // 2
                        if modality == STATIC_TEXT:
                            local_text_cap = split_cap
                            local_vision_cap = split_cap
                        else:
                            local_vision_cap = split_cap
                    global_text_cap = self._control_min(local_text_cap)
                    global_vision_cap = self._control_min(local_vision_cap)
                    if global_text_cap < sentinel:
                        caps[STATIC_TEXT] = min(caps[STATIC_TEXT], global_text_cap)
                        caps[STATIC_VISION] = min(caps[STATIC_VISION], global_text_cap)
                    if global_vision_cap < sentinel:
                        caps[STATIC_VISION] = min(caps[STATIC_VISION], global_vision_cap)

            global_tokens = int(self._control_sum(local_tokens, dtype=torch.int64))
            self._sync_trainable_gradients(model, max(global_tokens, 1))
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                peak_allocated = int(torch.cuda.max_memory_allocated())
                peak_reserved = int(torch.cuda.max_memory_reserved())
            else:
                peak_allocated = peak_reserved = 0
            for item in observations:
                if not item["oom"]:
                    item["peak_allocated"] = peak_allocated
                    item["peak_reserved"] = peak_reserved
            gathered = self._control_all_gather_object(observations)
            trees_before_update = self._static_safety_trees.to_dict()
            self._static_safety_trees.update([item for rank_items in gathered for item in rank_items])
            self._write_static_safety_trees()
            self._log_static_safety_event(
                "macro_tree_update",
                padded_length=bucket_max_length,
                selected=selected,
                final_caps=caps,
                local_split_count=local_split_count,
                gathered_observations=gathered,
                trees_before=trees_before_update,
                trees_after=self._static_safety_trees.to_dict(),
                peak_allocated_bytes=peak_allocated,
                peak_reserved_bytes=peak_reserved,
            )
            self.adaptive_controller.micro_batch_size = min(selected.values())
            total_bytes = (
                int(torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory)
                if torch.cuda.is_available()
                else 1
            )
            self.adaptive_controller.record_success(
                step=self.state.global_step,
                peak_allocated_bytes=peak_allocated,
                peak_reserved_bytes=peak_reserved,
                total_bytes=total_bytes,
                retry=local_split_count,
                max_sequence_length=bucket_max_length,
                padded_tokens=max(selected.values()) * bucket_max_length,
                vision_tokens=sum(vision_tokens),
            )
            global_loss_numerator = float(self._control_sum(local_loss_numerator, dtype=torch.float64))
            if self.state.global_step % max(int(self.args.logging_steps), 1) == 0:
                print(
                    f"[static-safety][rank={os.environ.get('RANK', '0')}] step={self.state.global_step} "
                    f"length={bucket_max_length} selected_text={selected[STATIC_TEXT]} "
                    f"selected_vision={selected[STATIC_VISION]} final_text_cap={caps[STATIC_TEXT]} "
                    f"final_vision_cap={caps[STATIC_VISION]} splits={local_split_count} "
                    f"peak_allocated={peak_allocated / 2**30:.2f}GiB "
                    f"peak_reserved={peak_reserved / 2**30:.2f}GiB",
                    flush=True,
                )
            return torch.tensor(global_loss_numerator / max(global_tokens, 1), device=self.args.device)

        def training_step(
            self,
            model: Any,
            inputs: dict[str, Any],
            num_items_in_batch: Any = None,
        ) -> Any:
            _batch_trace(f"training_step enter global_step={self.state.global_step}")
            if not self.adaptive_batch_config.enabled:
                return super().training_step(model, inputs, num_items_in_batch)
            if self.adaptive_batch_config.mode == "static_bucket":
                return self._static_bucket_training_step(model, inputs)
            examples = list(inputs["examples"])
            sequence_lengths = [int(value) for value in inputs["sequence_lengths"]]
            vision_tokens = [int(value) for value in inputs["vision_tokens"]]
            prefetched_batch = inputs.pop("prepared_batch", None)
            inputs.pop("bucket_max_length", None)
            batch_size = len(examples)
            total_bytes = (
                int(torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory)
                if torch.cuda.is_available()
                else 1
            )
            selected_micro_batch = self.adaptive_controller.select_micro_batch(
                sequence_lengths,
                vision_tokens,
                total_bytes=total_bytes,
            )
            _batch_trace(f"training_step selected_micro_batch={selected_micro_batch}")
            self.adaptive_controller.micro_batch_size = self._control_min(selected_micro_batch)
            _batch_trace(f"training_step synchronized_micro_batch={self.adaptive_controller.micro_batch_size}")
            model.train()
            if hasattr(self.optimizer, "train") and callable(self.optimizer.train):
                self.optimizer.train()

            last_error: BaseException | None = None
            for retry in range(self.adaptive_batch_config.max_retries + 1):
                rng_state = self._capture_rng_state()
                model.zero_grad(set_to_none=True)
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                token_budget_mode = self.adaptive_controller.current_token_budget > 0
                if token_budget_mode and retry == 0 and self.adaptive_controller.micro_batch_size >= batch_size:
                    local_slot_count = 1
                else:
                    local_slot_count = math.ceil(batch_size / self.adaptive_controller.micro_batch_size)
                slot_count = self._control_max(local_slot_count)
                if slot_count == 1:
                    chunk_indices = [list(range(batch_size))]
                else:
                    chunk_indices = balanced_micro_batch_indices(
                        sequence_lengths,
                        vision_tokens,
                        slot_count=slot_count,
                        max_micro_batch_size=self.adaptive_controller.micro_batch_size,
                        vision_token_weight=self.adaptive_batch_config.vision_token_weight,
                    )
                chunk_costs = [
                    planned_micro_batch_compute(
                        indices,
                        sequence_lengths,
                        vision_tokens,
                        micro_batch_size=max(len(indices), 1),
                        vision_token_weight=self.adaptive_batch_config.vision_token_weight,
                    )
                    for indices in chunk_indices
                ]
                planned_compute = sum(chunk_costs)
                _batch_trace(f"attempt retry={retry} planned_compute={planned_compute:.0f} slots={slot_count}")
                global_planned_compute = self._control_max(math.ceil(planned_compute))
                _batch_trace(f"attempt retry={retry} global_planned_compute={global_planned_compute}")
                max_sequence_length = max(
                    (max((sequence_lengths[index] for index in indices), default=0) for indices in chunk_indices),
                    default=0,
                )
                padded_tokens = max(
                    (
                        len(indices) * max((sequence_lengths[index] for index in indices), default=0)
                        for indices in chunk_indices
                    ),
                    default=0,
                )
                attempt_vision_tokens = max(
                    (sum(vision_tokens[index] for index in indices) for indices in chunk_indices),
                    default=0,
                )
                calibrate = self.adaptive_batch_config.online_vision_weight and torch.cuda.is_available()
                step_text_total = 0
                step_vision_total = 0
                attempt_started_at = None
                if calibrate:
                    for indices in chunk_indices:
                        if not indices:
                            continue
                        step_text_total += len(indices) * max((sequence_lengths[index] for index in indices), default=0)
                        step_vision_total += sum(vision_tokens[index] for index in indices)
                    torch.cuda.synchronize()
                    attempt_started_at = time.perf_counter()
                prepared: list[tuple[dict[str, Any] | None, int]] = []
                local_fatal = 0
                local_record = None
                try:
                    for indices in chunk_indices:
                        if not indices:
                            prepared.append((None, 0))
                            continue
                        if prefetched_batch is not None and retry == 0 and slot_count == 1:
                            batch = prefetched_batch
                            prefetched_batch = None
                        else:
                            chunk_examples = [examples[index] for index in indices]
                            batch = self.data_collator.collator(chunk_examples)
                        token_count = supervised_token_count(batch)
                        prepared.append((batch, token_count))
                except BaseException as exc:  # Coordinate preprocessing failures before any rank enters collectives.
                    local_fatal = 1
                    last_error = exc
                    local_record = record_training_exception(
                        self._adaptive_output_dir,
                        exc,
                        stage="adaptive_macro_batch_prepare",
                        context={
                            "global_step": int(self.state.global_step),
                            "retry": retry,
                            "batch_size": batch_size,
                            "micro_batch_size": self.adaptive_controller.micro_batch_size,
                            "slot_count": slot_count,
                            "chunk_sizes": [len(indices) for indices in chunk_indices],
                            "sequence_lengths": sequence_lengths,
                            "vision_tokens": vision_tokens,
                        },
                        samples=examples,
                        torch_module=torch,
                    )
                if self._control_max(local_fatal):
                    self._raise_coordinated_failure(
                        "A distributed rank failed while preparing an adaptive macro batch",
                        local_error=last_error,
                        local_record=local_record,
                    )

                local_tokens = sum(token_count for _, token_count in prepared)
                global_tokens = int(self._control_sum(local_tokens, dtype=torch.int64))
                local_loss_numerator = 0.0
                attempt_oom = False
                local_attempt_oom = False
                attempt_memory = self._cuda_memory_state()
                for slot in range(slot_count):
                    local_oom = 0
                    local_fatal = 0
                    local_record = None
                    device_batch = None
                    loss = None
                    weighted_loss = None
                    try:
                        if slot < len(prepared) and prepared[slot][0] is not None:
                            cpu_batch, token_count = prepared[slot]
                            device_batch = self._prepare_inputs(cpu_batch)
                            with self.accelerator.no_sync(model):
                                with self.compute_loss_context_manager():
                                    loss = self.compute_loss(model, device_batch)
                                weighted_loss = loss * token_count
                                self.accelerator.backward(weighted_loss)
                            local_loss_numerator += float(loss.detach().float().item()) * token_count
                    except torch.OutOfMemoryError as exc:
                        local_oom = 1
                        local_attempt_oom = True
                        last_error = detach_exception_traceback(exc)
                    except BaseException as exc:
                        local_fatal = 1
                        last_error = exc
                        slot_samples = (
                            [examples[index] for index in chunk_indices[slot]] if slot < len(chunk_indices) else []
                        )
                        local_record = record_training_exception(
                            self._adaptive_output_dir,
                            exc,
                            stage="adaptive_forward_backward",
                            context={
                                "global_step": int(self.state.global_step),
                                "retry": retry,
                                "slot": slot,
                                "slot_count": slot_count,
                                "batch_size": batch_size,
                                "micro_batch_size": self.adaptive_controller.micro_batch_size,
                                "chunk_size": len(slot_samples),
                                "max_sequence_length": max_sequence_length,
                                "padded_tokens": padded_tokens,
                                "vision_tokens": attempt_vision_tokens,
                            },
                            samples=slot_samples,
                            torch_module=torch,
                        )
                    finally:
                        del loss, weighted_loss
                        del device_batch
                    status = self._control_max(2 if local_fatal else local_oom)
                    if status == 2:
                        self._raise_coordinated_failure(
                            "A distributed rank failed during adaptive forward/backward",
                            local_error=last_error,
                            local_record=local_record,
                        )
                    if status == 1:
                        attempt_oom = True
                        break

                del prepared
                if attempt_oom:
                    model.zero_grad(set_to_none=True)
                    self._restore_rng_state(rng_state)
                    cleanup_memory = self._recover_cuda_after_oom(attempt_memory)
                    self._log_static_safety_event(
                        "adaptive_oom_cleanup",
                        retry=retry,
                        micro_batch_size=self.adaptive_controller.micro_batch_size,
                        cleanup=cleanup_memory,
                    )
                    local_cleanup_failed = int(not cleanup_memory["cleanup_recovered"])
                    if self._control_max(local_cleanup_failed):
                        local_record = None
                        if local_cleanup_failed:
                            local_record = record_training_exception(
                                self._adaptive_output_dir,
                                RuntimeError("CUDA active memory did not return to the pre-attempt baseline after OOM"),
                                stage="adaptive_oom_cleanup",
                                context={
                                    "global_step": int(self.state.global_step),
                                    "retry": retry,
                                    "micro_batch_size": self.adaptive_controller.micro_batch_size,
                                    "attempt_memory": attempt_memory,
                                    "cleanup_memory": cleanup_memory,
                                },
                                samples=examples,
                                torch_module=torch,
                            )
                        self._raise_coordinated_failure(
                            "CUDA memory cleanup failed after adaptive OOM",
                            local_error=last_error,
                            local_record=local_record,
                        )
                    if local_attempt_oom:
                        self.adaptive_controller.record_oom(
                            step=self.state.global_step,
                            retry=retry,
                            max_sequence_length=max_sequence_length,
                            padded_tokens=padded_tokens,
                            vision_tokens=attempt_vision_tokens,
                        )
                    self.adaptive_controller.micro_batch_size = self._control_min(
                        self.adaptive_controller.micro_batch_size
                    )
                    new_token_budget = self.adaptive_controller.update_token_budget_oom(
                        failed_compute=float(global_planned_compute)
                    )
                    if new_token_budget is not None and isinstance(self._adaptive_sampler, CostBalancedBatchSampler):
                        self._adaptive_sampler.set_token_budget(new_token_budget)
                    print(
                        f"[adaptive][rank={os.environ.get('RANK', '0')}] global_oom step={self.state.global_step} "
                        f"retry={retry} next_micro_batch={self.adaptive_controller.micro_batch_size} "
                        f"next_token_budget={self.adaptive_controller.current_token_budget} "
                        f"cleanup_allocated={cleanup_memory['allocated_bytes'] / 2**30:.2f}GiB "
                        f"cleanup_reserved={cleanup_memory['reserved_bytes'] / 2**30:.2f}GiB "
                        f"cleanup_recovered={cleanup_memory['cleanup_recovered']}",
                        flush=True,
                    )
                    local_exhausted = int(retry >= self.adaptive_batch_config.max_retries)
                    if self._control_max(local_exhausted):
                        raise RuntimeError("Adaptive micro-batching exhausted OOM retries") from last_error
                    continue

                compute_ms = None
                if calibrate and attempt_started_at is not None:
                    torch.cuda.synchronize()
                    compute_ms = (time.perf_counter() - attempt_started_at) * 1000.0
                self._sync_trainable_gradients(model, max(global_tokens, 1))
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    peak_allocated = int(torch.cuda.max_memory_allocated())
                    peak_reserved = int(torch.cuda.max_memory_reserved())
                else:
                    peak_allocated = peak_reserved = 0
                self.adaptive_controller.record_success(
                    step=self.state.global_step,
                    peak_allocated_bytes=peak_allocated,
                    peak_reserved_bytes=peak_reserved,
                    total_bytes=total_bytes,
                    retry=retry,
                    max_sequence_length=max_sequence_length,
                    padded_tokens=padded_tokens,
                    vision_tokens=attempt_vision_tokens,
                )
                global_peak_allocated = self._control_max(peak_allocated)
                new_token_budget = self.adaptive_controller.update_token_budget_success(
                    planned_compute=float(global_planned_compute),
                    utilization=global_peak_allocated / max(total_bytes, 1),
                )
                if new_token_budget is not None and isinstance(self._adaptive_sampler, CostBalancedBatchSampler):
                    self._adaptive_sampler.set_token_budget(new_token_budget)
                if calibrate and compute_ms is not None:
                    self.adaptive_controller.record_compute_time(
                        text_tokens=int(step_text_total),
                        vision_tokens=int(step_vision_total),
                        compute_ms=compute_ms,
                    )
                    if self.state.global_step % self.adaptive_batch_config.online_vision_weight_interval == 0:
                        self._refresh_vision_weight()
                global_loss_numerator = float(self._control_sum(local_loss_numerator, dtype=torch.float64))
                if self.state.global_step % max(int(self.args.logging_steps), 1) == 0:
                    state = self.adaptive_controller.state_dict()
                    print(
                        f"[adaptive][rank={os.environ.get('RANK', '0')}] step={self.state.global_step} "
                        f"micro_batch={state['micro_batch_size']} "
                        f"macro_samples={batch_size} slots={slot_count} "
                        f"planned_compute={planned_compute:.0f} "
                        f"max_seq_len={max_sequence_length} padded_tokens={padded_tokens} "
                        f"vision_tokens={attempt_vision_tokens} "
                        f"token_budget={state['token_budget_per_rank']} "
                        f"peak_allocated={peak_allocated / 2**30:.2f}GiB "
                        f"peak_reserved={peak_reserved / 2**30:.2f}GiB "
                        f"utilization={peak_allocated / max(total_bytes, 1):.3f} "
                        f"recent_oom_rate={state['recent_oom_rate']:.4f}",
                        flush=True,
                    )
                    self._write_adaptive_state()
                return torch.tensor(global_loss_numerator / max(global_tokens, 1), device=self.args.device)

            raise RuntimeError("Adaptive micro-batching failed without completing an optimizer step") from last_error

    return AdaptiveMicroBatchTrainer

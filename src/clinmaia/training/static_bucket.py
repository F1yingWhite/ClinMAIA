"""Static length-bucket training for high-memory accelerators."""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import random
import re
from collections import deque
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class StaticBucketConfig:
    enabled: bool = False
    distributed: bool = False
    logical_batch_size: int = 16
    batch_order: str = "round_robin"
    length_bucket_boundaries: tuple[int, ...] = (512, 1024, 2048, 4096, 8192)
    length_bucket_micro_batch_sizes: tuple[int, ...] = (16, 8, 4, 2, 1)
    safety_probe_ratio: float = 0.75
    pad_to_bucket_boundary: bool = True
    cost_cache_path: str = ""
    cost_estimation_batch_size: int = 512
    safety_cache_path: str = ""
    safety_cache_sha256: str = ""

    @classmethod
    def from_mapping(cls, value: dict[str, Any] | None) -> StaticBucketConfig:
        raw = dict(value or {})
        for key in ("length_bucket_boundaries", "length_bucket_micro_batch_sizes"):
            if key in raw:
                raw[key] = tuple(int(item) for item in raw[key])
        unknown = sorted(set(raw) - set(cls.__dataclass_fields__))
        if unknown:
            raise ValueError(f"Unknown static_bucket settings: {', '.join(unknown)}")
        config = cls(**raw)
        config.validate()
        return config

    def validate(self) -> None:
        if self.batch_order not in {"round_robin", "shuffled"}:
            raise ValueError("static_bucket.batch_order must be round_robin or shuffled")
        if self.logical_batch_size < 1:
            raise ValueError("static_bucket.logical_batch_size must be positive")
        if not self.length_bucket_boundaries:
            raise ValueError("static_bucket.length_bucket_boundaries must not be empty")
        if tuple(sorted(set(self.length_bucket_boundaries))) != self.length_bucket_boundaries:
            raise ValueError("static_bucket.length_bucket_boundaries must be strictly increasing")
        if len(self.length_bucket_boundaries) != len(self.length_bucket_micro_batch_sizes):
            raise ValueError("every static length bucket must have one micro-batch size")
        if any(size < 1 or size > self.logical_batch_size for size in self.length_bucket_micro_batch_sizes):
            raise ValueError("static bucket micro-batch sizes must be within the logical batch size")
        if not 0 < self.safety_probe_ratio < 1:
            raise ValueError("static_bucket.safety_probe_ratio must be between zero and one")
        if self.cost_estimation_batch_size < 1:
            raise ValueError("static_bucket.cost_estimation_batch_size must be positive")
        if bool(self.safety_cache_path) != bool(self.safety_cache_sha256):
            raise ValueError("static_bucket safety cache path and SHA-256 must be configured together")
        if self.safety_cache_sha256 and not re.fullmatch(r"[0-9a-f]{64}", self.safety_cache_sha256):
            raise ValueError("static_bucket.safety_cache_sha256 must be a lowercase SHA-256 digest")
        if self.distributed and not self.cost_cache_path.strip():
            raise ValueError("distributed static bucket training requires a shared cost_cache_path")

    def bucket(self, sequence_length: int) -> tuple[int, int]:
        for boundary, size in zip(
            self.length_bucket_boundaries,
            self.length_bucket_micro_batch_sizes,
            strict=True,
        ):
            if sequence_length <= boundary:
                return boundary, size
        return self.length_bucket_boundaries[-1], self.length_bucket_micro_batch_sizes[-1]


@dataclass
class SafetyNode:
    padded_length: int
    initial_batch_size: int
    successful_batch_sizes: list[int] = field(default_factory=list)
    failed_batch_size: int | None = None
    success_count: int = 0
    oom_count: int = 0
    peak_allocated_bytes: int = 0
    peak_reserved_bytes: int = 0
    last_updated_step: int = -1

    @property
    def safe_batch_size(self) -> int | None:
        candidates = [
            size
            for size in self.successful_batch_sizes
            if self.failed_batch_size is None or size < self.failed_batch_size
        ]
        return max(candidates, default=None)

    def record_success(self, batch_size: int, *, step: int, peak_allocated: int, peak_reserved: int) -> None:
        if batch_size not in self.successful_batch_sizes:
            self.successful_batch_sizes.append(batch_size)
            self.successful_batch_sizes.sort()
        self.success_count += 1
        self.peak_allocated_bytes = max(self.peak_allocated_bytes, peak_allocated)
        self.peak_reserved_bytes = max(self.peak_reserved_bytes, peak_reserved)
        self.last_updated_step = max(self.last_updated_step, step)

    def record_oom(self, batch_size: int, *, step: int) -> None:
        self.failed_batch_size = (
            batch_size if self.failed_batch_size is None else min(self.failed_batch_size, batch_size)
        )
        self.successful_batch_sizes = [size for size in self.successful_batch_sizes if size < batch_size]
        self.oom_count += 1
        self.last_updated_step = max(self.last_updated_step, step)


class SafetyFrontier:
    """Empirical safe micro-batch frontier indexed by padded token length."""

    def __init__(self, config: StaticBucketConfig) -> None:
        self.boundaries = config.length_bucket_boundaries
        self.initial_sizes = config.length_bucket_micro_batch_sizes
        self.probe_ratio = config.safety_probe_ratio
        self.nodes = {
            boundary: SafetyNode(boundary, size)
            for boundary, size in zip(self.boundaries, self.initial_sizes, strict=True)
        }

    def _safe_bound(self, boundary: int) -> int | None:
        values = [
            node.safe_batch_size
            for length, node in self.nodes.items()
            if length >= boundary and node.safe_batch_size is not None
        ]
        return max(values, default=None)

    def _failed_bound(self, boundary: int) -> int | None:
        values = [
            node.failed_batch_size
            for length, node in self.nodes.items()
            if length <= boundary and node.failed_batch_size is not None
        ]
        return min(values, default=None)

    def select(self, boundary: int) -> int:
        node = self.nodes[boundary]
        safe = self._safe_bound(boundary)
        failed = self._failed_bound(boundary)
        if failed is None:
            return node.initial_batch_size
        if safe is None:
            return max(1, min(node.initial_batch_size, failed - 1))
        if failed - safe <= 2:
            return safe
        candidate = math.floor(safe + self.probe_ratio * (failed - safe))
        if candidate > 1:
            candidate -= candidate % 2
        return max(safe, min(node.initial_batch_size, candidate, failed - 1))

    def update(
        self,
        boundary: int,
        observations: Sequence[tuple[int, bool]],
        *,
        step: int,
        peak_allocated: int,
        peak_reserved: int,
    ) -> None:
        failed_sizes = {size for size, oom in observations if oom}
        node = self.nodes[boundary]
        for batch_size, oom in sorted(observations, key=lambda item: (not item[1], item[0])):
            if oom:
                node.record_oom(batch_size, step=step)
            elif batch_size not in failed_sizes:
                node.record_success(
                    batch_size,
                    step=step,
                    peak_allocated=peak_allocated,
                    peak_reserved=peak_reserved,
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "boundaries": list(self.boundaries),
            "initial_sizes": list(self.initial_sizes),
            "probe_ratio": self.probe_ratio,
            "nodes": {str(boundary): asdict(node) for boundary, node in self.nodes.items()},
        }

    @classmethod
    def from_dict(cls, config: StaticBucketConfig, payload: dict[str, Any]) -> SafetyFrontier:
        frontier = cls(config)
        if (
            payload.get("schema_version") != 1
            or tuple(payload.get("boundaries", ())) != frontier.boundaries
            or tuple(payload.get("initial_sizes", ())) != frontier.initial_sizes
            or float(payload.get("probe_ratio", -1)) != frontier.probe_ratio
        ):
            raise ValueError("persisted static safety frontier does not match the current config")
        nodes = payload.get("nodes")
        if not isinstance(nodes, dict):
            raise ValueError("persisted static safety frontier has no nodes")
        frontier.nodes = {boundary: SafetyNode(**nodes[str(boundary)]) for boundary in frontier.boundaries}
        return frontier


class StaticBucketBatchSampler:
    """Yield rank-balanced, length-homogeneous logical batches."""

    batch_size = None

    def __init__(
        self,
        lengths: Sequence[int],
        *,
        logical_batch_size: int,
        boundaries: Sequence[int],
        seed: int,
        drop_last: bool = False,
        rank: int = 0,
        world_size: int = 1,
        batch_order: str = "round_robin",
    ) -> None:
        self.lengths = lengths
        self.logical_batch_size = logical_batch_size
        self.boundaries = tuple(boundaries)
        self.seed = seed
        self.drop_last = drop_last
        self.rank = int(rank)
        self.world_size = int(world_size)
        if batch_order not in {"round_robin", "shuffled"}:
            raise ValueError("static bucket batch_order must be round_robin or shuffled")
        self.batch_order = batch_order
        if self.world_size < 1 or not 0 <= self.rank < self.world_size:
            raise ValueError("static bucket rank/world_size is invalid")
        self.epoch = 0
        self.sampler = self

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _boundary(self, length: int) -> int:
        return next((value for value in self.boundaries if length <= value), self.boundaries[-1])

    def _buckets(self) -> dict[int, list[int]]:
        buckets: dict[int, list[int]] = {boundary: [] for boundary in self.boundaries}
        for index, length in enumerate(self.lengths):
            buckets[self._boundary(int(length))].append(index)
        return buckets

    def __len__(self) -> int:
        global_batch_size = self.logical_batch_size * self.world_size
        if self.drop_last:
            return sum(len(indices) // global_batch_size for indices in self._buckets().values())
        return sum(math.ceil(len(indices) / global_batch_size) for indices in self._buckets().values())

    def _rank_batches(self, indices: list[int]) -> list[list[int]]:
        local_size = len(indices) // self.world_size
        if local_size < 1 or local_size * self.world_size != len(indices):
            raise RuntimeError("distributed static bucket batch cannot be split evenly")
        rank_batches: list[list[int]] = [[] for _ in range(self.world_size)]
        rank_costs = [0 for _ in range(self.world_size)]
        for index in sorted(indices, key=lambda item: int(self.lengths[item]), reverse=True):
            candidates = [rank for rank in range(self.world_size) if len(rank_batches[rank]) < local_size]
            selected_rank = min(candidates, key=lambda rank: (rank_costs[rank], len(rank_batches[rank]), rank))
            rank_batches[selected_rank].append(index)
            rank_costs[selected_rank] += int(self.lengths[index])
        return rank_batches

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(self.seed + self.epoch)
        batches: dict[int, deque[list[int]]] = {}
        global_batch_size = self.logical_batch_size * self.world_size
        for boundary, indices in self._buckets().items():
            rng.shuffle(indices)
            chunks = [indices[start : start + global_batch_size] for start in range(0, len(indices), global_batch_size)]
            remainder: list[int] | None = None
            if chunks and len(chunks[-1]) < global_batch_size:
                if self.drop_last:
                    chunks.pop()
                else:
                    remainder = chunks.pop()
            rng.shuffle(chunks)
            if remainder is not None:
                target_size = math.ceil(len(remainder) / self.world_size) * self.world_size
                fill_pool = indices or remainder
                while len(remainder) < target_size:
                    remainder.append(fill_pool[len(remainder) % len(fill_pool)])
                chunks.append(remainder)
            batches[boundary] = deque(self._rank_batches(chunk)[self.rank] for chunk in chunks)
        if self.batch_order == "shuffled":
            # Both ranks use the same RNG and bucket counts, so their schedules
            # agree while each logical batch remains length-homogeneous.
            schedule = [boundary for boundary in self.boundaries for _ in batches[boundary]]
            rng.shuffle(schedule)
            for boundary in schedule:
                yield batches[boundary].popleft()
            return
        pending = True
        while pending:
            pending = False
            for boundary in self.boundaries:
                if batches[boundary]:
                    pending = True
                    yield batches[boundary].popleft()


@dataclass
class MacroBatchCollator:
    collator: Any
    boundaries: tuple[int, ...]

    def __call__(self, examples: list[dict[str, Any]]) -> dict[str, Any]:
        cached_lengths = [example.get("__token_length") for example in examples]
        cached_int_lengths = [value for value in cached_lengths if isinstance(value, int)]
        lengths = (
            cached_int_lengths
            if cached_lengths and len(cached_int_lengths) == len(cached_lengths)
            else self.collator.estimate_lengths(examples)
        )
        order = sorted(range(len(examples)), key=lengths.__getitem__)
        ordered_examples = [examples[index] for index in order]
        ordered_lengths = [lengths[index] for index in order]
        longest = max(ordered_lengths, default=0)
        boundary = next((value for value in self.boundaries if longest <= value), self.boundaries[-1])
        if any(
            next((value for value in self.boundaries if length <= value), self.boundaries[-1]) != boundary
            for length in lengths
        ):
            raise RuntimeError("static bucket sampler mixed token-length buckets")
        return {
            "examples": ordered_examples,
            "sequence_lengths": ordered_lengths,
            "bucket_max_length": boundary,
        }


def _chunk(indices: Sequence[int], size: int) -> list[list[int]]:
    return [list(indices[start : start + size]) for start in range(0, len(indices), size)]


def _oom_requested_bytes(exc: BaseException) -> int:
    match = re.search(r"Tried to allocate ([0-9.]+) (KiB|MiB|GiB)", str(exc))
    if match is None:
        return 0
    multiplier = {"KiB": 2**10, "MiB": 2**20, "GiB": 2**30}[match.group(2)]
    return int(float(match.group(1)) * multiplier)


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def epoch_aware_dataloader(torch: Any, dataset: Any, **kwargs: Any) -> Any:
    loader = torch.utils.data.DataLoader(dataset, **kwargs)
    # Trainer calls set_epoch on its dataloader, not on an arbitrary nested
    # batch sampler. Forward it explicitly for this unwrapped loader.
    loader.set_epoch = loader.batch_sampler.set_epoch
    return loader


def create_static_bucket_trainer_class(base_trainer: Any, torch_module: Any) -> Any:
    """Create a Trainer subclass that owns micro-batch gradient accumulation."""

    torch = torch_module

    class StaticBucketTrainer(base_trainer):
        def __init__(
            self,
            *args: Any,
            static_bucket_config: StaticBucketConfig,
            resume_topology: dict[str, int] | None = None,
            **kwargs: Any,
        ) -> None:
            self.static_bucket_config = static_bucket_config
            self.resume_topology = resume_topology
            self._static_output_dir = Path(kwargs["args"].output_dir)
            self._lengths: Any = None
            self._gradient_parameters: list[Any] = []
            self._gradient_backups: list[Any] = []
            self._frontier_path = self._static_output_dir / "static_bucket_safety.json"
            self._events_path = self._static_output_dir / "static_bucket_events.jsonl"
            self._frontier = SafetyFrontier(static_bucket_config)
            if self._frontier_path.is_file():
                try:
                    payload = json.loads(self._frontier_path.read_text(encoding="utf-8"))
                    self._frontier = SafetyFrontier.from_dict(static_bucket_config, payload)
                except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
                    print(f"[static-bucket] ignoring incompatible safety state: {exc}", flush=True)
            elif static_bucket_config.safety_cache_path:
                calibration_path = Path(static_bucket_config.safety_cache_path)
                payload_bytes = calibration_path.read_bytes()
                actual_sha256 = hashlib.sha256(payload_bytes).hexdigest()
                if actual_sha256 != static_bucket_config.safety_cache_sha256:
                    raise ValueError(
                        "static bucket safety calibration SHA-256 mismatch: "
                        f"expected {static_bucket_config.safety_cache_sha256}, got {actual_sha256}"
                    )
                payload = json.loads(payload_bytes)
                self._frontier = SafetyFrontier.from_dict(static_bucket_config, payload)
                _atomic_json(self._frontier_path, self._frontier.to_dict())
                print(
                    f"[static-bucket] loaded sealed safety calibration: {calibration_path} sha256={actual_sha256}",
                    flush=True,
                )
            super().__init__(*args, **kwargs)

        def _length_cache_contract(self) -> dict[str, Any]:
            authority = getattr(self.train_dataset, "authority", None)
            return {
                "schema_version": 1,
                "rows": len(self.train_dataset),
                "train_sha256": str(getattr(authority, "train_sha256", "")),
                "max_length": int(self.data_collator.collator.max_length),
            }

        @staticmethod
        def _distributed_barrier() -> None:
            torch.distributed.barrier(device_ids=[torch.cuda.current_device()])

        def _load_or_estimate_lengths(self) -> Any:
            if self._lengths is not None:
                return self._lengths
            contract = self._length_cache_contract()
            configured = self.static_bucket_config.cost_cache_path.strip()
            cache_path = Path(configured) if configured else None

            def load_cache() -> Any | None:
                if cache_path is None or not cache_path.is_file():
                    return None
                try:
                    payload = torch.load(cache_path, map_location="cpu", weights_only=True)
                    lengths = payload.get("lengths") if isinstance(payload, dict) else None
                    if (
                        not isinstance(payload, dict)
                        or payload.get("contract") != contract
                        or not isinstance(lengths, torch.Tensor)
                    ):
                        raise ValueError("cache contract does not match the current dataset")
                    if tuple(lengths.shape) != (len(self.train_dataset),):
                        raise ValueError("cached length tensor has the wrong shape")
                    self._lengths = lengths.to(dtype=torch.int32, device="cpu")
                    print(f"[static-bucket] loaded {len(lengths)} cached token lengths: {cache_path}", flush=True)
                    return self._lengths
                except (OSError, ValueError, TypeError, KeyError) as exc:
                    print(f"[static-bucket] ignoring invalid token-length cache: {exc}", flush=True)
                    return None

            cached = load_cache()
            if cached is not None:
                return cached

            distributed = int(self.args.world_size) > 1
            is_primary = int(self.args.process_index) == 0
            batch_size = self.static_bucket_config.cost_estimation_batch_size
            world_size = int(self.args.world_size) if distributed else 1
            process_index = int(self.args.process_index) if distributed else 0
            lengths = torch.zeros(len(self.train_dataset), dtype=torch.int32)
            starts = range(process_index * batch_size, len(self.train_dataset), batch_size * world_size)
            for local_batch, start in enumerate(starts, 1):
                stop = min(start + batch_size, len(self.train_dataset))
                examples = [self.train_dataset[index] for index in range(start, stop)]
                lengths[start:stop] = torch.tensor(
                    self.data_collator.collator.estimate_lengths(examples),
                    dtype=torch.int32,
                )
                if local_batch % 10 == 0:
                    print(
                        f"[static-bucket] rank {process_index} tokenized {local_batch * batch_size} local rows",
                        flush=True,
                    )
            if distributed:
                device_lengths = lengths.to(self.args.device)
                torch.distributed.all_reduce(device_lengths, op=torch.distributed.ReduceOp.SUM)
                lengths = device_lengths.cpu()
            if any(length < 1 for length in lengths.tolist()):
                raise RuntimeError("distributed static token-length estimation left unassigned rows")
            if cache_path is not None and is_primary:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                temporary = cache_path.with_name(f".{cache_path.name}.{os.getpid()}.tmp")
                torch.save({"contract": contract, "lengths": lengths}, temporary)
                temporary.replace(cache_path)
            self._lengths = lengths
            if is_primary:
                print(f"[static-bucket] estimated token lengths for {len(lengths)} rows", flush=True)
            if distributed:
                self._distributed_barrier()
            return lengths

        def _load_rng_state(self, checkpoint: str | None) -> None:
            topology = self.resume_topology
            if checkpoint and topology and self.state.global_step == topology["step"]:
                if self.args.world_size != topology["to_world_size"]:
                    raise ValueError("Resume topology does not match distributed world size")
                # A new world size changes rank assignment and requires reseeding.
                from transformers import set_seed

                seed = int(self.args.seed) + self.state.global_step + self.args.process_index
                set_seed(seed)
                print(
                    f"[resume-topology] rank={self.args.process_index} step={self.state.global_step} seed={seed}",
                    flush=True,
                )
                return
            super()._load_rng_state(checkpoint)

        def _run_epoch(self, model: Any, epoch: int, train_dataloader: Any, *args: Any, **kwargs: Any) -> Any:
            # Accelerate's resume skip wrapper drops the custom loader.set_epoch.
            # Set the underlying sampler before Trainer constructs that wrapper.
            train_dataloader.set_epoch(epoch)
            return super()._run_epoch(model, epoch, train_dataloader, *args, **kwargs)

        def get_train_dataloader(self) -> Any:
            world_size = int(self.args.world_size)
            if world_size != 1 and not self.static_bucket_config.distributed:
                raise ValueError("multi-GPU static bucket training requires static_bucket.distributed=true")
            if world_size == 1 and self.static_bucket_config.distributed:
                raise ValueError("distributed static bucket training requires more than one GPU")
            lengths = self._load_or_estimate_lengths()
            set_token_lengths = getattr(self.train_dataset, "set_token_lengths", None)
            if callable(set_token_lengths):
                set_token_lengths(lengths)
            sampler = StaticBucketBatchSampler(
                lengths,
                logical_batch_size=self.static_bucket_config.logical_batch_size,
                boundaries=self.static_bucket_config.length_bucket_boundaries,
                seed=int(self.args.seed),
                drop_last=bool(self.args.dataloader_drop_last),
                rank=int(self.args.process_index),
                world_size=world_size,
                batch_order=self.static_bucket_config.batch_order,
            )
            kwargs: dict[str, Any] = {
                "batch_sampler": sampler,
                "collate_fn": self.data_collator,
                "num_workers": int(self.args.dataloader_num_workers),
                "pin_memory": bool(self.args.dataloader_pin_memory),
            }
            if int(self.args.dataloader_num_workers) > 0:
                kwargs.update(
                    prefetch_factor=int(self.args.dataloader_prefetch_factor),
                    persistent_workers=bool(self.args.dataloader_persistent_workers),
                )
            return epoch_aware_dataloader(torch, self.train_dataset, **kwargs)

        def _initialize_gradients(self, model: Any) -> None:
            model.zero_grad(set_to_none=True)
            parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
            if not self._gradient_parameters:
                self._gradient_parameters = parameters
                self._gradient_backups = [torch.empty_like(parameter) for parameter in parameters]
            elif len(parameters) != len(self._gradient_parameters) or any(
                left is not right for left, right in zip(parameters, self._gradient_parameters, strict=True)
            ):
                raise RuntimeError("trainable parameters changed after static gradient initialization")
            for parameter in parameters:
                parameter.grad = torch.zeros_like(parameter)

        def _snapshot_gradients(self) -> None:
            torch._foreach_copy_(self._gradient_backups, [parameter.grad for parameter in self._gradient_parameters])

        def _restore_gradients(self) -> None:
            torch._foreach_copy_([parameter.grad for parameter in self._gradient_parameters], self._gradient_backups)

        @staticmethod
        def _capture_rng_state() -> tuple[Any, Any, tuple[Any, ...]]:
            return (
                torch.get_rng_state(),
                torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
                random.getstate(),
            )

        @staticmethod
        def _restore_rng_state(state: tuple[Any, Any, tuple[Any, ...]]) -> None:
            cpu_state, cuda_state, python_state = state
            torch.set_rng_state(cpu_state)
            if cuda_state is not None:
                torch.cuda.set_rng_state(cuda_state)
            random.setstate(python_state)

        def _recover_oom(self) -> None:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

        def _write_event(self, payload: dict[str, Any]) -> None:
            self._events_path.parent.mkdir(parents=True, exist_ok=True)
            with self._events_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, sort_keys=True) + "\n")

        def _coordinate_fatal_error(
            self,
            *,
            rank: int,
            world_size: int,
            local_error: BaseException | None,
            stage: str,
        ) -> None:
            fatal_flag = torch.tensor(
                [1 if local_error is not None else 0],
                dtype=torch.int32,
                device=self.args.device,
            )
            torch.distributed.all_reduce(fatal_flag, op=torch.distributed.ReduceOp.MAX)
            if int(fatal_flag.item()):
                local_summary = (
                    f"rank={rank} {type(local_error).__name__}: {local_error}" if local_error is not None else None
                )
                gathered: list[str | None] = [None] * world_size
                torch.distributed.all_gather_object(gathered, local_summary)
                if local_error is not None:
                    raise local_error
                details = "; ".join(item for item in gathered if item)
                raise RuntimeError(f"distributed static bucket rank failed during {stage}: {details}")

        def _distributed_training_step(self, model: Any, inputs: dict[str, Any]) -> Any:
            world_size = int(self.args.world_size)
            rank = int(self.args.process_index)
            examples: list[Any] = []
            boundary = 0
            precheck_error: BaseException | None = None
            try:
                examples = list(inputs["examples"])
                sequence_lengths = [int(value) for value in inputs["sequence_lengths"]]
                boundary = int(inputs["bucket_max_length"])
                expected_boundary, _ = self.static_bucket_config.bucket(max(sequence_lengths, default=0))
                if boundary != expected_boundary:
                    raise RuntimeError(f"static bucket selected length {boundary}, expected {expected_boundary}")
            except BaseException as exc:
                precheck_error = exc
            self._coordinate_fatal_error(
                rank=rank,
                world_size=world_size,
                local_error=precheck_error,
                stage="pre-microbatch validation",
            )

            shape = torch.tensor([len(examples), boundary], dtype=torch.int64, device=self.args.device)
            shape_min = shape.clone()
            shape_max = shape.clone()
            torch.distributed.all_reduce(shape_min, op=torch.distributed.ReduceOp.MIN)
            torch.distributed.all_reduce(shape_max, op=torch.distributed.ReduceOp.MAX)
            if not torch.equal(shape_min, shape_max):
                raise RuntimeError(
                    f"distributed static bucket ranks disagree on local batch shape: min={shape_min.tolist()} "
                    f"max={shape_max.tolist()}"
                )

            init_error: BaseException | None = None
            selected_local = 1
            try:
                model.train()
                if hasattr(self.optimizer, "train") and callable(self.optimizer.train):
                    self.optimizer.train()
                self._initialize_gradients(model)
                torch.cuda.reset_peak_memory_stats()
                selected_local = self._frontier.select(boundary)
            except BaseException as exc:
                init_error = exc
            self._coordinate_fatal_error(
                rank=rank,
                world_size=world_size,
                local_error=init_error,
                stage="step initialization",
            )
            selected_tensor = torch.tensor(
                [selected_local],
                dtype=torch.int64,
                device=self.args.device,
            )
            torch.distributed.all_reduce(selected_tensor, op=torch.distributed.ReduceOp.MIN)
            selected = int(selected_tensor.item())
            cap = selected
            pending = deque(_chunk(list(range(len(examples))), selected))
            observations: list[tuple[int, bool]] = []
            total_tokens = 0
            loss_numerator = 0.0
            splits = 0
            status_flags = torch.zeros(2, dtype=torch.int32, device=self.args.device)

            while pending:
                while len(pending[0]) > cap:
                    current = pending.popleft()
                    pending.extendleft(reversed(_chunk(current, cap)))
                indices = pending.popleft()
                cpu_batch = None
                device_batch = None
                loss = None
                weighted_loss = None
                rng_state: tuple[Any, Any, tuple[Any, ...]] | None = None
                snapshot_taken = False
                local_oom = False
                local_fatal = False
                local_error: BaseException | None = None
                requested = 0
                token_count = 0
                try:
                    self._snapshot_gradients()
                    snapshot_taken = True
                    rng_state = self._capture_rng_state()
                    chunk_examples = [examples[index] for index in indices]
                    cpu_batch = self.data_collator.collator.collate_examples(
                        chunk_examples,
                        pad_to_length=boundary if self.static_bucket_config.pad_to_bucket_boundary else None,
                    )
                    labels = cpu_batch.get("labels")
                    token_count = max(int(labels.ne(-100).sum().item()), 1)
                    device_batch = self._prepare_inputs(cpu_batch)
                    # Both forward and backward must be inside no_sync. An OOM
                    # on one rank must not leave its peer inside DDP gradient
                    # reduction while this rank reduces the OOM status flag.
                    # Synchronize gradients explicitly only after every rank
                    # has finished every microbatch successfully.
                    with self.accelerator.no_sync(model):
                        with self.compute_loss_context_manager():
                            loss = self.compute_loss(model, device_batch)
                        weighted_loss = loss * token_count
                        self.accelerator.backward(weighted_loss)
                except torch.OutOfMemoryError as exc:
                    local_oom = True
                    requested = _oom_requested_bytes(exc)
                except BaseException as exc:
                    local_fatal = True
                    local_error = exc

                status_flags[0] = int(local_fatal)
                status_flags[1] = int(local_oom)
                torch.distributed.all_reduce(status_flags, op=torch.distributed.ReduceOp.MAX)
                if int(status_flags[0].item()):
                    weighted_loss = loss = device_batch = cpu_batch = None
                    local_summary = (
                        f"rank={rank} {type(local_error).__name__}: {local_error}" if local_error is not None else None
                    )
                    gathered: list[str | None] = [None] * world_size
                    torch.distributed.all_gather_object(gathered, local_summary)
                    if local_error is not None:
                        raise local_error
                    details = "; ".join(item for item in gathered if item)
                    raise RuntimeError(f"distributed static bucket rank failed: {details}")

                if int(status_flags[1].item()):
                    if snapshot_taken:
                        self._restore_gradients()
                    if rng_state is not None:
                        self._restore_rng_state(rng_state)
                    weighted_loss = loss = device_batch = cpu_batch = None
                    self._recover_oom()
                    observations.append((len(indices), True))
                    if len(indices) == 1:
                        raise RuntimeError(f"distributed static bucket OOM at batch size 1 and length {boundary}")
                    midpoint = (len(indices) + 1) // 2
                    left, right = indices[:midpoint], indices[midpoint:]
                    pending.appendleft(right)
                    pending.appendleft(left)
                    cap = min(cap, midpoint)
                    splits += 1
                    if rank == 0:
                        print(
                            f"[static-bucket-ddp] OOM step={self.state.global_step} length={boundary} "
                            f"failed_bs={len(indices)} split={len(left)}+{len(right)} "
                            f"requested={requested / 2**30:.2f}GiB",
                            flush=True,
                        )
                    continue

                if loss is None:
                    raise RuntimeError("trainer returned no loss for a successful static-bucket step")
                loss_numerator += float(loss.detach().float().item()) * token_count
                total_tokens += token_count
                observations.append((len(indices), False))
                del weighted_loss, loss, device_batch, cpu_batch

            totals = torch.tensor(
                [loss_numerator, float(total_tokens)],
                dtype=torch.float64,
                device=self.args.device,
            )
            torch.distributed.all_reduce(totals, op=torch.distributed.ReduceOp.SUM)
            global_loss_numerator = float(totals[0].item())
            global_tokens = max(int(totals[1].item()), 1)
            for parameter in self._gradient_parameters:
                torch.distributed.all_reduce(parameter.grad, op=torch.distributed.ReduceOp.SUM)
            gradient_scale = 1.0 / global_tokens
            torch._foreach_mul_(
                [parameter.grad for parameter in self._gradient_parameters],
                gradient_scale,
            )
            torch.cuda.synchronize()
            peaks = torch.tensor(
                [torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()],
                dtype=torch.int64,
                device=self.args.device,
            )
            torch.distributed.all_reduce(peaks, op=torch.distributed.ReduceOp.MAX)
            peak_allocated, peak_reserved = (int(value) for value in peaks.tolist())
            self._frontier.update(
                boundary,
                observations,
                step=int(self.state.global_step),
                peak_allocated=peak_allocated,
                peak_reserved=peak_reserved,
            )
            if rank == 0:
                _atomic_json(self._frontier_path, self._frontier.to_dict())
                event = {
                    "global_step": int(self.state.global_step),
                    "gradient_reduction": "sum_after_successful_microbatches_then_divide_global_supervised_tokens_v1",
                    "world_size": world_size,
                    "padded_length": boundary,
                    "local_logical_batch_size": len(examples),
                    "global_logical_batch_size": len(examples) * world_size,
                    "selected_micro_batch_size_per_rank": selected,
                    "final_micro_batch_cap_per_rank": cap,
                    "splits": splits,
                    "global_supervised_tokens": global_tokens,
                    "peak_allocated_bytes": peak_allocated,
                    "peak_reserved_bytes": peak_reserved,
                }
                self._write_event(event)
                print(
                    f"[static-bucket-ddp] step={self.state.global_step} length={boundary} "
                    f"global_logical={len(examples) * world_size} micro_per_rank={selected}->{cap} "
                    f"splits={splits} allocated={peak_allocated / 2**30:.2f}GiB "
                    f"reserved={peak_reserved / 2**30:.2f}GiB",
                    flush=True,
                )
            return torch.tensor(global_loss_numerator / global_tokens, device=self.args.device)

        def training_step(self, model: Any, inputs: dict[str, Any], num_items_in_batch: Any = None) -> Any:
            del num_items_in_batch
            if int(self.args.world_size) > 1:
                return self._distributed_training_step(model, inputs)
            examples = list(inputs["examples"])
            sequence_lengths = [int(value) for value in inputs["sequence_lengths"]]
            boundary = int(inputs["bucket_max_length"])
            expected_boundary, _ = self.static_bucket_config.bucket(max(sequence_lengths, default=0))
            if boundary != expected_boundary:
                raise RuntimeError(f"static bucket selected length {boundary}, expected {expected_boundary}")

            model.train()
            if hasattr(self.optimizer, "train") and callable(self.optimizer.train):
                self.optimizer.train()
            self._initialize_gradients(model)
            torch.cuda.reset_peak_memory_stats()
            selected = self._frontier.select(boundary)
            cap = selected
            pending = deque(_chunk(list(range(len(examples))), selected))
            observations: list[tuple[int, bool]] = []
            total_tokens = 0
            loss_numerator = 0.0
            splits = 0

            while pending:
                while len(pending[0]) > cap:
                    current = pending.popleft()
                    pieces = _chunk(current, cap)
                    pending.extendleft(reversed(pieces))
                indices = pending.popleft()
                self._snapshot_gradients()
                rng_state = self._capture_rng_state()
                cpu_batch = None
                device_batch = None
                loss = None
                weighted_loss = None
                token_count = 0
                try:
                    chunk_examples = [examples[index] for index in indices]
                    cpu_batch = self.data_collator.collator.collate_examples(
                        chunk_examples,
                        pad_to_length=boundary if self.static_bucket_config.pad_to_bucket_boundary else None,
                    )
                    labels = cpu_batch.get("labels")
                    token_count = max(int(labels.ne(-100).sum().item()), 1)
                    device_batch = self._prepare_inputs(cpu_batch)
                    with self.compute_loss_context_manager():
                        loss = self.compute_loss(model, device_batch)
                    weighted_loss = loss * token_count
                    self.accelerator.backward(weighted_loss)
                    loss_numerator += float(loss.detach().float().item()) * token_count
                    total_tokens += token_count
                    observations.append((len(indices), False))
                except torch.OutOfMemoryError as exc:
                    self._restore_gradients()
                    self._restore_rng_state(rng_state)
                    requested = _oom_requested_bytes(exc)
                    weighted_loss = loss = device_batch = cpu_batch = None
                    self._recover_oom()
                    observations.append((len(indices), True))
                    if len(indices) == 1:
                        raise RuntimeError(f"static bucket OOM at batch size 1 and length {boundary}") from exc
                    midpoint = (len(indices) + 1) // 2
                    left, right = indices[:midpoint], indices[midpoint:]
                    pending.appendleft(right)
                    pending.appendleft(left)
                    cap = min(cap, midpoint)
                    splits += 1
                    print(
                        f"[static-bucket] OOM step={self.state.global_step} length={boundary} "
                        f"failed_bs={len(indices)} split={len(left)}+{len(right)} "
                        f"requested={requested / 2**30:.2f}GiB",
                        flush=True,
                    )
                    continue
                finally:
                    del weighted_loss, loss, device_batch, cpu_batch

            denominator = max(total_tokens, 1)
            for parameter in self._gradient_parameters:
                parameter.grad.div_(denominator)
            torch.cuda.synchronize()
            peak_allocated = int(torch.cuda.max_memory_allocated())
            peak_reserved = int(torch.cuda.max_memory_reserved())
            self._frontier.update(
                boundary,
                observations,
                step=int(self.state.global_step),
                peak_allocated=peak_allocated,
                peak_reserved=peak_reserved,
            )
            _atomic_json(self._frontier_path, self._frontier.to_dict())
            event = {
                "global_step": int(self.state.global_step),
                "padded_length": boundary,
                "logical_batch_size": len(examples),
                "selected_micro_batch_size": selected,
                "final_micro_batch_cap": cap,
                "splits": splits,
                "supervised_tokens": total_tokens,
                "peak_allocated_bytes": peak_allocated,
                "peak_reserved_bytes": peak_reserved,
            }
            self._write_event(event)
            print(
                f"[static-bucket] step={self.state.global_step} length={boundary} logical={len(examples)} "
                f"micro={selected}->{cap} splits={splits} allocated={peak_allocated / 2**30:.2f}GiB "
                f"reserved={peak_reserved / 2**30:.2f}GiB",
                flush=True,
            )
            return torch.tensor(loss_numerator / denominator, device=self.args.device)

        def save_static_bucket_state(self) -> None:
            _atomic_json(self._frontier_path, self._frontier.to_dict())

    return StaticBucketTrainer

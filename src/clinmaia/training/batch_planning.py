"""Deterministic distributed sample planning and observed text/image cost fitting."""

from __future__ import annotations

import math
import random
from collections import deque
from collections.abc import Iterator, Sequence

from clinmaia.training.error_logging import batch_trace as _batch_trace


def _solve_linear_system(augmented: list[list[float]]) -> list[float] | None:
    """Solve a 3x3 augmented system [A | b] by Gaussian elimination with pivoting."""
    matrix = [list(row) for row in augmented]
    size = 3
    for column in range(size):
        pivot = max(
            range(column, size),
            key=lambda row: abs(matrix[row][column]),
        )
        if abs(matrix[pivot][column]) < 1e-12:
            return None
        matrix[column], matrix[pivot] = matrix[pivot], matrix[column]
        pivot_value = matrix[column][column]
        for row in range(column + 1, size):
            factor = matrix[row][column] / pivot_value
            for col in range(column, size + 1):
                matrix[row][col] -= factor * matrix[column][col]
    solution = [0.0, 0.0, 0.0]
    for row in range(size - 1, -1, -1):
        acc = matrix[row][size]
        for col in range(row + 1, size):
            acc -= matrix[row][col] * solution[col]
        solution[row] = acc / matrix[row][row]
    return solution


class VisionWeightEstimator:
    """Estimate vision/text token cost as beta/alpha in a linear timing model.

    Each rank accumulates (text, vision, compute_ms) observations. Summing the
    3x3 normal equations across ranks keeps their cost-based plans identical.
    """

    def __init__(
        self,
        *,
        memory: int,
        min_samples: int,
        min_vision: int,
        min_weight: float,
        max_weight: float,
        adopt: float,
    ) -> None:
        self.memory = max(int(memory), 1)
        self.min_samples = int(min_samples)
        self.min_vision = int(min_vision)
        self.min_weight = float(min_weight)
        self.max_weight = float(max_weight)
        self.adopt = float(adopt)
        self._window: deque[tuple[tuple[float, float, float], float, int]] = deque(maxlen=self.memory)
        self._normal: list[list[float]] = [[0.0, 0.0, 0.0] for _ in range(3)]
        self._rhs: list[float] = [0.0, 0.0, 0.0]
        self._n_vision = 0

    def record(self, *, text_tokens: int, vision_tokens: int, compute_ms: float) -> None:
        x = (1.0, float(text_tokens), float(vision_tokens))
        y = float(compute_ms)
        has_vision = int(vision_tokens > 0)
        if len(self._window) == self.memory:
            oldest_x, oldest_y, oldest_vision = self._window[0]
            self._subtract(oldest_x, oldest_y)
            self._n_vision -= oldest_vision
        self._add(x, y)
        self._window.append((x, y, has_vision))
        self._n_vision += has_vision

    def _add(self, x: tuple[float, float, float], y: float) -> None:
        for i in range(3):
            self._rhs[i] += x[i] * y
            for j in range(3):
                self._normal[i][j] += x[i] * x[j]

    def _subtract(self, x: tuple[float, float, float], y: float) -> None:
        for i in range(3):
            self._rhs[i] -= x[i] * y
            for j in range(3):
                self._normal[i][j] -= x[i] * x[j]

    def moments(self) -> list[float]:
        """Return the local normal-equation terms plus counters for the reduce."""
        flattened: list[float] = []
        for row in self._normal:
            flattened.extend(row)
        flattened.extend(self._rhs)
        flattened.extend([float(self._n_vision), float(len(self._window))])
        return flattened

    @staticmethod
    def fit_global(
        reduced: Sequence[float],
        *,
        min_samples: int,
        min_vision: int,
        min_weight: float,
        max_weight: float,
    ) -> float | None:
        if len(reduced) < 14:
            return None
        normal = [list(reduced[index * 3 : index * 3 + 3]) for index in range(3)]
        rhs = list(reduced[9:12])
        vision_steps = int(reduced[12])
        total_steps = int(reduced[13])
        if total_steps < min_samples or vision_steps < min_vision:
            return None
        solution = _solve_linear_system([normal[row] + [rhs[row]] for row in range(3)])
        if solution is None:
            return None
        _, alpha, beta = solution
        if alpha <= 1e-12:
            return None
        weight = beta / alpha
        return min(max(weight, min_weight), max_weight)

    @staticmethod
    def smooth(current: float, candidate: float, *, adopt: float) -> float:
        return current * (1.0 - adopt) + candidate * adopt


def planned_micro_batch_compute(
    indices: Sequence[int],
    sequence_lengths: Sequence[int],
    vision_tokens: Sequence[int],
    *,
    micro_batch_size: int,
    vision_token_weight: float,
) -> float:
    ordered = sorted(indices, key=lambda item: (sequence_lengths[item], vision_tokens[item], item))
    total = 0.0
    for start in range(0, len(ordered), micro_batch_size):
        chunk = ordered[start : start + micro_batch_size]
        padded_tokens = len(chunk) * max((int(sequence_lengths[index]) for index in chunk), default=0)
        chunk_vision_tokens = sum(int(vision_tokens[index]) for index in chunk)
        total += padded_tokens + vision_token_weight * chunk_vision_tokens
    return total


def balanced_micro_batch_indices(
    sequence_lengths: Sequence[int],
    vision_tokens: Sequence[int],
    *,
    slot_count: int,
    max_micro_batch_size: int,
    vision_token_weight: float,
) -> list[list[int]]:
    if slot_count < 1 or max_micro_batch_size < 1:
        raise ValueError("slot_count and max_micro_batch_size must be positive")
    if len(sequence_lengths) != len(vision_tokens):
        raise ValueError("sequence_lengths and vision_tokens must have equal length")
    if len(sequence_lengths) > slot_count * max_micro_batch_size:
        raise ValueError("slot capacity is smaller than the local macro batch")

    slots: list[list[int]] = [[] for _ in range(slot_count)]

    def chunk_cost(indices: Sequence[int]) -> float:
        if not indices:
            return 0.0
        padded_tokens = len(indices) * max(int(sequence_lengths[index]) for index in indices)
        media_tokens = sum(int(vision_tokens[index]) for index in indices)
        return padded_tokens + vision_token_weight * media_tokens

    order = sorted(
        range(len(sequence_lengths)),
        key=lambda index: (
            float(sequence_lengths[index]) + vision_token_weight * float(vision_tokens[index]),
            index,
        ),
        reverse=True,
    )
    for index in order:
        candidates = [slot for slot in range(slot_count) if len(slots[slot]) < max_micro_batch_size]
        selected = min(
            candidates,
            key=lambda slot: (chunk_cost([*slots[slot], index]), len(slots[slot]), slot),
        )
        slots[selected].append(index)
    for slot in slots:
        slot.sort(key=lambda index: (sequence_lengths[index], vision_tokens[index], index))
    return sorted(slots, key=lambda slot: (chunk_cost(slot), len(slot)))


class CostBalancedBatchSampler:
    """Build identical global batch plans that Accelerate shards one batch per rank."""

    batch_size = None

    def __init__(
        self,
        sequence_lengths: Sequence[int],
        vision_tokens: Sequence[int],
        *,
        per_rank_sample_target: int,
        num_processes: int,
        seed: int,
        micro_batch_size: int = 16,
        vision_token_weight: float = 4.0,
        token_budget_per_rank: int = 0,
        max_samples_per_rank: int = 64,
        planning_window_size: int = 4096,
        drop_last: bool = False,
    ) -> None:
        if len(sequence_lengths) != len(vision_tokens):
            raise ValueError("sequence_lengths and vision_tokens must have equal length")
        if per_rank_sample_target < 1 or num_processes < 1 or micro_batch_size < 1:
            raise ValueError("batch sample target and process count must be positive")
        if max_samples_per_rank < 1 or planning_window_size < 1 or token_budget_per_rank < 0:
            raise ValueError("sample/window limits must be positive and token budget must be nonnegative")
        self.sequence_lengths = sequence_lengths
        self.vision_tokens = vision_tokens
        self.per_rank_sample_target = per_rank_sample_target
        self.num_processes = num_processes
        self.seed = seed
        self.micro_batch_size = micro_batch_size
        self.vision_token_weight = vision_token_weight
        self.token_budget_per_rank = token_budget_per_rank
        self.max_samples_per_rank = max_samples_per_rank
        self.planning_window_size = planning_window_size
        self.drop_last = drop_last
        self.epoch = 0
        self._planned_epoch: int | None = None
        self._planned_batches: list[list[int]] = []
        # DataLoaderShard discovers set_epoch through batch_sampler.sampler.
        self.sampler = self

    @property
    def global_batch_size(self) -> int:
        return self.per_rank_sample_target * self.num_processes

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        if self._planned_epoch != self.epoch:
            self._planned_batches = []

    def set_vision_token_weight(self, weight: float) -> None:
        """Set the vision weight and invalidate the next batch plan."""
        self.vision_token_weight = max(0.0, float(weight))
        self._planned_batches = []
        self._planned_epoch = -1

    def set_token_budget(self, budget: int) -> None:
        self.token_budget_per_rank = max(1, int(budget))
        self._planned_batches = []
        self._planned_epoch = -1

    def __len__(self) -> int:
        if self.token_budget_per_rank > 0:
            planned_epoch = self._planned_epoch
            planned_batches = self._planned_batches
            self._planned_epoch = None
            self._planned_batches = []
            try:
                return len(self._token_budget_batches())
            finally:
                self._planned_epoch = planned_epoch
                self._planned_batches = planned_batches
        sample_count = len(self.sequence_lengths)
        if self.drop_last:
            global_steps = sample_count // self.global_batch_size
        else:
            global_steps = math.ceil(sample_count / self.global_batch_size)
        return global_steps * self.num_processes

    def _single_batch_cost(self, indices: Sequence[int]) -> float:
        if not indices:
            return 0.0
        padded_tokens = len(indices) * max(int(self.sequence_lengths[index]) for index in indices)
        media_tokens = sum(int(self.vision_tokens[index]) for index in indices)
        return padded_tokens + self.vision_token_weight * media_tokens

    def _budget_window_batches(self, window: list[int], rng: random.Random) -> list[list[int]]:
        window_batches: list[list[int]] = []
        window.sort(
            key=lambda index: (
                self.sequence_lengths[index],
                self.vision_tokens[index],
                rng.random(),
            )
        )
        current: list[int] = []
        for index in window:
            candidate = [*current, index]
            exceeds_budget = self._single_batch_cost(candidate) > self.token_budget_per_rank
            exceeds_samples = len(candidate) > self.max_samples_per_rank
            if current and (exceeds_budget or exceeds_samples):
                window_batches.append(current)
                current = [index]
            else:
                current = candidate
        if current:
            window_batches.append(current)

        if len(window_batches) >= 2:
            donor = window_batches[-2]
            tail = window_batches[-1]
            while len(donor) > 1 and len(tail) < self.max_samples_per_rank:
                current_objective = max(self._single_batch_cost(donor), self._single_batch_cost(tail))
                best_move: tuple[float, int] | None = None
                for index in donor:
                    candidate_donor = [item for item in donor if item != index]
                    candidate_tail = [*tail, index]
                    tail_cost = self._single_batch_cost(candidate_tail)
                    if tail_cost > self.token_budget_per_rank:
                        continue
                    objective = max(self._single_batch_cost(candidate_donor), tail_cost)
                    if objective < current_objective and (best_move is None or objective < best_move[0]):
                        best_move = objective, index
                if best_move is None:
                    break
                donor.remove(best_move[1])
                tail.append(best_move[1])
        return window_batches

    def _align_rank_batches(self, micro_batches: list[list[int]], rng: random.Random) -> list[list[int]]:
        micro_batches.sort(key=self._single_batch_cost)
        if len(micro_batches) % self.num_processes:
            needed = self.num_processes - len(micro_batches) % self.num_processes
            if self.num_processes == 2 and needed == 1:
                costs = [self._single_batch_cost(batch) for batch in micro_batches]
                prefix_max: dict[int, float] = {}
                running = 1.0
                for index in range(0, len(costs), 2):
                    prefix_max[index] = running
                    if index + 1 < len(costs):
                        running = max(running, costs[index + 1] / max(costs[index], 1.0))
                suffix_max: dict[int, float] = {}
                running = 1.0
                for index in range(len(costs) - 1, -1, -2):
                    suffix_max[index] = running
                    if index >= 2:
                        running = max(running, costs[index] / max(costs[index - 1], 1.0))
                duplicate_at = min(
                    range(0, len(costs), 2),
                    key=lambda index: max(prefix_max[index], suffix_max[index]),
                )
                micro_batches.insert(duplicate_at, list(micro_batches[duplicate_at]))
            else:
                micro_batches.extend(list(micro_batches[-1]) for _ in range(needed))
        pairs = [
            micro_batches[start : start + self.num_processes]
            for start in range(0, len(micro_batches), self.num_processes)
        ]
        rng.shuffle(pairs)
        return [batch for pair in pairs for batch in pair]

    def _token_budget_batches(self) -> list[list[int]]:
        if self._planned_epoch == self.epoch and self._planned_batches:
            return self._planned_batches
        rng = random.Random(self.seed + self.epoch)
        indices = list(range(len(self.sequence_lengths)))
        rng.shuffle(indices)
        micro_batches: list[list[int]] = []
        for start in range(0, len(indices), self.planning_window_size):
            window = indices[start : start + self.planning_window_size]
            micro_batches.extend(self._budget_window_batches(window, rng))

        self._planned_batches = self._align_rank_batches(micro_batches, rng)
        self._planned_epoch = self.epoch
        return self._planned_batches

    def _planned_compute(self, indices: Sequence[int]) -> float:
        return planned_micro_batch_compute(
            indices,
            self.sequence_lengths,
            self.vision_tokens,
            micro_batch_size=self.micro_batch_size,
            vision_token_weight=self.vision_token_weight,
        )

    def _aligned_compute_costs(self, assignments: Sequence[Sequence[int]]) -> list[float]:
        slot_count = max(
            1,
            max((math.ceil(len(assignment) / self.micro_batch_size) for assignment in assignments), default=1),
        )
        costs: list[float] = []
        for assignment in assignments:
            lengths = [int(self.sequence_lengths[index]) for index in assignment]
            visions = [int(self.vision_tokens[index]) for index in assignment]
            slots = balanced_micro_batch_indices(
                lengths,
                visions,
                slot_count=slot_count,
                max_micro_batch_size=self.micro_batch_size,
                vision_token_weight=self.vision_token_weight,
            )
            costs.append(
                sum(
                    len(slot) * max((lengths[index] for index in slot), default=0)
                    + self.vision_token_weight * sum(visions[index] for index in slot)
                    for slot in slots
                )
            )
        return costs

    def _assignment_objective(self, assignments: Sequence[Sequence[int]]) -> tuple[float, float]:
        costs = self._aligned_compute_costs(assignments)
        return max(costs, default=0.0), max(costs, default=0.0) - min(costs, default=0.0)

    def _partition(self, pool: list[int], step: int) -> list[list[int]]:
        assignments: list[list[int]] = [[] for _ in range(self.num_processes)]
        rank_offset = (self.epoch + step) % self.num_processes

        def sample_cost(item: int) -> tuple[float, int]:
            return (
                float(self.sequence_lengths[item]) + self.vision_token_weight * float(self.vision_tokens[item]),
                item,
            )

        vision_indices = sorted(
            (index for index in pool if self.vision_tokens[index] > 0),
            key=sample_cost,
            reverse=True,
        )
        text_indices = sorted(
            (index for index in pool if self.vision_tokens[index] <= 0),
            key=sample_cost,
            reverse=True,
        )
        vision_counts = [0] * self.num_processes
        for index in vision_indices:

            def vision_candidate_key(candidate: int, sample_index: int = index) -> tuple[int, tuple[float, float], int]:
                projected = [list(assignment) for assignment in assignments]
                projected[candidate].append(sample_index)
                return (
                    vision_counts[candidate],
                    self._assignment_objective(projected),
                    (candidate - rank_offset) % self.num_processes,
                )

            rank = min(
                range(self.num_processes),
                key=vision_candidate_key,
            )
            assignments[rank].append(index)
            vision_counts[rank] += 1

        for index in text_indices:

            def text_candidate_key(candidate: int, sample_index: int = index) -> tuple[tuple[float, float], int, int]:
                projected = [list(assignment) for assignment in assignments]
                projected[candidate].append(sample_index)
                return (
                    self._assignment_objective(projected),
                    len(assignments[candidate]),
                    (candidate - rank_offset) % self.num_processes,
                )

            rank = min(
                range(self.num_processes),
                key=text_candidate_key,
            )
            assignments[rank].append(index)
        for _ in range(len(pool)):
            costs = self._aligned_compute_costs(assignments)
            heavy_rank = max(range(self.num_processes), key=lambda candidate: costs[candidate])
            light_rank = min(range(self.num_processes), key=lambda candidate: costs[candidate])
            if heavy_rank == light_rank or len(assignments[heavy_rank]) <= 1:
                break
            current_objective = self._assignment_objective(assignments)
            best_move: tuple[tuple[float, float], int] | None = None
            for index in assignments[heavy_rank]:
                if self.vision_tokens[index] > 0 and vision_counts[heavy_rank] <= vision_counts[light_rank] + 1:
                    continue
                heavy_candidate = [item for item in assignments[heavy_rank] if item != index]
                light_candidate = [*assignments[light_rank], index]
                candidate_assignments = [list(assignment) for assignment in assignments]
                candidate_assignments[heavy_rank] = heavy_candidate
                candidate_assignments[light_rank] = light_candidate
                objective = self._assignment_objective(candidate_assignments)
                if best_move is None or objective < best_move[0]:
                    best_move = objective, index
            if best_move is None or best_move[0] >= current_objective:
                break
            moved_index = best_move[1]
            assignments[heavy_rank].remove(moved_index)
            assignments[light_rank].append(moved_index)
            if self.vision_tokens[moved_index] > 0:
                vision_counts[heavy_rank] -= 1
                vision_counts[light_rank] += 1
        for rank in range(self.num_processes):
            assignments[rank].sort(key=lambda item: (self.sequence_lengths[item], self.vision_tokens[item], item))
        return assignments

    def __iter__(self) -> Iterator[list[int]]:
        _batch_trace(f"sampler begin epoch={self.epoch} token_budget={self.token_budget_per_rank}")
        if self.token_budget_per_rank > 0:
            if self._planned_epoch == self.epoch and self._planned_batches:
                yield from self._planned_batches
                return
            rng = random.Random(self.seed + self.epoch)
            indices = list(range(len(self.sequence_lengths)))
            rng.shuffle(indices)
            yielded: list[list[int]] = []
            for start in range(0, len(indices), self.planning_window_size):
                window = indices[start : start + self.planning_window_size]
                planned = self._align_rank_batches(self._budget_window_batches(window, rng), rng)
                _batch_trace(
                    f"sampler window={start // self.planning_window_size} batches={len(planned)} "
                    f"token_budget={self.token_budget_per_rank}"
                )
                yielded.extend(planned)
                yield from planned
            self._planned_batches = yielded
            self._planned_epoch = self.epoch
            return
        indices = list(range(len(self.sequence_lengths)))
        random.Random(self.seed + self.epoch).shuffle(indices)
        if self.drop_last:
            usable = len(indices) - len(indices) % self.global_batch_size
            indices = indices[:usable]
        elif indices and len(indices) % self.global_batch_size:
            needed = self.global_batch_size - len(indices) % self.global_batch_size
            indices.extend(indices[index % len(indices)] for index in range(needed))

        for step, start in enumerate(range(0, len(indices), self.global_batch_size)):
            pool = indices[start : start + self.global_batch_size]
            yield from self._partition(pool, step)


class StaticBucketBatchSampler:
    """Shuffle fixed-size macro batches while keeping every macro in one length bucket."""

    batch_size = None

    def __init__(
        self,
        sequence_lengths: Sequence[int],
        *,
        per_rank_sample_target: int,
        num_processes: int,
        seed: int,
        boundaries: Sequence[int],
        vision_tokens: Sequence[int] | None = None,
        selected_boundary: int = 0,
        vision_only: bool = False,
        process_index: int | None = None,
        drop_last: bool = False,
    ) -> None:
        if per_rank_sample_target < 1 or num_processes < 1:
            raise ValueError("batch sample target and process count must be positive")
        if not boundaries or any(value < 1 for value in boundaries):
            raise ValueError("static bucket boundaries must contain positive lengths")
        if tuple(sorted(set(boundaries))) != tuple(boundaries):
            raise ValueError("static bucket boundaries must be strictly increasing")
        if vision_tokens is not None and len(sequence_lengths) != len(vision_tokens):
            raise ValueError("sequence_lengths and vision_tokens must have equal length")
        if selected_boundary and selected_boundary not in boundaries:
            raise ValueError("selected_boundary must name a configured static bucket")
        self.sequence_lengths = sequence_lengths
        self.vision_tokens = vision_tokens
        self.per_rank_sample_target = per_rank_sample_target
        self.num_processes = num_processes
        self.seed = seed
        self.boundaries = tuple(int(item) for item in boundaries)
        self.selected_boundary = int(selected_boundary)
        self.vision_only = bool(vision_only)
        self.process_index = process_index
        if self.process_index is not None and not 0 <= self.process_index < self.num_processes:
            raise ValueError("static bucket process index is outside the distributed world")
        if self.vision_only and self.vision_tokens is None:
            raise ValueError("vision-only static buckets require vision token costs")
        self.drop_last = drop_last
        self.epoch = 0
        self.sampler = self

    @property
    def global_batch_size(self) -> int:
        return self.per_rank_sample_target * self.num_processes

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def bucket_boundary(self, sequence_length: int) -> int:
        for boundary in self.boundaries:
            if sequence_length <= boundary:
                return boundary
        return self.boundaries[-1]

    def _bucket_indices(self) -> dict[int, list[int]]:
        buckets: dict[int, list[int]] = {boundary: [] for boundary in self.boundaries}
        for index, length in enumerate(self.sequence_lengths):
            boundary = self.bucket_boundary(int(length))
            has_vision = self.vision_tokens is not None and int(self.vision_tokens[index]) > 0
            if (not self.selected_boundary or boundary == self.selected_boundary) and (
                not self.vision_only or has_vision
            ):
                buckets[boundary].append(index)
        return buckets

    def __len__(self) -> int:
        macro_batches = 0
        for indices in self._bucket_indices().values():
            if self.drop_last:
                macro_batches += len(indices) // self.global_batch_size
            elif indices:
                macro_batches += math.ceil(len(indices) / self.global_batch_size)
        return macro_batches if self.process_index is not None else macro_batches * self.num_processes

    def _partition_pool(self, pool: list[int], step: int) -> list[list[int]]:
        """Balance one length-homogeneous global pool across distributed ranks."""
        assignments: list[list[int]] = [[] for _ in range(self.num_processes)]
        vision_costs = [0] * self.num_processes
        rank_offset = (self.epoch + step) % self.num_processes
        ordered = sorted(
            pool,
            key=lambda index: (
                int(self.vision_tokens[index]) if self.vision_tokens is not None else 0,
                int(self.sequence_lengths[index]),
                index,
            ),
            reverse=True,
        )
        for index in ordered:
            candidates = [
                rank for rank in range(self.num_processes) if len(assignments[rank]) < self.per_rank_sample_target
            ]
            rank = min(
                candidates,
                key=lambda candidate: (
                    vision_costs[candidate],
                    len(assignments[candidate]),
                    (candidate - rank_offset) % self.num_processes,
                ),
            )
            assignments[rank].append(index)
            if self.vision_tokens is not None:
                vision_costs[rank] += int(self.vision_tokens[index])
        return assignments

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(self.seed + self.epoch)
        macros_by_boundary: dict[int, list[list[list[int]]]] = {boundary: [] for boundary in self.boundaries}
        step = 0
        for boundary, indices in self._bucket_indices().items():
            if not indices:
                continue
            rng.shuffle(indices)
            if self.drop_last:
                indices = indices[: len(indices) - len(indices) % self.global_batch_size]
            elif len(indices) % self.global_batch_size:
                original = list(indices)
                needed = self.global_batch_size - len(indices) % self.global_batch_size
                indices.extend(original[offset % len(original)] for offset in range(needed))
            for start in range(0, len(indices), self.global_batch_size):
                pool = indices[start : start + self.global_batch_size]
                if len(pool) != self.global_batch_size:
                    continue
                rank_batches = self._partition_pool(pool, step)
                if any(self.bucket_boundary(int(self.sequence_lengths[index])) != boundary for index in pool):
                    raise RuntimeError("static bucket planner mixed sequence buckets")
                macros_by_boundary[boundary].append(rank_batches)
                step += 1

        # Accelerate consumes each consecutive group of num_processes batches as
        # one distributed step. Keep that boundary schedule independent of RNG
        # state while still shuffling samples inside every bucket each epoch.
        pending = True
        while pending:
            pending = False
            for boundary in self.boundaries:
                boundary_macros = macros_by_boundary[boundary]
                if boundary_macros:
                    pending = True
                    rank_batches = boundary_macros.pop()
                    if self.process_index is None:
                        yield from rank_batches
                    else:
                        yield rank_batches[self.process_index]

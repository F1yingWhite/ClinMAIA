"""Frozen patient-cluster bootstrap, including score masks on the full frame."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from clinmaia.evaluation.binary_metrics import metric_names, verified_point, weighted_metrics


@dataclass(frozen=True)
class FrozenDraws:
    patient_keys: np.ndarray
    inverse: np.ndarray
    multiplicities: np.ndarray


def load_frozen_draws(path: Path, patients, *, replicates: int = 1000) -> FrozenDraws:
    """Bind saved cluster counts to the exact full-source patient ordering."""
    labels, inverse = np.unique(np.asarray(patients, dtype=str), return_inverse=True)
    if not len(labels):
        raise ValueError("A frozen bootstrap source group cannot be empty")
    with np.load(path, allow_pickle=False) as data:
        if not {"patient_keys", "multiplicities"} <= set(data.files):
            raise ValueError("Frozen draws lack patient keys or multiplicities")
        keys, counts = data["patient_keys"], data["multiplicities"]
    if not np.array_equal(labels, keys):
        raise ValueError("Frozen bootstrap patient ordering differs from actual source patients")
    if (
        counts.shape != (replicates, len(labels))
        or not np.issubdtype(counts.dtype, np.integer)
        or np.any(counts < 0)
        or not np.all(counts.sum(axis=1) == len(labels))
    ):
        raise ValueError("Invalid frozen full-source patient multiplicities")
    return FrozenDraws(labels, inverse, counts)


def bootstrap(truth, prediction, scores, inverse, counts, *, include_ba: bool = False) -> np.ndarray:
    """Use original cluster counts; masking never constructs a new draw frame.

    ``inverse`` may index only the available-score subset, while ``counts``
    continues to describe every original source patient. Empty weighted draws
    remain undefined and do not contribute invented values to their intervals.
    """
    y, p, score = np.asarray(truth), np.asarray(prediction), np.asarray(scores, dtype=float)
    inverse, counts = np.asarray(inverse), np.asarray(counts)
    if inverse.shape != y.shape or not np.issubdtype(inverse.dtype, np.integer):
        raise ValueError("Patient inverse must describe exactly the selected cases")
    if counts.ndim != 2 or not len(counts) or not np.issubdtype(counts.dtype, np.integer) or np.any(counts < 0):
        raise ValueError("Bootstrap requires a frozen nonnegative integer draw matrix")
    if len(inverse) and (inverse.min() < 0 or inverse.max() >= counts.shape[1]):
        raise ValueError("Selected cases point outside the original patient draw frame")
    if counts.shape[1] == 0 or not np.all(counts.sum(axis=1) == counts.shape[1]):
        raise ValueError("Bootstrap patient draw frame or draw sizes changed")
    output = np.empty((len(counts), len(metric_names(include_ba=include_ba))))
    for start in range(0, len(counts), 32):
        weights = counts[start : start + 32, inverse].astype(float)
        output[start : start + len(weights)] = weighted_metrics(y, p, score, weights, include_ba=include_ba)
    # Cross-check selected replicates by expanding their patient counts into cases.
    for repeat in sorted({0, len(counts) // 2 - 1, len(counts) - 1}):
        indices = np.repeat(np.arange(len(y)), counts[repeat, inverse])
        expected = verified_point(y[indices], p[indices], score[indices], include_ba=include_ba)
        if not np.allclose(output[repeat], expected, atol=1e-12, rtol=1e-12, equal_nan=True):
            raise ValueError("Actual frozen patient replicate disagrees with independent case calculation")
    return output

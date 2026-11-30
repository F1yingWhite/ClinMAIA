"""Binary metrics with failed predictions retained as category 2.

Ranking metrics use continuous scores independently of parse validity."""

from __future__ import annotations

import math
from typing import Any, cast

import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score

METRICS = ("acc", "F1", "recall", "pre", "macroF1", "microF1", "weighted F1", "ROC AUC", "PR AP")


def metric_names(*, include_ba: bool = False) -> tuple[str, ...]:
    return (*METRICS, "BA") if include_ba else METRICS


def divide(numerator, denominator):
    return np.divide(
        numerator,
        denominator,
        out=np.full(np.broadcast_shapes(np.shape(numerator), np.shape(denominator)), np.nan),
        where=denominator != 0,
    )


def _arrays(truth, prediction, scores):
    y, p, score = np.asarray(truth), np.asarray(prediction), np.asarray(scores, dtype=float)
    if y.ndim != 1 or p.shape != y.shape or score.shape != y.shape:
        raise ValueError("Truth, prediction and scores must be equally sized one-dimensional arrays")
    if not np.isin(y, (0, 1)).all() or not np.isin(p, (0, 1, 2)).all():
        raise ValueError("Truth requires 0/1 and predictions require 0/1/2 (invalid)")
    if np.isinf(score).any():
        raise ValueError("Missing scores must be NaN; infinite scores are not admissible")
    return y.astype(int), p.astype(int), score


def weighted_metrics(truth, prediction, scores, weights, *, include_ba: bool = False) -> np.ndarray:
    """Calculate each row of nonnegative case weights without dropping failures.

    Score ties share their exact weight in ROC AUC and average precision.
    A row of zero total weight has no defined metrics, including macro-F1.
    """
    y, p, score = _arrays(truth, prediction, scores)
    weights = np.asarray(weights, dtype=float)
    if weights.ndim != 2 or weights.shape[1] != len(y):
        raise ValueError("Each weight row must describe the same case membership")
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Case weights must be finite and nonnegative")
    counts = weights @ np.eye(6)[3 * y + p]
    tn, fp, invalid_negative, fn, tp, invalid_positive = counts.T
    positive = tp + fn + invalid_positive
    negative = tn + fp + invalid_negative
    total = positive + negative
    f1_positive = divide(2 * tp, 2 * tp + fp + fn + invalid_positive)
    f1_negative = divide(2 * tn, 2 * tn + fp + fn + invalid_negative)
    fpos0, fneg0 = np.nan_to_num(f1_positive), np.nan_to_num(f1_negative)
    accuracy = divide(tp + tn, total)
    columns = [
        accuracy,
        f1_positive,
        divide(tp, positive),
        divide(tp, tp + fp),
        (fpos0 + fneg0) / 2,
        accuracy,
        divide(positive * fpos0 + negative * fneg0, total),
        np.full(len(weights), np.nan),
        np.full(len(weights), np.nan),
    ]
    if include_ba:
        columns.append((divide(tp, positive) + divide(tn, negative)) / 2)
    result = np.stack(columns, axis=1)
    available = np.isfinite(score)
    if available.any():
        sy = y[available]
        order = np.argsort(score[available], kind="stable")
        sorted_score = score[available][order]
        starts = np.r_[0, np.flatnonzero(np.diff(sorted_score)) + 1]
        wp = weights[:, available][:, order] * sy[order]
        wn = weights[:, available][:, order] * (1 - sy[order])
        gp, gn = np.add.reduceat(wp, starts, axis=1), np.add.reduceat(wn, starts, axis=1)
        scored_positive, scored_negative = gp.sum(axis=1), gn.sum(axis=1)
        result[:, 7] = divide((gp * (np.cumsum(gn, axis=1) - gn / 2)).sum(axis=1), scored_positive * scored_negative)
        rp, rn = np.cumsum(gp[:, ::-1], axis=1), np.cumsum(gn[:, ::-1], axis=1)
        precision = np.nan_to_num(divide(rp, rp + rn))
        result[:, 8] = divide((gp[:, ::-1] * precision).sum(axis=1), scored_positive)
    result[total == 0] = np.nan
    return result


def native(values) -> list[float | None]:
    """Use explicit missing values in artifacts, never JSON NaN."""
    return [float(value) if np.isfinite(value) else None for value in values]


def intervals(samples: np.ndarray) -> list[dict[str, Any]]:
    """Finite-draw percentile 95% intervals with their actual denominators."""
    samples = np.asarray(samples, dtype=float)
    if samples.ndim != 2:
        raise ValueError("Bootstrap samples must be a replicate-by-metric matrix")
    result: list[dict[str, Any]] = []
    for column in samples.T:
        valid = column[np.isfinite(column)]
        if len(valid):
            low, high = np.percentile(valid, [2.5, 97.5])
            result.append(
                {
                    "low": float(low),
                    "high": float(high),
                    "valid_replicates": len(valid),
                    "degenerate": bool(low == high),
                }
            )
        else:
            result.append({"low": None, "high": None, "valid_replicates": 0, "degenerate": True})
    return result


def matrix(truth, prediction) -> list[list[int]]:
    y, p, _ = _arrays(truth, prediction, np.full(len(truth), np.nan))
    return np.bincount(3 * y + p, minlength=6).reshape(2, 3).tolist()


def verified_point(truth, prediction, scores, *, include_ba: bool = False) -> np.ndarray:
    """Check actual case metrics against direct counts and sklearn."""
    y, p, score = _arrays(truth, prediction, scores)
    result = weighted_metrics(y, p, score, np.ones((1, len(y))), include_ba=include_ba)[0]
    if not len(y):
        return cast(np.ndarray, result)
    tn, fp, invalid_negative, fn, tp, invalid_positive = np.asarray(matrix(y, p)).ravel()
    positive, negative = fn + tp + invalid_positive, tn + fp + invalid_negative

    def ratio(numerator, denominator):
        return numerator / denominator if denominator else np.nan

    fpos = ratio(2 * tp, 2 * tp + fp + fn + invalid_positive)
    fneg = ratio(2 * tn, 2 * tn + fp + fn + invalid_negative)
    fpos0, fneg0 = np.nan_to_num(fpos), np.nan_to_num(fneg)
    accuracy = (tp + tn) / len(y)
    expected = [
        accuracy,
        fpos,
        ratio(tp, positive),
        ratio(tp, tp + fp),
        (fpos0 + fneg0) / 2,
        accuracy,
        (positive * fpos0 + negative * fneg0) / len(y),
    ]
    if not np.allclose(result[:7], expected, atol=1e-12, rtol=1e-12, equal_nan=True):
        raise ValueError("Actual case metrics disagree with direct confusion counts")
    if include_ba and not np.allclose(
        result[9], (ratio(tp, positive) + ratio(tn, negative)) / 2, equal_nan=True, atol=1e-12, rtol=1e-12
    ):
        raise ValueError("Actual balanced accuracy disagrees with direct confusion counts")
    checks = [(result[0], accuracy_score(y, p))]
    checks.extend(
        (result[column], f1_score(y, p, labels=[0, 1], average=average, zero_division=0))
        for column, average in ((4, "macro"), (6, "weighted"))
    )
    available = np.isfinite(score)
    if len(set(y[available])) == 2:
        checks.append((result[7], roc_auc_score(y[available], score[available])))
    if y[available].sum():
        checks.append((result[8], average_precision_score(y[available], score[available])))
    if any(
        not math.isclose(float(actual), float(expected), abs_tol=1e-12, rel_tol=1e-12) for actual, expected in checks
    ):
        raise ValueError("Actual case metrics disagree with sklearn")
    return cast(np.ndarray, result)

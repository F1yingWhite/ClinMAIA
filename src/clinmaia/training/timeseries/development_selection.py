"""Development metrics and patient folds shared by bilirubin and Moirai fitting."""

import numpy as np

from .timeseries_data import patient_key as key, require_disjoint_patients


def metrics(targets, predictions):
    """Historical selection metrics; MAPE excludes zero outcomes explicitly."""
    targets, predictions = np.asarray(targets), np.asarray(predictions)
    if targets.ndim != 1 or predictions.shape != targets.shape or not len(targets):
        raise ValueError("Metrics need equally sized, nonempty one-dimensional arrays")
    if not np.isfinite(targets).all() or not np.isfinite(predictions).all():
        raise ValueError("Failed/nonfinite predictions must be resolved before development selection")
    error = abs(targets - predictions)
    nonzero = targets != 0
    return {
        "MAE": float(error.mean()),
        "MAPE_pct": float(np.mean(error[nonzero] / abs(targets[nonzero])) * 100) if nonzero.any() else None,
        "n": len(targets),
        "n_mape": int(nonzero.sum()),
    }


def patient_cv_indices(rows, folds, fold):
    """Keep the frozen three-fold and inner-stop patient ordering."""
    if set(folds) != {key(row) for row in rows} or set(folds.values()) != {0, 1, 2}:
        raise ValueError("Patient folds must cover exactly the original train patients in three folds")
    if fold not in (0, 1, 2):
        raise ValueError("Patient fold must be 0, 1 or 2")
    outer_ids = [i for i, row in enumerate(rows) if folds[key(row)] == fold]
    pool = sorted(patient for patient in folds if folds[patient] != fold)
    rng = np.random.default_rng(20261000 + fold)
    rng.shuffle(pool)
    stop_patients = set(pool[: max(1, len(pool) // 5)])
    fit_patients = set(pool) - stop_patients
    fit_ids = [i for i, row in enumerate(rows) if key(row) in fit_patients]
    stop_ids = [i for i, row in enumerate(rows) if key(row) in stop_patients]
    if not fit_ids or not stop_ids or not outer_ids:
        raise ValueError("Each CV partition requires original train patients")
    require_disjoint_patients(*[[rows[i] for i in ids] for ids in (fit_ids, stop_ids, outer_ids)])
    return fit_ids, stop_ids, outer_ids


def selection_score(metrics, baseline):
    for name in ("MAE", "MAPE_pct"):
        if baseline[name] is None or baseline[name] <= 0:
            raise ValueError(f"Frozen selection score is undefined for baseline {name}")
    return 0.5 * (metrics["MAE"] / baseline["MAE"] + metrics["MAPE_pct"] / baseline["MAPE_pct"])

"""Profile weighting within the fitting split.

Future targets enter supervised training weights, never model inputs.
"""

import json
import math

import numpy as np
import torch

from .timeseries_data import require_internal_rows, validate_history

FEATURE_NAMES = [
    "log_last",
    "log_count",
    "log_span_hours",
    "log_last_gap_hours",
    "recent_log_ratio",
    "history_log_mean",
    "history_log_std",
    "zero_fraction",
    "log_age_hours",
    "log_horizon_hours",
    "known_horizon",
    "log_last_recency_hours",
    "log_history_interval_width_hours",
    "log_age_interval_width_hours",
]


def input_features(rows, task):
    """Fourteen past-only profile fields, preserving hour and value transformations."""
    validate_history(rows, task)
    result = []
    for r in rows:
        inp = r["input"]
        hs = inp["history"]
        values = np.array([h["bleeding_ml" if task == "M4-07" else "value"] for h in hs], dtype=float)
        log = np.log1p(values)
        if task == "M4-07":
            times = np.array([-h["hours_before_index"] for h in hs])
            age = 0.0
            horizon = 72.0
            known = 0.0
            width = 0.0
            agewidth = 0.0
        else:
            times = np.array([(h["time_lower_hours"] + h["time_upper_hours"]) / 2 for h in hs])
            age = sum(inp["index_age_hours"]) / 2
            planned = inp["planned_horizon_hours"]
            horizon = planned or (48 if inp["forecast_view"] == "next_48h" else 168)
            known = float(planned is not None)
            width = float(np.mean([h["time_upper_hours"] - h["time_lower_hours"] for h in hs]))
            agewidth = inp["index_age_hours"][1] - inp["index_age_hours"][0]
        gap = abs(times[-1] - times[-2]) if len(hs) > 1 else 0.0
        result.append(
            [
                log[-1],
                math.log1p(len(hs)),
                math.log1p(max(0.0, times[-1] - times[0])),
                math.log1p(gap),
                log[-1] - log[-2] if len(hs) > 1 else 0.0,
                float(log.mean()),
                float(log.std()),
                float((values == 0).mean()),
                math.log1p(age),
                math.log1p(horizon),
                known,
                math.log1p(max(0.0, -times[-1])),
                math.log1p(max(0.0, width)),
                math.log1p(max(0.0, agewidth)),
            ]
        )
    return torch.tensor(result, dtype=torch.float32)


def focus_scores(rows, task, device):
    require_internal_rows(rows, "train", task)
    x = input_features(rows, task).to(device)
    y = torch.tensor([r["target"] for r in rows], device=device)
    median = x.median(0).values
    spread = (x.quantile(0.75, dim=0) - x.quantile(0.25, dim=0)).clamp_min(0.25)
    high = ((x[:, 0] - x[:, 0].quantile(0.9)) / spread[0]).sigmoid()
    log_ratio = torch.log1p(y) - x[:, 0]
    if task == "M4-07":
        # Emphasize high levels with short histories and high follow-up values.
        short = torch.exp(-(x[:, 1] - math.log(2)))
        direction = (log_ratio / 0.5).sigmoid()
        score = high * short * direction
    else:
        # Emphasize older infants with high levels followed by a decline.
        older = ((x[:, 8] - median[8]) / spread[8]).sigmoid()
        direction = (-log_ratio / 0.5).sigmoid()
        score = high * older * direction
    assert torch.isfinite(score).all() and bool(((score >= 0) & (score <= 1)).all())
    audit = {
        "rows": len(rows),
        "task": task,
        "fit_only": True,
        "external_data_used": False,
        "source_patient_keys": sorted({r["center"] + "/" + r["patient_id"] for r in rows}),
        "feature_names": FEATURE_NAMES,
        "fit_medians": median.tolist(),
        "fit_iqr": spread.tolist(),
        "high_level_log_q90": float(x[:, 0].quantile(0.9)),
        "direction": "retain real high next values"
        if task == "M4-07"
        else "real declining high-level older-age episodes",
        "score_quantiles": score.quantile(torch.tensor([0.0, 0.5, 0.9, 0.99, 1.0], device=device)).tolist(),
        "supervised_fit_targets_used_for_training_weights": True,
        "validation_or_outer_targets_used": False,
        "hard_gate": False,
        "inference_weighting": False,
    }
    return score, audit


def mixture_weights(base, score, strength):
    focused = base * (1 + strength * score)
    focused /= focused.mean()
    natural = base / base.mean()
    # Half of the loss always retains the original all-training distribution.
    weights = 0.5 * natural + 0.5 * focused
    assert torch.isfinite(weights).all() and bool((weights > 0).all())
    return weights


def replay_probabilities(base, score, power):
    """Positive patient-balanced probabilities, using only supervised fit scores."""
    assert power >= 1 and bool((base > 0).all())
    raw = base * (score.clamp_min(1e-6) ** power)
    probabilities = raw / raw.sum()
    assert torch.isfinite(probabilities).all() and bool((probabilities > 0).all())
    return probabilities


def development_focus_weights(rows, task, fit_audit, strength=16.0, pure=False):
    """Evaluation weights only; statistics frozen on the corresponding fit split.

    Held-out targets are scoring outcomes, never fitting weights.
    """
    if not rows or any(row["cohort"] != "internal" or row["split"] not in ("train", "validation") for row in rows):
        raise ValueError("Development weighting accepts only original internal train/validation rows")
    x = input_features(rows, task)
    y = torch.tensor([r["target"] for r in rows])
    median = torch.tensor(fit_audit["fit_medians"])
    spread = torch.tensor(fit_audit["fit_iqr"])
    high = ((x[:, 0] - fit_audit["high_level_log_q90"]) / spread[0]).sigmoid()
    ratio = torch.log1p(y) - x[:, 0]
    if task == "M4-07":
        score = high * torch.exp(-(x[:, 1] - math.log(2))) * (ratio / 0.5).sigmoid()
    else:
        score = high * ((x[:, 8] - median[8]) / spread[8]).sigmoid() * (-ratio / 0.5).sigmoid()
    if pure:
        return (replay_probabilities(torch.ones(len(rows)), score, 2.0) * len(rows)).numpy()
    return mixture_weights(torch.ones(len(rows)), score, strength).numpy()


def weighted_metrics(y, pred, weights):
    y = np.asarray(y)
    pred = np.asarray(pred)
    weights = np.asarray(weights)
    assert len(y) == len(pred) == len(weights) and np.isfinite(weights).all() and (weights > 0).all()
    error = abs(pred - y)
    nz = y != 0
    return {
        "MAE": float(np.average(error, weights=weights)),
        "MAPE_pct": float(np.average(error[nz] / abs(y[nz]), weights=weights[nz]) * 100) if nz.any() else None,
        "n": len(y),
        "n_mape": int(nz.sum()),
        "weight_sum": float(weights.sum()),
        "weighted_development_only": True,
    }


def profile_oof_score(states, train, reference, filename="oof.jsonl"):
    """Each outer prediction is scored with statistics from its own inner fit."""
    require_internal_rows(train, "train", "M5-04")
    predictions = {}
    weights = {}
    for d in states:
        pp = {r["sample_id"]: r["prediction"] for r in map(json.loads, (d / filename).open())}
        outer = [r for r in train if r["sample_id"] in pp]
        audit = json.loads((d / "TRAIN_PROFILE_FOCUS_AUDIT.json").read_text())
        assert len(outer) == len(pp)
        ww = development_focus_weights(outer, "M5-04", audit, pure=audit.get("sharp_profile_development", False))
        for r, w in zip(outer, ww, strict=True):
            sid = r["sample_id"]
            assert sid not in predictions
            predictions[sid] = pp[sid]
            weights[sid] = w
    ids = [r["sample_id"] for r in train]
    assert set(ids) == set(predictions) == set(reference)
    y = np.array([r["target"] for r in train])
    p = np.array([predictions[sid] for sid in ids])
    w = np.array([weights[sid] for sid in ids])
    ref = np.array([reference[sid] for sid in ids])
    focused = weighted_metrics(y, p, w)
    baseline = weighted_metrics(y, ref, w)
    score = 0.5 * (focused["MAE"] / baseline["MAE"] + focused["MAPE_pct"] / baseline["MAPE_pct"])
    return score, focused, baseline

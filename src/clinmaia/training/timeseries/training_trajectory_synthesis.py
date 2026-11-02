"""Interpolate trajectories between independent fitting patients.

Targets are synthetic labels, not measured observations. Only fitting rows and
their supervised follow-up intervals enter the generator.
"""

import collections
import json
import math

import numpy as np

from .timeseries_data import patient_key, require_internal_rows
from .training_profile_focus import input_features


def interpolate(first: float, second: float, coefficient: float, log: bool = False) -> float:
    if log:
        return float(np.expm1(coefficient * np.log1p(first) + (1 - coefficient) * np.log1p(second)))
    return float(coefficient * first + (1 - coefficient) * second)


def contract(row, task):
    inp = row["input"]
    if task == "M4-07":
        return row["center"], inp["channel"], inp["target_window_hours"]
    return row["center"], inp["forecast_view"], inp["planned_horizon_hours"], inp["time_axis_kind"]


def synthesize(
    rows: list[dict],
    task,
    focus,
    gap_bounds,
    seed,
    size=2048,
    focus_fraction=0.75,
    focus_power=2.0,
    space="log",
    singleton_fraction=0.75,
):
    require_internal_rows(rows, "train", task)
    if space not in ("linear", "log") or not 0 <= focus_fraction <= 1 or not 0 <= singleton_fraction <= 1:
        raise ValueError("Invalid trajectory interpolation settings")
    if size < 1 or focus_power < 1:
        raise ValueError("Synthesis requires a positive pool size and focus power >= 1")
    rng = np.random.default_rng(seed)
    keys = [patient_key(r) for r in rows]
    counts = collections.Counter(keys)
    groups = collections.defaultdict(list)
    for i, r in enumerate(rows):
        groups[contract(r, task)].append(i)
    valid = {g: ids for g, ids in groups.items() if len({keys[i] for i in ids}) > 1}
    eligible = np.array([i for ids in valid.values() for i in ids])
    assert len(eligible) > 1, "No independent compatible fit patients"
    f = np.asarray(focus, dtype=float)
    gap = np.asarray(gap_bounds, dtype=float)
    if len(f) != len(rows) or gap.shape != (len(rows), 2) or not np.isfinite(gap).all():
        raise ValueError("Fit focus scores and follow-up interval rows must align")
    if not np.isfinite(f).all() or (gap < 0).any() or (gap[:, 1] < gap[:, 0]).any():
        raise ValueError("Invalid fit focus score or supervised follow-up interval")
    x = input_features(rows, task).numpy().astype(float)
    valuekey = "bleeding_ml" if task == "M4-07" else "value"
    ratio = np.array([math.log1p(r["target"]) - math.log1p(r["input"]["history"][-1][valuekey]) for r in rows])
    if task == "M4-07":
        # Keep high-growth episodes from dominating the synthetic pool.
        f = f * np.exp(-0.5 * (ratio / 0.65) ** 2)
    # Fit targets and times are used only to match supervised interpolation pairs.
    features = np.column_stack([x, ratio, np.log1p(gap)])
    center = np.median(features, axis=0)
    scale = np.maximum(np.quantile(features, 0.75, axis=0) - np.quantile(features, 0.25, axis=0), 0.25)
    z = (features - center) / scale
    z = z / (1 + np.abs(z) / 8)
    z[:, [0, 8, 14, 15, 16]] *= 2
    base = np.array([1 / counts[k] if task == "M5-04" else 1.0 for k in keys])

    def probabilities(ids):
        natural = base[ids] / base[ids].sum()
        positive = base[ids] * np.maximum(f[ids], 1e-6) ** focus_power
        return (1 - focus_fraction) * natural + focus_fraction * positive / positive.sum()

    anchor_ids = rng.choice(eligible, size=size, replace=True, p=probabilities(eligible))
    cache = {}
    result: list[dict] = []
    parents = []
    bounds = []

    for number, ai in enumerate(anchor_ids):
        ai = int(ai)
        a = rows[ai]
        if ai not in cache:
            ids = np.array([i for i in valid[contract(a, task)] if keys[i] != keys[ai]])
            if len(ids) > 512:
                ids = rng.choice(ids, size=512, replace=False, p=probabilities(ids))
            distance = ((z[ids] - z[ai]) ** 2).mean(1)
            nearest = np.argsort(distance)[: min(8, len(ids))]
            candidates = ids[nearest]
            d = distance[nearest]
            p = np.exp(-(d - d.min()) / 0.25)
            p /= p.sum()
            cache[ai] = candidates, p
        candidates, probability = cache[ai]
        bi = int(rng.choice(candidates, p=probability))
        b = rows[bi]
        assert keys[ai] != keys[bi] and contract(a, task) == contract(b, task)
        t = float(0.1 + 0.8 * rng.beta(2, 2))
        ah = a["input"]["history"]
        bh = b["input"]["history"]
        keep = min(len(ah), len(bh), int(rng.choice([1, 2, 4])))
        if rng.random() < singleton_fraction:
            keep = 1
        history = []
        for ha, hb in zip(ah[-keep:], bh[-keep:], strict=True):
            h = {valuekey: interpolate(ha[valuekey], hb[valuekey], t, space == "log")}
            timekeys = ["hours_before_index"] if task == "M4-07" else ["time_lower_hours", "time_upper_hours"]
            for k in timekeys:
                h[k] = interpolate(ha[k], hb[k], t)
            history.append(h)
        inp: dict = dict(a["input"], history=history)
        if task == "M5-04":
            inp["index_age_hours"] = [
                interpolate(u, v, t)
                for u, v in zip(a["input"]["index_age_hours"], b["input"]["index_age_hours"], strict=True)
            ]
        target = interpolate(a["target"], b["target"], t, space == "log")
        # Run-local IDs are bound to both parents and their interpolation coefficient.
        sid = f"synthetic:{task}:seed{seed}:row{number}"
        source = {
            "synthesis_seed": seed,
            "synthesis_row": number,
            "parent_sample_ids": [a["sample_id"], b["sample_id"]],
            "parent_patient_keys": [keys[ai], keys[bi]],
            "first_parent_coefficient": t,
            "value_interpolation_space": space,
            "retained_history": keep,
            "target_kind": "synthetic_interpolation_not_measured",
        }
        row = {
            "sample_id": sid,
            "patient_id": sid,
            "center": a["center"],
            "split": "train",
            "cohort": "internal",
            "synthetic": True,
            "input": inp,
            "target": target,
            "synthesis": source,
        }
        result.append(row)
        parents.append([ai, bi])
        bounds.append(t * gap[ai] + (1 - t) * gap[bi])
    assert len({r["sample_id"] for r in result}) == size
    last = np.array([r["input"]["history"][-1][valuekey] for r in result])
    y = np.array([r["target"] for r in result])
    audit = {
        "method": "fit_only_local_two_patient_trajectory_interpolation",
        "task": task,
        "fit_rows": len(rows),
        "synthetic_rows": size,
        "fit_only": True,
        "external_or_validation_data_used": False,
        "target_kind": "synthetic_interpolation_not_measured",
        "value_space": space,
        "focus_fraction": focus_fraction,
        "focus_power": focus_power,
        "singleton_fraction": singleton_fraction,
        "actual_singletons": sum(len(r["input"]["history"]) == 1 for r in result),
        "two_independent_patients_per_sample": True,
        "compatible_source_contracts": True,
        "labels_and_times_interpolated_from_original_fit_only": True,
        "fit_sample_ids": [row["sample_id"] for row in rows],
        "source_patients": len({keys[i] for pair in parents for i in pair}),
        "target_quantiles": np.quantile(y, [0, 0.5, 0.9, 0.99, 1]).tolist(),
        "last_quantiles": np.quantile(last, [0, 0.5, 0.9, 0.99, 1]).tolist(),
        "high_retention_rows": int(((last > 100) & (y >= 0.5 * last)).sum()) if task == "M4-07" else None,
        "older_high_decline_rows": sum(
            sum(r["input"]["index_age_hours"]) / 2 >= 72
            and r["input"]["history"][-1]["value"] >= 200
            and r["target"] <= 0.7 * r["input"]["history"][-1]["value"]
            for r in result
        )
        if task == "M5-04"
        else None,
    }
    return result, np.asarray(bounds), np.asarray(parents), audit


def save(directory, rows, bounds, audit):
    (directory / "SYNTHETIC_TRAIN.jsonl").write_text(
        "".join(
            json.dumps(dict(r, synthetic_followup_interval_hours=b.tolist()), ensure_ascii=False) + "\n"
            for r, b in zip(rows, bounds, strict=True)
        )
    )
    (directory / "SYNTHESIS_AUDIT.json").write_text(json.dumps(audit, indent=2) + "\n")

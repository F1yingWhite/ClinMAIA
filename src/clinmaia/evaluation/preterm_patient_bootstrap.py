"""Compute paired patient bootstrap curves from the anonymous preterm export."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
from threadpoolctl import threadpool_limits


def macro_f1(y, prediction, weights):
    """Compute binary Macro-F1 while counting invalid predictions as errors."""
    counts = weights @ np.eye(6)[3 * y + prediction]
    tn, fp, invalid_negative, fn, tp, invalid_positive = counts.T
    positive_denominator = 2 * tp + fp + fn + invalid_positive
    negative_denominator = 2 * tn + fp + fn + invalid_negative
    positive_f1 = np.divide(2 * tp, positive_denominator, out=np.zeros(len(weights)), where=positive_denominator > 0)
    negative_f1 = np.divide(2 * tn, negative_denominator, out=np.zeros(len(weights)), where=negative_denominator > 0)
    result = (positive_f1 + negative_f1) / 2
    result[weights.sum(axis=1) == 0] = np.nan
    return result


def auc(y, scores, weights):
    """Compute weighted AUROC with half credit for tied finite scores."""
    available = np.isfinite(scores)
    if not available.any():
        return np.full(len(weights), np.nan)
    sy = y[available]
    order = np.argsort(scores[available], kind="stable")
    sorted_scores = scores[available][order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_scores)) + 1]
    sorted_weights = weights[:, available][:, order]
    positive = np.add.reduceat(sorted_weights * sy[order], starts, axis=1)
    negative = np.add.reduceat(sorted_weights * (1 - sy[order]), starts, axis=1)
    denominator = positive.sum(axis=1) * negative.sum(axis=1)
    numerator = (positive * (np.cumsum(negative, axis=1) - negative / 2)).sum(axis=1)
    return np.divide(numerator, denominator, out=np.full(len(weights), np.nan), where=denominator > 0)


def finite_interval(values):
    """Return percentile limits and the number of defined bootstrap draws."""
    usable = values[np.isfinite(values)]
    low, high = np.percentile(usable, [2.5, 97.5]) if len(usable) else (np.nan, np.nan)
    return low, high, len(usable)


def csv_value(value):
    """Encode undefined floating metrics as empty CSV cells."""
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else ""
    return int(value) if isinstance(value, np.integer) else value


def independent_check(y, prediction, scores, values):
    """Audit actual patient metrics against scikit-learn's direct calculation."""
    expected_macro = f1_score(y, prediction, labels=[0, 1], average="macro", zero_division=0) if len(y) else np.nan
    available = np.isfinite(scores)
    expected_auc = roc_auc_score(y[available], scores[available]) if len(set(y[available])) == 2 else np.nan
    if not np.allclose(values, [expected_macro, expected_auc], atol=1e-12, rtol=1e-12, equal_nan=True):
        raise ValueError("Actual patient metrics disagree with independent direct calculation")


def main() -> None:
    """Compute and audit curves from the complete frozen patient draw frame."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Anonymous export directory")
    parser.add_argument("--output", required=True, type=Path, help="New output directory")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    columns = [
        "anonymous_patient_id",
        "model",
        "cutoff_exclusive_week",
        "true_label",
        "positive_score",
        "prediction_class",
        "strict_prediction_class",
        "not_delivered_eligible",
    ]
    frame = pd.read_parquet(args.data / "patient_predictions.parquet", columns=columns)
    order = pd.read_csv(args.data / "bootstrap_patient_order.csv")
    aliases = order["anonymous_patient_id"].tolist()
    counts = np.load(args.data / "bootstrap_patient_counts.npy", allow_pickle=False)
    n_patients = len(aliases)
    if (
        n_patients == 0
        or order["anonymous_patient_id"].isna().any()
        or len(set(aliases)) != n_patients
        or counts.ndim != 2
        or counts.shape[0] < 1
        or counts.shape[1] != n_patients
        or not np.issubdtype(counts.dtype, np.integer)
        or (counts < 0).any()
        or not np.all(counts.sum(axis=1) == n_patients)
    ):
        raise ValueError("Frozen patient draw frame is incomplete")
    replicates = int(counts.shape[0])
    models = frame["model"].drop_duplicates().tolist()
    windows = sorted(int(w) for w in frame["cutoff_exclusive_week"].dropna().unique().tolist())
    if not models or not windows or len(frame) != n_patients * len(models) * len(windows):
        raise ValueError("Full fixed model and patient grid required")
    if frame.duplicated(["anonymous_patient_id", "model", "cutoff_exclusive_week"]).any():
        raise ValueError("Duplicate patient/model/cutoff")
    if frame[["anonymous_patient_id", "model", "cutoff_exclusive_week"]].isna().any().any():
        raise ValueError("Missing patient, model, or cutoff identity")
    if (
        not frame["true_label"].isin([0, 1]).all()
        or not frame["prediction_class"].dropna().isin([0, 1, 2]).all()
        or not frame["strict_prediction_class"].dropna().isin([0, 1, 2]).all()
    ):
        raise ValueError("Invalid anonymous binary labels or prediction states")
    if not frame["not_delivered_eligible"].isin([True, False]).all():
        raise ValueError("Missing or invalid not-delivered eligibility")
    if (frame.groupby("anonymous_patient_id")["true_label"].nunique() != 1).any():
        raise ValueError("Patient labels vary across models or cutoffs")
    if (
        frame.groupby(["anonymous_patient_id", "cutoff_exclusive_week"])["not_delivered_eligible"].nunique() != 1
    ).any():
        raise ValueError("Patient window eligibility varies across models")
    summaries = []
    metric_names = ("macro_f1", "roc_auc")
    metric_path = args.output / f"weekly_metrics_patient_bootstrap_{replicates}.csv"
    replicate_path = args.output / "bootstrap_replicates.csv"
    check_repeats = sorted({0, replicates // 2, replicates - 1})
    with replicate_path.open("x", encoding="utf-8-sig", newline="") as stream:
        replicates_writer = csv.writer(stream)
        replicates_writer.writerow(
            ["model", "cohort", "cutoff_exclusive_week", "parse_view", "replicate", *metric_names]
        )
        for model in models:
            for b in windows:
                selected = frame[(frame["model"] == model) & (frame["cutoff_exclusive_week"] == b)]
                if len(selected) != n_patients or set(selected["anonymous_patient_id"]) != set(aliases):
                    raise ValueError("A model window lacks the full fixed patient frame")
                selected = selected.set_index("anonymous_patient_id").loc[aliases]
                for cohort in ("full_fixed_test", "not_delivered_sensitivity"):
                    mask = (
                        np.ones(n_patients, dtype=bool)
                        if cohort == "full_fixed_test"
                        else selected["not_delivered_eligible"].to_numpy(dtype=bool)
                    )
                    values = selected.loc[mask]
                    y = values["true_label"].to_numpy(dtype=int)
                    scores = values["positive_score"].to_numpy(dtype=float, na_value=np.nan)
                    compatible = values["prediction_class"].fillna(2).to_numpy(dtype=int)
                    strict = values["strict_prediction_class"].fillna(2).to_numpy(dtype=int)
                    available = np.isfinite(scores)
                    if np.isinf(scores).any() or ((scores[available] < 0) | (scores[available] > 1)).any():
                        raise ValueError("Unreliable continuous score")
                    draws = np.empty((replicates, 3))
                    with threadpool_limits(limits=1):
                        for start in range(0, replicates, 32):
                            weights = counts[start : start + 32, mask].astype(float)
                            draws[start : start + len(weights), 0] = macro_f1(y, compatible, weights)
                            draws[start : start + len(weights), 1] = macro_f1(y, strict, weights)
                            draws[start : start + len(weights), 2] = auc(y, scores, weights)
                        unit = np.ones((1, len(y)))
                        point_auc = auc(y, scores, unit)[0]
                        for parse_view, prediction, column in (("compatible", compatible, 0), ("strict", strict, 1)):
                            point_macro = macro_f1(y, prediction, unit)[0]
                            independent_check(y, prediction, scores, [point_macro, point_auc])
                            for repeat in check_repeats:
                                sampled = np.repeat(np.arange(len(y)), counts[repeat, mask])
                                independent_check(
                                    y[sampled],
                                    prediction[sampled],
                                    scores[sampled],
                                    [draws[repeat, column], draws[repeat, 2]],
                                )
                            macro_low, macro_high, macro_valid = finite_interval(draws[:, column])
                            auc_low, auc_high, auc_valid = finite_interval(draws[:, 2])
                            summaries.append(
                                {
                                    "model": model,
                                    "cohort": cohort,
                                    "interval_start_week": b - 1,
                                    "cutoff_exclusive_week": b,
                                    "parse_view": parse_view,
                                    "n": len(y),
                                    "positive": int(y.sum()),
                                    "negative": int(len(y) - y.sum()),
                                    "invalid_positive": int(((y == 1) & (prediction == 2)).sum()),
                                    "invalid_negative": int(((y == 0) & (prediction == 2)).sum()),
                                    "score_n": int(available.sum()),
                                    "score_positive": int(y[available].sum()),
                                    "score_negative": int(available.sum() - y[available].sum()),
                                    "missing_score": int((~available).sum()),
                                    "macro_f1": point_macro,
                                    "macro_f1_ci_low": macro_low,
                                    "macro_f1_ci_high": macro_high,
                                    "macro_f1_valid_bootstrap": macro_valid,
                                    "roc_auc": point_auc,
                                    "roc_auc_ci_low": auc_low,
                                    "roc_auc_ci_high": auc_high,
                                    "roc_auc_valid_bootstrap": auc_valid,
                                    "bootstrap_replicates": replicates,
                                }
                            )
                            for repeat in range(replicates):
                                replicates_writer.writerow(
                                    [
                                        model,
                                        cohort,
                                        b,
                                        parse_view,
                                        repeat,
                                        csv_value(draws[repeat, column]),
                                        csv_value(draws[repeat, 2]),
                                    ]
                                )
            print(json.dumps({"model": model, "status": "METRICS_AND_PATIENT_CI_COMPLETE"}), flush=True)
    with metric_path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows({k: csv_value(v) for k, v in row.items()} for row in summaries)
    actual = pd.read_csv(metric_path)
    expected_summary_rows = len(models) * len(windows) * 4
    if (
        len(actual) != expected_summary_rows
        or actual.duplicated(["model", "cohort", "cutoff_exclusive_week", "parse_view"]).any()
    ):
        raise ValueError("Bootstrap summary readback is incomplete or duplicated")
    with replicate_path.open(encoding="utf-8-sig", newline="") as stream:
        readback_replicates = sum(1 for _ in csv.DictReader(stream))
    if readback_replicates != expected_summary_rows * replicates:
        raise ValueError("Bootstrap replicate readback has the wrong row count")
    audit = {
        "status": "PASS_ACTUAL_PATIENT_METRICS_AND_BOOTSTRAP",
        "rows": len(actual),
        "replicate_rows": readback_replicates,
        "bootstrap_replicates": replicates,
        "sampling_unit": "patient",
        "replacement": True,
        "shared_draws_across_models_and_weeks": True,
        "interval": "percentile 2.5 and 97.5",
        "compatible_ci_recomputed": True,
        "invalid_predictions_kept_in_macro_f1_denominator": True,
        "auc_uses_only_verified_available_scores": True,
        "undefined_draws_excluded_per_metric_and_counted": True,
        "independent_actual_point_and_replicates_checked": check_repeats,
        "tests_run": False,
        "digests_computed": False,
        "new_inference": False,
    }
    (args.output / "BOOTSTRAP_AUDIT.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

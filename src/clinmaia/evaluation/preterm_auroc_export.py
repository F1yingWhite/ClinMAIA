"""Export existing audited preterm AUROC results without new inference or bootstrap."""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font
from sklearn.metrics import roc_auc_score

FULL = "full_fixed_test"
SENSITIVITY = "not_delivered_sensitivity"


def stat_state(path: Path) -> dict:
    state = path.stat()
    return {
        "size": state.st_size,
        "mtime_ns": state.st_mtime_ns,
        "inode": state.st_ino,
        "device": state.st_dev,
    }


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def number(value: str) -> float | None:
    return None if value == "" else float(value)


def check_number(actual: float | None, expected: str) -> None:
    wanted = number(expected)
    if actual is None or wanted is None:
        if actual is not None or wanted is not None:
            raise ValueError("Missing numeric result differs from the source")
    elif not math.isclose(actual, wanted, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError("Calculated AUROC differs from the source")


def auc(scored: dict) -> float | None:
    values = list(scored.values())
    labels = [item[0] for item in values]
    if len(set(labels)) != 2:
        return None
    return float(roc_auc_score(labels, [item[1] for item in values]))


def validate_auc_intervals(metrics: list[dict], *, replicates: int) -> None:
    """Validate inherited patient bootstrap ranges and identical score parse views."""
    intervals: dict[tuple[str, str, int], tuple[float | None, float | None, float | None, int]] = {}
    for row in metrics:
        point, low, high = (number(row[field]) for field in ("roc_auc", "roc_auc_ci_low", "roc_auc_ci_high"))
        valid = int(row["roc_auc_valid_bootstrap"])
        if int(row["bootstrap_replicates"]) != replicates or not 0 <= valid <= replicates:
            raise ValueError("Continuous AUROC bootstrap replicate count differs from the frozen protocol")
        for value in (point, low, high):
            if value is not None and (not math.isfinite(value) or not 0 <= value <= 1):
                raise ValueError("Continuous AUROC estimate or confidence bound is outside [0, 1]")
        if point is None and valid:
            raise ValueError("Undefined continuous AUROC has defined bootstrap replicates")
        if valid:
            if low is None or high is None or low > high:
                raise ValueError("Defined continuous AUROC interval is missing or reversed")
        elif low is not None or high is not None:
            raise ValueError("Continuous AUROC interval is present without valid bootstrap replicates")
        key = row["model"], row["cohort"], int(row["cutoff_exclusive_week"])
        interval = point, low, high, valid
        if key in intervals and intervals[key] != interval:
            raise ValueError("The same continuous scores have different AUROC intervals across parse views")
        intervals[key] = interval


def validate_predictions(
    path: Path,
    metrics: list[dict],
    paired: list[dict],
    models: set[str],
    bootstrap_patients: set[str],
    *,
    windows: list[int],
    reference_model: str,
) -> dict:
    counts: defaultdict[tuple[str, int, str], Counter[str]] = defaultdict(Counter)
    members: defaultdict[tuple[str, int, str], set[str]] = defaultdict(set)
    scored: defaultdict[tuple[str, int, str], dict[str, tuple[int, float]]] = defaultdict(dict)
    patients: dict[str, int] = {}
    patient_centers: dict[str, str] = {}
    window_set = set(windows)
    row_count = 0
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            row_count += 1
            model = row["model"]
            cutoff = int(row["cutoff_exclusive_week"])
            patient = row["anonymous_patient_id"]
            center = row["center"]
            truth = int(row["true_label"])
            score = number(row["positive_score"])
            if (
                not patient
                or not center
                or model not in models
                or cutoff not in window_set
                or row["task_id"] != "M1-05"
            ):
                raise ValueError("Anonymous prediction membership differs from the frozen experiment")
            if int(row["interval_start_week"]) + 1 != cutoff or truth not in (0, 1):
                raise ValueError("Invalid frozen window or truth label")
            if patient in patients and patients[patient] != truth:
                raise ValueError("Patient truth changes across windows or models")
            if patient in patient_centers and patient_centers[patient] != center:
                raise ValueError("Patient center changes across windows or models")
            patients[patient] = truth
            patient_centers[patient] = center
            if score is not None and (not math.isfinite(score) or not 0 <= score <= 1):
                raise ValueError("Invalid continuous score")
            cohorts = [FULL]
            if row["not_delivered_eligible"] == "1":
                cohorts.append(SENSITIVITY)
            for cohort in cohorts:
                key = model, cutoff, cohort
                if patient in members[key]:
                    raise ValueError("Duplicated anonymous patient/model/window")
                members[key].add(patient)
                counts[key]["n"] += 1
                counts[key]["positive" if truth else "negative"] += 1
                if score is not None:
                    counts[key]["score_n"] += 1
                    counts[key]["score_positive" if truth else "score_negative"] += 1
                    scored[key][patient] = truth, score
                else:
                    counts[key]["missing_score"] += 1
    expected_rows = len(models) * len(windows) * len(bootstrap_patients)
    if row_count != expected_rows or set(patients) != bootstrap_patients:
        raise ValueError("Full anonymous patient export differs from the established frame")
    for cutoff in windows:
        for cohort in (FULL, SENSITIVITY):
            reference = members[reference_model, cutoff, cohort]
            if cohort == FULL and reference != bootstrap_patients:
                raise ValueError("A full model window does not contain the complete frozen patient frame")
            if any(members[model, cutoff, cohort] != reference for model in models):
                raise ValueError("Models do not share the frozen cohort membership")
    actual_auc = {key: auc(values) for key, values in scored.items()}
    for row in metrics:
        key = row["model"], int(row["cutoff_exclusive_week"]), row["cohort"]
        for field in ("n", "positive", "negative", "score_n", "score_positive", "score_negative", "missing_score"):
            if int(row[field]) != counts[key][field]:
                raise ValueError("Metric denominator or score coverage differs from anonymous predictions")
        check_number(actual_auc.get(key), row["roc_auc"])
    for row in paired:
        cutoff = int(row["cutoff_exclusive_week"])
        ours = scored[reference_model, cutoff, FULL]
        comparator = scored[row["model"], cutoff, FULL]
        common = ours.keys() & comparator.keys()
        if (
            len(common) != int(row["common_score_n"])
            or sum(ours[patient][0] for patient in common) != int(row["common_positive"])
            or sum(not ours[patient][0] for patient in common) != int(row["common_negative"])
        ):
            raise ValueError("Paired AUROC coverage differs from anonymous predictions")
        check_number(auc({patient: ours[patient] for patient in common}), row["ours_auc"])
        check_number(auc({patient: comparator[patient] for patient in common}), row["comparator_auc"])
    return {
        "prediction_rows_checked_once": row_count,
        "unique_patients": len(patients),
        "positive_patients": sum(patients.values()),
        "negative_patients": len(patients) - sum(patients.values()),
        "patients_by_center": dict(Counter(patient_centers.values())),
        "duplicate_patient_model_window_rows": 0,
        "metric_rows_denominators_and_point_auc_checked": len(metrics),
        "paired_rows_coverage_and_point_auc_checked": len(paired),
        "model_cohort_membership_equal_at_all_windows": True,
        "patient_center_consistent_at_all_models_and_windows": True,
        "prediction_members_match_bootstrap_patient_order": True,
    }


def cell_value(value: str):
    if value == "":
        return None
    if value in ("True", "False"):
        return value == "True"
    try:
        numeric = float(value)
    except ValueError:
        return value
    return int(numeric) if numeric.is_integer() else numeric


def _resolve_metrics_path(source: Path) -> Path:
    default_path = source / "bootstrap/weekly_metrics_patient_bootstrap_1000.csv"
    if default_path.is_file():
        return default_path
    candidates = sorted((source / "bootstrap").glob("weekly_metrics_patient_bootstrap_*.csv"))
    if len(candidates) == 1:
        return candidates[0]
    return default_path


def export(source: Path, output: Path, *, reference_model: str | None = None) -> None:
    paths = {
        "metrics": _resolve_metrics_path(source),
        "paired": source / "paired_auc_coverage.csv",
        "predictions": source / "patient_predictions.csv",
        "catalog": source / "model_catalog.csv",
        "export_audit": source / "EXPORT_AUDIT.json",
        "bootstrap_audit": source / "bootstrap/BOOTSTRAP_AUDIT.json",
        "bootstrap_order": source / "bootstrap_patient_order.csv",
        "bootstrap_counts": source / "bootstrap_patient_counts.npy",
        "bootstrap_replicates": source / "bootstrap/bootstrap_replicates.csv",
        "bootstrap_source_predictions": source / "patient_predictions.parquet",
    }
    before = {name: stat_state(path) for name, path in paths.items()}
    metrics, paired, catalog = (read_csv(paths[name]) for name in ("metrics", "paired", "catalog"))
    models = {row["model"] for row in catalog}
    windows = sorted({int(row["cutoff_exclusive_week"]) for row in metrics})
    if not models or len(catalog) != len(models) or not windows:
        raise ValueError("Source model/window catalogue is empty or has duplicate models")
    if reference_model is not None and reference_model not in models:
        raise ValueError(f"Reference model {reference_model!r} is not in model_catalog.csv")
    resolved_reference = reference_model if reference_model is not None else str(catalog[0]["model"])
    expected_metric_count = len(models) * len(windows) * 4
    expected_paired_count = len(models) * len(windows)
    if len(metrics) != expected_metric_count or len(paired) != expected_paired_count:
        raise ValueError("Source model/window coverage differs from the frozen experiment")
    keys = {(r["model"], r["cohort"], r["parse_view"], int(r["cutoff_exclusive_week"])) for r in metrics}
    expected = {
        (model, cohort, parse, cutoff)
        for model in models
        for cohort in (FULL, SENSITIVITY)
        for parse in ("strict", "compatible")
        for cutoff in windows
    }
    if keys != expected or len(keys) != len(metrics):
        raise ValueError("Metric rows have missing or duplicate source keys")
    paired_keys = {(r["model"], int(r["cutoff_exclusive_week"])) for r in paired}
    if paired_keys != {(model, cutoff) for model in models for cutoff in windows}:
        raise ValueError("Paired rows have missing or duplicate source keys")
    inherited = {
        name: json.loads(paths[name].read_text(encoding="utf-8")) for name in ("export_audit", "bootstrap_audit")
    }
    if inherited["export_audit"]["status"] != "PASS_FULL_ANONYMOUS_PATIENT_WINDOW_MODEL_EXPORT":
        raise ValueError("The source anonymous export is not audited")
    if inherited["bootstrap_audit"]["status"] != "PASS_ACTUAL_PATIENT_METRICS_AND_BOOTSTRAP":
        raise ValueError("The source patient bootstrap is not audited")
    bootstrap_audit = inherited["bootstrap_audit"]
    replicates = int(bootstrap_audit["bootstrap_replicates"])
    if (
        replicates < 1
        or bootstrap_audit["rows"] != len(metrics)
        or bootstrap_audit["replicate_rows"] != len(metrics) * replicates
        or bootstrap_audit["sampling_unit"] != "patient"
        or bootstrap_audit["replacement"] is not True
        or bootstrap_audit["shared_draws_across_models_and_weeks"] is not True
        or bootstrap_audit["auc_uses_only_verified_available_scores"] is not True
        or bootstrap_audit["undefined_draws_excluded_per_metric_and_counted"] is not True
    ):
        raise ValueError("Inherited continuous bootstrap protocol or source row counts differ")
    patient_order = read_csv(paths["bootstrap_order"])
    bootstrap_patients = {row["anonymous_patient_id"] for row in patient_order}
    n_patients = len(patient_order)
    multiplicities = np.load(paths["bootstrap_counts"], allow_pickle=False)
    if (
        n_patients == 0
        or len(bootstrap_patients) != n_patients
        or "" in bootstrap_patients
        or [int(row["patient_index"]) for row in patient_order] != list(range(n_patients))
        or multiplicities.shape != (replicates, n_patients)
        or not np.issubdtype(multiplicities.dtype, np.integer)
        or (multiplicities < 0).any()
        or not np.all(multiplicities.sum(axis=1) == n_patients)
    ):
        raise ValueError("Inherited continuous bootstrap patient order or draw multiplicities are invalid")
    validate_auc_intervals(metrics, replicates=replicates)
    validation = validate_predictions(
        paths["predictions"],
        metrics,
        paired,
        models,
        bootstrap_patients,
        windows=windows,
        reference_model=resolved_reference,
    )
    export_audit = inherited["export_audit"]
    if (
        validation["prediction_rows_checked_once"] != export_audit["rows"]
        or validation["unique_patients"] != export_audit["patient_count"]
        or validation["positive_patients"] != export_audit["positive_patients"]
        or validation["negative_patients"] != export_audit["negative_patients"]
        or validation["patients_by_center"] != export_audit["center_patients"]
        or len(models) != export_audit["model_count"]
        or len(windows) != export_audit["windows"]
    ):
        raise ValueError("Anonymous patient export and its inherited audit disagree")
    main = [row for row in metrics if row["parse_view"] == "compatible" and row["cohort"] == FULL]
    sensitivity = [row for row in metrics if row["parse_view"] == "compatible" and row["cohort"] == SENSITIVITY]
    if len(main) != expected_paired_count or len(sensitivity) != expected_paired_count:
        raise ValueError("The exported cohort tables are incomplete")
    output.mkdir(parents=True, exist_ok=False)
    all_metrics_name = f"source_all_metrics_{len(metrics)}.csv"
    shutil.copyfile(paths["metrics"], output / all_metrics_name)
    shutil.copyfile(paths["paired"], output / "paired_auc_coverage.csv")
    shutil.copyfile(paths["catalog"], output / "model_catalog.csv")
    write_csv(output / "continuous_main_auroc.csv", main)
    write_csv(output / "continuous_not_delivered_sensitivity.csv", sensitivity)
    tables = [
        (f"Main_{len(main)}", main),
        (f"Undelivered_sensitivity_{len(sensitivity)}", sensitivity),
        (f"Common_case_coverage_{len(paired)}", paired),
        (f"Original_metrics_{len(metrics)}", metrics),
        ("Model catalogue", catalog),
    ]
    workbook = Workbook()
    workbook.remove(workbook.active)
    for title, rows in tables:
        sheet = workbook.create_sheet(title)
        sheet.append(list(rows[0]))
        for row in rows:
            sheet.append([cell_value(value) for value in row.values()])
        for cell in sheet[1]:
            cell.font = Font(bold=True)
        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions
    workbook_path = output / "continuous_preterm_existing_auroc.xlsx"
    workbook.save(workbook_path)
    check = load_workbook(workbook_path, read_only=True, data_only=True)
    checked_cells = 0
    for sheet, (_, rows) in zip(check.worksheets, tables, strict=True):
        expected_rows = [list(rows[0])] + [[cell_value(value) for value in row.values()] for row in rows]
        for actual, expected_row in zip(sheet.values, expected_rows, strict=True):
            for value, expected_value in zip(actual, expected_row, strict=True):
                if isinstance(value, (int, float)) and isinstance(expected_value, (int, float)):
                    if not math.isclose(value, expected_value, rel_tol=1e-12, abs_tol=1e-12):
                        raise ValueError("Workbook numeric readback differs from its source")
                elif value != expected_value:
                    raise ValueError("Workbook readback differs from its source")
                checked_cells += 1
    check.close()
    for name, path in paths.items():
        if stat_state(path) != before[name]:
            raise ValueError("Frozen source changed during export")
    for filename, expected_csv_rows in (
        (all_metrics_name, metrics),
        ("paired_auc_coverage.csv", paired),
        ("continuous_main_auroc.csv", main),
        ("continuous_not_delivered_sensitivity.csv", sensitivity),
    ):
        if read_csv(output / filename) != expected_csv_rows:
            raise ValueError("Exported CSV readback differs from source fields")
    audit = {
        "status": "PASS_EXISTING_CONTINUOUS_AUROC_EXPORT",
        "task": "M1-05",
        "reference_model": resolved_reference,
        "models": len(models),
        "windows": len(windows),
        "main_rows": len(main),
        "sensitivity_rows": len(sensitivity),
        "source_all_metric_rows": len(metrics),
        "paired_rows": len(paired),
        "validation": validation,
        "xlsx_cells_readback_checked": checked_cells,
        "source_files": {name: {"path": str(path), "stat": before[name]} for name, path in paths.items()},
        "bootstrap": {
            "recomputed": False,
            "replicates": replicates,
            "sampling_unit": "patient",
            "patient_order_and_multiplicities_checked": True,
            "auc_interval_ranges_and_parse_view_consistency_checked": True,
            "ci": "inherited audited percentile 2.5/97.5 interval, shared draws across models/windows",
        },
        "scores": "same-generation-position true/false candidate logprob normalized conditional label score",
        "new_inference": False,
        "thresholds_or_models_selected": False,
        "tests_run": False,
        "digests_computed": False,
        "limitations": [
            "Within the three human-machine comparison tasks, only preterm continuous decision results are completed; VBAC and intraoperative hemorrhage have no completed window-by-window predictions.",
            "True label is frozen spontaneous preterm mechanism with delivery before 37 weeks; gestational week alone cannot reconstruct this label.",
            "Main table includes already delivered patients at later cutoffs and is retrospective history accumulation.",
            "AUROC uses each model's verified available scores; paired coverage is provided separately. Missing scores remain missing.",
            "The not-delivered cohort has no positive cases at cutoff <37 weeks, so that AUROC is undefined.",
            "The source is an existing research reference, without new physician adjudication or a new blind cohort.",
            "Windows are not pooled into independent rows for AUROC or bootstrap.",
        ],
    }
    (output / "AUDIT.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "README.md").write_text(
        "# Existing continuous-decision AUROC results\n\n"
        f"Completed M1-05 spontaneous preterm-birth results: {len(models)} models and {len(windows)} cutoffs "
        f"(weeks {min(windows)} through {max(windows)}). "
        f"The main table has {validation['unique_patients']:,} patients "
        f"({validation['positive_patients']:,} positive, {validation['negative_patients']:,} negative) at each cutoff "
        f"and {len(main)} rows; the undelivered sensitivity analysis has {len(sensitivity)} rows.\n\n"
        "`continuous_main_auroc.csv` uses compatible parsing in the full fixed test set; "
        "`continuous_not_delivered_sensitivity.csv` uses compatible parsing in the undelivered cohort. "
        f"`{all_metrics_name}` retains all original strict/compatible results for both cohorts. "
        f"`paired_auc_coverage.csv` describes cases with scores shared with `{resolved_reference}`. The workbook contains these tables and the model catalogue.\n\n"
        f"A single pass checks {validation['prediction_rows_checked_once']:,} anonymous source rows, patient/model-window uniqueness, denominators and score coverage. "
        f"Point estimates are independently recalculated from actual labels and continuous scores; 95% confidence intervals reuse {replicates:,} audited patient bootstrap draws. "
        "No new inference or repeated bootstrap is performed.\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": audit["status"], "output": str(output), "validation": validation}, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, required=True, help="Reviewed anonymous prediction and patient bootstrap package"
    )
    parser.add_argument("--output", type=Path, required=True, help="New AUROC export directory")
    parser.add_argument(
        "--reference-model",
        default=None,
        help="Optional reference model identifier in model_catalog.csv (defaults to the first catalog entry).",
    )
    args = parser.parse_args()
    export(args.source, args.output, reference_model=args.reference_model)


if __name__ == "__main__":
    main()

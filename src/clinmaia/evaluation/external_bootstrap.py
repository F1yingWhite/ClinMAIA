"""Export 1,000 patient-cluster bootstrap replicates from frozen external predictions.

Uses the complete source cohort, never the outcome-selected historical subset.
This is a statistical supplement to historical predictions, not a new blind trial.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import openpyxl
from sklearn.metrics import precision_recall_curve, roc_curve
from threadpoolctl import threadpool_limits

from clinmaia.clinical.general_obstetrics import LEGACY_PROFILE, PROFILE, validate_protocol
from clinmaia.config import find_repository_root
from clinmaia.evaluation.binary_metrics import (
    intervals,
    metric_names,
    native,
    verified_point,
    weighted_metrics,
)
from clinmaia.evaluation.study_metrics import parse_output

METRICS = metric_names(include_ba=True)
REPLICATES = 1000
SEED = 20260924
OURS = "s3-v3-step500"
GROUPS = (("hefei", "M1-05"), ("nanjing", "M1-05"), ("nanjing", "M4-06"), ("ningxia", "M1-05"))
SUPPORT = ((1671, 90), (27804, 1067), (462, 97), (1880, 34))


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    with Path(path).open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def save(path, obj):
    with Path(path).open("x") as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def state(path):
    stat = Path(path).stat()
    return {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns, "inode": stat.st_ino, "device": stat.st_dev}


def key(row):
    return row["center"], row["task_id"], row["sample_id"]


def number_equal(a, b):
    return a is None and b is None or a is not None and b is not None and math.isclose(a, b, abs_tol=1e-12)


def parsed(row, protocol):
    if row.get("status") == "completed" and row.get("finish_reason") == "stop":
        try:
            value = parse_output(row["output"], "prediction", row["task_id"], protocol)
            if type(value) is bool:
                return int(value)
        except (ValueError, TypeError, KeyError):
            pass
    return 2


def bootstrap(y, p, score, inverse, counts):
    output = np.empty((REPLICATES, len(METRICS)))
    for start in range(0, REPLICATES, 32):
        weights = counts[start : start + 32, inverse].astype(np.float64)
        output[start : start + len(weights)] = weighted_metrics(y, p, score, weights, include_ba=True)
    # Validate real resampled data against sklearn and the independent confusion formulas.
    for replicate in (0, 499, 999):
        indices = np.repeat(np.arange(len(y)), counts[replicate, inverse])
        expected = verified_point(y[indices], p[indices], score[indices], include_ba=True)
        if not np.allclose(output[replicate], expected, atol=1e-12, rtol=1e-12, equal_nan=True):
            raise ValueError("Real bootstrap replicate failed independent numerical verification")
    return output


def draw_clusters(private, center, task, scope, patients, seed):
    labels, inverse = np.unique(patients, return_inverse=True)
    if not len(labels):
        raise ValueError("Cannot resample an empty patient cohort")
    counts = np.random.default_rng(seed).multinomial(
        len(labels), np.full(len(labels), 1 / len(labels)), size=REPLICATES
    )
    np.savez_compressed(private / f"{center}_{task}_{scope}_draws.npz", patient_keys=labels, multiplicities=counts)
    if not np.all(counts.sum(axis=1) == len(labels)):
        raise ValueError("Bootstrap patient count changed")
    return inverse, counts, len(labels)


def write_curves(writer, center, task, scope, model, y, score):
    if len(set(y)) == 2:
        fpr, tpr, thresholds = roc_curve(y, score, drop_intermediate=False)
        for x, value, threshold in zip(fpr, tpr, thresholds, strict=True):
            writer.writerow([center, task, scope, model, "ROC", x, value, threshold, len(y), int(y.sum())])
    if y.sum():
        precision, recall, thresholds = precision_recall_curve(y, score)
        for i, (x, value) in enumerate(zip(recall, precision, strict=True)):
            writer.writerow(
                [
                    center,
                    task,
                    scope,
                    model,
                    "PR",
                    x,
                    value,
                    thresholds[i] if i < len(thresholds) else "",
                    len(y),
                    int(y.sum()),
                ]
            )


def export_workbook(report, records, comparisons):
    book = openpyxl.Workbook()
    first = book.active
    first.title = "Notes"
    for line in (
        "Statistical supplement to historical external evaluations using complete sources; not a new blinded evaluation. No candidates selected by post hoc exclusion are used.",
        "Within each centre/task, resample source-patient clusters 1,000 times with a fixed seed and percentile 95% confidence intervals.",
        "full_source retains all classification failures. Full-cohort AUROC/AP are blank when score coverage is incomplete; available_scores is reported separately.",
        "common_scores uses the model set prespecified by score coverage in the original table; results apply only to cases scored by all selected models.",
        "AP is average precision, not trapezoidal PR area. Regression MAPE and retrieval Recall@K do not apply to these binary results.",
        "Degenerate or undefined bootstrap replicates are not assigned fabricated values; valid counts and degeneracy flags are reported for each metric.",
        "paired_delta computes our model minus each comparator using the same patient resample. Intervals are unadjusted for multiple comparisons and do not establish state of the art.",
    ):
        first.append([line])
    first.column_dimensions["A"].width = 130
    header = list(records[0])
    expected = []
    for center in dict.fromkeys(c for c, _ in GROUPS):
        sheet = book.create_sheet(center)
        sheet.append(header)
        for record in records:
            if record["center"] == center:
                values = [record[k] for k in header]
                sheet.append(values)
                expected.append((center, sheet.max_row, values))
        sheet.freeze_panes = "E2"
        sheet.auto_filter.ref = sheet.dimensions
    paired = book.create_sheet("paired_delta")
    if comparisons:
        paired.append(list(comparisons[0]))
        for row in comparisons:
            values = list(row.values())
            paired.append(values)
            expected.append((paired.title, paired.max_row, values))
    path = report / "full_source_23_models_1000_bootstrap.xlsx"
    book.save(path)
    reread = openpyxl.load_workbook(path, read_only=True, data_only=True)
    checked = 0
    lookup = {(title, index): values for title, index, values in expected}
    for sheet in reread:
        if sheet.title == "Notes":
            continue
        for index, values in enumerate(sheet.iter_rows(values_only=True), 1):
            if index == 1:
                continue
            expected_values = lookup.pop((sheet.title, index))
            for actual, expected_value in zip(values, expected_values, strict=True):
                if isinstance(expected_value, float):
                    if actual is None or not math.isclose(actual, expected_value, abs_tol=1e-12):
                        raise ValueError("Workbook numeric readback mismatch")
                elif actual != expected_value:
                    raise ValueError("Workbook readback mismatch")
                checked += 1
    if lookup:
        raise ValueError("Workbook rows missing")
    reread.close()
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, type=Path, help="Admitted complete-source prediction snapshot")
    parser.add_argument("--protocol-profile", choices=[PROFILE, LEGACY_PROFILE], default=PROFILE)
    parser.add_argument("--output-name", required=True, help="Dedicated report and protected output directory name")
    parser.add_argument("--patient-clusters", type=Path, required=True)
    parser.add_argument("--patient-audit", type=Path, required=True)
    args = parser.parse_args()
    repository_root = find_repository_root(Path(__file__))
    if Path(args.output_name).name != args.output_name or args.output_name.startswith("."):
        parser.error("--output-name must be one dedicated output directory name")
    snapshot = args.snapshot.resolve(strict=True)
    os.umask(0o077)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    private = repository_root / "outputs/protected" / args.output_name / stamp
    report = repository_root / "outputs/reports" / args.output_name / stamp
    private.mkdir(parents=True, exist_ok=False)
    report.mkdir(parents=True, exist_ok=False)
    source_paths = [
        snapshot / name
        for name in (
            "references.jsonl",
            "PREDICTION_SNAPSHOT.jsonl",
            "PROTOCOL.json",
            "RESULTS.json",
            "independent_audit/AUDIT.json",
        )
    ]
    source_paths += [args.patient_clusters.resolve(), args.patient_audit.resolve(), Path(__file__).resolve()]
    source_paths += [Path(__file__).with_name(name) for name in ("binary_metrics.py", "study_metrics.py")]
    source_states = {str(path): state(path) for path in source_paths}
    old = read(snapshot / "RESULTS.json")
    if read(snapshot / "independent_audit/AUDIT.json")["status"] != "PASS_INDEPENDENT_QWEN72_TRANSPORT_REASSESSMENT":
        raise ValueError("Input snapshot has not passed its original audit")
    protocol = read(snapshot / "PROTOCOL.json")
    validate_protocol(protocol, profile=args.protocol_profile)
    patient_audit = read(args.patient_audit)
    if patient_audit["status"] != "PASS_COMPLETE_SOURCE_LOCAL_PATIENT_BINDING":
        raise ValueError("Patient binding audit has not passed")
    if (
        Path(patient_audit["mapping"]).resolve() != args.patient_clusters.resolve()
        or Path(patient_audit["references"]).resolve() != (snapshot / "references.jsonl").resolve()
        or patient_audit["missing_rows"] != 0
    ):
        raise ValueError("Patient binding audit does not describe the selected complete mapping")
    references = list(rows(snapshot / "references.jsonl"))
    lookup = {key(row): row for row in references}
    patient_rows = list(rows(args.patient_clusters))
    patients = {key(row): row for row in patient_rows}
    if len(lookup) != len(references) or len(patients) != len(patient_rows) or patients.keys() != lookup.keys():
        raise ValueError("Duplicate or incomplete patient membership")
    if patient_audit["reference_rows"] != len(references) or patient_audit["mapped_rows"] != len(patient_rows):
        raise ValueError("Patient binding audit row counts changed")
    if any(not row.get("patient_key") or not row.get("patient_key_basis") for row in patient_rows):
        raise ValueError("Missing source patient identity; sample IDs must not be substituted")
    predictions = {}
    for row in rows(snapshot / "PREDICTION_SNAPSHOT.jsonl"):
        k = key(row)
        if k not in lookup:
            raise ValueError("Prediction outside frozen reference membership")
        model = row["model"]
        table = predictions.setdefault(model, {})
        if k in table:
            raise ValueError("Duplicate prediction identity")
        table[k] = (parsed(row, protocol), row.get("positive_score"))
    models = sorted(predictions, key=lambda name: (name != OURS, name))
    if len(models) != 23 or any(table.keys() != lookup.keys() for table in predictions.values()):
        raise ValueError("Expected full 23-model frozen prediction matrix")
    save(
        private / "PROTOCOL.json",
        {
            "scope": "Complete source historical external evaluation; no outcome-selected subset",
            "replicates": REPLICATES,
            "seed": SEED,
            "method": "patient_cluster_percentile_bootstrap",
            "ci_percentiles": [2.5, 97.5],
            "model_comparisons": "paired within full and common scopes",
            "auc": "standard tied-score ROC AUC; positive score direction unchanged",
            "ap": "noninterpolated average precision, not trapezoidal PR AUC",
            "missing_scores": "full-cohort AUC/AP undefined; available score subset explicitly separate",
            "single_class_resamples": "undefined metrics omitted from percentiles; valid replicate counts reported",
            "source_snapshot": str(snapshot),
            "source_states": source_states,
            "patient_key_basis": [
                json.loads(value)
                for value in sorted({json.dumps(r["patient_key_basis"], sort_keys=True) for r in patient_rows})
            ],
            "new_training_or_inference": False,
            "cohort_or_label_changes": False,
        },
    )
    records, comparisons, coverage, point_checks = [], [], [], 0
    with (
        threadpool_limits(limits=1),
        (report / "bootstrap_replicates.csv").open("x", newline="") as stream,
        (report / "roc_pr_points.csv").open("x", newline="") as curve_stream,
    ):
        draws_writer = csv.writer(stream)
        draws_writer.writerow(["center", "task", "scope", "model", "replicate", *METRICS])
        curve_writer = csv.writer(curve_stream)
        curve_writer.writerow(["center", "task", "scope", "model", "curve", "x", "y", "threshold", "rows", "positive"])
        for group_index, ((center, task), (n, positive)) in enumerate(zip(GROUPS, SUPPORT, strict=True)):
            cohort = [r for r in references if r["center"] == center and r["task_id"] == task]
            keys = [key(row) for row in cohort]
            y = np.asarray([int(parse_output(json.dumps(r["answer"]), "prediction", task, protocol)) for r in cohort])
            if (len(y), int(y.sum())) != (n, positive):
                raise ValueError("Frozen source support changed")
            patient_keys = np.asarray([patients[k]["patient_key"] for k in keys])
            audited_group = next(
                group for group in patient_audit["groups"] if (group["center"], group["task_id"]) == (center, task)
            )
            if (
                audited_group["samples"] != len(keys)
                or audited_group["patients"] != len(np.unique(patient_keys))
                or audited_group["missing"] != 0
            ):
                raise ValueError("Patient cluster support differs from its binding audit")
            p = {model: np.asarray([predictions[model][k][0] for k in keys]) for model in models}
            s = {model: np.asarray([predictions[model][k][1] for k in keys], dtype=float) for model in models}
            if any(
                np.any(np.isinf(a)) or np.any((a[np.isfinite(a)] < 0) | (a[np.isfinite(a)] > 1)) for a in s.values()
            ):
                raise ValueError("Invalid continuous score")
            previous = next(g for g in old["groups"] if (g["center"], g["task"]) == (center, task))
            old_rows = {
                r["model"]: r
                for r in previous["views"]["original_full_source"]["all23_results_provisional_until_complete"]
            }
            common_models = previous["common_score_models_fixed_from_original_coverage"]
            common = np.logical_and.reduce([np.isfinite(s[m]) for m in common_models])
            scopes = [("full_source", np.ones(n, dtype=bool), models), ("common_scores", common, common_models)]
            for model in models:
                present = np.isfinite(s[model])
                if 0 < present.sum() < n:
                    scopes.append(("available_scores_" + model, present, [model]))
            for scope_index, (scope, mask, chosen_models) in enumerate(scopes):
                ys = y[mask]
                if not len(ys):
                    continue
                inverse, counts, patient_count = draw_clusters(
                    private, center, task, scope, patient_keys[mask], SEED + group_index * 100 + scope_index
                )
                bootstrap_values, point_values = {}, {}
                for model in chosen_models:
                    ps, ss = p[model][mask], s[model][mask]
                    point = verified_point(ys, ps, ss, include_ba=True)
                    if scope == "full_source":
                        for metric, value in zip(METRICS[:9], native(point[:9]), strict=True):
                            if not number_equal(value, old_rows[model]["metrics"][metric]):
                                raise ValueError(f"Historical point metric mismatch: {center}/{task}/{model}/{metric}")
                            point_checks += 1
                    samples = bootstrap(ys, ps, ss, inverse, counts)
                    if scope == "full_source" and not np.isfinite(ss).all():
                        point[7:9] = np.nan
                        samples[:, 7:9] = np.nan
                    bootstrap_values[model], point_values[model] = samples, point
                    for metric, estimate, ci in zip(METRICS, native(point), intervals(samples), strict=True):
                        records.append(
                            {
                                "center": center,
                                "task": task,
                                "scope": scope,
                                "model": model,
                                "metric": metric,
                                "estimate": estimate,
                                "ci_low": ci["low"],
                                "ci_high": ci["high"],
                                "valid_replicates": ci["valid_replicates"],
                                "degenerate": ci["degenerate"],
                                "rows": len(ys),
                                "patients": patient_count,
                                "positive": int(ys.sum()),
                                "negative": int(len(ys) - ys.sum()),
                                "valid_outputs": int((ps != 2).sum()),
                                "score_rows": int(np.isfinite(ss).sum()),
                                "replicates": REPLICATES,
                                "small_support": bool(min(ys.sum(), len(ys) - ys.sum()) < 5 or patient_count < 10),
                            }
                        )
                    for replicate, values in enumerate(samples, 1):
                        draws_writer.writerow([center, task, scope, model, replicate, *native(values)])
                    if np.isfinite(ss).all():
                        write_curves(curve_writer, center, task, scope, model, ys, ss)
                    coverage.append(
                        {
                            "center": center,
                            "task": task,
                            "scope": scope,
                            "model": model,
                            "rows": len(ys),
                            "patients": patient_count,
                            "score_rows": int(np.isfinite(ss).sum()),
                        }
                    )
                    print(
                        json.dumps(
                            {"center": center, "task": task, "scope": scope, "model": model, "replicates": REPLICATES}
                        ),
                        flush=True,
                    )
                if OURS in chosen_models and scope in ("full_source", "common_scores"):
                    for model in chosen_models:
                        if model == OURS:
                            continue
                        differences = bootstrap_values[OURS] - bootstrap_values[model]
                        observed = point_values[OURS] - point_values[model]
                        for metric, value, ci in zip(METRICS, native(observed), intervals(differences), strict=True):
                            comparisons.append(
                                {
                                    "center": center,
                                    "task": task,
                                    "scope": scope,
                                    "comparator": model,
                                    "metric": metric,
                                    "ours_minus_comparator": value,
                                    "ci_low": ci["low"],
                                    "ci_high": ci["high"],
                                    "valid_replicates": ci["valid_replicates"],
                                    "multiplicity_adjusted": False,
                                }
                            )
    for filename, data in (
        ("metrics_ci.csv", records),
        ("paired_differences_ci.csv", comparisons),
        ("coverage.csv", coverage),
    ):
        with (report / filename).open("x", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    checked = export_workbook(report, records, comparisons)
    if any(state(path) != original for path, original in source_states.items()):
        raise ValueError("Source changed during computation")
    audit = {
        "status": "PASS_EXTERNAL_HISTORICAL_PATIENT_BOOTSTRAP_EXPORT",
        "source_rows": len(references),
        "models": len(models),
        "groups": len(GROUPS),
        "replicates": REPLICATES,
        "historical_point_values_verified": point_checks,
        "model_scope_rows": len(coverage),
        "metric_ci_rows": len(records),
        "paired_ci_rows": len(comparisons),
        "workbook_cells_verified": checked,
        "real_resamples_verified_against_sklearn_per_model_scope": 3,
        "report": str(report),
        "private": str(private),
        "source_states": source_states,
        "new_inference": False,
        "independent_blind_validation_claimed": False,
    }
    save(private / "AUDIT.json", audit)
    save(report / "AUDIT.json", {k: v for k, v in audit.items() if k not in ("private", "source_states")})
    with (report / "README.md").open("x") as stream:
        stream.write(
            "# Historical external results from complete sources: patient-cluster bootstrap\n\n"
            "There are 31,817 task inputs, four centre-task groups and 23 models. Each group uses 1,000 source-patient cluster resamples and percentile 95% confidence intervals. "
            "All records from each sampled patient remain together; models share draws for paired differences. Patient identities remain protected.\n\n"
            "These tables recalculate existing complete-source results without post hoc exclusion candidates. Cases have already been exposed during research, so this is not a new independent blinded evaluation. "
            "full_source retains all classification failures. Full-cohort AUROC/AP are blank with incomplete scores; available_scores reports conditional results separately. "
            "common_scores uses the model set prespecified by score coverage in the original table and has a different denominator.\n\n"
            "metrics_ci.csv is a long table; bootstrap_replicates.csv retains all metrics for each draw. roc_pr_points.csv contains coordinates and thresholds; "
            "the first ROC threshold, inf, denotes no positive predictions, and the final PR point has no threshold. "
            "paired_differences_ci.csv reports our model minus comparators without multiplicity correction. Single-class resamples have undefined AUROC; valid replicate counts are reported. "
            "Degenerate intervals do not establish stability. AP is average precision, not trapezoidal PR area.\n\n"
            "This batch covers only four retained external groups. Ten-centre coverage, other tasks and public datasets remain separate requirements; this export does not establish completion of that broader objective.\n"
        )
    print(
        json.dumps(
            {"status": audit["status"], "report": str(report), "model_scope_rows": len(coverage)}, ensure_ascii=False
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()

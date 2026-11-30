"""Score three-task predictions against protected references and frozen patient draws.

Historical label contracts remain attached to each result."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from collections.abc import Sequence
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

import clinmaia
from clinmaia import cli, config as runtime_config
from clinmaia.evaluation import binary_metrics, patient_bootstrap
from clinmaia.evaluation.binary_metrics import intervals, matrix, metric_names, native, verified_point
from clinmaia.evaluation.patient_bootstrap import bootstrap, load_frozen_draws

SCHEMA_VERSION = "three_task_results_v1"
TASKS = frozenset({"M1-05", "M4-02", "M4-06"})
CASE_FIELDS = ("model", "sample_id", "center", "task", "patient_key", "truth", "prediction", "score")
METRIC_FIELDS = (
    "cohort",
    "version",
    "track",
    "source_id",
    "center",
    "task",
    "scope",
    "model",
    "metric",
    "point",
    "estimate",
    "low",
    "high",
    "ci_low",
    "ci_high",
    "valid_replicates",
    "degenerate",
    "rows",
    "positive",
    "negative",
    "patients",
    "valid_outputs",
    "invalid_outputs",
    "score_rows",
    "score_positive_rows",
    "bootstrap_patient_frame",
    "bootstrap_source_rows",
    "bootstrap_score_mask_only",
)
RESULT_ID = ("source_id", "center", "task", "scope", "model")


def file_state(path: Path) -> dict:
    current = path.stat()
    return {
        "bytes": current.st_size,
        "mtime_ns": current.st_mtime_ns,
        "inode": current.st_ino,
        "device": current.st_dev,
    }


class Sources:
    """Capture and recheck real input/source-code metadata without digests."""

    def __init__(self, root: Path):
        self.root = root
        self.states: dict[str, dict[str, int]] = {}

    def capture(self, value: str | Path) -> Path:
        path = Path(value)
        path = (self.root / path).resolve() if not path.is_absolute() else path.resolve()
        if not path.is_file():
            raise ValueError(f"Expected regular input file: {path}")
        before = file_state(path)
        if str(path) in self.states and self.states[str(path)] != before:
            raise ValueError("An admitted source changed between reads")
        self.states[str(path)] = before
        return path

    def read(self, value: str | Path):
        return json.loads(self.capture(value).read_text(encoding="utf-8"))

    def check(self) -> None:
        if any(file_state(Path(path)) != before for path, before in self.states.items()):
            raise ValueError("An admitted source changed during scoring")


def save(path: Path, value) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def read_records(sources: Sources, descriptor: dict):
    path = sources.capture(descriptor["path"])
    format_name = descriptor["format"]
    fields, defaults = descriptor["fields"], descriptor.get("defaults", {})
    if not isinstance(fields, dict) or set(fields) & set(defaults):
        raise ValueError("Each canonical field must have one explicit mapping or default")

    def mapped(row, line):
        if not isinstance(row, dict) or any(name not in row for name in fields.values()):
            raise ValueError(f"Missing mapped source field: {path}:{line}")
        return {**defaults, **{name: row[field] for name, field in fields.items()}, "_source_line": line}

    with path.open(encoding="utf-8-sig", newline="") as stream:
        if format_name == "jsonl":
            for line_number, line in enumerate(stream, 1):
                if not line.endswith("\n"):
                    raise ValueError(f"Incomplete JSONL source line: {path}:{line_number}")
                if line.strip():
                    yield mapped(json.loads(line), line_number)
        elif format_name == "csv":
            for line_number, row in enumerate(csv.DictReader(stream), 2):
                yield mapped(row, line_number)
        else:
            raise ValueError("Explicit source format must be jsonl or csv")


def binary(value, *, prediction=False) -> int:
    permitted = (0, 1, 2) if prediction else (0, 1)
    if isinstance(value, str):
        if value not in tuple(str(item) for item in permitted):
            raise ValueError("Invalid or unknown classification value; no negative imputation")
        value = int(value)
    if value not in permitted or not isinstance(value, (int, bool)):
        raise ValueError("Truth requires 0/1 and predictions require 0/1/2")
    return int(value)


def score_value(value, kind: str) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ValueError("A hard Boolean label is not a continuous score")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError("Missing scores must be explicit null/empty; nonfinite scores are rejected")
    if kind == "verified_probability" and not 0 <= numeric <= 1:
        raise ValueError("Admitted probability is outside [0,1]")
    return numeric


def identity(row: dict, fields: Sequence[str]) -> tuple:
    values = tuple(row[field] for field in fields)
    if any(value is None or value == "" for value in values):
        raise ValueError("Empty source identity field")
    return values


def unique(records, fields: Sequence[str]) -> dict:
    result = {}
    for row in records:
        key = identity(row, fields)
        if key in result:
            raise ValueError("Duplicate protected reference or patient binding")
        result[key] = row
    return result


def admitted_input_states(source: dict, sources: Sources) -> int:
    """Bind data inputs to a prior passed audit, independently of legacy code."""
    descriptor = source["state_ledger"]
    ledger = sources.read(descriptor["path"])
    if ledger["status"] != descriptor["expected_status"]:
        raise ValueError("The source input-state ledger was not admitted")
    states = ledger[descriptor["states_field"]]
    inputs = {
        source["cases"]["path"],
        source["references"]["path"],
        source["patient_bindings"]["path"],
        *(group["draws"] for group in source["groups"]),
    }
    for value in inputs:
        path = sources.capture(value)
        old = states.get(str(path))
        raw_state = sources.states[str(path)]
        current: dict[str, int] | list[int] = raw_state
        if descriptor["state_format"] == "tuple_size_mtime_inode_device":
            current = [raw_state[field] for field in ("bytes", "mtime_ns", "inode", "device")]
        elif descriptor["state_format"] != "named_bytes_mtime_inode_device":
            raise ValueError("Unknown input-state ledger metadata format")
        if old != current:
            raise ValueError("A data input differs from its prior admitted source state")
    return len(inputs)


def collect_source(source: dict, contracts: dict, sources: Sources) -> tuple[dict, dict]:
    if source["track"] != "strict" or source["membership"] != "frozen":
        raise ValueError("This scorer requires already frozen strict-classification membership")
    if source["patient_namespace"] != "source_center_json_pair":
        raise ValueError("Frozen patient keys must explicitly preserve their source-center namespace")
    kind = source["score_kind"]
    if kind not in ("verified_probability", "verified_ranking_score"):
        raise ValueError("Continuous score kind must be explicitly admitted")
    admission = source["admission"]
    if sources.read(admission["path"])["status"] != admission["expected_status"]:
        raise ValueError("The existing scored-case source admission did not pass")
    admitted_states = admitted_input_states(source, sources)
    models = source["models"]
    if not models or len(models) != len(set(models)):
        raise ValueError("Models must be an explicit nonempty unique list")
    id_fields = source["identity_fields"]
    if not {"sample_id", "task"} <= set(id_fields) or set(id_fields) - {"center", "sample_id", "task"}:
        raise ValueError("Identity must bind sample/task and may also bind its source center")
    refs = unique(read_records(sources, source["references"]), id_fields)
    bindings = unique(read_records(sources, source["patient_bindings"]), id_fields)
    if not refs or refs.keys() != bindings.keys():
        raise ValueError("Reference and patient-binding identities differ")
    for key, ref in refs.items():
        task = ref["task"]
        if task not in TASKS or task not in contracts:
            raise ValueError("Source task lacks an explicit three-task label contract")
        answer = ref["answer"]
        answer = json.loads(answer) if isinstance(answer, str) else answer
        field = contracts[task]["field"]
        if not isinstance(answer, dict) or set(answer) != {field} or type(answer[field]) is not bool:
            raise ValueError("Protected label differs from its explicit frozen label contract")
        ref["truth"] = int(answer[field])
        if not bindings[key].get("patient_key") or not bindings[key].get("center"):
            raise ValueError("Source patient identity and center must be explicit")
        patient = json.loads(bindings[key]["patient_key"])
        if (
            not isinstance(patient, list)
            or len(patient) != 2
            or patient[0] != bindings[key]["center"]
            or not isinstance(patient[1], str)
            or not patient[1]
        ):
            raise ValueError("Patient key differs from its declared source-center namespace")
    tables: dict[str, dict[tuple, dict]] = {model: {} for model in models}
    total = 0
    for row in read_records(sources, source["cases"]):
        if any(field not in row for field in CASE_FIELDS):
            raise ValueError("Scored-case adapter lacks a required canonical field")
        model, key = row["model"], identity(row, id_fields)
        if model not in tables or key not in refs or key in tables[model]:
            raise ValueError("Extra model/case, unknown source member, or duplicate scored case")
        ref, binding = refs[key], bindings[key]
        row["truth"] = binary(row["truth"])
        row["prediction"] = binary(row["prediction"], prediction=True)
        row["score"] = score_value(row["score"], kind)
        if row["truth"] != ref["truth"] or any(row[field] != binding[field] for field in ("patient_key", "center")):
            raise ValueError("Case label, patient or center differs from its protected source binding")
        for field in ("inference_source", "inference_version"):
            if not row.get(field):
                raise ValueError("Case must retain explicit same-run inference source and version")
        line = row.get("inference_source_line")
        if isinstance(line, str) and line.isdecimal():
            line = int(line)
        if not isinstance(line, int) or isinstance(line, bool) or line < 1:
            raise ValueError("Case lacks its original inference source line")
        row["inference_source_line"] = line
        tables[model][key] = row
        total += 1
    if any(table.keys() != refs.keys() for table in tables.values()):
        raise ValueError("Every configured model must retain every frozen source member")
    if total != len(models) * len(refs):
        raise ValueError("Scored-case row count differs from complete model membership")
    if source.get("expected_records") is not None and len(refs) != source["expected_records"]:
        raise ValueError("Source record count differs from its configured frozen support")
    actual_groups = {(row["center"], row["task"]) for row in tables[models[0]].values()}
    declared_groups = {
        (group["center"], group["task"]) for group in source["groups"] if group["source_centers"] == [group["center"]]
    }
    if actual_groups != declared_groups:
        raise ValueError("Explicit source-center groups must cover the complete frozen membership")
    return tables, {
        "source_id": source["id"],
        "records": len(refs),
        "model_case_rows": total,
        "models": len(models),
        "prior_admitted_data_states_verified": admitted_states,
    }


def result_record(source, group, contract, scope, model, cases, full_rows, full_patients, mask, y, p, scores, values):
    point = verified_point(y, p, scores, include_ba=source.get("include_ba", False))
    if scope == "full_source" and not np.isfinite(scores).all():
        point[7:9], values[:, 7:9] = np.nan, np.nan
    names = metric_names(include_ba=source.get("include_ba", False))
    selected = [row for row, keep in zip(cases, mask, strict=True) if keep]
    available = np.isfinite(scores)
    return {
        "cohort": source["cohort"],
        "version": source["version"],
        "track": source["track"],
        "source_id": source["id"],
        "center": group["center"],
        "task": group["task"],
        "scope": scope,
        "model": model,
        "rows": len(y),
        "positive": int(y.sum()),
        "negative": int(len(y) - y.sum()),
        "patients": len({row["patient_key"] for row in selected}),
        "valid_outputs": int((p != 2).sum()),
        "invalid_outputs": int((p == 2).sum()),
        "score_rows": int(available.sum()),
        "score_positive_rows": int(y[available].sum()),
        "metrics": dict(zip(names, native(point), strict=True)),
        "ci": dict(zip(names, intervals(values), strict=True)),
        "matrix": matrix(y, p),
        "inference_model": model,
        "inference_versions": sorted({row["inference_version"] for row in selected}),
        "inference_sources": sorted({row["inference_source"] for row in selected}),
        "bootstrap_replicates": len(values),
        "bootstrap_patient_frame": full_patients,
        "bootstrap_source_rows": full_rows,
        "bootstrap_score_mask_only": scope != "full_source",
        "common_models": len(source["models"]) if scope == "common_scores" else None,
        "small_support": len({row["patient_key"] for row in selected}) < 10
        or min(int(y.sum()), len(y) - int(y.sum())) < 5,
        "label_contract": contract,
        "hemorrhage_threshold": contract.get("threshold") if group["task"] == "M4-06" else None,
        "auc_scope": scope if available.all() else "missing_full_source_scores_see_available_scores",
    }


def score_source(source, contracts, tables, sources, metric_writer, replicate_writer, case_writer):
    names = metric_names(include_ba=source.get("include_ba", False))
    results, coverage, common_coverage = [], [], []
    groups, seen = source["groups"], set()
    for table in tables.values():
        for key in sorted(table):
            case_writer.write(
                json.dumps({**table[key], "source_id": source["id"]}, ensure_ascii=False, allow_nan=False) + "\n"
            )
    for group in groups:
        group_key = group["center"], group["task"]
        if group_key in seen or group["task"] not in contracts:
            raise ValueError("Duplicate output group or task without a label contract")
        seen.add(group_key)
        centers = group["source_centers"]
        if not centers or len(centers) != len(set(centers)):
            raise ValueError("Each group requires explicit unique source centers")
        first = tables[source["models"][0]]
        keys = sorted(
            (key for key, row in first.items() if row["task"] == group["task"] and row["center"] in centers),
            key=lambda key: (first[key]["sample_id"], first[key]["center"]),
        )
        if not keys:
            raise ValueError("Configured source group has no frozen members")
        rows = [first[key] for key in keys]
        y = np.asarray([row["truth"] for row in rows], dtype=int)
        patients = [row["patient_key"] for row in rows]
        for field, actual in (("rows", len(rows)), ("positive", int(y.sum())), ("negative", int(len(y) - y.sum()))):
            if field in group.get("expected_support", {}) and group["expected_support"][field] != actual:
                raise ValueError("Actual group support differs from the declared frozen source")
        draws = load_frozen_draws(sources.capture(group["draws"]), patients, replicates=1000)
        arrays, common = {}, np.ones(len(keys), dtype=bool)
        for model in source["models"]:
            cases = [tables[model][key] for key in keys]
            if any(
                row["truth"] != truth or row["patient_key"] != patient
                for row, truth, patient in zip(cases, y, patients, strict=True)
            ):
                raise ValueError("Cross-model label or patient identity differs")
            p = np.asarray([row["prediction"] for row in cases], dtype=int)
            scores = np.asarray([np.nan if row["score"] is None else row["score"] for row in cases])
            arrays[model] = cases, p, scores
            common &= np.isfinite(scores)
            coverage.append(
                {
                    "source_id": source["id"],
                    "center": group["center"],
                    "task": group["task"],
                    "model": model,
                    "rows": len(keys),
                    "patients": len(draws.patient_keys),
                    "positive": int(y.sum()),
                    "negative": int(len(y) - y.sum()),
                    "invalid_outputs": int((p == 2).sum()),
                    "score_rows": int(np.isfinite(scores).sum()),
                    "score_positive_rows": int(y[np.isfinite(scores)].sum()),
                }
            )
        common_coverage.append(
            {
                "source_id": source["id"],
                "center": group["center"],
                "task": group["task"],
                "models": len(source["models"]),
                "source_rows": len(keys),
                "rows": int(common.sum()),
                "positive": int(y[common].sum()),
                "negative": int(common.sum() - y[common].sum()),
                "patients": len(set(np.asarray(patients)[common])),
                "bootstrap_patient_frame": len(draws.patient_keys),
            }
        )
        scopes = [("full_source", np.ones(len(keys), dtype=bool), source["models"])]
        for model, (_, _, scores) in arrays.items():
            available = np.isfinite(scores)
            if 0 < available.sum() < len(keys):
                scopes.append(("available_scores_" + model, available, [model]))
        if common.any():
            scopes.append(("common_scores", common, source["models"]))
        for scope, mask, models in scopes:
            for model in models:
                cases, p, scores = arrays[model]
                ys, ps, ss = y[mask], p[mask], scores[mask]
                values = bootstrap(
                    ys, ps, ss, draws.inverse[mask], draws.multiplicities, include_ba=source.get("include_ba", False)
                )
                record = result_record(
                    source,
                    group,
                    contracts[group["task"]],
                    scope,
                    model,
                    cases,
                    len(keys),
                    len(draws.patient_keys),
                    mask,
                    ys,
                    ps,
                    ss,
                    values,
                )
                results.append(record)
                for name in names:
                    estimate, ci = record["metrics"][name], record["ci"][name]
                    metric_writer.writerow(
                        {
                            **{field: record[field] for field in METRIC_FIELDS if field in record},
                            "metric": name,
                            "point": estimate,
                            "estimate": estimate,
                            **ci,
                            "ci_low": ci["low"],
                            "ci_high": ci["high"],
                        }
                    )
                for repeat, value in enumerate(values, 1):
                    replicate_writer.writerow(
                        [
                            source["cohort"],
                            source["version"],
                            source["track"],
                            source["id"],
                            group["center"],
                            group["task"],
                            scope,
                            model,
                            repeat,
                            *native(value),
                        ]
                    )
        print(
            json.dumps(
                {
                    "source_id": source["id"],
                    "center": group["center"],
                    "task": group["task"],
                    "source_rows": len(keys),
                    "models": len(source["models"]),
                    "common_score_rows": int(common.sum()),
                }
            ),
            flush=True,
        )
    return results, coverage, common_coverage


def close_number(actual, expected) -> bool:
    return (actual is None and expected is None) or (
        actual is not None and expected is not None and math.isclose(actual, expected, abs_tol=1e-12, rel_tol=1e-12)
    )


def compare_results(sources: Sources, source: dict, results: list[dict]) -> dict | None:
    descriptor = source.get("compare_results")
    if descriptor is None:
        return None
    previous = sources.read(descriptor["path"])["results"]
    fields = ("center", "task", "scope", "model")
    before = unique(previous, fields)
    current = unique(results, fields)
    if before.keys() != current.keys():
        raise ValueError("New result scopes differ from the admitted comparison artifact")
    metrics_checked = 0
    for key, row in current.items():
        old = before[key]
        for field in (
            "rows",
            "positive",
            "negative",
            "patients",
            "score_rows",
            "invalid_outputs",
            "bootstrap_patient_frame",
            "bootstrap_source_rows",
            "bootstrap_score_mask_only",
        ):
            if row[field] != old[field]:
                raise ValueError("New support, failure denominator or patient frame differs")
        if row["matrix"] != old["matrix"]:
            raise ValueError("New confusion matrix differs from admitted actual cases")
        for name in binary_metrics.METRICS:
            if not close_number(row["metrics"][name], old["metrics"][name]):
                raise ValueError("New actual-case point estimate differs from admitted result")
            ci, prior = row["ci"][name], old["ci"][name]
            if any(not close_number(ci[field], prior[field]) for field in ("low", "high")):
                raise ValueError("New frozen-draw percentile interval differs")
            if any(ci[field] != prior[field] for field in ("valid_replicates", "degenerate")):
                raise ValueError("New effective-draw count or degenerate interval differs")
            metrics_checked += 1
    return {
        "source_id": source["id"],
        "source": str(sources.capture(descriptor["path"])),
        "result_groups": len(current),
        "metrics_and_ci_checked": metrics_checked,
        "status": "PASS_ACTUAL_FROZEN_RESULTS_COMPARISON",
    }


def write_csv(path: Path, records: list[dict]) -> None:
    if not records:
        raise ValueError("Coverage output cannot be empty")
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def compare_bootstrap(sources: Sources, descriptor: dict, generated: Path, source_id: str, names: tuple) -> dict:
    """Audit every generated patient draw against an existing actual artifact."""
    original = sources.capture(descriptor["path"])
    identity_fields = ("center", "task", "scope", "model", "replicate")
    checked = 0
    with (
        original.open(encoding="utf-8-sig", newline="") as old_stream,
        generated.open(encoding="utf-8-sig", newline="") as new_stream,
    ):
        old_rows = csv.DictReader(old_stream)
        new_rows = (row for row in csv.DictReader(new_stream) if row["source_id"] == source_id)
        for old, new in zip(old_rows, new_rows, strict=True):
            if any(old[field] != new[field] for field in identity_fields):
                raise ValueError("Actual bootstrap comparison membership/order differs")
            for name in names:
                if name not in binary_metrics.METRICS:
                    continue
                before = None if old[name] == "" else float(old[name])
                after = None if new[name] == "" else float(new[name])
                if not close_number(before, after):
                    raise ValueError("Actual generated bootstrap metric differs from its admitted frozen draw")
            checked += 1
    return {
        "source_id": source_id,
        "source": str(original),
        "bootstrap_rows_checked": checked,
        "status": "PASS_ALL_ACTUAL_FROZEN_BOOTSTRAP_DRAWS",
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-name", required=True)
    args = parser.parse_args(argv)
    if Path(args.output_name).name != args.output_name or args.output_name.startswith("."):
        parser.error("--output-name must be a dedicated new output directory name")
    root = runtime_config.find_repository_root()
    sources = Sources(root)
    for path in (
        Path(__file__),
        Path(binary_metrics.__file__),
        Path(patient_bootstrap.__file__),
        Path(runtime_config.__file__),
        Path(cli.__file__),
        Path(clinmaia.__file__),
    ):
        sources.capture(path)
    config = sources.read(args.config)
    if config["schema_version"] != "three_task_score_config_v1":
        raise ValueError("Unknown three-task scoring configuration schema")
    contracts = config["label_contracts"]
    if set(contracts) != TASKS or any(
        not value.get("field") or not value.get("positive_definition") or not value.get("version")
        for value in contracts.values()
    ):
        raise ValueError("All three tasks require explicit versioned field/positive-label contracts")
    hemorrhage = contracts["M4-06"]
    thresholds = {
        "intraoperative_hemorrhage_gt_1000ml": ">1000 mL",
        "intraoperative_hemorrhage_ge_1000ml": "≥1000 mL",
    }
    if hemorrhage["field"] not in thresholds or hemorrhage.get("threshold") != thresholds[hemorrhage["field"]]:
        raise ValueError("Hemorrhage field and exact threshold contract disagree")
    source_configs = config["sources"]
    if not source_configs or len({source["id"] for source in source_configs}) != len(source_configs):
        raise ValueError("Source configs require unique explicit source identifiers")
    if len({bool(source.get("include_ba", False)) for source in source_configs}) != 1:
        raise ValueError("One scoring artifact must use one consistent metric column contract")
    include_ba = source_configs[0].get("include_ba", False)
    names = metric_names(include_ba=include_ba)
    admitted = [(source, *collect_source(source, contracts, sources)) for source in source_configs]
    sources.check()
    private, report = root / "outputs/protected" / args.output_name, root / "outputs/reports" / args.output_name
    if private.exists() or report.exists():
        raise FileExistsError("Existing result packages are immutable; choose a new output name")
    os.umask(0o077)
    private.mkdir(parents=True)
    report.mkdir(parents=True)
    results, coverage, common_coverage, source_audits, comparisons = [], [], [], [], []
    with (
        (report / "metrics_ci.csv").open("x", encoding="utf-8-sig", newline="") as metrics_stream,
        (report / "bootstrap_replicates.csv").open("x", encoding="utf-8-sig", newline="") as replicates_stream,
        (private / "scored_cases.jsonl").open("x", encoding="utf-8") as case_stream,
        threadpool_limits(limits=1),
    ):
        metric_writer = csv.DictWriter(metrics_stream, fieldnames=METRIC_FIELDS)
        metric_writer.writeheader()
        replicate_writer = csv.writer(replicates_stream)
        replicate_writer.writerow(
            ["cohort", "version", "track", "source_id", "center", "task", "scope", "model", "replicate", *names]
        )
        for source, tables, admission_audit in admitted:
            calculated, cv, cc = score_source(
                source, contracts, tables, sources, metric_writer, replicate_writer, case_stream
            )
            results.extend(calculated)
            coverage.extend(cv)
            common_coverage.extend(cc)
            source_audits.append(admission_audit)
            comparison = compare_results(sources, source, calculated)
            if comparison:
                comparisons.append(comparison)
    for source in source_configs:
        if source.get("compare_bootstrap"):
            comparisons.append(
                compare_bootstrap(
                    sources, source["compare_bootstrap"], report / "bootstrap_replicates.csv", source["id"], names
                )
            )
    sources.check()
    artifact = {
        "schema_version": SCHEMA_VERSION,
        "status": "COMPLETE",
        "results": results,
        "metrics": list(names),
        "bootstrap_replicates": 1000,
        "classification_track": "strict",
        "cohorts": list(dict.fromkeys(source["cohort"] for source in source_configs)),
        "models_by_source": {source["id"]: source["models"] for source in source_configs},
        "label_contracts": contracts,
        "private": str(private),
        "report": str(report),
        "auc_policy": "Missing full-source scores leave AUC/AP undefined; available/common scores use the frozen full patient draw frame",
        "old_classification_and_new_score_blending": False,
        "new_inference": False,
        "new_member_selection": False,
    }
    save(private / "RESULTS.json", artifact)
    write_csv(report / "SCORING_COVERAGE.csv", coverage)
    write_csv(report / "SCORING_COMMON_SCORE_COVERAGE.csv", common_coverage)
    sources.check()
    audit = {
        "status": "PASS_ACTUAL_THREE_TASK_PATIENT_BOOTSTRAP_SCORING",
        "checked_at_utc": datetime.now(UTC).isoformat(),
        "sources": source_audits,
        "result_groups": len(results),
        "metric_ci_rows": sum(len(row["metrics"]) for row in results),
        "bootstrap_rows": 1000 * len(results),
        "comparisons": comparisons,
        "all_classification_failures_retained": True,
        "source_files_unchanged": True,
        "score_subsets_use_original_patient_frame": True,
        "zero_weight_draws_undefined": True,
        "validation_scope": "Already admitted scored-case provenance, protected labels/patient bindings and frozen draws; no new clinical source-row adjudication",
        "runtime_versions": {name: version(name) for name in ("numpy", "scikit-learn", "threadpoolctl")},
        "test_suites_run": False,
        "file_or_content_digests_computed": False,
        "results": str(private / "RESULTS.json"),
        "report": str(report),
    }
    save(private / "SOURCE_AUDIT.json", {**audit, "source_file_states": sources.states})
    save(report / "AUDIT.json", audit)
    save(private / "CONFIG_AT_RUN.json", config)
    print(json.dumps(audit, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

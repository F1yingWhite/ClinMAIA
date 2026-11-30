"""Read completed three-task results and validate workbook input contracts."""

from __future__ import annotations

import copy
import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from clinmaia.config import find_repository_root

METRICS = ("acc", "F1", "recall", "pre", "macroF1", "microF1", "weighted F1", "ROC AUC", "PR AP")
FIELDS = (
    "cohort",
    "version",
    "center",
    "task",
    "scope",
    "model",
    "metric",
    "point",
    "low",
    "high",
    "valid_replicates",
    "degenerate",
    "rows",
    "positive",
    "negative",
    "patients",
    "invalid_outputs",
    "score_rows",
)
SUPPORT_FIELDS = ("rows", "positive", "negative", "patients", "invalid_outputs", "score_rows")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def equivalent(left: Any, right: Any) -> bool:
    return (left is None and right is None) or (
        left is not None and right is not None and math.isclose(float(left), float(right), abs_tol=1e-12, rel_tol=1e-12)
    )


def displayed(value: float | None, ci: dict[str, Any]) -> str:
    if value is None:
        return "—"
    if ci["low"] is None:
        return f"{value:.4f}\n95% CI unavailable"
    return f"{value:.4f}\n({ci['low']:.4f}–{ci['high']:.4f})"


def save_json(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def file_state(path: Path) -> dict[str, int]:
    stat = path.stat()
    return {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns, "inode": stat.st_ino, "device": stat.st_dev}


def normalized_threshold(value: str) -> str:
    """Normalize equivalent notation without merging strict/non-strict labels."""
    compact = value.split(";", 1)[0].replace("≥", ">=").replace(" ", "")
    matched = re.fullmatch(r"(>=|>)(\d+(?:\.\d+)?)mL", compact)
    return f"{matched[1]}{float(matched[2]):g}mL" if matched else compact


def source_label_contract(config: ExportConfig, source: dict[str, Any], task: str) -> dict[str, Any]:
    """Require an explicit contract for original source wording and version."""
    return cast(dict[str, Any], source.get("label_contracts", config.value["label_contracts"])[task])


class SourceReader:
    """Keep source states and compare metadata only; no file/content digests."""

    def __init__(self) -> None:
        self.states: dict[str, dict[str, int]] = {}

    def capture(self, path: Path) -> Path:
        path = path.resolve(strict=True)
        state = file_state(path)
        require(str(path) not in self.states or self.states[str(path)] == state, "Result source changed between reads")
        self.states[str(path)] = state
        return path

    def read_json(self, path: Path) -> Any:
        return json.loads(self.capture(path).read_text(encoding="utf-8"))

    def check(self) -> None:
        for path, original in list(self.states.items()):
            require(file_state(Path(path)) == original, "Result source changed during export")


@dataclass(frozen=True)
class ExportConfig:
    path: Path
    root: Path
    value: dict[str, Any]

    @classmethod
    def load(cls, path: Path) -> ExportConfig:
        path = path.resolve(strict=True)
        value = json.loads(path.read_text(encoding="utf-8"))
        require(value["schema_version"] == "three_task_export_v1", "Unknown three-task export config schema")
        root = find_repository_root(Path(__file__))
        contracts = value["label_contracts"]
        require(set(contracts) == {"M1-05", "M4-02", "M4-06"}, "Explicit contracts must contain the three tasks")
        for task, contract in contracts.items():
            require(
                isinstance(contract.get("field"), str)
                and contract["field"]
                and isinstance(contract.get("title"), str)
                and isinstance(contract.get("positive_definition"), str),
                "Task field, title and positive definition must be explicit: " + task,
            )
        hemorrhage = contracts["M4-06"]
        require(
            hemorrhage.get("comparison") in (">", ">=", "≥")
            and type(hemorrhage.get("threshold_mL")) in (int, float)
            and hemorrhage["threshold_mL"] > 0,
            "Hemorrhage threshold and comparison must be explicit",
        )
        if hemorrhage["threshold_mL"] == 1000:
            expected_field = (
                "intraoperative_hemorrhage_gt_1000ml"
                if hemorrhage["comparison"] == ">"
                else "intraoperative_hemorrhage_ge_1000ml"
            )
            require(hemorrhage["field"] == expected_field, "Hemorrhage field and threshold comparator disagree")
        own = value["own_model"]
        for role in ("internal", "external"):
            models = value["model_orders"][role]
            require(models and models[0] == own and len(models) == len(set(models)), "Explicit model order is invalid")
            require(all(model in value["model_labels"] for model in models), "Model display labels incomplete")
            require(
                len({value["model_labels"][model] for model in models}) == len(models),
                "Model display labels must be unique",
            )
            require(value["centers"][role], "Explicit source-center names missing")
        require("pooled" in value["centers"]["internal"], "Internal pooled center label is required")
        bootstrap = value["bootstrap"]
        require(
            bootstrap["replicates"] == 1000 and bootstrap["percentiles"] == [2.5, 97.5],
            "Three-task reporting requires the actual 1000 percentile patient-bootstrap artifacts",
        )
        require(value["display_support"] == {"rows": 30, "each_class": 5}, "Confirmed display support must be retained")
        sources = value["sources"]
        require(
            sources
            and len({source["id"] for source in sources}) == len(sources)
            and {source["role"] for source in sources} == {"internal", "external"},
            "Explicit unique internal/external sources are required",
        )
        for source in sources:
            require(
                all(source.get(field) for field in ("results", "metrics_csv", "bootstrap_csv", "required_status")),
                "Each source must name completed results and its original metric/bootstrap CSVs",
            )
            if "label_contracts" in source:
                require(set(source["label_contracts"]) == set(contracts), "Source task label contracts incomplete")
                for task, original in source["label_contracts"].items():
                    require(
                        original.get("field") == contracts[task]["field"]
                        and isinstance(original.get("positive_definition"), str)
                        and original["positive_definition"],
                        "Explicit source label contract differs in task field: " + task,
                    )
                original = source["label_contracts"]["M4-06"]
                threshold = original.get("threshold")
                if threshold is None and "comparison" in original and "threshold_mL" in original:
                    threshold = f"{original['comparison']}{original['threshold_mL']} mL"
                expected_threshold = f"{hemorrhage['comparison']}{hemorrhage['threshold_mL']} mL"
                require(
                    isinstance(threshold, str)
                    and normalized_threshold(threshold) == normalized_threshold(expected_threshold),
                    "Explicit source hemorrhage threshold differs from export label contract",
                )
        require(value.get("external_status", {}).get("path"), "Explicit existing center/task status ledger required")
        output = value["output"]
        require(
            Path(output["filename"]).name == output["filename"] and output["filename"].endswith(".xlsx"),
            "Invalid workbook filename",
        )
        return cls(path, root, value)

    def resolve(self, value: str) -> Path:
        path = Path(value).expanduser()
        return path if path.is_absolute() else self.root / path

    @property
    def tasks(self) -> dict[str, str]:
        return {task: contract["title"] for task, contract in self.value["label_contracts"].items()}

    def admitted(self, record: dict[str, Any]) -> bool:
        return bool(record["rows"] >= 30 and min(record["positive"], record["negative"]) >= 5)


@dataclass(frozen=True)
class ThreeTaskResult:
    """Validated assessment row preserving all original metadata and numbers."""

    data: dict[str, Any]

    @property
    def key(self) -> tuple[str, ...]:
        return tuple(self.data[field] for field in ("cohort", "version", "center", "task", "scope", "model"))

    @classmethod
    def from_source(
        cls, raw: dict[str, Any], config: ExportConfig, source: dict[str, Any], *, common: bool = False
    ) -> ThreeTaskResult:
        row = copy.deepcopy(raw)
        row.setdefault("cohort", "internal_test" if source["role"] == "internal" else "external")
        row.setdefault("version", source.get("version", "frozen"))
        row.setdefault("scope", "common_scores" if common else "full_source")
        row.setdefault("track", source.get("track", "strict"))
        row.setdefault("rows", row.get("common_score_rows"))
        row.setdefault("patients", 0)
        row.setdefault("invalid_outputs", 0)
        row.setdefault("score_rows", row["rows"])
        row.setdefault("valid_outputs", row["rows"] - row["invalid_outputs"])
        require(
            row["task"] in config.tasks and row["model"] in config.value["model_orders"][source["role"]],
            "Unknown configured task/model",
        )
        require(
            row["center"] in config.value["centers"][source["role"]] and row["track"] == "strict",
            "Unknown center or changed classification track",
        )
        for field in SUPPORT_FIELDS + ("valid_outputs",):
            require(type(row[field]) is int and row[field] >= 0, "Noninteger/negative support: " + field)
        require(
            row["positive"] + row["negative"] == row["rows"] and row["patients"] <= row["rows"],
            "Source label/patient support inconsistent",
        )
        require(
            row["valid_outputs"] + row["invalid_outputs"] == row["rows"] and row["score_rows"] <= row["rows"],
            "Source failure denominator/score coverage inconsistent",
        )
        expected = set(METRICS[7:]) if common and set(row["metrics"]) == set(METRICS[7:]) else set(METRICS)
        require(
            expected <= set(row["metrics"]) and expected <= set(row["ci"]), "Source point/CI metric matrix incomplete"
        )
        for metric in expected:
            value, ci = row["metrics"][metric], row["ci"][metric]
            require(
                value is None or type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1,
                "Invalid metric point",
            )
            require(
                type(ci["valid_replicates"]) is int
                and 0 <= ci["valid_replicates"] <= 1000
                and type(ci["degenerate"]) is bool,
                "Invalid bootstrap CI metadata",
            )
            require((ci["low"] is None) == (ci["high"] is None), "Incomplete percentile interval")
            if ci["low"] is not None:
                require(0 <= ci["low"] <= ci["high"] <= 1 and ci["valid_replicates"] > 0, "Invalid percentile interval")
            elif value is None:
                require(ci["valid_replicates"] == 0, "Undefined source point has calculated CI")
        contract = source_label_contract(config, source, row["task"])
        if row.get("label_contract"):
            require(
                row["label_contract"] == {key: value for key, value in contract.items() if key != "title"}
                or row["label_contract"] == contract,
                "Source label contract differs from explicit export contract",
            )
        if row["task"] == "M4-06":
            canonical = config.value["label_contracts"][row["task"]]
            expected_threshold = canonical["comparison"] + str(canonical["threshold_mL"]) + " mL"
            threshold = row.get("hemorrhage_threshold") or row.get("historical_M4_06_threshold")
            require(
                threshold is None or normalized_threshold(threshold) == normalized_threshold(expected_threshold),
                "Historical hemorrhage threshold differs",
            )
        return cls(row)


@dataclass
class ResultsBundle:
    config: ExportConfig
    internal: list[dict[str, Any]]
    external: list[dict[str, Any]]
    common: list[dict[str, Any]]
    long_rows: list[dict[str, Any]]
    status: list[dict[str, Any]]
    reader: SourceReader
    source_manifests: list[dict[str, Any]]


def _number(value: Any) -> float | None:
    return None if value in (None, "", "nan") else float(value)


def _validate_metric_csv(reader: SourceReader, path: Path, records: list[ThreeTaskResult]) -> None:
    expected = {
        (*record.key, metric): record.data
        for record in records
        for metric in record.data["metrics"]
        if metric in METRICS
    }
    seen: set[tuple[str, ...]] = set()
    with reader.capture(path).open(encoding="utf-8-sig", newline="") as stream:
        for raw in csv.DictReader(stream):
            if raw["metric"] not in METRICS:
                continue
            key = (*(raw[field] for field in ("cohort", "version", "center", "task", "scope", "model")), raw["metric"])
            require(key in expected and key not in seen, "Source metric CSV has unbound/duplicate result")
            seen.add(key)
            row, metric = expected[key], raw["metric"]
            require(
                equivalent(_number(raw.get("point", raw.get("estimate"))), row["metrics"][metric]),
                "Source CSV point differs from RESULT object",
            )
            ci = row["ci"][metric]
            require(
                equivalent(_number(raw.get("low", raw.get("ci_low"))), ci["low"])
                and equivalent(_number(raw.get("high", raw.get("ci_high"))), ci["high"])
                and int(raw["valid_replicates"]) == ci["valid_replicates"]
                and (raw["degenerate"].lower() == "true") == ci["degenerate"],
                "Source metric CSV confidence interval differs from RESULT object",
            )
            require(
                all(int(raw[field]) == row[field] for field in SUPPORT_FIELDS),
                "Source metric CSV failure/score support differs",
            )
    require(seen == set(expected), "Source metric CSV is incomplete")


def load_results(config: ExportConfig) -> ResultsBundle:
    reader = SourceReader()
    reader.capture(config.path)
    for relative in (
        "src/clinmaia/evaluation/three_task_results.py",
        "src/clinmaia/evaluation/three_task_workbook.py",
        "src/clinmaia/evaluation/export_three_task_results.py",
        "src/clinmaia/config.py",
        "src/clinmaia/cli.py",
    ):
        reader.capture(config.root / relative)
    internal, external, common, manifests = [], [], [], []
    for source in config.value["sources"]:
        result_path = config.resolve(source["results"])
        obj = reader.read_json(result_path)
        require(
            obj.get("status") == source["required_status"],
            "Explicit result source is not at its required completed status",
        )
        if "bootstrap_replicates" in obj:
            require(obj["bootstrap_replicates"] == 1000, "Source bootstrap count differs")
        if obj.get("label_contracts"):
            require(
                obj["label_contracts"] == source.get("label_contracts", config.value["label_contracts"]),
                "Original result label contracts differ from explicitly configured source contracts",
            )
        contract = config.value["label_contracts"]["M4-06"]
        source_threshold = obj.get("hemorrhage_threshold") or obj.get("historical_M4_06_threshold")
        if source_threshold is not None:
            expected_threshold = contract["comparison"] + str(contract["threshold_mL"]) + " mL"
            require(
                normalized_threshold(source_threshold) == normalized_threshold(expected_threshold),
                "Completed source hemorrhage definition differs from the export configuration",
            )
        else:
            source_rows = [raw for raw in obj[source.get("results_field", "results")] if raw["task"] == "M4-06"]
            require(
                bool(source_rows) and all(raw.get("label_contract") for raw in source_rows),
                "Source lacks original hemorrhage label-contract/threshold evidence; configuration cannot relabel it",
            )
        rows = [
            ThreeTaskResult.from_source(raw, config, source, common=raw.get("scope", "").startswith("common_scores"))
            for raw in obj[source.get("results_field", "results")]
        ]
        rows += [ThreeTaskResult.from_source(raw, config, source, common=True) for raw in obj.get("common_scores", [])]
        if source.get("versions"):
            rows = [row for row in rows if row.data["version"] in source["versions"]]
        require(len({row.key for row in rows}) == len(rows), "Duplicate source result identity")
        metrics = config.resolve(source["metrics_csv"])
        _validate_metric_csv(reader, metrics, rows)
        bootstrap = reader.capture(config.resolve(source["bootstrap_csv"]))
        with bootstrap.open(encoding="utf-8-sig", newline="") as stream:
            columns = next(csv.reader(stream))
        require(
            {"center", "task", "scope", "model", "replicate", *METRICS} <= set(columns),
            "Source bootstrap CSV header incomplete",
        )
        manifests.append(
            {
                "id": source["id"],
                "role": source["role"],
                "result_path": str(result_path.resolve()),
                "metrics_csv": str(metrics.resolve()),
                "bootstrap_csv": str(bootstrap),
                "result_rows": len(rows),
                "required_status": source["required_status"],
            }
        )
        for record in rows:
            if source["role"] == "internal":
                internal.append(record.data)
            elif record.data["scope"].startswith("common_scores"):
                common.append(record.data)
            else:
                external.append(record.data)
    all_records = internal + external + common
    require(
        len(
            {
                tuple(row[field] for field in ("cohort", "version", "center", "task", "scope", "model"))
                for row in all_records
            }
        )
        == len(all_records),
        "Sources overlap result identities; combine them explicitly upstream",
    )
    for role, records in (("internal", internal), ("external", external)):
        grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
        for row in records:
            if row["scope"] == "full_source":
                grouped.setdefault((row["version"], row["center"], row["task"]), []).append(row)
        require(bool(grouped), "Full source result matrix is missing")
        for group in grouped.values():
            require(
                {row["model"] for row in group} == set(config.value["model_orders"][role]),
                "Configured complete model set is not present in a full-source group",
            )
            require(
                len({tuple(row[field] for field in ("rows", "positive", "negative", "patients")) for row in group})
                == 1,
                "Full-source models have different classification denominators",
            )
    pooled = [row for row in internal if row["center"] == "pooled" and row["scope"] == "full_source"]
    require(
        {row["task"] for row in pooled} == set(config.tasks),
        "Internal pooled three-task source incomplete",
    )
    require(
        len({(row["cohort"], row["version"]) for row in pooled}) == 1,
        "Internal pooled display requires one explicit cohort/version; exporter cannot choose among sources",
    )
    ledger = config.value["external_status"]
    status = reader.read_json(config.resolve(ledger["path"]))[ledger.get("field", "status")]
    require(
        len({(row["center"], row["task"]) for row in status}) == len(status)
        and {(row["center"], row["task"]) for row in status}
        == {(center, task) for center in config.value["centers"]["external"] for task in config.tasks},
        "Existing center/task ledger has duplicate or incomplete center/task coverage",
    )
    full = {
        (row["center"], row["task"]): row
        for row in external
        if row["version"] == "full" and row["scope"] == "full_source" and row["model"] == config.value["own_model"]
    }
    for row in status:
        key = row["center"], row["task"]
        require(
            key[0] in config.value["centers"]["external"] and key[1] in config.tasks,
            "Unconfigured center/task in status ledger",
        )
        if key in full:
            require(
                tuple(row[field] for field in ("full_rows", "full_positive", "full_negative"))
                == tuple(full[key][field] for field in ("rows", "positive", "negative")),
                "Existing status ledger differs from source result support",
            )
    long_rows = [
        {
            **{field: row[field] for field in FIELDS if field in row},
            "metric": metric,
            "point": row["metrics"][metric],
            **row["ci"][metric],
        }
        for row in all_records
        for metric in row["metrics"]
        if metric in METRICS
    ]
    reader.check()
    return ResultsBundle(config, internal, external, common, long_rows, status, reader, manifests)


def internal_available_view(internal: list[dict[str, Any]], config: ExportConfig) -> list[dict[str, Any]]:
    identity = ("cohort", "version", "center", "task", "model")
    available_rows = [row for row in internal if row["scope"].startswith("available_scores")]
    available = {tuple(row[field] for field in identity): row for row in available_rows}
    require(len(available) == len(available_rows), "Multiple available-score subsets for one result group")
    view = []
    for source in internal:
        if source["scope"] != "full_source":
            continue
        result = copy.deepcopy(source)
        subset = available.get(tuple(source[field] for field in identity))
        if subset:
            require(subset["rows"] == source["score_rows"], "Available score coverage differs from full source")
            require(
                subset["score_rows"] == subset["rows"]
                and subset["positive"] <= source["positive"]
                and subset["negative"] <= source["negative"]
                and source.get("score_positive_rows", subset["positive"]) == subset["positive"],
                "Available score class coverage differs from full source",
            )
            for field in ("version", "inference_model", "inference_versions", "inference_sources"):
                require(source.get(field) == subset.get(field), "Conditional scores blend inference versions")
            result["score_subset_positive"], result["score_subset_negative"] = subset["positive"], subset["negative"]
            if not config.admitted(subset):
                result["score_subset_display_omitted"] = True
            else:
                for metric in METRICS[7:]:
                    if source["metrics"][metric] is None and subset["metrics"][metric] is not None:
                        result["metrics"][metric], result["ci"][metric] = (
                            subset["metrics"][metric],
                            subset["ci"][metric],
                        )
                        result["scope"] = "classifications_with_available_scores"
        view.append(result)
    return view


def external_score_display_view(external: list[dict[str, Any]], config: ExportConfig) -> list[dict[str, Any]]:
    view = []
    for source in internal_available_view(external, config):
        result = copy.deepcopy(source)
        positive = source.get("score_subset_positive", source.get("score_positive_rows"))
        if positive is None and source["score_rows"] == source["rows"]:
            positive = source["positive"]
        require(
            type(positive) is int and 0 <= positive <= source["score_rows"],
            "External score-class coverage is not explicit",
        )
        negative = source["score_rows"] - positive
        result["score_subset_positive"], result["score_subset_negative"] = positive, negative
        if source["score_rows"] < 30 or min(positive, negative) < 5:
            result["score_subset_display_omitted"] = True
            for metric in METRICS[7:]:
                result["metrics"][metric] = None
                result["ci"][metric] = {"low": None, "high": None, "valid_replicates": 0, "degenerate": True}
        view.append(result)
    return view

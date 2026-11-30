"""Read protected development rows and bind caches to ordered source evidence.

Source ledgers and manifests contain case identifiers and must remain protected.
They are not model inputs. Historical caches without this schema need a source
review and a new cache; an existing cache cannot be admitted by renaming fields.
"""

import copy
import json
import math
from pathlib import Path

TASKS = ("M4-07", "M5-04")
MANIFEST_SCHEMA = "timeseries_source_rows_v1"
MODEL_UNITS = {
    "M4-07": {
        "input.history[].bleeding_ml": "mL",
        "input.history[].hours_before_index": "hours",
        "input.channel": "category",
        "input.target_window_hours": "hours",
        "target": "mL",
    },
    "M5-04": {
        "input.history[].value": "umol/L",
        "input.history[].time_lower_hours": "hours",
        "input.history[].time_upper_hours": "hours",
        "input.index_age_hours": "hours",
        "input.planned_horizon_hours": "hours",
        "input.forecast_view": "category",
        "input.time_axis_kind": "category",
        "target": "umol/L",
    },
}


def patient_key(row: dict) -> str:
    return f"{row['center']}/{row['patient_id']}"


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                raise ValueError(f"{path}: blank source row at line {line_number}")
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}: invalid JSON at line {line_number}") from error
            if not isinstance(row, dict):
                raise ValueError(f"{path}: expected an object at line {line_number}")
            rows.append(row)
    if not rows:
        raise ValueError(f"{path}: no rows")
    return rows


def validate_task(task: str) -> None:
    if task not in TASKS:
        raise ValueError(f"Unsupported timeseries task: {task}")


def validate_history(rows: list[dict], task: str) -> None:
    """Check numeric histories at the model boundary without modifying them."""
    validate_task(task)
    if not rows:
        raise ValueError("Cannot pack an empty timeseries split")
    value_field = "bleeding_ml" if task == "M4-07" else "value"
    for position, row in enumerate(rows):
        history = row["input"]["history"]
        if not history:
            raise ValueError(f"{task}: empty history at row {position}")
        previous_time = -math.inf
        for observation in history:
            value = observation[value_field]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{task}: invalid {value_field} at row {position}")
            time_values = (
                [observation["hours_before_index"]]
                if task == "M4-07"
                else [observation["time_lower_hours"], observation["time_upper_hours"]]
            )
            if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in time_values):
                raise ValueError(f"{task}: nonnumeric or boolean history time at row {position}")
            if task == "M4-07":
                lower = upper = -time_values[0]
            else:
                lower, upper = time_values
            if not math.isfinite(lower) or not math.isfinite(upper) or lower > upper or upper > 0:
                raise ValueError(f"{task}: invalid or future history time at row {position}")
            midpoint = (lower + upper) / 2
            if midpoint < previous_time:
                raise ValueError(f"{task}: history order changed at row {position}")
            previous_time = midpoint
        if task == "M5-04":
            age = row["input"]["index_age_hours"]
            planned = row["input"]["planned_horizon_hours"]
            if (
                len(age) != 2
                or not all(
                    not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)
                    for value in age
                )
                or not 0 <= age[0] <= age[1]
            ):
                raise ValueError(f"{task}: invalid age interval at row {position}")
            if planned is not None and (
                isinstance(planned, bool)
                or not isinstance(planned, (int, float))
                or not math.isfinite(planned)
                or planned < 0
            ):
                raise ValueError(f"{task}: invalid planned horizon at row {position}")


def require_internal_rows(rows: list[dict], split: str, task: str) -> None:
    if split not in ("train", "validation"):
        raise ValueError("Fitting accepts original train or validation rows only")
    validate_history(rows, task)
    seen = set()
    for position, row in enumerate(rows):
        if row["cohort"] != "internal" or row["split"] != split or row.get("synthetic", False):
            raise ValueError(f"{task}: row {position} is not an original internal {split} row")
        target = row["target"]
        if isinstance(target, bool) or not isinstance(target, (int, float)) or not math.isfinite(target) or target < 0:
            raise ValueError(f"{task}: missing or invalid supervised target at row {position}")
        sample_id = row["sample_id"]
        if sample_id in seen:
            raise ValueError(f"{task}: duplicate sample identifier at row {position}")
        seen.add(sample_id)
        for field in ("sample_id", "center", "patient_id"):
            if not isinstance(row[field], str) or not row[field]:
                raise ValueError(f"{task}: empty {field} at row {position}")


def read_development_rows(directory: Path, name: str, task: str) -> list[dict]:
    validation_name = "validation.jsonl" if task == "M4-07" else "val.jsonl"
    if name not in ("train.jsonl", validation_name):
        raise ValueError("Fit reader accepts its task's train and validation filenames only")
    rows = read_jsonl(directory / name)
    require_internal_rows(rows, "train" if name == "train.jsonl" else "validation", task)
    return rows


def require_disjoint_patients(*partitions: list[dict]) -> None:
    seen: set[str] = set()
    for rows in partitions:
        patients = {patient_key(row) for row in rows}
        if seen & patients:
            raise ValueError("Patient overlap between fitting, stopping or outer partitions")
        seen.update(patients)


def dataset_manifest(rows: list[dict], task: str, source_ledger: list[dict]) -> dict:
    """Bind exact JSON rows to separately reviewed, ordered source-row evidence.

    Each ledger entry has sample_id, center, patient_id, encounter_id,
    prediction_time, source_rows, and field_mappings. A source_rows entry has
    source_file, source_row, and role (input/label). Every field mapping records
    dataset_field, source_field, source_unit, model_unit, time_rule, and role.
    Label evidence stays on this protected side of the pipeline.
    """
    validate_task(task)
    if len(rows) != len(source_ledger):
        raise ValueError("Source ledger row count differs from dataset")
    for position, (row, evidence) in enumerate(zip(rows, source_ledger, strict=True)):
        if any(evidence.get(field) != row.get(field) for field in ("sample_id", "center", "patient_id")):
            raise ValueError(f"Source ledger identity/order mismatch at row {position}")
        if not evidence.get("encounter_id") or not evidence.get("prediction_time"):
            raise ValueError(f"Source ledger lacks encounter or prediction time at row {position}")
        for field in ("encounter_id", "prediction_time"):
            if field in row and row[field] != evidence[field]:
                raise ValueError(f"Source ledger {field} mismatch at row {position}")
        if not evidence.get("source_rows") or not evidence.get("field_mappings"):
            raise ValueError(f"Source ledger lacks row evidence or field mappings at row {position}")
        for source in evidence["source_rows"]:
            if not source.get("source_file") or source.get("source_row") in (None, ""):
                raise ValueError(f"Source ledger lacks an original source row at row {position}")
            if source.get("role") not in ("input", "label"):
                raise ValueError(f"Source ledger has an invalid evidence role at row {position}")
        if {source["role"] for source in evidence["source_rows"]} != {"input", "label"}:
            raise ValueError(f"Source ledger needs input and label evidence at row {position}")
        for mapping in evidence["field_mappings"]:
            required = ("dataset_field", "source_field", "source_unit", "model_unit", "time_rule")
            if any(not isinstance(mapping.get(field), str) or not mapping[field] for field in required):
                raise ValueError(f"Source ledger has an incomplete field/unit/time mapping at row {position}")
            if mapping.get("role") not in ("input", "label"):
                raise ValueError(f"Source ledger has an invalid field role at row {position}")
        for field, unit in MODEL_UNITS[task].items():
            mappings = [entry for entry in evidence["field_mappings"] if entry["dataset_field"] == field]
            role = "label" if field == "target" else "input"
            if not mappings or any(entry["model_unit"] != unit or entry["role"] != role for entry in mappings):
                raise ValueError(f"Source ledger lacks the declared {field} mapping/unit/role at row {position}")
    return {
        "schema": MANIFEST_SCHEMA,
        "task": task,
        "row_count": len(rows),
        "rows": copy.deepcopy(rows),
        "source_ledger": copy.deepcopy(source_ledger),
    }


def read_dataset_manifest(path: Path, rows: list[dict], task: str) -> dict:
    ledger_path = path.with_suffix(".source_rows.jsonl")
    if not ledger_path.is_file():
        raise ValueError(
            f"{ledger_path}: required ordered source ledger is missing; review original source rows, "
            "encounters, fields, units and prediction times before migrating this dataset/cache"
        )
    return dataset_manifest(rows, task, read_jsonl(ledger_path))


def require_cached_rows(cache: dict, split: str, expected: dict) -> None:
    actual = cache.get("dataset_manifests", {}).get(split)
    if not isinstance(actual, dict) or actual.get("schema") != MANIFEST_SCHEMA:
        raise ValueError(
            f"{split} cache has no {MANIFEST_SCHEMA} manifest; rebuild it after source-ledger review. "
            "Historical cache metadata cannot establish ordered row and source correspondence."
        )
    if actual != expected:
        raise ValueError(f"{split} cache differs in rows, order, source evidence, field units or prediction times")


def fitting_manifest(dataset: dict, rows: list[dict]) -> dict:
    """Select an ordered fit partition from an already reviewed original dataset."""
    entries = {
        row["sample_id"]: (row, source) for row, source in zip(dataset["rows"], dataset["source_ledger"], strict=True)
    }
    sources = []
    for position, row in enumerate(rows):
        original = entries.get(row["sample_id"])
        if original is None or original[0] != row:
            raise ValueError(f"Fitting row {position} differs from the reviewed original dataset")
        sources.append(original[1])
    return dataset_manifest(rows, dataset["task"], sources)


def require_teacher_fitting_rows(checkpoint: dict, expected_fit: dict) -> None:
    """An initializer may learn only from rows in this job's inner fitting split."""
    actual = checkpoint.get("fitting_manifest")
    if not isinstance(actual, dict) or actual.get("schema") != MANIFEST_SCHEMA:
        raise ValueError(
            "Teacher checkpoint lacks fitting_manifest; review its actual training members before migration"
        )
    if actual.get("task") != expected_fit["task"]:
        raise ValueError("Teacher fitting task differs from this job")
    require_internal_rows(actual["rows"], "train", actual["task"])
    subset = fitting_manifest(expected_fit, actual["rows"])
    if actual != subset:
        raise ValueError("Teacher rows or source evidence are outside this job's original fitting partition")

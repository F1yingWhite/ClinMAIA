"""Private resource boundaries, ordered source evidence and pH cache validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np

_ASSET_ROOT: Path | None = None
_OUTPUT_ROOT: Path | None = None
_DEVICE = "cuda"
_INPUT_FILES: dict[str, dict[str, Any]] = {}
_FIT_ROWS: list[dict[str, Any]] = []
MEMBER_FIELDS = ("sample_id", "patient_id", "split", "target", "signal_file")


def configure(asset_root: str | Path, output_root: str | Path, device: str = "cuda") -> None:
    """Set the two explicit roots once at the training entrypoint."""
    global _ASSET_ROOT, _OUTPUT_ROOT, _DEVICE
    assets = Path(asset_root).expanduser().resolve()
    outputs = Path(output_root).expanduser().resolve()
    if not assets.is_dir():
        raise FileNotFoundError(f"pH asset root is not a directory: {assets}")
    if outputs == assets or assets.is_relative_to(outputs) or outputs.is_relative_to(assets):
        raise ValueError("pH asset and output roots must be separate directories")
    if device != "cpu" and device != "cuda" and (not device.startswith("cuda:")):
        raise ValueError("device must be cpu, cuda, or cuda:<index>")
    _ASSET_ROOT, _OUTPUT_ROOT, _DEVICE = (assets, outputs, device)
    _INPUT_FILES.clear()
    _FIT_ROWS.clear()


def device() -> str:
    return _DEVICE


def relative_directory(directory: Path) -> Path:
    path = Path(directory)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"pH asset directory must be relative: {directory}")
    return path


def asset_file(directory: Path, name: str) -> Path:
    if _ASSET_ROOT is None:
        raise RuntimeError("Call train(asset_root=..., output_root=...) before loading pH assets")
    path = _ASSET_ROOT / relative_directory(directory) / name
    if not path.is_file():
        raise FileNotFoundError(f"Required private pH asset is absent: {path}")
    _INPUT_FILES[str(path)] = file_status(path)
    return path


def output_file(directory: Path, name: str) -> Path:
    if _OUTPUT_ROOT is None:
        raise RuntimeError("pH output_root has not been configured")
    return _OUTPUT_ROOT / relative_directory(directory) / name


def prepare_output(directory: Path) -> None:
    directory = output_file(directory, ".")
    for name in ("model.joblib", "FROZEN.json"):
        if (directory / name).exists():
            raise FileExistsError(f"Refusing to overwrite completed pH artifacts: {directory / name}")
    directory.mkdir(parents=True, exist_ok=True)


def write_json(directory: Path, name: str, value: Any) -> None:
    path = output_file(directory, name)
    if name == "FROZEN.json":
        value = {
            **value,
            "input_files": list(_INPUT_FILES.values()),
            "provenance": "ordered source rows and file status; no content digest",
        }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def file_status(path: str | Path) -> dict[str, Any]:
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Required pH file is absent: {path}")
    status = path.stat()
    return {"path": str(path), "size_bytes": status.st_size, "mtime_ns": status.st_mtime_ns}


def record_sources(paths) -> list[dict[str, Any]]:
    statuses = [file_status(path) for path in paths]
    for status in statuses:
        _INPUT_FILES[status["path"]] = status
    return statuses


def source_members(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep ordered case, patient, split, label, and source-path evidence without a digest."""
    return [{key: row[key] for key in MEMBER_FIELDS if key in row} for row in rows]


def load_asset(directory: Path, name: str, *, required_keys: tuple[str, ...] = ()) -> Any:
    # These are trusted private artifacts; callers must control asset_root.
    path = asset_file(directory, name)
    if name == "model.joblib":
        frozen_path = asset_file(directory, "FROZEN.json")
        frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
        if not _FIT_ROWS:
            raise RuntimeError("Read fitting rows before loading a predecessor pH model")
        for split, key in (("train", "train_ids"), ("validation", "validation_ids")):
            expected = [row["sample_id"] for row in _FIT_ROWS if row["split"] == split]
            if frozen.get(key) != expected:
                raise ValueError(f"Predecessor pH model has different ordered {split} members: {frozen_path}")
        if "source_rows" in frozen and frozen["source_rows"] != source_members(_FIT_ROWS):
            raise ValueError(f"Predecessor pH model source-row/label evidence differs: {frozen_path}")
    value = joblib.load(path)
    if required_keys and (not isinstance(value, dict) or any(key not in value for key in required_keys)):
        raise ValueError(f"pH asset lacks required keys {required_keys}: {path}")
    return value


def resolve_signal_path(value: str) -> Path:
    if not value:
        raise ValueError("A numeric pH record has no signal_file")
    path = Path(value)
    if not path.is_absolute():
        if _ASSET_ROOT is None:
            raise RuntimeError("pH asset_root has not been configured")
        path = _ASSET_ROOT / path
    if not path.is_file():
        raise FileNotFoundError(f"pH signal_file is absent: {path}")
    record_sources([path])
    return path


def fit_rows(records: list[dict[str, Any]], visual: np.ndarray, signal: np.ndarray):
    """Expose only train/validation fields and reject patient overlap before fitting."""
    if len(records) != len(visual) or len(records) != len(signal):
        raise ValueError("pH record and feature row counts differ")
    allowed = [index for index, row in enumerate(records) if row["split"] in ("train", "validation")]
    rows = [source_members([records[index]])[0] for index in allowed]
    sample_ids = [row["sample_id"] for row in rows]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("pH train/validation sample_id values are not unique")
    for index, row in enumerate(rows):
        if not row.get("patient_id") or not row.get("sample_id"):
            raise ValueError(f"pH fitting row {index} lacks case or patient identity")
        if (
            isinstance(row.get("target"), bool)
            or not isinstance(row.get("target"), (float, int))
            or (not np.isfinite(row["target"]))
            or (row["target"] == 0)
        ):
            raise ValueError(f"pH fitting row {index} has no finite nonzero target")
    train = np.array([index for index, row in enumerate(rows) if row["split"] == "train"], dtype=int)
    validation = np.array([index for index, row in enumerate(rows) if row["split"] == "validation"], dtype=int)
    if not len(train) or not len(validation):
        raise ValueError("pH fitting needs both train and validation members")
    groups = np.array([rows[index]["patient_id"] for index in train])
    if set(groups) & {rows[index]["patient_id"] for index in validation}:
        raise ValueError("pH train/validation partitions overlap by patient_id")
    if len(set(groups)) < 4:
        raise ValueError("pH four-fold selection requires at least four training patients")
    visual = np.asarray(visual[allowed])
    signal = np.asarray(signal[allowed])
    if visual.ndim != 2 or visual.shape[1] % 3 or signal.ndim != 2 or (signal.shape[1] < 40):
        raise ValueError("Expected pooled mean/last/std visual blocks and at least 40 signal fields")
    if not np.isfinite(visual).all() or not np.isfinite(signal).all():
        raise ValueError("pH feature matrices contain non-finite values")
    _FIT_ROWS[:] = rows
    targets = np.array([rows[index]["target"] for index in train])
    validation_targets = np.array([rows[index]["target"] for index in validation])
    return (rows, visual, signal, train, validation, targets, validation_targets, groups)


def prediction_cache_evidence(rows, train, validation, dependencies=()):
    signal_files = [resolve_signal_path(row["signal_file"]) for row in rows if row.get("signal_file")]
    return {
        "train_rows": source_members([rows[index] for index in train]),
        "validation_rows": source_members([rows[index] for index in validation]),
        "source_files": [file_status(path) for path in [*dependencies, *signal_files]],
    }


def check_prediction_vector(values, expected_rows: int, label: str) -> None:
    array = np.asarray(values)
    if array.shape != (expected_rows,) or not np.isfinite(array).all():
        raise ValueError(f"pH {label} must contain {expected_rows} finite predictions")


def check_prediction_cache(cache, rows, train, validation, dependencies=()) -> None:
    expected = prediction_cache_evidence(rows, train, validation, dependencies)
    if cache.get("source_evidence") != expected:
        raise ValueError(
            "pH cached predictions lack matching ordered member/source evidence; rebuild in a new output root"
        )
    if cache.get("train_ids") != [rows[index]["sample_id"] for index in train]:
        raise ValueError("pH prediction cache training order differs")
    if cache.get("validation_ids") != [rows[index]["sample_id"] for index in validation]:
        raise ValueError("pH prediction cache validation order differs")
    for key, predictions in cache.get("predictions", {}).items():
        if not isinstance(predictions, (list, tuple)) or len(predictions) != 2:
            raise ValueError(f"pH cached candidate {key} lacks train/validation predictions")
        check_prediction_vector(predictions[0], len(train), f"{key} training cache")
        check_prediction_vector(predictions[1], len(validation), f"{key} validation cache")


def require_selection(selection, label: str = "candidate") -> None:
    if not selection:
        raise ValueError(f"No {label} passed the frozen validation noncollapse rule")

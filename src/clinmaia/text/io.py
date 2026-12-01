import csv
import json
from pathlib import Path

from clinmaia.text.config import TASK_INSTRUCTIONS, resolve_text_task


def read_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON: {path}:{line_number}") from error
            if not isinstance(row, dict):
                raise ValueError(f"Expected an object: {path}:{line_number}")
            rows.append(row)
    return rows


def append_jsonl(path, row):
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()


def completed_indices(path, rows, task):
    """Resume only rows whose saved source fields still match the current input."""
    if not Path(path).exists():
        return set()
    done = set()
    for record in read_jsonl(path):
        resolve_text_task(record, expected=task)
        index = record.get("idx")
        if type(index) is not int or not 0 <= index < len(rows) or index in done:
            raise ValueError(f"Invalid or duplicate saved row index in {path}: {index}")
        source = rows[index]
        if record.get("task") != task or any(
            record.get(saved) != source.get(original, "")
            for saved, original in (("input", "input"), ("instruction", "instruction"))
        ):
            raise ValueError(f"Saved prediction belongs to different source data: {path}, row {index}")
        saved_index, source_index = identity(record), identity(source)
        if type(saved_index) is not type(source_index) or saved_index != source_index:
            raise ValueError(f"Saved prediction has a different stable case index: {path}, row {index}")
        saved_frozen, source_frozen = frozen_identity(record), frozen_identity(source)
        if type(saved_frozen) is not type(source_frozen) or saved_frozen != source_frozen:
            raise ValueError(f"Saved prediction has a different frozen case identity: {path}, row {index}")
        # Count saved empty answers as completed attempts when resuming.
        done.add(index)
    return done


def row_metadata(row):
    """Return a row's metadata mapping, normalizing absent or null metadata to {}."""
    metadata = row.get("metadata")
    if metadata is None:
        return {}
    if not isinstance(metadata, dict):
        raise ValueError("Text task metadata must be an object")
    return metadata


def validate_inference_rows(rows, task):
    """Reject reference-bearing records before inference or resume processing."""
    if task not in TASK_INSTRUCTIONS:
        raise ValueError(f"Unsupported text inference task: {task}")
    protected = {"output", "answer", "gold", "gold_positive", "gold_mask", "target", "target_text", "label", "labels"}
    for index, row in enumerate(rows):
        metadata = row_metadata(row)
        if protected.intersection(row) or protected.intersection(metadata):
            raise ValueError(f"Inference requires input-only records; protected reference field at row {index}")
        try:
            resolve_text_task(row, expected=task)
        except ValueError as exc:
            raise ValueError(f"Inference task differs at row {index}: {exc}") from exc
        frozen_identity(row)
    identifiers = [identity(row) for row in rows]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Inference requires unique stable case indices")


def prepare_generation_run(output, settings, resume=False):
    output = Path(output)
    manifest = output / "RUN_CONFIG.json"
    if output.exists() and any(output.iterdir()):
        if not resume or not manifest.is_file():
            raise FileExistsError("Use a new output directory, or --resume with its original RUN_CONFIG.json")
        if json.loads(manifest.read_text(encoding="utf-8")) != settings:
            raise ValueError("Model, inputs or generation settings differ from the saved run")
    else:
        if resume:
            raise FileNotFoundError("There is no saved run to resume")
        output.mkdir(parents=True, exist_ok=True)
        write_json(manifest, settings)


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        raise ValueError("No rows to write")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def source_record(path):
    """Record file location and state; this does not establish clinical identity."""
    path = Path(path).resolve(strict=True)
    state = path.stat()
    return {"path": str(path), "bytes": state.st_size, "mtime_ns": state.st_mtime_ns}


def select_rows(rows, indices=None):
    if indices is None:
        return rows
    if isinstance(indices, dict):
        indices = indices["selected_indices"]
    if any(type(i) is not int for i in indices):
        raise ValueError("Indices must be integers")
    if len(indices) != len(set(indices)) or any(i < 0 or i >= len(rows) for i in indices):
        raise ValueError("Duplicate or out-of-range selection index")
    return [rows[i] for i in indices]


def identity(row, *, prefer_frozen=False):
    fields = (
        ("frozen_idx", "case_id", "original_idx", "idx", "id")
        if prefer_frozen
        else ("original_idx", "idx", "id", "frozen_idx", "case_id")
    )
    metadata = row_metadata(row)
    for field in fields:
        for source in (row, metadata):
            if field in source and source[field] is not None:
                value = source[field]
                if type(value) not in (int, str) or value == "":
                    raise ValueError(
                        "Case identity must be an explicit integer or nonempty string "
                        "frozen_idx/case_id/original_idx/idx/id"
                    )
                return value
    raise ValueError(
        "Case identity must be an explicit integer or nonempty string frozen_idx/case_id/original_idx/idx/id"
    )


def frozen_identity(row):
    metadata = row_metadata(row)
    value = row.get("frozen_idx")
    if value is None:
        value = metadata.get("frozen_idx")
    if value is not None and (type(value) not in (int, str) or value == ""):
        raise ValueError("Frozen case identity must be an integer or nonempty string when present")
    return value


def index_rows_by_identity(rows, *, label="rows", prefer_frozen=False):
    """Index rows by typed stable sample identity, rejecting empty or duplicate populations."""
    if not rows:
        raise ValueError(f"Empty {label}")
    indexed = {}
    for row in rows:
        key = identity(row, prefer_frozen=prefer_frozen)
        typed_key = (type(key), key)
        if typed_key in indexed:
            raise ValueError(f"Duplicate sample index in {label}: {key!r}")
        indexed[typed_key] = row
    return indexed


def validate_alignment(first, second):
    if not first or len(first) != len(second):
        raise ValueError("Different or empty sample populations")
    first_ids = [identity(row) for row in first]
    if len(set(first_ids)) != len(first_ids):
        raise ValueError("Missing or duplicate sample indices")
    second_ids = [identity(row) for row in second]
    if any(type(a) is not type(b) or a != b for a, b in zip(first_ids, second_ids, strict=True)):
        raise ValueError("Sample order differs")

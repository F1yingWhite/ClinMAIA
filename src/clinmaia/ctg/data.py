import json
import math
from pathlib import Path

import numpy as np
import torch


def read_records(path: Path, tasks: tuple[str, ...]) -> list[dict]:
    if not tasks or not set(tasks) <= {"M4-03", "M5-01"}:
        raise ValueError("CTG records require task IDs M4-03 or M5-01")
    source = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(source, list):
        raise ValueError(f"Expected a record array: {path}")
    rows = []
    seen = set()
    patients: dict[str, set[str]] = {"train": set(), "validation": set()}
    partition_pages: dict[str, set[int]] = {"train": set(), "validation": set()}
    counts = {(task, split): 0 for task in tasks for split in patients}
    for index, row in enumerate(source):
        if not isinstance(row, dict):
            raise ValueError(f"Record {index + 1} is not an object: {path}")
        if row.get("task") not in {"M4-03", "M5-01"}:
            raise ValueError(f"Record {index + 1} must use task ID M4-03 or M5-01: {path}")
        if row.get("task") not in tasks or row.get("split") not in patients:
            continue
        sample_id, patient_id = row.get("sample_id"), row.get("patient_id")
        if not isinstance(sample_id, str) or not sample_id or not isinstance(patient_id, str) or not patient_id:
            raise ValueError(f"Record {index + 1} lacks a sample or patient identifier: {path}")
        key = (row["task"], sample_id)
        if key in seen:
            raise ValueError(f"Duplicate task/sample membership at record {index + 1}: {path}")
        seen.add(key)
        pages = row.get("pages")
        if not isinstance(pages, list) or not 1 <= len(pages) <= 64:
            raise ValueError(f"Record {index + 1} must have 1–64 ordered pages: {path}")
        if any(type(page) is not int or page < 0 for page in pages) or len(set(pages)) != len(pages):
            raise ValueError(f"Invalid or duplicate page indices at record {index + 1}: {path}")
        target = row.get("target")
        maximum = 2 if row["task"] == "M4-03" else 10
        if isinstance(target, bool) or not isinstance(target, (int, float)) or target not in range(maximum + 1):
            raise ValueError(f"Missing or invalid target at record {index + 1}: {path}")
        length = row.get("sequence_length")
        if length is not None and (
            isinstance(length, bool) or not isinstance(length, (int, float)) or not math.isfinite(length) or length < 0
        ):
            raise ValueError(f"Invalid sequence length at record {index + 1}: {path}")
        patients[row["split"]].add(patient_id)
        partition_pages[row["split"]].update(pages)
        counts[row["task"], row["split"]] += 1
        if "_input_record_number" in row:
            raise ValueError("Input uses the reserved _input_record_number field")
        rows.append({**row, "_input_record_number": index + 1})
    if not all(counts.values()):
        raise ValueError(f"Each task requires nonempty train and validation records: {counts}")
    if patients["train"] & patients["validation"]:
        raise ValueError("Training and validation share patients")
    if partition_pages["train"] & partition_pages["validation"]:
        raise ValueError("Training and validation reference shared feature pages")
    return rows


def read_page_array(path: Path, rows: list[dict], *, signals: bool = False):
    values = np.load(path, mmap_mode="r", allow_pickle=False)
    expected_width = 1024 if signals else 4096
    if (
        values.ndim != 3
        or values.shape[1] == 0
        or values.shape[2] != expected_width
        or (signals and values.shape[1] != 4)
    ):
        raise ValueError(f"Unexpected {'signal' if signals else 'feature'} dimensions: {path}: {values.shape}")
    if max(page for row in rows for page in row["pages"]) >= len(values):
        raise ValueError(f"Record page indices exceed the feature array: {path}")
    return values


def observable_metadata(rows: list[dict], device: str) -> torch.Tensor:
    # Historical input-length features, with delivery and admission proxies zeroed.
    return torch.tensor(
        [
            [
                math.log1p(row.get("sequence_length") or 0),
                math.log1p(len(row["pages"])),
                0.0,
                float(row.get("sequence_length") is not None),
                1.0,
                0.0,
            ]
            for row in rows
        ],
        device=device,
    )


def page_batches(indices, lengths, batch_size, *, shuffle_blocks=False, shuffle_rows=False):
    ordered = sorted(indices, key=lambda index: lengths[index])
    blocks = [ordered[start : start + batch_size] for start in range(0, len(ordered), batch_size)]
    if shuffle_blocks:
        np.random.shuffle(blocks)
    for block in blocks:
        if shuffle_rows:
            np.random.shuffle(block)
        # Limit each batch to 2,048 padded pages.
        size = max(1, min(batch_size, 2048 // max(lengths[index] for index in block)))
        for start in range(0, len(block), size):
            yield block[start : start + size]


def write_membership(output: Path, records_path: Path, rows: list[dict], feature_path: Path, signal_path=None):
    sources = []
    for path in (records_path, feature_path, signal_path):
        if path is not None:
            status = path.stat()
            sources.append({"path": str(path.resolve()), "bytes": status.st_size, "mtime_ns": status.st_mtime_ns})
    report = {
        "schema": "ctg_development_members_v1",
        "sources": sources,
        "records": rows,
        "selection_source": "validation",
        "clinical_source_audit_completed": False,
    }
    (output / "INPUT_MEMBERSHIP.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")

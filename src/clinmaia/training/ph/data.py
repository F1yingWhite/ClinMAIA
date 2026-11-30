"""Read reviewed pH records, pooled tokens and final visual feature spaces."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from . import io
from .assets import MODEL_DIRECTORY, SOURCE_DATA

EXPECTED_FEATURE_ROWS: int | None = None


def feature_rows(
    feature_directory: str | Path,
    *,
    expected_feature_rows: int | None = EXPECTED_FEATURE_ROWS,
) -> list[dict]:
    directory = Path(feature_directory)
    shards = sorted(directory.glob("all.shard*.pt"))
    if not shards:
        raise FileNotFoundError(f"No frozen CTG feature shards in {directory}")
    records = []
    for shard in shards:
        shard_rows = torch.load(shard, map_location="cpu", weights_only=False)
        if not isinstance(shard_rows, list):
            raise ValueError(f"CTG feature shard must contain a row list: {shard}")
        for source_row, row in enumerate(shard_rows):
            if not isinstance(row, dict) or any(key not in row for key in ("sample_id", "features", "metadata_raw")):
                raise ValueError(f"Invalid CTG feature record: {shard}, row {source_row}")
            features = row["features"]
            if features.ndim != 3 or min(features.shape) == 0 or features.shape[-1] != 4096:
                raise ValueError(f"Expected page/token/4096-channel features: {shard}, row {source_row}")
            if not torch.isfinite(features).all():
                raise ValueError(f"Non-finite CTG feature values: {shard}, row {source_row}")
        records.extend(shard_rows)
    identities = [row["sample_id"] for row in records]
    if not records or len(set(identities)) != len(records):
        raise ValueError(
            f"CTG feature shards must contain non-empty unique sample_id rows; found {len(records)} rows "
            f"({len(set(identities))} unique)"
        )
    if expected_feature_rows is not None and len(records) != expected_feature_rows:
        raise ValueError(f"CTG feature contract requires {expected_feature_rows} unique rows; found {len(records)}")
    return sorted(records, key=lambda row: row["sample_id"])


def feature_directory() -> Path:
    records_path = io.asset_file(SOURCE_DATA, "records.json")
    directory = records_path.parent / "features"
    if not directory.is_dir():
        raise FileNotFoundError(f"Frozen CTG feature directory is absent: {directory}")
    return directory


def read_features():
    """Pool frozen tokens after checking case order and the exact source-file inventory."""
    records_path = io.asset_file(SOURCE_DATA, "records.json")
    records = json.loads(records_path.read_text(encoding="utf-8"))
    if not isinstance(records, list) or any(not isinstance(row, dict) for row in records):
        raise ValueError(f"Expected a JSON record list: {records_path}")
    records = sorted(records, key=lambda row: row["sample_id"])
    expected_ids = [row["sample_id"] for row in records]
    if len(expected_ids) != len(set(expected_ids)):
        raise ValueError("Duplicate sample_id values in the pH source records")
    shards = sorted(feature_directory().glob("all.shard*.pt"))
    if not shards:
        raise FileNotFoundError("No frozen CTG feature shards were supplied")
    evidence = {
        "source_files": io.record_sources([records_path, *shards]),
        "source_rows": io.source_members(records),
        "pooling": "token mean, followed by page mean / last page / page std",
    }
    path = io.output_file(MODEL_DIRECTORY, "pooled_features.npz")
    evidence_path = path.with_suffix(".sources.json")
    if path.exists():
        if not evidence_path.is_file():
            raise ValueError(f"Pooled feature cache lacks source evidence: {evidence_path}")
        recorded = json.loads(evidence_path.read_text(encoding="utf-8"))
        if recorded.get("inputs") != evidence or recorded.get("cache_file") != io.file_status(path):
            raise ValueError("Pooled feature cache/source status changed; use a new output root")
    else:
        torch.set_num_threads(4)
        rows = feature_rows(feature_directory())
        if [row["sample_id"] for row in rows] != expected_ids:
            raise ValueError("Frozen feature rows differ from the ordered source records")
        visual = []
        for row in rows:
            page_features = row["features"].float().numpy().mean(axis=1)
            visual.append(np.concatenate([page_features.mean(0), page_features[-1], page_features.std(0)]))
        signal = np.asarray([row["metadata_raw"] for row in rows])
        if not np.isfinite(signal).all():
            raise ValueError("Frozen numeric feature rows contain non-finite values")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, visual=np.asarray(visual), signal=signal, ids=np.asarray(expected_ids))
        io.write_json(MODEL_DIRECTORY, evidence_path.name, {"inputs": evidence, "cache_file": io.file_status(path)})
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != {"ids", "visual", "signal"} or data["ids"].tolist() != expected_ids:
            raise ValueError("Pooled feature cache fields or source-row order differ")
        visual = data["visual"].copy()
        signal = data["signal"].copy()
    if len(visual) != len(records) or len(signal) != len(records):
        raise ValueError("Pooled feature cache row counts differ from source records")
    allowed = [index for index, row in enumerate(records) if row["split"] in ("train", "validation")]
    return ([records[index] for index in allowed], visual[allowed], signal[allowed])


def read_fit_data():
    return io.fit_rows(*read_features())


def extract_visual_features(sample_ids, visual_features):
    torch.set_num_threads(4)
    projection = np.random.default_rng(804).choice([-1.0, 1.0], (4096, 128)).astype("float32") / np.sqrt(128)
    requested = set(sample_ids)
    features = {}
    for row in feature_rows(feature_directory()):
        if row["sample_id"] not in requested:
            continue
        token_features = row["features"].float().numpy()[:, :32] @ projection
        grid = token_features.reshape(len(token_features), 2, 4, 4, 128).mean(3)
        features[row["sample_id"]] = {
            "layout": np.concatenate([grid.mean(0).ravel(), grid[-1].ravel()]),
            "dynamics": np.concatenate(
                [
                    token_features.std(1).mean(0),
                    np.abs(np.diff(token_features.reshape(len(token_features), 2, 16, 128), axis=2)).mean((0, 1, 2)),
                    grid[-1].ravel(),
                ]
            ),
        }
    if set(features) != requested:
        raise ValueError("Spatial features do not cover the requested sample IDs")
    return {
        "mean": visual_features[:, :4096],
        **{
            space: np.stack([features[sample_id][space] for sample_id in sample_ids])
            for space in ("layout", "dynamics")
        },
    }

"""Verify sealed training manifests using their original identities and serialization."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl

from clinmaia.constants import validate_task_id

SCHEMA_VERSION = 1
BUILDER_NAME = "all_training_sft"
BUILDER_VERSION = "all_training_sft_v2_multi_image"
PUBLICATION_MANIFEST_NAME = "PUBLICATION_MANIFEST.json"
READY_NAME = "READY"


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


class TrainingManifestError(ValueError):
    """Raised when published training data fails its manifest contract."""


def manifest_payload_sha256(manifest: Mapping[str, Any]) -> str:
    payload = dict(manifest)
    payload.pop("manifest_sha256", None)
    payload.pop("fingerprint_sha256", None)
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def count_nonempty_rows(path: Path) -> int:
    with path.open("rb") as handle:
        return sum(1 for line in handle if line.strip())


def image_nested_paths(row: Mapping[str, Any]) -> list[str]:
    paths: list[str] = []
    for message in row.get("messages") or ():
        if not isinstance(message, Mapping):
            continue
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for item in content:
            if isinstance(item, Mapping) and item.get("type") == "image":
                value = item.get("image")
                if not isinstance(value, str) or not value:
                    raise TrainingManifestError("Image message contains an invalid path")
                paths.append(value)
    return paths


def image_top_level_paths(row: Mapping[str, Any]) -> list[str]:
    single = row.get("image_path")
    multiple = row.get("image_paths")
    if single is not None and multiple is not None:
        raise TrainingManifestError("Image row cannot contain both image_path and image_paths")
    if single is not None:
        if not isinstance(single, str) or not single:
            raise TrainingManifestError("Image row has an invalid image_path")
        return [single]
    if not isinstance(multiple, list) or not multiple:
        raise TrainingManifestError("Image row has no image_path or image_paths")
    if any(not isinstance(path, str) or not path for path in multiple):
        raise TrainingManifestError("Image row contains an invalid image_paths entry")
    return [path for path in multiple if isinstance(path, str)]


@dataclass(frozen=True)
class VerifiedTrainingManifest:
    root: Path
    manifest: dict[str, Any]
    manifest_file_sha256: str
    train_sha256: str
    train_rows: int
    train_bytes: int


def load_json_object(path: Path, *, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TrainingManifestError(f"{label} is not valid JSON: {path}") from exc
    if not isinstance(value, dict):
        raise TrainingManifestError(f"{label} root must be an object: {path}")
    return value


def require_sha256(value: Any, *, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise TrainingManifestError(f"{label} is not a lowercase SHA-256")
    return value


def verify_training_manifest(
    root: Path,
    *,
    require_ready: bool = False,
    publication_manifest_name: str = PUBLICATION_MANIFEST_NAME,
) -> VerifiedTrainingManifest:
    root = root.resolve(strict=True)
    manifest_path = root / "MANIFEST.json"
    manifest = load_json_object(manifest_path, label="all-training manifest")
    if (
        manifest.get("schema_version") != SCHEMA_VERSION
        or manifest.get("builder") != BUILDER_NAME
        or manifest.get("builder_version") != BUILDER_VERSION
        or manifest.get("sealed") is not True
        or manifest.get("has_test_artifact") is not False
        or manifest.get("test_samples") != 0
    ):
        raise TrainingManifestError("All-training manifest identity or train-only contract is invalid")
    task_counts = manifest.get("task_row_counts")
    if not isinstance(task_counts, dict) or not task_counts:
        raise TrainingManifestError("All-training manifest must declare task row counts")
    for task in task_counts:
        try:
            validate_task_id(task)
        except ValueError as exc:
            raise TrainingManifestError(str(exc)) from exc
    expected_manifest_sha = require_sha256(manifest.get("manifest_sha256"), label="manifest_sha256")
    if manifest.get("fingerprint_sha256") != expected_manifest_sha:
        raise TrainingManifestError("Manifest fingerprint alias disagrees")
    if manifest_payload_sha256(manifest) != expected_manifest_sha:
        raise TrainingManifestError("Manifest payload SHA-256 mismatch")
    if (root / "test.jsonl").exists():
        raise TrainingManifestError("Training-only authority must not contain test.jsonl")

    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict) or set(artifacts) != {
        "DATASET_SUMMARY.md",
        "PUBLICATION_VALIDATION.json",
        "train.jsonl",
    }:
        raise TrainingManifestError("All-training artifact inventory is not exact")
    for name, entry in artifacts.items():
        if not isinstance(entry, Mapping):
            raise TrainingManifestError(f"Artifact entry is malformed: {name}")
        path = (root / name).resolve(strict=True)
        try:
            path.relative_to(root)
        except ValueError as exc:
            raise TrainingManifestError(f"Artifact escapes root: {name}") from exc
        expected_sha = require_sha256(entry.get("sha256"), label=f"{name} sha256")
        if path.stat().st_size != entry.get("bytes") or sha256_file(path) != expected_sha:
            raise TrainingManifestError(f"Artifact bytes or SHA-256 mismatch: {name}")
        if count_nonempty_rows(path) != entry.get("rows"):
            raise TrainingManifestError(f"Artifact row count mismatch: {name}")

    train_path = root / "train.jsonl"
    lazy = pl.scan_ndjson(train_path, infer_schema_length=None, low_memory=True)
    schema_names = set(lazy.collect_schema().names())
    required = {"sample_id", "patient_id", "patient_source", "task_key", "split", "modality", "messages"}
    if not required <= schema_names:
        raise TrainingManifestError("train.jsonl is missing required row metadata")
    totals = (
        lazy.select(
            pl.len().alias("rows"),
            pl.col("sample_id").n_unique().alias("unique_samples"),
            pl.col("patient_id").n_unique().alias("unique_patients"),
        )
        .collect()
        .row(0, named=True)
    )
    expected_rows = manifest.get("training_samples")
    if (
        totals["rows"] != expected_rows
        or totals["unique_samples"] != expected_rows
        or totals["unique_patients"] != manifest["metadata_audit"]["unique_patients"]
    ):
        raise TrainingManifestError("Training row/sample/patient totals disagree with the manifest")

    def grouped_counts(column: str) -> dict[str, int]:
        frame = lazy.group_by(pl.col(column).cast(pl.String, strict=False)).len().collect()
        return {str(row[column]): int(row["len"]) for row in frame.iter_rows(named=True)}

    if grouped_counts("task_key") != manifest.get("task_row_counts"):
        raise TrainingManifestError("Task row counts disagree with the manifest")
    if grouped_counts("patient_source") != manifest.get("source_row_counts"):
        raise TrainingManifestError("Source row counts disagree with the manifest")
    if grouped_counts("split") != manifest.get("source_split_counts_retained_as_provenance"):
        raise TrainingManifestError("Source split provenance counts disagree with the manifest")
    modality_counts = grouped_counts("modality")
    if sum(modality_counts.values()) != expected_rows:
        raise TrainingManifestError("Modality counts do not conserve training rows")

    runtime_root = Path(str(manifest.get("runtime_root") or "")).resolve(strict=False)
    image_root = (runtime_root / "images").resolve(strict=False)
    image_counts: Counter[str] = Counter()
    with train_path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            row = json.loads(line)
            nested = image_nested_paths(row)
            if row.get("modality") == "image":
                try:
                    image_paths = image_top_level_paths(row)
                except TrainingManifestError as exc:
                    raise TrainingManifestError(f"Image path mismatch at training row {line_number}") from exc
                if nested != image_paths:
                    raise TrainingManifestError(f"Image path mismatch at training row {line_number}")
                for image_path in image_paths:
                    supplied = Path(image_path)
                    if not supplied.is_absolute() or supplied.is_symlink():
                        raise TrainingManifestError(f"Unsafe image path at training row {line_number}")
                    try:
                        supplied.resolve(strict=False).relative_to(image_root)
                    except ValueError as exc:
                        raise TrainingManifestError(
                            f"Image path escapes runtime root at training row {line_number}"
                        ) from exc
                    image_counts[image_path] += 1
            elif nested or row.get("image_path") is not None or row.get("image_paths") is not None:
                raise TrainingManifestError(f"Non-image row contains image metadata at row {line_number}")
    image_contract = manifest.get("image_runtime_publication")
    if not isinstance(image_contract, Mapping):
        raise TrainingManifestError("Manifest has no image runtime contract")
    if sum(image_counts.values()) != image_contract.get("image_references") or len(image_counts) != image_contract.get(
        "unique_runtime_paths"
    ):
        raise TrainingManifestError("Image reference inventory disagrees with the manifest")

    if require_ready:
        if root != runtime_root:
            raise TrainingManifestError("READY runtime path disagrees with manifest runtime_root")
        publication_path = root / publication_manifest_name
        publication = load_json_object(publication_path, label="publication manifest")
        publication_sha = require_sha256(publication.get("manifest_sha256"), label="publication manifest SHA-256")
        if manifest_payload_sha256(publication) != publication_sha:
            raise TrainingManifestError("Publication manifest payload SHA-256 mismatch")
        source_seal = publication.get("source_seal")
        if not isinstance(source_seal, Mapping) or source_seal.get("manifest_payload_sha256") != expected_manifest_sha:
            raise TrainingManifestError("Publication does not bind the source seal")
        if source_seal.get("manifest_file_sha256") != sha256_file(manifest_path):
            raise TrainingManifestError("Publication does not bind MANIFEST.json bytes")
        ready = (root / READY_NAME).read_text(encoding="utf-8")
        expected_ready = (
            f"source_manifest_sha256={expected_manifest_sha}\npublication_manifest_sha256={publication_sha}\n"
        )
        if ready != expected_ready:
            raise TrainingManifestError("READY marker does not bind both manifests")
        from PIL import Image

        for raw_path in sorted(image_counts):
            path = Path(raw_path)
            try:
                resolved = path.resolve(strict=True)
                resolved.relative_to(image_root)
            except (FileNotFoundError, ValueError) as exc:
                raise TrainingManifestError("A runtime image is missing or outside image root") from exc
            if resolved.stem != sha256_file(resolved):
                raise TrainingManifestError("Runtime image content hash disagrees with its filename")
            try:
                with Image.open(resolved) as image:
                    image.verify()
            except Exception as exc:
                raise TrainingManifestError("Runtime image is not decodable") from exc

    train_entry = artifacts["train.jsonl"]
    return VerifiedTrainingManifest(
        root=root,
        manifest=manifest,
        manifest_file_sha256=sha256_file(manifest_path),
        train_sha256=str(train_entry["sha256"]),
        train_rows=int(train_entry["rows"]),
        train_bytes=int(train_entry["bytes"]),
    )

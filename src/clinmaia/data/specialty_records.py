"""Verified four-specialty S3/general-obstetrics input for the shared trainer."""

from __future__ import annotations

import copy
import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROFILE = "s3_general_obstetrics_v1"
SPECIALTY_ID = "general_obstetrics"
RELEASE_STATUS = "S3_FOUR_SPECIALTY_SPECIALIST_AUTHORITY_V10_M406_MULTICENTER"
SELECTION_CONTRACT = (
    "stage.patients.split=train; specialist training uses only mdt_split=specialist; "
    "train_mdt artifacts are retained byte-identical but are outside the current training scope; "
    "TODO-defined single-specialty M4-07 is assigned only to specialist"
)
TRAINING_SCOPE = "specialist_only"
ROW_SCHEMA_VERSION = "s3-specialist-row-v2"
DATA_VERSION = "s3-ready-v10-m406-multicenter"
LEGACY_ROW_DATA_VERSION = "s3-ready-v7"
LEGACY_ROW_CREATED_BY = "scripts/build_s3_specialist_semantic_correction_v7.py"
M105_ROW_DATA_VERSION = "s3-ready-v9-m105-hva02-contract"
M105_ROW_CREATED_BY = "scripts/promote_s3_m105_hva02_contract.py"
M402_ROW_DATA_VERSION = "s3-ready-v8-m402-hva05-contract"
M402_ROW_CREATED_BY = "scripts/promote_s3_m402_hva05_contract.py"
M406_ROW_DATA_VERSION = "s3-m406-multicenter-weak-supervision-experiment-20260826"
M406_ROW_CREATED_BY = "scripts/build_s3_m406_multicenter_experiment.py"
COMPREHENSIVE_V10_ROW_CREATED_BY = "scripts/build_s3_ready_m406_multicenter_candidate.py"
REPOSITORY_AUTHORITY_ROOT = Path(__file__).resolve().parents[3] / "datasets/s3_ready"
DEFAULT_AUTHORITY_ROOT = REPOSITORY_AUTHORITY_ROOT

# M1-08 is intentionally absent: it is a base-model imaging capability, not an
# S3 specialist supervision task.
TRAIN_TASKS = (
    "M1-05",
    "M4-01",
    "M4-02",
    "M4-03",
    "M4-04",
    "M4-05",
    "M4-06",
    "M4-07",
    "COMPREHENSIVE_DIAGNOSIS",
)
TASK_LABEL_NAMES = {
    "M1-05": "spontaneous_preterm_birth_lt37w",
    "M4-01": "delivery_mode",
    "M4-02": "vbac",
    "M4-03": "ctg_class",
    "M4-04": "next_blood_gas_ph",
    "M4-05": "pph_ge_500ml",
    "M4-06": "intraoperative_hemorrhage_gt_1000ml",
    "M4-07": "next_bleeding_volume_ml",
    "COMPREHENSIVE_DIAGNOSIS": "documented_problems",
}
EVALUATION_TASK_GUARDS = {
    "COMPREHENSIVE_DIAGNOSIS": (
        'Return only {"documented_problems":[{"normalized_diagnosis_name":"..."}]}. '
        "Using case evidence visible before the prediction time, select zero, one, or multiple discharge diagnosis categories from the provided S3 label space. "
        "Do not output categories outside the label space, missing items, or missing examinations."
    ),
    "M4-02": 'Return only {"vbac": true or false}, without explanation.',
    "M4-04": 'Return only {"next_blood_gas_ph": number}, without explanation.',
    "M4-05": 'Return only {"pph_ge_500ml": true or false}, without explanation.',
    "M4-06": 'Return only {"intraoperative_hemorrhage_gt_1000ml": true or false}, without explanation.',
}
EVALUATION_GUARD_VERSION = "s3-evaluation-guards-en-v2"
READY_MANIFEST_KEYS = (
    "manifest_file_sha256",
    "manifest_sha256",
    "public_manifest_sha256",
    "publication_manifest_sha256",
    "source_manifest_sha256",
)


class SpecialtyDataError(RuntimeError):
    """Raised when an S3 input is not a verified training authority."""


@dataclass(frozen=True)
class VerifiedArtifact:
    task_id: str
    path: Path
    rows: int
    sha256: str


@dataclass(frozen=True)
class VerifiedS3Authority:
    root: Path
    manifest_sha256: str
    artifacts: tuple[VerifiedArtifact, ...]
    partition: str = "train_specialist"

    @property
    def rows_by_task(self) -> dict[str, int]:
        return {artifact.task_id: artifact.rows for artifact in self.artifacts}


@dataclass(frozen=True)
class _RowRef:
    path: Path
    offset: int
    task_id: str
    instance_id: str


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _count_nonempty_lines(path: Path) -> int:
    with path.open("rb") as handle:
        return sum(bool(line.strip()) for line in handle)


def _parse_ready(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise SpecialtyDataError(f"READY marker is empty: {path}")
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        value = {}
        for line in text.splitlines():
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            key, separator, raw_value = line.partition("=")
            if not separator or not key.strip() or not raw_value.strip():
                raise SpecialtyDataError(f"Malformed READY line in {path}") from None
            value[key.strip()] = raw_value.strip()
    if not isinstance(value, dict):
        raise SpecialtyDataError(f"READY must be a JSON object or key=value file: {path}")
    return value


def _resolve_under(root: Path, relative: str) -> Path:
    raw = Path(relative)
    if raw.is_absolute() or ".." in raw.parts:
        raise SpecialtyDataError(f"Manifest artifact path is not relative and contained: {relative!r}")
    path = (root / raw).resolve(strict=True)
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise SpecialtyDataError(f"Manifest artifact escapes the authority root: {relative!r}") from exc
    return path


def verify_s3_authority(
    root: str | Path,
    *,
    tasks: Sequence[str] = TRAIN_TASKS,
    train_authority_root: Path | None = None,
) -> VerifiedS3Authority:
    """Verify the final READY authority and its frozen specialist/MDT binding."""
    authority_root = Path(root).expanduser().resolve(strict=True)
    repository_authority = REPOSITORY_AUTHORITY_ROOT.resolve(strict=False)
    if authority_root != repository_authority:
        if train_authority_root is None:
            configured_root = os.environ.get("CLINMAIA_TRAINING_ROOT")
            if not configured_root:
                raise SpecialtyDataError("Set CLINMAIA_TRAINING_ROOT to the reviewed external training root")
            train_authority_root = Path(configured_root)
        allowed_root = train_authority_root.expanduser().resolve(strict=True)
        try:
            authority_root.relative_to(allowed_root)
        except ValueError as exc:
            raise SpecialtyDataError(
                "S3 training input must be datasets/s3_ready or resolve under the configured training authority "
                f"{allowed_root}: {authority_root}"
            ) from exc

    manifest_path = authority_root / "MANIFEST.json"
    ready_path = authority_root / "READY"
    if not manifest_path.is_file() or not ready_path.is_file():
        raise SpecialtyDataError(f"S3 authority requires readable MANIFEST.json and READY: {authority_root}")
    manifest_sha256 = _sha256_file(manifest_path)
    ready = _parse_ready(ready_path)
    if not any(ready.get(key) == manifest_sha256 for key in READY_MANIFEST_KEYS):
        raise SpecialtyDataError("READY does not bind the exact MANIFEST.json SHA-256")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise SpecialtyDataError("MANIFEST.json must contain an object")
    if manifest.get("dataset_id") != authority_root.name:
        raise SpecialtyDataError("Manifest dataset_id does not match the publication directory")
    if manifest.get("status_on_ready") != RELEASE_STATUS:
        raise SpecialtyDataError(f"Unexpected S3 release status: {manifest.get('status_on_ready')!r}")
    if manifest.get("training_authority_on_ready") is not True:
        raise SpecialtyDataError("Manifest does not grant training authority")
    if manifest.get("specialty_id") != SPECIALTY_ID:
        raise SpecialtyDataError("Manifest specialty_id is not general_obstetrics")
    if manifest.get("selection_contract") != SELECTION_CONTRACT:
        raise SpecialtyDataError("Manifest does not bind the frozen specialist/MDT partition contract")
    if manifest.get("training_scope") != TRAINING_SCOPE:
        raise SpecialtyDataError("Manifest does not restrict training authority to Specialist rows")
    if manifest.get("retained_mdt_scope") != "retained_not_training_input":
        raise SpecialtyDataError("Manifest does not mark retained MDT rows outside the training scope")

    requested = tuple(tasks)
    if not requested or len(set(requested)) != len(requested):
        raise SpecialtyDataError("data.tasks must be a non-empty list without duplicates")
    unknown = sorted(set(requested) - set(TRAIN_TASKS))
    if unknown:
        raise SpecialtyDataError(f"Tasks are outside the S3 specialist contract: {unknown}")

    task_metadata = manifest.get("tasks")
    artifacts = manifest.get("artifacts")
    if not isinstance(task_metadata, dict) or not isinstance(artifacts, list):
        raise SpecialtyDataError("Manifest tasks/artifacts are malformed")
    artifact_by_path: dict[str, Mapping[str, Any]] = {}
    for entry in artifacts:
        if not isinstance(entry, Mapping) or not isinstance(entry.get("path"), str):
            raise SpecialtyDataError("Manifest contains a malformed artifact entry")
        path_key = str(entry["path"])
        if path_key in artifact_by_path:
            raise SpecialtyDataError(f"Duplicate manifest artifact: {path_key}")
        artifact_by_path[path_key] = entry

    verified: list[VerifiedArtifact] = []
    for task_id in requested:
        metadata = task_metadata.get(task_id)
        if not isinstance(metadata, Mapping):
            raise SpecialtyDataError(f"Manifest lacks task metadata for {task_id}")
        split_rows = metadata.get("split_rows")
        if not isinstance(split_rows, Mapping):
            raise SpecialtyDataError(f"Manifest has malformed partition counts for {task_id}")
        verified_partitions: dict[str, tuple[Path, int, str]] = {}
        for artifact_partition in ("specialist", "mdt"):
            count_key = f"train_{artifact_partition}"
            expected_rows = split_rows.get(count_key)
            relative = f"{task_id}/{count_key}.jsonl"
            entry = artifact_by_path.get(relative)
            if not isinstance(expected_rows, int) or entry is None:
                raise SpecialtyDataError(f"Manifest lacks the selected training artifact {relative}")
            if entry.get("rows") != expected_rows or not isinstance(entry.get("bytes"), int):
                raise SpecialtyDataError(f"Manifest count/size contract is inconsistent for {relative}")
            expected_sha = entry.get("sha256")
            if not isinstance(expected_sha, str) or len(expected_sha) != 64:
                raise SpecialtyDataError(f"Manifest SHA-256 is malformed for {relative}")
            path = _resolve_under(authority_root, relative)
            if path.stat().st_size != entry["bytes"] or _sha256_file(path) != expected_sha:
                raise SpecialtyDataError(f"Published bytes do not match the manifest for {relative}")
            if _count_nonempty_lines(path) != expected_rows:
                raise SpecialtyDataError(f"Published row count does not match the manifest for {relative}")
            verified_partitions[artifact_partition] = (path, expected_rows, expected_sha)
        path, expected_rows, expected_sha = verified_partitions["specialist"]
        verified.append(VerifiedArtifact(task_id, path, expected_rows, expected_sha))
    return VerifiedS3Authority(authority_root, manifest_sha256, tuple(verified))


def _json_label(task_id: str, row: Mapping[str, Any]) -> Any:
    target = row.get("target")
    if not isinstance(target, Mapping) or target.get("loss_mask") is not True:
        raise SpecialtyDataError("Selected training row does not have target.loss_mask=true")
    if target.get("label_name") != TASK_LABEL_NAMES[task_id]:
        raise SpecialtyDataError(f"Selected {task_id} row has a non-canonical target.label_name")
    raw = target.get("label_value")
    if not isinstance(raw, str):
        raise SpecialtyDataError("Selected training row has no JSON-encoded target.label_value")
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SpecialtyDataError("Selected training row has invalid target.label_value JSON") from exc


def _assistant_payload(task_id: str, row: Mapping[str, Any]) -> Any:
    value = _json_label(task_id, row)
    if task_id == "M1-05":
        if not isinstance(value, bool):
            raise SpecialtyDataError("M1-05 target must be boolean")
        return value
    if task_id == "M4-01":
        return {"delivery_outcome_type": value}
    if task_id == "M4-02":
        return {"vbac": value}
    if task_id == "M4-03":
        return {"ctg_class": value}
    if task_id == "M4-04":
        return {"next_blood_gas_ph": value}
    if task_id == "M4-05":
        if not isinstance(value, bool):
            raise SpecialtyDataError("M4-05 target must be boolean")
        return {"pph_ge_500ml": value}
    if task_id == "M4-06":
        if not isinstance(value, bool):
            raise SpecialtyDataError("M4-06 hemorrhage target must be boolean")
        return {"intraoperative_hemorrhage_gt_1000ml": value}
    if task_id == "M4-07":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise SpecialtyDataError("M4-07 next bleeding target must be numeric")
        return {"next_bleeding_volume_ml": value}
    if task_id == "COMPREHENSIVE_DIAGNOSIS":
        if not isinstance(value, dict) or not isinstance(value.get("documented_problems"), list):
            raise SpecialtyDataError("Comprehensive diagnosis target is malformed")
        documented_problems = [
            {"normalized_diagnosis_name": str(problem["normalized_diagnosis_name"])}
            for problem in value["documented_problems"]
            if isinstance(problem, dict)
            and problem.get("loss_mask") is True
            and problem.get("label_quality") in {"gold", "silver"}
            and isinstance(problem.get("normalized_diagnosis_name"), str)
            and problem["normalized_diagnosis_name"].strip()
        ]
        result: dict[str, Any] = {"documented_problems": documented_problems}
        primary = value.get("primary_problem")
        if isinstance(primary, Mapping) and isinstance(primary.get("normalized_diagnosis_name"), str):
            result["primary_problem"] = {"normalized_diagnosis_name": primary["normalized_diagnosis_name"]}
        return result
    raise SpecialtyDataError(f"Unsupported S3 task: {task_id}")


def _append_evaluation_guard(messages: list[dict[str, Any]], task_id: str) -> None:
    guard = EVALUATION_TASK_GUARDS.get(task_id)
    if guard is None:
        return
    user_messages = [message for message in messages if message.get("role") == "user"]
    if not user_messages:
        raise SpecialtyDataError("Selected training row has no user message")
    content = user_messages[-1].get("content")
    if isinstance(content, str):
        user_messages[-1]["content"] = f"{content}\n\n{guard}"
    elif isinstance(content, list):
        content.append({"type": "text", "text": guard})
    else:
        raise SpecialtyDataError("Selected training row has unsupported user content")


def normalize_s3_row(row: Mapping[str, Any], *, expected_task: str | None = None) -> dict[str, Any]:
    """Turn one authority row into the generic trainer's messages contract."""
    task_id = row.get("task_id")
    instance_id = row.get("instance_id")
    if task_id not in TRAIN_TASKS or (expected_task is not None and task_id != expected_task):
        raise SpecialtyDataError(f"Unexpected task_id in selected training row: {task_id!r}")
    if not isinstance(instance_id, str) or not instance_id:
        raise SpecialtyDataError("Selected training row has no instance_id")
    if row.get("split") != "train":
        raise SpecialtyDataError("Selected training row is not split=train")
    if row.get("mdt_split") != "specialist":
        raise SpecialtyDataError("Selected training row is not mdt_split=specialist")
    if row.get("specialty_id") != SPECIALTY_ID:
        raise SpecialtyDataError("Selected training row is not assigned to general_obstetrics")
    row_metadata = {
        "M1-05": {(M105_ROW_DATA_VERSION, M105_ROW_CREATED_BY)},
        "M4-02": {(M402_ROW_DATA_VERSION, M402_ROW_CREATED_BY)},
        # Final authority rows retain their original source metadata.
        "M4-06": {
            (LEGACY_ROW_DATA_VERSION, LEGACY_ROW_CREATED_BY),
            (M406_ROW_DATA_VERSION, M406_ROW_CREATED_BY),
        },
        "COMPREHENSIVE_DIAGNOSIS": {
            (LEGACY_ROW_DATA_VERSION, LEGACY_ROW_CREATED_BY),
            (DATA_VERSION, COMPREHENSIVE_V10_ROW_CREATED_BY),
        },
    }
    allowed_row_metadata = row_metadata.get(str(task_id), {(LEGACY_ROW_DATA_VERSION, LEGACY_ROW_CREATED_BY)})
    required_metadata = {
        "schema_version": ROW_SCHEMA_VERSION,
    }
    for key, expected in required_metadata.items():
        if row.get(key) != expected:
            raise SpecialtyDataError(f"Selected training row has invalid {key}")
    if (row.get("data_version"), row.get("created_by")) not in allowed_row_metadata:
        raise SpecialtyDataError("Selected training row has invalid data_version/created_by")
    if not isinstance(row.get("created_at"), str) or not row["created_at"]:
        raise SpecialtyDataError("Selected training row has no created_at")
    if not isinstance(row.get("source_snapshot_version"), str) or not row["source_snapshot_version"]:
        raise SpecialtyDataError("Selected training row has no source_snapshot_version")
    raw_messages = row.get("input_messages")
    if not isinstance(raw_messages, list) or not raw_messages:
        raise SpecialtyDataError("Selected training row has no input_messages")
    messages = copy.deepcopy(raw_messages)
    while messages and isinstance(messages[-1], dict) and messages[-1].get("role") == "assistant":
        messages.pop()
    if not messages or any(not isinstance(message, dict) for message in messages):
        raise SpecialtyDataError("Selected training row has malformed input_messages")
    _append_evaluation_guard(messages, str(task_id))
    payload = _assistant_payload(str(task_id), row)
    content = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    messages.append({"role": "assistant", "content": content})
    return {
        "messages": messages,
        "evaluation_guard_version": EVALUATION_GUARD_VERSION,
        "task_id": task_id,
        "instance_id": instance_id,
        "split": "train",
        "mdt_split": "specialist",
        "specialty_id": SPECIALTY_ID,
    }


class S3SpecialistDataset:
    """Offset-indexed, deterministic, task-balanced view of S3 train JSONLs."""

    def __init__(self, authority: VerifiedS3Authority, *, max_samples_per_task: int = 0, seed: int = 42) -> None:
        if max_samples_per_task < 0:
            raise ValueError("data.max_samples_per_task must be non-negative")
        self.authority = authority
        self.max_samples_per_task = max_samples_per_task
        self.seed = seed
        self._handles: dict[Path, Any] = {}
        self._handle_pid = os.getpid()
        refs: list[_RowRef] = []
        for artifact in authority.artifacts:
            task_refs = self._index_artifact(artifact)
            if max_samples_per_task and len(task_refs) > max_samples_per_task:
                task_refs.sort(key=self._sample_key)
                task_refs = task_refs[:max_samples_per_task]
            refs.extend(task_refs)
        self.refs = tuple(refs)
        self.selected_rows_by_task = {
            task_id: sum(ref.task_id == task_id for ref in self.refs) for task_id in authority.rows_by_task
        }

    def _index_artifact(self, artifact: VerifiedArtifact) -> list[_RowRef]:
        refs: list[_RowRef] = []
        seen_ids: set[str] = set()
        with artifact.path.open("rb") as handle:
            while True:
                offset = handle.tell()
                line = handle.readline()
                if not line:
                    break
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise SpecialtyDataError(f"Invalid JSON in verified artifact {artifact.path}") from exc
                normalized = normalize_s3_row(row, expected_task=artifact.task_id)
                instance_id = normalized["instance_id"]
                if instance_id in seen_ids:
                    raise SpecialtyDataError(f"Duplicate instance_id in {artifact.task_id} training partition")
                seen_ids.add(instance_id)
                refs.append(_RowRef(artifact.path, offset, artifact.task_id, instance_id))
        if len(refs) != artifact.rows:
            raise SpecialtyDataError(f"Indexed row count changed for {artifact.task_id}")
        return refs

    def _sample_key(self, ref: _RowRef) -> bytes:
        return hashlib.sha256(f"{self.seed}\0{ref.task_id}\0{ref.instance_id}".encode()).digest()

    def __len__(self) -> int:
        return len(self.refs)

    def authority_record(self) -> dict[str, Any]:
        selected_set_sha256: dict[str, str] = {}
        for task_id in self.authority.rows_by_task:
            selected_ids = sorted(ref.instance_id for ref in self.refs if ref.task_id == task_id)
            selected_set_sha256[task_id] = hashlib.sha256(("\n".join(selected_ids) + "\n").encode()).hexdigest()
        return {
            "schema_version": 1,
            "status": "VERIFIED_S3_TRAINING_INPUT",
            "profile": PROFILE,
            "specialty_id": SPECIALTY_ID,
            "authority_root": self.authority.root.as_posix(),
            "manifest_sha256": self.authority.manifest_sha256,
            "published_rows_by_task": self.authority.rows_by_task,
            "selected_rows_by_task": self.selected_rows_by_task,
            "selected_instance_id_set_sha256_by_task": selected_set_sha256,
            "selected_rows": len(self),
            "max_samples_per_task": self.max_samples_per_task,
            "sample_seed": self.seed,
            "formal_evaluation_enabled": False,
        }

    def __getitem__(self, index: int) -> dict[str, Any]:
        ref = self.refs[index]
        current_pid = os.getpid()
        if current_pid != self._handle_pid:
            for inherited_handle in self._handles.values():
                inherited_handle.close()
            self._handles = {}
            self._handle_pid = current_pid
        handle = self._handles.get(ref.path)
        if handle is None or handle.closed:
            handle = ref.path.open("rb")
            self._handles[ref.path] = handle
        handle.seek(ref.offset)
        row = json.loads(handle.readline())
        return normalize_s3_row(row, expected_task=ref.task_id)

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_handles"] = {}
        state["_handle_pid"] = os.getpid()
        return state

    def __del__(self) -> None:
        for handle in self._handles.values():
            handle.close()


def load_s3_datasets(data_cfg: dict[str, Any], *, do_eval: bool) -> tuple[S3SpecialistDataset, None]:
    if do_eval:
        raise SpecialtyDataError("S3 formal evaluation requires a separate reviewed READY evaluation authority")
    if data_cfg.get("dataset_profile") != PROFILE:
        raise SpecialtyDataError(f"Expected data.dataset_profile={PROFILE}")
    raw_tasks = data_cfg.get("tasks", list(TRAIN_TASKS))
    if not isinstance(raw_tasks, list) or not all(isinstance(task, str) for task in raw_tasks):
        raise SpecialtyDataError("data.tasks must be a list of task IDs")
    authority = verify_s3_authority(data_cfg.get("authority_root", DEFAULT_AUTHORITY_ROOT), tasks=raw_tasks)
    dataset = S3SpecialistDataset(
        authority,
        max_samples_per_task=int(data_cfg.get("max_samples_per_task") or 0),
        seed=int(data_cfg.get("sample_seed", 42)),
    )
    return dataset, None

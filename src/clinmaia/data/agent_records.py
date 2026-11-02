"""Verified S3 department-Agent SFT input for the shared LoRA trainer."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from clinmaia.data.specialty_records import TRAIN_TASKS

if TYPE_CHECKING:
    from clinmaia.data.reviewed_records import ReviewedResearchDataset

PROFILE = "s3_general_obstetrics_agent_v1"
SPECIALTY_ID = "general_obstetrics"
AGENT_ID = "intrapartum_emergency"
RELEASE_STATUS = "S3_GENERAL_OBSTETRICS_AGENT_SFT_V1"
ROW_SCHEMA_VERSION = "s3-department-agent-sft-v4"
SUPPORTED_ROW_SCHEMA_VERSIONS = frozenset({"s3-department-agent-sft-v3", ROW_SCHEMA_VERSION})
DIRECT_SPECIALIST_TASKS = frozenset({"M1-05", "M4-02", "M4-06"})
ROOT = Path(__file__).resolve().parents[3]
LOCAL_DATASET_ROOT = ROOT / "datasets"
DEFAULT_AUTHORITY_ROOT = LOCAL_DATASET_ROOT / "s3_agent_sft"
PATIENT_CASE_STATUSES = frozenset({"matched", "no_case", "ambiguous"})
FORBIDDEN_MODEL_VISIBLE_KEYS = frozenset(
    {
        "target",
        "label_value",
        "loss_mask",
        "source_patient_id",
        "internal_patient_id",
        "patient_id",
        "instance_id",
        "episode_id",
    }
)
ABSOLUTE_PATH_RE = re.compile(r"/(?:app|home|data_ipsan|data1_2|mnt|tmp)/[^\s\"']+")
EXACT_DATE_RE = re.compile(
    r"(?<!\d)(?:(?:19|20)\d{2}[-/.]\d{1,2}[-/.]\d{1,2}|"
    r"(?:19|20)\d{2}年\d{1,2}月\d{1,2}日?|(?:19|20)\d{6})(?!\d)"
)


class AgentDataError(RuntimeError):
    """Raised when an Agent SFT input or training config is not authoritative."""


@dataclass(frozen=True)
class VerifiedAgentAuthority:
    root: Path
    storage_scope: str
    manifest_sha256: str
    train_path: Path
    rows: int
    train_sha256: str
    rows_by_task: dict[str, int]
    source_manifest_sha256: str
    patient_lineage_manifest_sha256: str
    patient_case_lineage_manifest_sha256: str
    patient_case_manifest_sha256: str
    patient_case_status_counts: dict[str, int]


@dataclass(frozen=True)
class _RowRef:
    offset: int
    byte_length: int
    sample_id: str
    task_id: str
    length_hint: int


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _count_rows(path: Path) -> int:
    with path.open("rb") as handle:
        return sum(bool(line.strip()) for line in handle)


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(character in "0123456789abcdef" for character in value)


def _walk_keys(value: Any):
    if isinstance(value, dict):
        for key, item in value.items():
            yield str(key)
            yield from _walk_keys(item)
    elif isinstance(value, list):
        for item in value:
            yield from _walk_keys(item)


def _authority_storage_scope(authority_root: Path) -> str:
    seaweedfs_roots = tuple(
        Path(value).expanduser().resolve(strict=False)
        for key in ("CLINMAIA_TRAINING_ROOT", "CLINMAIA_READONLY_TRAINING_ROOT")
        if (value := os.environ.get(key))
    )
    if any(authority_root.is_relative_to(allowed_root) for allowed_root in seaweedfs_roots):
        return "seaweedfs"
    local_root = LOCAL_DATASET_ROOT.expanduser().resolve(strict=True)
    if authority_root.parent == local_root:
        return "repository_local"
    raise AgentDataError(
        "S3 Agent SFT must resolve under CLINMAIA_TRAINING_ROOT or CLINMAIA_READONLY_TRAINING_ROOT "
        f"or be a direct child of {local_root}: {authority_root}"
    )


def verify_agent_authority(root: str | Path) -> VerifiedAgentAuthority:
    authority_root = Path(root).expanduser().resolve(strict=True)
    storage_scope = _authority_storage_scope(authority_root)
    manifest_path = authority_root / "MANIFEST.json"
    ready_path = authority_root / "READY"
    if not manifest_path.is_file() or not ready_path.is_file():
        raise AgentDataError("Agent SFT authority requires MANIFEST.json and READY")
    manifest_sha256 = _sha256_file(manifest_path)
    try:
        ready = json.loads(ready_path.read_text(encoding="utf-8"))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise AgentDataError("Agent SFT manifest or READY is invalid JSON") from exc
    if not isinstance(ready, dict) or ready.get("manifest_file_sha256") != manifest_sha256:
        raise AgentDataError("READY does not bind the exact Agent SFT manifest")
    if not isinstance(manifest, dict):
        raise AgentDataError("Agent SFT manifest is not an object")
    manifest_storage_scope = manifest.get("storage_scope")
    ready_storage_scope = ready.get("storage_scope")
    if storage_scope == "repository_local":
        if manifest_storage_scope != storage_scope or ready_storage_scope != storage_scope:
            raise AgentDataError("Local Agent SFT manifest and READY must declare storage_scope=repository_local")
    elif manifest_storage_scope not in (None, storage_scope) or ready_storage_scope not in (None, storage_scope):
        raise AgentDataError("Agent SFT storage scope does not match its resolved authority root")
    if manifest.get("status") != RELEASE_STATUS or manifest.get("training_authority") is not True:
        raise AgentDataError("Agent SFT manifest does not grant the expected training authority")
    if manifest.get("dataset_id") != authority_root.name:
        raise AgentDataError("Agent SFT dataset_id does not match its directory")
    if manifest.get("specialty_id") != SPECIALTY_ID or manifest.get("agent_id") != AGENT_ID:
        raise AgentDataError("Agent SFT specialty or runtime agent is incorrect")
    if manifest.get("row_schema_version") not in SUPPORTED_ROW_SCHEMA_VERSIONS:
        raise AgentDataError("Agent SFT manifest has an invalid row schema version")
    artifact = manifest.get("artifacts", {}).get("specialist_sft.jsonl")
    if not isinstance(artifact, Mapping):
        raise AgentDataError("Agent SFT manifest lacks specialist_sft.jsonl")
    train_path = (authority_root / "specialist_sft.jsonl").resolve(strict=True)
    try:
        train_path.relative_to(authority_root)
    except ValueError as exc:
        raise AgentDataError("Agent SFT train file escapes its authority root") from exc
    rows = artifact.get("rows")
    expected_bytes = artifact.get("bytes")
    expected_sha256 = artifact.get("sha256")
    if not isinstance(rows, int) or rows <= 0 or not isinstance(expected_bytes, int):
        raise AgentDataError("Agent SFT artifact count or byte contract is invalid")
    if not isinstance(expected_sha256, str) or len(expected_sha256) != 64:
        raise AgentDataError("Agent SFT artifact SHA-256 is invalid")
    if train_path.stat().st_size != expected_bytes or _sha256_file(train_path) != expected_sha256:
        raise AgentDataError("Agent SFT bytes do not match the manifest")
    if _count_rows(train_path) != rows:
        raise AgentDataError("Agent SFT row count does not match the manifest")
    rows_by_task = manifest.get("rows_by_task")
    if (
        not isinstance(rows_by_task, dict)
        or not rows_by_task
        or not set(rows_by_task).issubset(TRAIN_TASKS)
        or any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in rows_by_task.values())
        or sum(rows_by_task.values()) != rows
    ):
        raise AgentDataError("Agent SFT task counts are malformed")
    source_manifest_sha256 = manifest.get("source_manifest_sha256")
    if not _is_sha256(source_manifest_sha256):
        raise AgentDataError("Agent SFT source manifest binding is malformed")
    patient_lineage_manifest_sha256 = manifest.get("patient_lineage_manifest_sha256")
    if not _is_sha256(patient_lineage_manifest_sha256):
        raise AgentDataError("Agent SFT patient-lineage manifest binding is malformed")
    if ready.get("patient_lineage_manifest_sha256") != patient_lineage_manifest_sha256:
        raise AgentDataError("READY does not bind the Agent SFT patient-lineage manifest")
    patient_case_lineage_manifest_sha256 = manifest.get("patient_case_lineage_manifest_sha256")
    if patient_case_lineage_manifest_sha256 != patient_lineage_manifest_sha256:
        raise AgentDataError("Agent SFT patient-case lineage binding is malformed")
    if ready.get("patient_case_lineage_manifest_sha256") != patient_case_lineage_manifest_sha256:
        raise AgentDataError("READY does not bind the Agent SFT patient-case lineage manifest")
    patient_case_manifest_sha256 = manifest.get("patient_case_manifest_sha256")
    if not _is_sha256(patient_case_manifest_sha256):
        raise AgentDataError("Agent SFT patient-case manifest binding is malformed")
    if ready.get("patient_case_manifest_sha256") != patient_case_manifest_sha256:
        raise AgentDataError("READY does not bind the Agent SFT patient-case manifest")
    patient_case_rows_by_task = manifest.get("patient_case_rows_by_task")
    if patient_case_rows_by_task != rows_by_task:
        raise AgentDataError("Agent SFT patient-case task coverage is malformed")
    patient_case_status_counts = manifest.get("patient_case_status_counts")
    if (
        not isinstance(patient_case_status_counts, dict)
        or not patient_case_status_counts
        or not set(patient_case_status_counts).issubset(PATIENT_CASE_STATUSES)
        or any(
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
            for value in patient_case_status_counts.values()
        )
        or sum(patient_case_status_counts.values()) != rows
    ):
        raise AgentDataError("Agent SFT patient-case status coverage is malformed")
    return VerifiedAgentAuthority(
        root=authority_root,
        storage_scope=storage_scope,
        manifest_sha256=manifest_sha256,
        train_path=train_path,
        rows=rows,
        train_sha256=expected_sha256,
        rows_by_task={str(key): int(value) for key, value in rows_by_task.items()},
        source_manifest_sha256=source_manifest_sha256,
        patient_lineage_manifest_sha256=patient_lineage_manifest_sha256,
        patient_case_lineage_manifest_sha256=patient_case_lineage_manifest_sha256,
        patient_case_manifest_sha256=patient_case_manifest_sha256,
        patient_case_status_counts={str(key): int(value) for key, value in patient_case_status_counts.items()},
    )


def _validate_row(
    row: Any,
    *,
    source_manifest_sha256: str | None = None,
    patient_lineage_manifest_sha256: str | None = None,
    patient_case_manifest_sha256: str | None = None,
    authority_root: Path | None = None,
) -> tuple[str, str, str]:
    if not isinstance(row, dict):
        raise AgentDataError("Agent SFT row is not an object")
    messages = row.get("messages")
    metadata = row.get("metadata")
    if (
        not isinstance(messages, list)
        or len(messages) != 3
        or any(not isinstance(item, dict) for item in messages)
        or [item.get("role") for item in messages] != ["system", "user", "assistant"]
        or not isinstance(messages[0].get("content"), str)
        or not isinstance(messages[1].get("content"), (str, list))
        or not isinstance(messages[2].get("content"), str)
    ):
        raise AgentDataError("Agent SFT row does not have the real three-message shape")
    if not isinstance(metadata, dict) or metadata.get("schema_version") not in SUPPORTED_ROW_SCHEMA_VERSIONS:
        raise AgentDataError("Agent SFT row metadata has an invalid schema version")
    if metadata.get("agent_id") != AGENT_ID or metadata.get("specialty_id") != SPECIALTY_ID:
        raise AgentDataError("Agent SFT row is assigned to the wrong Agent")
    sample_id = metadata.get("sample_id")
    task_id = metadata.get("task_id")
    if (
        not isinstance(sample_id, str)
        or not sample_id
        or task_id not in TRAIN_TASKS
        or not isinstance(metadata.get("source_instance_id"), str)
        or not metadata["source_instance_id"]
    ):
        raise AgentDataError("Agent SFT row lacks sample_id or task_id")
    user_content = messages[1]["content"]
    media_paths: list[str] = []
    if isinstance(user_content, list):
        text_items = [
            item.get("text")
            for item in user_content
            if isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str)
        ]
        if len(text_items) != 1:
            raise AgentDataError("Multimodal Agent user content requires exactly one JSON text item")
        for item in user_content:
            if not isinstance(item, dict) or item.get("type") == "text":
                continue
            path = item.get("image") if item.get("type") == "image" else None
            if not isinstance(path, str):
                raise AgentDataError("Multimodal Agent user content has an invalid media item")
            relative = Path(path)
            if relative.is_absolute() or ".." in relative.parts or relative.parts[:2] != ("media", "m406"):
                raise AgentDataError("Agent media reference is not a contained M4-06 relative path")
            if authority_root is not None:
                resolved = (authority_root / relative).resolve(strict=True)
                try:
                    resolved.relative_to(authority_root)
                except ValueError as exc:
                    raise AgentDataError("Agent media reference escapes its authority") from exc
            media_paths.append(path)
        user_json = text_items[0]
    else:
        user_json = user_content
    try:
        user_payload = json.loads(user_json)
        assistant_payload = json.loads(messages[2]["content"])
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise AgentDataError("Agent SFT user or assistant content is not serialized JSON") from exc
    if not isinstance(user_payload, dict) or not isinstance(user_payload.get("tool_results"), list):
        raise AgentDataError("Agent SFT user payload lacks tool_results")
    if (
        metadata.get("schema_version") == ROW_SCHEMA_VERSION
        and task_id in DIRECT_SPECIALIST_TASKS
        and (
            not isinstance(user_content, list)
            or user_payload["tool_results"]
            or metadata.get("training_mode") != "direct_specialist"
            or metadata.get("tool_status") != "not_required"
            or metadata.get("tool_cache_key") is not None
            or metadata.get("direct_media_count") != len(media_paths)
            or (task_id != "M4-06" and media_paths)
        )
    ):
        raise AgentDataError("Direct Specialist row contains a bottom-model result or invalid media")
    if FORBIDDEN_MODEL_VISIBLE_KEYS.intersection(_walk_keys(user_payload)):
        raise AgentDataError("Agent SFT user payload exposes protected or target metadata")
    visible_text = "\n".join((messages[0]["content"], user_json, messages[2]["content"]))
    if ABSOLUTE_PATH_RE.search(visible_text) or EXACT_DATE_RE.search(visible_text):
        raise AgentDataError("Agent SFT messages expose an exact path or date")
    row_source_manifest_sha256 = metadata.get("source_manifest_sha256")
    row_lineage_manifest_sha256 = metadata.get("lineage_manifest_sha256")
    row_patient_case_manifest_sha256 = metadata.get("patient_case_manifest_sha256")
    patient_case_status = metadata.get("patient_case_status")
    if (
        metadata.get("case_lineage_verified") is not True
        or not _is_sha256(row_source_manifest_sha256)
        or not _is_sha256(row_lineage_manifest_sha256)
        or (source_manifest_sha256 is not None and row_source_manifest_sha256 != source_manifest_sha256)
        or (
            patient_lineage_manifest_sha256 is not None
            and row_lineage_manifest_sha256 != patient_lineage_manifest_sha256
        )
    ):
        raise AgentDataError("Agent SFT row provenance does not match its authority")
    if (
        metadata.get("patient_case_verified") is not True
        or not _is_sha256(row_patient_case_manifest_sha256)
        or (
            patient_case_manifest_sha256 is not None
            and row_patient_case_manifest_sha256 != patient_case_manifest_sha256
        )
        or patient_case_status not in PATIENT_CASE_STATUSES
    ):
        raise AgentDataError("Agent SFT row patient-case provenance does not match its authority")
    questions = user_payload.get("clinical_questions")
    if (
        not isinstance(questions, list)
        or not questions
        or not all(isinstance(item, str) and item for item in questions)
    ):
        raise AgentDataError("Agent SFT user payload lacks clinical questions")
    opinion = assistant_payload.get("opinion") if isinstance(assistant_payload, dict) else None
    if not isinstance(opinion, dict) or opinion.get("risk_level") not in {"high", "medium", "low", "unknown"}:
        raise AgentDataError("Agent SFT assistant output has an invalid opinion")
    answers = opinion.get("answers")
    if not isinstance(answers, list) or not answers:
        raise AgentDataError("Agent SFT assistant output does not answer its clinical question")
    if [answer.get("question") for answer in answers if isinstance(answer, dict)] != questions:
        raise AgentDataError("Agent SFT assistant output does not cover its clinical questions")
    if any(
        not isinstance(answer, dict)
        or not isinstance(answer.get("answer"), str)
        or not answer["answer"].strip()
        or answer["answer"].lstrip().startswith("RESULT_JSON:")
        for answer in answers
    ):
        raise AgentDataError("Agent SFT assistant output is not a clinical department opinion")
    return sample_id, task_id, patient_case_status


class S3AgentDataset:
    """Offset-indexed view of an immutable Agent SFT JSONL."""

    def __init__(
        self,
        authority: VerifiedAgentAuthority,
        *,
        preload_to_memory: bool = False,
    ) -> None:
        self.authority = authority
        self._handle: Any = None
        self._handle_pid = os.getpid()
        self._payload = authority.train_path.read_bytes() if preload_to_memory else None
        self._token_lengths: Sequence[int] | None = None
        refs: list[_RowRef] = []
        seen_ids: set[str] = set()
        counts: dict[str, int] = {}
        patient_case_status_counts: dict[str, int] = {}

        def record_line(offset: int, line: bytes) -> None:
            if not line.strip():
                return
            try:
                row = json.loads(line)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise AgentDataError("Agent SFT contains invalid JSON") from exc
            sample_id, task_id, patient_case_status = _validate_row(
                row,
                source_manifest_sha256=authority.source_manifest_sha256,
                patient_lineage_manifest_sha256=authority.patient_lineage_manifest_sha256,
                patient_case_manifest_sha256=authority.patient_case_manifest_sha256,
                authority_root=authority.root,
            )
            if sample_id in seen_ids:
                raise AgentDataError("Agent SFT contains a duplicate sample_id")
            seen_ids.add(sample_id)
            counts[task_id] = counts.get(task_id, 0) + 1
            patient_case_status_counts[patient_case_status] = patient_case_status_counts.get(patient_case_status, 0) + 1
            refs.append(
                _RowRef(
                    offset=offset,
                    byte_length=len(line),
                    sample_id=sample_id,
                    task_id=task_id,
                    length_hint=len(line),
                )
            )

        if self._payload is not None:
            offset = 0
            payload_size = len(self._payload)
            while offset < payload_size:
                newline = self._payload.find(b"\n", offset)
                stop = payload_size if newline < 0 else newline + 1
                record_line(offset, self._payload[offset:stop])
                offset = stop
        else:
            with authority.train_path.open("rb") as handle:
                while True:
                    offset = handle.tell()
                    line = handle.readline()
                    if not line:
                        break
                    record_line(offset, line)
        if (
            len(refs) != authority.rows
            or counts != authority.rows_by_task
            or patient_case_status_counts != authority.patient_case_status_counts
        ):
            raise AgentDataError("Agent SFT indexed counts do not match the manifest")
        self.refs = tuple(refs)
        self.length_hints = tuple(ref.length_hint for ref in refs)

    def __len__(self) -> int:
        return len(self.refs)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row_index = int(index)
        ref = self.refs[row_index]
        if self._payload is not None:
            row = json.loads(self._payload[ref.offset : ref.offset + ref.byte_length])
        else:
            if self._handle is None or self._handle.closed or self._handle_pid != os.getpid():
                if self._handle is not None and not self._handle.closed:
                    self._handle.close()
                self._handle = self.authority.train_path.open("rb")
                self._handle_pid = os.getpid()
            self._handle.seek(ref.offset)
            row = json.loads(self._handle.read(ref.byte_length))
            _validate_row(
                row,
                source_manifest_sha256=self.authority.source_manifest_sha256,
                patient_lineage_manifest_sha256=self.authority.patient_lineage_manifest_sha256,
                patient_case_manifest_sha256=self.authority.patient_case_manifest_sha256,
                authority_root=self.authority.root,
            )
        user_content = row["messages"][1].get("content")
        if isinstance(user_content, list):
            for item in user_content:
                if not isinstance(item, dict) or item.get("type") != "image":
                    continue
                relative = Path(str(item["image"]))
                item["image"] = (self.authority.root / relative).resolve(strict=True).as_posix()
        if self._token_lengths is not None:
            row["__token_length"] = int(self._token_lengths[row_index])
        return row

    def set_token_lengths(self, lengths: Sequence[int]) -> None:
        if len(lengths) != len(self.refs) or any(int(value) < 1 for value in lengths):
            raise ValueError("token length cache does not match the Agent dataset")
        self._token_lengths = lengths

    def authority_record(self) -> dict[str, Any]:
        record = {
            "schema_version": 1,
            "status": "VERIFIED_S3_AGENT_TRAINING_INPUT",
            "profile": PROFILE,
            "authority_root": self.authority.root.as_posix(),
            "storage_scope": self.authority.storage_scope,
            "manifest_sha256": self.authority.manifest_sha256,
            "train_sha256": self.authority.train_sha256,
            "source_manifest_sha256": self.authority.source_manifest_sha256,
            "patient_lineage_manifest_sha256": self.authority.patient_lineage_manifest_sha256,
            "patient_case_lineage_manifest_sha256": self.authority.patient_case_lineage_manifest_sha256,
            "patient_case_manifest_sha256": self.authority.patient_case_manifest_sha256,
            "patient_case_rows_by_task": self.authority.rows_by_task,
            "patient_case_status_counts": self.authority.patient_case_status_counts,
            "source_rows": self.authority.rows,
            "source_rows_by_task": self.authority.rows_by_task,
            "rows": len(self.refs),
            "rows_by_task": self.authority.rows_by_task,
            "formal_evaluation_enabled": False,
        }
        return record

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_handle"] = None
        state["_handle_pid"] = os.getpid()
        return state

    def __del__(self) -> None:
        if self._handle is not None and not self._handle.closed:
            self._handle.close()


def load_s3_agent_datasets(
    data_cfg: dict[str, Any], *, do_eval: bool
) -> tuple[S3AgentDataset | ReviewedResearchDataset, None]:
    if do_eval:
        raise AgentDataError("S3 Agent training has no reviewed evaluation authority")
    if data_cfg.get("dataset_profile") != PROFILE:
        raise AgentDataError(f"Expected data.dataset_profile={PROFILE}")
    if any(data_cfg.get(key) is not None for key in ("balanced_replay_view", "balanced_replay_augmentation")):
        raise AgentDataError("Use prepared, reviewed Agent membership; in-loader replay experiments are unsupported")
    if data_cfg.get("result_reviewed_research") is True:
        from clinmaia.data.reviewed_records import ReviewedResearchDataset

        return ReviewedResearchDataset(data_cfg["authority_root"]), None
    preload_to_memory = data_cfg.get("preload_to_memory", False)
    if not isinstance(preload_to_memory, bool):
        raise AgentDataError("data.preload_to_memory must be boolean")
    return (
        S3AgentDataset(
            verify_agent_authority(data_cfg.get("authority_root", DEFAULT_AUTHORITY_ROOT)),
            preload_to_memory=preload_to_memory,
        ),
        None,
    )

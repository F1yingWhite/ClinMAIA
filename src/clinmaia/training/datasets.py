"""Read training JSONL and shards with profile-specific sampling and admission rules."""

from __future__ import annotations

import copy
import glob
import io
import json
import re
import tarfile
from pathlib import Path
from typing import Any, cast

from clinmaia.clinical.general_obstetrics import PROFILE
from clinmaia.constants import TASK_KEYS, validate_task_id
from clinmaia.evaluation.structured_outputs import row_output_schema_version
from clinmaia.text.config import PROMPT_VERSION as TEXT_PROMPT_VERSION, TASK_INSTRUCTIONS
from clinmaia.training.runtime_config import assert_path, resolve_project_path


def validate_sft_row_contract(row: dict[str, Any], *, source: str) -> str:
    """Check paper task identifiers and declared structured-output versions."""
    metadata = row.get("metadata")
    if metadata is not None and not isinstance(metadata, dict):
        raise ValueError(f"{source}: metadata must be an object")
    try:
        tasks = [
            value
            for location in (row, metadata or {})
            for key in ("task", "task_key", "task_id")
            if (value := location.get(key)) is not None
        ]
        if not tasks:
            raise ValueError("SFT records require an explicit paper task ID")
        for task in tasks:
            validate_task_id(task)
        if len(set(tasks)) > 1:
            raise ValueError("Conflicting task identifiers")
        task = tasks[0]
        prompt_versions = [
            value for location in (row, metadata or {}) if (value := location.get("prompt_version")) is not None
        ]
        has_output_schema = any(location.get("output_schema_version") is not None for location in (row, metadata or {}))
        if TEXT_PROMPT_VERSION in prompt_versions:
            if task not in TASK_INSTRUCTIONS or any(version != TEXT_PROMPT_VERSION for version in prompt_versions):
                raise ValueError("Text prompt version does not match the task or other declarations")
            if has_output_schema:
                raise ValueError("Text task prompts cannot declare the structured prediction output schema")
        elif task in TASK_KEYS or has_output_schema:
            if task not in TASK_KEYS:
                raise ValueError(f"No structured prediction output schema for task {task!r}")
            row_output_schema_version(row)
        elif task in TASK_INSTRUCTIONS and prompt_versions:
            raise ValueError(f"Unsupported text prompt version: {prompt_versions!r}")
        return str(task)
    except ValueError as exc:
        raise ValueError(f"{source}: {exc}") from exc


class JsonlSFTDataset:
    def __init__(
        self,
        path: str,
        max_samples: int = 0,
        *,
        sample_strategy: str = "head",
        seed: int = 42,
    ) -> None:
        self.path = Path(path)
        self.rows: list[dict[str, Any]] = []
        self._token_lengths: Any | None = None
        if sample_strategy not in {"head", "task_stratified"}:
            raise ValueError(
                f"Unsupported JSONL sample strategy {sample_strategy!r}; expected 'head' or 'task_stratified'."
            )
        selected_indices: set[int] | None = None
        if sample_strategy == "task_stratified" and max_samples > 0:
            selected_indices = set(task_stratified_jsonl_indices(self.path, max_samples, seed))

        nonempty_index = 0
        with self.path.open("r", encoding="utf-8") as f:
            for line_number, line in enumerate(f, 1):
                if not line.strip():
                    continue
                if selected_indices is None or nonempty_index in selected_indices:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError(f"{self.path}:line={line_number}: expected a JSON object")
                    validate_sft_row_contract(row, source=f"{self.path}:line={line_number}")
                    self.rows.append(row)
                    if selected_indices is not None and len(self.rows) >= len(selected_indices):
                        break
                    if selected_indices is None and max_samples > 0 and len(self.rows) >= max_samples:
                        break
                nonempty_index += 1

        if selected_indices is not None and len(self.rows) != len(selected_indices):
            raise RuntimeError(
                f"Polars JSONL index selected {len(selected_indices)} rows from {self.path}, "
                f"but only {len(self.rows)} could be loaded."
            )

    def __len__(self) -> int:
        return len(self.rows)

    def set_token_lengths(self, lengths: Any) -> None:
        if len(lengths) != len(self.rows):
            raise ValueError("token-length cache does not match the JSONL dataset")
        self._token_lengths = lengths

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        if self._token_lengths is None:
            return row
        return {**row, "__token_length": int(self._token_lengths[index])}


def allocate_task_sample_quotas(task_counts: dict[str, int], budget: int) -> dict[str, int]:
    """Allocate equal task quotas, redistributing unused capacity from smaller tasks."""
    counts = {str(task): int(count) for task, count in task_counts.items() if int(count) > 0}
    if budget < 0:
        raise ValueError("Sample budget must be non-negative.")
    if budget == 0 or budget >= sum(counts.values()):
        return dict(sorted(counts.items()))
    if budget < len(counts):
        raise ValueError(
            f"max_eval_samples={budget} cannot cover all {len(counts)} non-empty tasks; "
            "increase the total evaluation budget or use data.eval_sample_strategy=head."
        )

    quotas = dict.fromkeys(counts, 0)
    active = sorted(counts)
    remaining = budget
    while active:
        fair_share = remaining // len(active)
        small_tasks = [task for task in active if counts[task] <= fair_share]
        if small_tasks:
            for task in small_tasks:
                quotas[task] = counts[task]
                remaining -= counts[task]
            small_task_set = set(small_tasks)
            active = [task for task in active if task not in small_task_set]
            continue

        base, extra = divmod(remaining, len(active))
        for position, task in enumerate(active):
            quotas[task] = base + (position < extra)
        remaining = 0
        break

    if remaining != 0 or sum(quotas.values()) != budget:
        raise RuntimeError("Internal error while allocating task-stratified evaluation budget.")
    return quotas


def task_stratified_jsonl_indices(path: Path, max_samples: int, seed: int) -> list[int]:
    """Return deterministic task-stratified JSONL row indices in file order."""
    import polars as pl

    if max_samples <= 0:
        raise ValueError("task-stratified JSONL indexing requires a positive max_samples value.")

    first_record: dict[str, Any] | None = None
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                parsed = json.loads(line)
                if not isinstance(parsed, dict):
                    raise ValueError(f"Expected JSON objects in task-stratified eval file {path}.")
                first_record = parsed
                break
    if first_record is None:
        return []

    task_field = next((field for field in ("task_key", "task_id") if field in first_record), None)
    if task_field is None:
        raise ValueError(f"Task-stratified evaluation requires a top-level task_key or task_id column in {path}.")

    # Supplying a one-column schema prevents Polars from materializing nested
    # conversations and image payloads while it builds the large-file index.
    task_index = (
        pl.scan_ndjson(path, schema={task_field: pl.String})
        .with_row_index("_row_index")
        .select(
            pl.col("_row_index"),
            pl.col(task_field).str.strip_chars().alias("_task"),
        )
        .collect(engine="streaming")
    )
    invalid_tasks = task_index.filter(pl.col("_task").is_null() | (pl.col("_task") == "")).height
    if invalid_tasks:
        raise ValueError(
            f"Task-stratified evaluation found {invalid_tasks} rows without a non-empty {task_field} in {path}."
        )
    if task_index.is_empty():
        return []

    counts_frame = task_index.group_by("_task").len().sort("_task")
    task_counts = dict(zip(counts_frame["_task"].to_list(), counts_frame["len"].to_list(), strict=True))
    for task in task_counts:
        try:
            validate_task_id(task)
        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from exc
    quotas = allocate_task_sample_quotas(task_counts, max_samples)

    selected_indices: list[int] = []
    normalized_seed = int(seed) & ((1 << 64) - 1)
    for position, task in enumerate(sorted(quotas)):
        task_rows = task_index.filter(pl.col("_task") == task).select("_row_index")
        quota = quotas[task]
        if quota < task_rows.height:
            task_seed = (normalized_seed + position * 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
            task_rows = task_rows.sample(n=quota, shuffle=True, seed=task_seed)
        selected_indices.extend(task_rows["_row_index"].to_list())
    return sorted(selected_indices)


def expand_shard_paths(patterns: str | list[str]) -> list[Path]:
    if isinstance(patterns, str):
        patterns = [patterns]
    paths: list[Path] = []
    for raw_pattern in patterns:
        pattern = str(raw_pattern)
        numeric_brace = re.search(r"\{(\d+)\.\.(\d+)\}", pattern)
        expanded_patterns = [pattern]
        if numeric_brace:
            start_text, end_text = numeric_brace.groups()
            width = len(start_text)
            start = int(start_text)
            end = int(end_text)
            if end < start:
                raise ValueError(f"Invalid descending shard range: {pattern}")
            expanded_patterns = [
                pattern[: numeric_brace.start()] + f"{index:0{width}d}" + pattern[numeric_brace.end() :]
                for index in range(start, end + 1)
            ]
        for expanded in expanded_patterns:
            matches = sorted(glob.glob(expanded))
            if matches:
                paths.extend(Path(match) for match in matches)
            else:
                path = Path(expanded)
                if path.exists():
                    paths.append(path)
    unique_paths = []
    seen = set()
    for path in paths:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique_paths.append(path)
    if not unique_paths:
        raise FileNotFoundError(f"No shard files matched: {patterns}")
    return unique_paths


def replace_message_image_payloads(value: Any, media_by_original_path: dict[str, Any]) -> Any:
    """Resolve each image using its declared source path in the shard metadata."""
    if isinstance(value, dict):
        item = copy.deepcopy(value)
        image = item.get("image")
        if isinstance(image, str):
            item["image"] = media_by_original_path[str(Path(image))]
        for key, nested in list(item.items()):
            if key != "image":
                item[key] = replace_message_image_payloads(nested, media_by_original_path)
        return item
    if isinstance(value, list):
        return [replace_message_image_payloads(item, media_by_original_path) for item in value]
    return value


class TarShardSFTDataset:
    def __init__(self, shard_patterns: str | list[str], max_samples: int = 0) -> None:
        self.shards = expand_shard_paths(shard_patterns)
        self.samples: list[tuple[Path, str, str, list[dict[str, str]]]] = []
        self._tar_handles: dict[Path, tarfile.TarFile] = {}
        for shard_path in self.shards:
            with tarfile.open(shard_path, "r") as tar:
                files = [member for member in tar.getmembers() if member.isfile()]
                members = {member.name: member for member in files}
                if len(members) != len(files):
                    raise ValueError(f"{shard_path}: duplicate tar member names make source identity ambiguous")
                for member_name in sorted(name for name in members if name.endswith(".json")):
                    member = members[member_name]
                    extracted = tar.extractfile(member)
                    if extracted is None:
                        raise FileNotFoundError(f"Missing JSON member {member_name} in {shard_path}")
                    row = json.loads(extracted.read().decode("utf-8"))
                    if not isinstance(row, dict):
                        raise ValueError(f"{shard_path}:{member_name}: expected a JSON object")
                    validate_sft_row_contract(row, source=f"{shard_path}:{member_name}")
                    webdataset_info = row.get("_webdataset") if isinstance(row, dict) else None
                    media = webdataset_info.get("media", []) if isinstance(webdataset_info, dict) else []
                    for item in media:
                        if item["member"] not in members:
                            raise FileNotFoundError(f"Missing declared media member {item['member']} in {shard_path}")
                    self.samples.append((shard_path, member_name, str(row.get("sample_id") or member_name), media))
                    if max_samples > 0 and len(self.samples) >= max_samples:
                        return

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_tar_handles"] = {}
        return state

    def __len__(self) -> int:
        return len(self.samples)

    def _tar(self, shard_path: Path) -> tarfile.TarFile:
        tar = self._tar_handles.get(shard_path)
        if tar is None:
            tar = tarfile.open(shard_path, "r")  # noqa: SIM115 - cached per worker and dropped on pickle.
            self._tar_handles[shard_path] = tar
        return tar

    def __getitem__(self, index: int) -> dict[str, Any]:
        from PIL import Image

        shard_path, json_member, sample_id, media = self.samples[index]
        tar = self._tar(shard_path)
        extracted = tar.extractfile(json_member)
        if extracted is None:
            raise FileNotFoundError(f"Missing JSON member {json_member} in {shard_path}")
        row = json.loads(extracted.read().decode("utf-8"))
        if not isinstance(row, dict):
            raise ValueError(f"{shard_path}:{json_member}: expected a JSON object")
        validate_sft_row_contract(row, source=f"{shard_path}:{json_member}")

        media_by_original_path = {}
        for item in media:
            media_member = str(item["member"])
            media_file = tar.extractfile(media_member)
            if media_file is None:
                raise FileNotFoundError(f"Missing declared media member {media_member} in {shard_path}")
            payload = media_file.read()
            if item.get("type") == "image":
                with Image.open(io.BytesIO(payload)) as source_image:
                    image = source_image.convert("RGB")
                original_path = str(Path(item["original_path"]))
                if original_path in media_by_original_path:
                    raise ValueError(f"Duplicate image original_path {original_path!r} in {shard_path}:{json_member}")
                media_by_original_path[original_path] = image
        row["messages"] = replace_message_image_payloads(row["messages"], media_by_original_path)
        row.setdefault("sample_id", sample_id)
        return row


SFTDataset = JsonlSFTDataset | TarShardSFTDataset


def load_sft_datasets(
    data_cfg: dict[str, Any],
    *,
    do_eval: bool = True,
) -> tuple[SFTDataset, SFTDataset | None]:
    if data_cfg.get("input_format") == "qwen35_numeric_inputs_v1":
        from clinmaia.data.pretokenized import load_numeric_training_dataset

        numeric_cfg = dict(data_cfg, numeric_root=str(resolve_project_path(data_cfg["numeric_root"])))
        return cast(tuple[SFTDataset, SFTDataset | None], load_numeric_training_dataset(numeric_cfg, do_eval=do_eval))
    dataset_profile = data_cfg.get("dataset_profile")
    if dataset_profile == PROFILE:
        from clinmaia.data.general_obstetrics import load_s3_protocol_datasets

        return cast(tuple[SFTDataset, SFTDataset | None], load_s3_protocol_datasets(data_cfg, do_eval=do_eval))
    if dataset_profile is not None:
        raise ValueError(f"Unsupported data.dataset_profile: {dataset_profile!r}")
    max_train = int(data_cfg.get("max_train_samples") or 0)
    max_eval = int(data_cfg.get("max_eval_samples") or 0)
    eval_sample_strategy = str(data_cfg.get("eval_sample_strategy", "head"))
    eval_sample_seed = int(data_cfg.get("eval_sample_seed", 42))
    if eval_sample_strategy not in {"head", "task_stratified"}:
        raise ValueError(
            f"data.eval_sample_strategy must be 'head' or 'task_stratified', got {eval_sample_strategy!r}."
        )
    train_dataset: SFTDataset
    if data_cfg.get("train_shards") or data_cfg.get("eval_shards"):
        if not data_cfg.get("train_shards"):
            raise ValueError("data.train_shards is required when shard input is configured.")
        if do_eval and not data_cfg.get("eval_shards"):
            raise ValueError("data.eval_shards is required when evaluation is enabled.")
        if eval_sample_strategy != "head":
            raise ValueError(
                "data.eval_sample_strategy=task_stratified is currently supported only for JSONL eval_file; "
                "TarShard eval_shards supports only head sampling."
            )
        train_dataset = TarShardSFTDataset(data_cfg["train_shards"], max_train)
        eval_dataset = TarShardSFTDataset(data_cfg["eval_shards"], max_eval) if do_eval else None
        return train_dataset, eval_dataset
    assert_path(data_cfg["train_file"], "train_file")
    train_dataset = JsonlSFTDataset(data_cfg["train_file"], max_train)
    if not do_eval:
        return train_dataset, None
    if not data_cfg.get("eval_file"):
        raise ValueError("data.eval_file is required when evaluation is enabled.")
    assert_path(data_cfg["eval_file"], "eval_file")
    return train_dataset, JsonlSFTDataset(
        data_cfg["eval_file"],
        max_eval,
        sample_strategy=eval_sample_strategy,
        seed=eval_sample_seed,
    )

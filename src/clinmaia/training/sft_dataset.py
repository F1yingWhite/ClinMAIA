"""Read SFT sources and apply the configured, deterministic training membership."""

from __future__ import annotations

import copy
import io
import json
import multiprocessing
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from clinmaia.constants import validate_task_id
from clinmaia.training.datasets import (
    expand_shard_paths,
    replace_message_image_payloads,
    task_stratified_jsonl_indices,
    validate_sft_row_contract,
)


def jsonl_byte_ranges(path: Path, workers: int) -> list[tuple[int, int]]:
    if workers < 1:
        raise ValueError("dataset load workers must be positive")
    size = path.stat().st_size
    if size == 0:
        return [(0, 0)]
    chunk_size = max(1, (size + workers - 1) // workers)
    return [(start, min(start + chunk_size, size)) for start in range(0, size, chunk_size)]


def load_jsonl_range(
    path: Path,
    start: int,
    end: int,
    task_keys: frozenset[str] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("rb") as handle:
        handle.seek(start)
        if start:
            handle.seek(start - 1)
            if handle.read(1) != b"\n":
                handle.readline()
        while True:
            byte_offset = handle.tell()
            if byte_offset >= end:
                break
            raw_line = handle.readline()
            if not raw_line:
                break
            if not raw_line.strip():
                continue
            row = parse_sft_row(raw_line, source=f"{path}:byte={byte_offset}")
            if task_keys is not None and str(row.get("task_key") or "") not in task_keys:
                continue
            rows.append(row)
    return rows


def load_jsonl_parallel(
    path: Path,
    workers: int,
    task_keys: frozenset[str] | None = None,
) -> list[dict[str, Any]]:
    ranges = jsonl_byte_ranges(path, workers)
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=len(ranges), mp_context=context) as executor:
        parts = executor.map(
            load_jsonl_range,
            [path] * len(ranges),
            [start for start, _ in ranges],
            [end for _, end in ranges],
            [task_keys] * len(ranges),
        )
        return [row for part in parts for row in part]


def parse_sft_row(raw: str | bytes, *, source: str) -> dict[str, Any]:
    try:
        row = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"{source}: invalid JSON record") from exc
    if not isinstance(row, dict):
        raise ValueError(f"{source}: expected a JSON object")
    row["task_key"] = validate_sft_row_contract(row, source=source)
    messages = row.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError(f"{source}: messages must be a nonempty list")
    for position, message in enumerate(messages):
        if not isinstance(message, dict):
            raise ValueError(f"{source}: messages[{position}] must be an object")
        if not isinstance(message.get("role"), str) or not message["role"]:
            raise ValueError(f"{source}: messages[{position}] needs a role")
        if not isinstance(message.get("content"), (str, list)):
            raise ValueError(f"{source}: messages[{position}].content must be text or content items")
    if messages[-1]["role"] != "assistant":
        raise ValueError(f"{source}: the final SFT message must be the assistant target")
    return row


def assistant_json_target(row: dict[str, Any], *, source: str) -> dict[str, Any]:
    """Configured class edits require an object target; never silently skip bad supervision."""
    content = row["messages"][-1]["content"]
    if not isinstance(content, str):
        raise ValueError(f"{source}: configured target normalization requires assistant JSON text")
    try:
        target = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{source}: configured assistant target is invalid JSON") from exc
    if not isinstance(target, dict):
        raise ValueError(f"{source}: configured assistant target must be a JSON object")
    return target


def validate_target_rules(config: dict[str, Any] | None, *, values_key: str) -> dict[str, Any]:
    if config is None:
        return {}
    if not isinstance(config, dict):
        raise ValueError(f"Target {values_key} rules must be a task mapping")
    for task, rule in config.items():
        validate_task_id(task)
        if not isinstance(rule, dict) or not isinstance(rule.get("field"), str) or not rule["field"]:
            raise ValueError(f"Target rule for {task} requires a nonempty field")
        values = rule.get(values_key)
        if not isinstance(values, dict):
            raise ValueError(f"Target rule for {task} requires a {values_key} mapping")
        if values_key == "extra_repetitions":
            for label, count in values.items():
                if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                    raise ValueError(f"Class repetition for {task}.{rule['field']}={label} must be nonnegative integer")
    return config


class JsonlSFTDataset:
    def __init__(
        self,
        path: str,
        max_samples: int = 0,
        *,
        sample_strategy: str = "head",
        seed: int = 42,
        load_workers: int = 1,
        task_keys: list[str] | None = None,
        target_value_aliases: dict[str, Any] | None = None,
        class_repetitions: dict[str, Any] | None = None,
        task_repetitions: dict[str, int] | None = None,
    ) -> None:
        self.path = Path(path)
        if max_samples < 0:
            raise ValueError("max_samples must be nonnegative")
        if sample_strategy not in {"head", "task_stratified"}:
            raise ValueError(f"Unsupported JSONL sample strategy: {sample_strategy!r}")
        if load_workers < 1:
            raise ValueError("dataset load workers must be positive")
        if task_keys is not None and (
            not isinstance(task_keys, list) or not all(isinstance(task, str) and task for task in task_keys)
        ):
            raise ValueError("train_task_keys must be a list of paper task IDs")
        for task in task_keys or []:
            validate_task_id(task)
        aliases = validate_target_rules(target_value_aliases, values_key="aliases")
        repetitions = validate_target_rules(class_repetitions, values_key="extra_repetitions")
        if task_repetitions is not None and (
            not isinstance(task_repetitions, dict)
            or any(
                isinstance(count, bool) or not isinstance(count, int) or count < 0
                for count in task_repetitions.values()
            )
        ):
            raise ValueError("train_task_repetitions must map tasks to nonnegative integers")
        for task in task_repetitions or {}:
            validate_task_id(task)

        allowed_tasks = frozenset(task_keys) if task_keys else None
        selected = None
        if sample_strategy == "task_stratified" and max_samples:
            selected = set(task_stratified_jsonl_indices(self.path, max_samples, seed))
        if selected is None and max_samples == 0 and load_workers > 1:
            self.rows = load_jsonl_parallel(self.path, load_workers, allowed_tasks)
        else:
            self.rows = self._read_selected_rows(allowed_tasks, selected, max_samples)

        # Keep the historical order: aliases first, then class extras, then task
        # extras over the already expanded index. Duplicates share source objects.
        self._apply_target_value_aliases(aliases)
        self._apply_class_repetitions(repetitions)
        self._apply_task_repetitions(task_repetitions)

    def _read_selected_rows(
        self, allowed_tasks: frozenset[str] | None, selected: set[int] | None, max_samples: int
    ) -> list[dict[str, Any]]:
        rows = []
        nonempty_index = 0
        with self.path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                row = parse_sft_row(line, source=f"{self.path}:line={line_number}")
                eligible = allowed_tasks is None or str(row.get("task_key") or "") in allowed_tasks
                chosen = selected is None or nonempty_index in selected
                nonempty_index += 1
                if not eligible or not chosen:
                    continue
                rows.append(row)
                limit = len(selected) if selected is not None else max_samples
                if limit and len(rows) >= limit:
                    break
        if selected is not None and len(rows) != len(selected):
            raise ValueError(
                f"{self.path}: selected {len(selected)} task-stratified records but loaded {len(rows)}; "
                "check train_task_keys against the frozen sample selection"
            )
        return rows

    def _apply_target_value_aliases(self, config: dict[str, Any] | None) -> None:
        if not config:
            return
        normalized: dict[str, int] = {}
        for index, original in enumerate(self.rows):
            task = str(original.get("task_key") or "")
            rule = config.get(task)
            if rule is None:
                continue
            target = assistant_json_target(original, source=f"{self.path}:selected_row={index}")
            field = rule["field"]
            old_value = str(target.get(field))
            if old_value not in rule["aliases"]:
                continue
            new_value = rule["aliases"][old_value]
            if new_value == target.get(field):
                continue
            row = copy.deepcopy(original)
            target[field] = new_value
            row["messages"][-1]["content"] = json.dumps(target, ensure_ascii=False, separators=(",", ":"))
            self.rows[index] = row
            key = f"{task}.{field}:{old_value}->{new_value}"
            normalized[key] = normalized.get(key, 0) + 1
        print(
            f"[target-value-aliases] rows={len(self.rows)} "
            f"normalized={json.dumps(normalized, ensure_ascii=False, sort_keys=True)}",
            flush=True,
        )

    def _apply_class_repetitions(self, config: dict[str, Any] | None) -> None:
        if not config:
            return
        expanded = list(self.rows)
        repeated: dict[str, int] = {}
        for index, row in enumerate(self.rows):
            task = str(row.get("task_key") or "")
            rule = config.get(task)
            if rule is None:
                continue
            target = assistant_json_target(row, source=f"{self.path}:selected_row={index}")
            value = str(target.get(rule["field"]))
            extra = rule["extra_repetitions"].get(value, 0)
            if extra:
                expanded.extend([row] * extra)
                key = f"{task}.{rule['field']}={value}"
                repeated[key] = repeated.get(key, 0) + extra
        source_rows = len(self.rows)
        self.rows = expanded
        print(
            f"[class-repetitions] source_rows={source_rows} expanded_rows={len(self.rows)} "
            f"extras={json.dumps(repeated, ensure_ascii=False, sort_keys=True)}",
            flush=True,
        )

    def _apply_task_repetitions(self, config: dict[str, int] | None) -> None:
        if not config:
            return
        expanded = list(self.rows)
        repeated: dict[str, int] = {}
        for row in self.rows:
            task = row["task_key"]
            extra = config.get(task, 0)
            if extra:
                expanded.extend([row] * extra)
                repeated[task] = repeated.get(task, 0) + extra
        source_rows = len(self.rows)
        self.rows = expanded
        print(
            f"[task-repetitions] source_rows={source_rows} expanded_rows={len(self.rows)} "
            f"extras={json.dumps(repeated, ensure_ascii=False, sort_keys=True)}",
            flush=True,
        )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.rows[index]


class TarShardSFTDataset:
    def __init__(self, shard_patterns: str | list[str], max_samples: int = 0) -> None:
        if max_samples < 0:
            raise ValueError("max_samples must be nonnegative")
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
                    row = parse_sft_row(extracted.read(), source=f"{shard_path}:{member_name}")
                    webdataset_info = row.get("_webdataset") if isinstance(row, dict) else None
                    media = webdataset_info.get("media", []) if isinstance(webdataset_info, dict) else []
                    if not isinstance(media, list):
                        raise ValueError(f"{shard_path}:{member_name}: media metadata must be a list")
                    for item in media:
                        if not isinstance(item, dict) or item.get("member") not in members:
                            raise ValueError(f"{shard_path}:{member_name}: missing or invalid declared media member")
                    self.samples.append((shard_path, member_name, str(row.get("sample_id") or member_name), media))
                    if max_samples > 0 and len(self.samples) >= max_samples:
                        return

    def close(self) -> None:
        for handle in self._tar_handles.values():
            handle.close()
        self._tar_handles.clear()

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
        row = parse_sft_row(extracted.read(), source=f"{shard_path}:{json_member}")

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


def load_sft_datasets(
    data_cfg: dict[str, Any],
    *,
    do_eval: bool = True,
) -> tuple[SFTDataset, SFTDataset | None]:
    max_train = int(data_cfg.get("max_train_samples") or 0)
    max_eval = int(data_cfg.get("max_eval_samples") or 0)
    train_sample_strategy = str(data_cfg.get("train_sample_strategy", "head"))
    train_sample_seed = int(data_cfg.get("train_sample_seed", 42))
    dataset_load_workers = int(data_cfg.get("dataset_load_workers", 1))
    eval_sample_strategy = str(data_cfg.get("eval_sample_strategy", "head"))
    eval_sample_seed = int(data_cfg.get("eval_sample_seed", 42))
    if eval_sample_strategy not in {"head", "task_stratified"}:
        raise ValueError(
            f"data.eval_sample_strategy must be 'head' or 'task_stratified', got {eval_sample_strategy!r}."
        )
    if train_sample_strategy not in {"head", "task_stratified"}:
        raise ValueError(
            f"data.train_sample_strategy must be 'head' or 'task_stratified', got {train_sample_strategy!r}."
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
        if train_sample_strategy != "head":
            raise ValueError("TarShard train_shards supports only data.train_sample_strategy=head.")
        train_dataset = TarShardSFTDataset(data_cfg["train_shards"], max_train)
        eval_dataset = TarShardSFTDataset(data_cfg["eval_shards"], max_eval) if do_eval else None
        return train_dataset, eval_dataset
    require_source_file(data_cfg["train_file"], "train_file")
    train_dataset = JsonlSFTDataset(
        data_cfg["train_file"],
        max_train,
        sample_strategy=train_sample_strategy,
        seed=train_sample_seed,
        load_workers=dataset_load_workers,
        task_keys=data_cfg.get("train_task_keys"),
        target_value_aliases=data_cfg.get("train_target_value_aliases"),
        class_repetitions=data_cfg.get("train_class_repetitions"),
        task_repetitions=data_cfg.get("train_task_repetitions"),
    )
    if not do_eval:
        return train_dataset, None
    if not data_cfg.get("eval_file"):
        raise ValueError("data.eval_file is required when evaluation is enabled.")
    require_source_file(data_cfg["eval_file"], "eval_file")
    return train_dataset, JsonlSFTDataset(
        data_cfg["eval_file"],
        max_eval,
        sample_strategy=eval_sample_strategy,
        seed=eval_sample_seed,
        load_workers=dataset_load_workers,
    )


SFTDataset = JsonlSFTDataset | TarShardSFTDataset


def require_source_file(path: str, field: str) -> None:
    if not Path(path).is_file():
        raise FileNotFoundError(f"Missing {field}: {path}")

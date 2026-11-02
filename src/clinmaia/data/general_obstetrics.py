"""Load audited S3 protocol rows with explicit task and assistant-only contracts."""

import copy
import json
from collections import Counter
from pathlib import Path

from clinmaia.clinical.general_obstetrics import PROFILE, contained_media, read_jsonl, validate_protocol, validate_row


class S3ProtocolDataset:
    def __init__(self, root, *, profile=PROFILE, required_task_types=(), require_review=True):
        if profile != PROFILE:
            raise ValueError(f"Unsupported general-obstetrics protocol: {profile}; expected {PROFILE}")
        self.root = Path(root).resolve(strict=True)
        self.protocol = json.loads((self.root / "PROTOCOL.json").read_text())
        self.manifest = json.loads((self.root / "MANIFEST.json").read_text())
        self.review = json.loads((self.root / "REVIEW.json").read_text()) if require_review else {}
        validate_protocol(self.protocol, profile)
        if (
            self.manifest["profile"] != profile
            or self.manifest["protocol_version"] != self.protocol["protocol_version"]
        ):
            raise ValueError("Wrong S3 protocol dataset version")
        if require_review and (
            self.review.get("status") != "RESULT_AUDITED_PROTOCOL_DATA"
            or self.review.get("training_allowed") is not True
            or not (self.root / "READY").is_file()
        ):
            raise ValueError("Protocol data has not passed result audit")
        self.rows = []
        self._token_lengths = None
        seen = set()
        for row in read_jsonl(self.root / "train.jsonl"):
            sample = validate_row(row, self.protocol, self.root, supervised=True)
            if row["metadata"]["split"] != "train" or sample in seen:
                raise ValueError("Duplicate or non-training sample in training input")
            seen.add(sample)
            self.rows.append(row)
        counts = Counter(f"train/{r['metadata']['task_type']}/{r['metadata']['task_id']}" for r in self.rows)
        expected = {k: v for k, v in self.manifest["counts"].items() if k.startswith("train/")}
        if dict(counts) != expected or not self.rows:
            raise ValueError("Training membership differs from generated inventory")
        available = {row["metadata"]["task_type"] for row in self.rows}
        if not set(required_task_types) <= available:
            missing = sorted(set(required_task_types) - available)
            raise ValueError(f"Requested S3 supervision is unavailable: {missing}; complete pending annotations first")
        private = Path(self.manifest["private_root"])
        exclusions = set(json.loads((private / "excluded_patients.json").read_text()))
        bindings = {}
        for binding in read_jsonl(private / "lineage.jsonl"):
            if binding["sample_id"] in seen:
                if binding["sample_id"] in bindings or binding["patient"] in exclusions or binding["split"] != "train":
                    raise ValueError("Duplicate, excluded or non-training patient binding")
                bindings[binding["sample_id"]] = binding
        if bindings.keys() != seen:
            raise ValueError("Missing protected training lineage")
        targets = {}
        for reference in read_jsonl(private / "references.jsonl"):
            if reference["sample_id"] in seen:
                if reference["sample_id"] in targets or reference["answer"] is None:
                    raise ValueError("Duplicate or missing supervised target")
                targets[reference["sample_id"]] = reference["answer"]
        for row in self.rows:
            meta = row["metadata"]
            binding = bindings[meta["sample_id"]]
            if any(
                binding[field] != meta[field]
                for field in ("source_sample_id", "task_type", "task_id", "split", "protocol_version")
            ):
                raise ValueError("Row differs from protected source binding")
            if targets.get(meta["sample_id"]) != json.loads(row["messages"][2]["content"]):
                raise ValueError("Assistant answer differs from protected reference")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = copy.deepcopy(self.rows[index])
        for block in row["messages"][1]["content"]:
            if block["type"] == "image":
                block["image"] = str(contained_media(self.root, block["image"]))
        if self._token_lengths is not None:
            row["__token_length"] = int(self._token_lengths[index])
        return row

    def set_token_lengths(self, lengths):
        if len(lengths) != len(self) or any(int(n) < 1 for n in lengths):
            raise ValueError("Token lengths must cover this exact protocol view")
        self._token_lengths = lengths

    def authority_record(self):
        return {**self.review, "profile": self.protocol["profile"], "authority_root": str(self.root)}


def load_s3_protocol_datasets(data_cfg, *, do_eval=False):
    if do_eval:
        raise ValueError("S3 val/test are input-only; use generation evaluation and separate protected references")
    dataset = S3ProtocolDataset(
        data_cfg["authority_root"],
        profile=data_cfg["dataset_profile"],
        required_task_types=data_cfg.get("required_task_types", ["prediction", "diagnosis"]),
    )
    if data_cfg.get("sampling_plan"):
        plan = json.loads(Path(data_cfg["sampling_plan"]).read_text())
        if Path(plan["authority_root"]).resolve() != dataset.root or plan["eligible_unique_rows"] != len(dataset):
            raise ValueError("Sampling plan selects a different training authority")
        indices = plan["indices"]
        if not indices or any(type(i) is not int or not 0 <= i < len(dataset) for i in indices):
            raise ValueError("Invalid replay source index")
        if [dataset.rows[i]["metadata"]["sample_id"] for i in indices] != plan["source_sample_ids"]:
            raise ValueError("Replay membership differs from source rows")
        counts = Counter(indices)
        if plan.get("all_eligible_rows_retained") is not True or len(counts) != len(dataset):
            raise ValueError("Capped replay must retain every eligible training row")
        if max(counts.values()) > plan["max_repeat"] or len(counts) != plan["selected_unique_rows"]:
            raise ValueError("Replay repetition or unique coverage differs")
        replay = [dataset.rows[i] for i in indices]
        task_counts = Counter(r["metadata"]["task_id"] for r in replay)
        class_counts = Counter(
            f"{r['metadata']['task_id']}/{next(iter(json.loads(r['messages'][2]['content']).values()))}" for r in replay
        )
        if (
            dict(task_counts) != plan["task_counts"]
            or dict(class_counts) != plan["task_class_counts"]
            or len(replay) != plan["train_rows"]
        ):
            raise ValueError("Actual replay task/class exposure differs from reviewed plan")
        dataset.rows = replay
        dataset.review = {
            **dataset.review,
            "train_rows": len(replay),
            "eligible_unique_rows": plan["eligible_unique_rows"],
            "selected_unique_rows": len(counts),
            "sampling_plan": str(Path(data_cfg["sampling_plan"]).resolve()),
            "task_counts": dict(task_counts),
            "task_class_counts": dict(class_counts),
            "max_repeat_per_epoch": max(counts.values()),
        }
    return dataset, None


def iter_s3_protocol_inputs(root, split, *, profile=PROFILE):
    """Yield public inference messages with real image paths, without reading labels."""
    if profile != PROFILE:
        raise ValueError(f"Unsupported general-obstetrics protocol: {profile}; expected {PROFILE}")
    if split not in {"val", "test", "hva100"}:
        raise ValueError("Inference split must be val, test or hva100")
    root = Path(root).resolve(strict=True)
    protocol = json.loads((root / "PROTOCOL.json").read_text())
    validate_protocol(protocol, profile)
    seen = set()
    for row in read_jsonl(root / f"{split}.jsonl"):
        sample = validate_row(row, protocol, root, supervised=False)
        if sample in seen or row["metadata"]["split"] != split:
            raise ValueError("Duplicate inference identity or incorrect split")
        seen.add(sample)
        for block in row["messages"][1]["content"]:
            if block["type"] == "image":
                block["image"] = str(contained_media(root, block["image"]))
        yield row

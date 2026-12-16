"""Read the numeric-only Qwen transfer format without loading reference answers."""

import json
from collections import OrderedDict
from pathlib import Path

import numpy as np


class PretokenizedDataset:
    def __init__(self, root, split, *, replay=False):
        self.root = Path(root)
        self.split = split
        self.manifest = json.loads((self.root / "MANIFEST.json").read_text())
        if self.manifest.get("format") != "qwen35_numeric_inputs_v1":
            raise ValueError("Unsupported numeric package format")
        if not (self.root / "READY").is_file():
            raise ValueError("Numeric package has not passed its data audit")
        if split not in self.manifest["splits"]:
            raise ValueError("Unknown partition")
        self.count = self.manifest["splits"][split]["rows"]
        self.shard_rows = self.manifest["shard_rows"]
        self.indices = None
        self._cache = OrderedDict()
        if replay:
            if split != "train":
                raise ValueError("Replay is restricted to the training partition")
            self.indices = np.load(self.root / "training/replay_indices.npy", allow_pickle=False)
            if (
                self.indices.ndim != 1
                or self.indices.dtype.kind not in "iu"
                or not len(self.indices)
                or self.indices.min() < 0
                or self.indices.max() >= self.count
            ):
                raise ValueError("Replay must contain valid integer training indices")
            unique = len(np.unique(self.indices))
            if self.manifest.get("training_sampling_mode") == "reviewed_negative_subsample":
                if (
                    self.manifest.get("training_unique_rows") != unique
                    or self.manifest.get("training_replay_rows") != len(self.indices)
                    or self.manifest.get("source_rows_retained") is not True
                    or self.manifest.get("negative_subsampling_audited") is not True
                ):
                    raise ValueError("Negative subsampling differs from its explicit data audit")
            elif unique != self.count:
                raise ValueError("Full-member replay must cover every training row")

    def authority_record(self):
        return {
            "format": self.manifest["format"],
            "source_release": self.manifest["source_release"],
            "numeric_root": str(self.root),
            "split": self.split,
            "source_rows": self.count,
            "unique_rows": len(np.unique(self.indices)) if self.indices is not None else self.count,
            "sampling_mode": self.manifest.get("training_sampling_mode", "full_member_replay"),
            "effective_rows": len(self),
            "replay": self.indices is not None,
            "max_tokens": self.manifest["splits"][self.split]["max_tokens"],
            "organizer_references_loaded": False,
        }

    def __len__(self):
        return len(self.indices) if self.indices is not None else self.count

    def _shard(self, number):
        if number not in self._cache:
            with np.load(self.root / "inputs" / self.split / f"{number:05d}.npz", allow_pickle=False) as f:
                self._cache[number] = {key: f[key] for key in f.files}
            if len(self._cache) > 4:
                self._cache.popitem(last=False)
        self._cache.move_to_end(number)
        return self._cache[number]

    def __getitem__(self, index):
        import torch

        if index < 0 or index >= len(self):
            raise IndexError(index)
        row = int(self.indices[index]) if self.indices is not None else index
        shard = self._shard(row // self.shard_rows)
        local = row % self.shard_rows
        begin, end = map(int, shard["offsets"][local : local + 2])
        ids = torch.from_numpy(shard["input_ids"][begin:end].astype(np.int64))
        feature = {
            "input_ids": ids,
            "attention_mask": torch.ones_like(ids),
            "mm_token_type_ids": torch.from_numpy(shard["mm_token_type_ids"][begin:end].astype(np.int64)),
        }
        if self.split == "train":
            start = int(shard["loss_starts"][local])
            if not 0 < start < len(ids):
                raise ValueError("Invalid assistant supervision boundary")
            feature["labels"] = ids.clone()
            feature["labels"][:start] = -100
        visual = self.root / "vision" / f"{self.split}_{row:06d}.npz"
        if visual.is_file():
            with np.load(visual, allow_pickle=False) as f:
                feature.update({key: torch.from_numpy(f[key].copy()) for key in f.files})
        return feature


class PretokenizedCollator:
    """Right padding for training; use left padding for batched generation."""

    def __init__(self, pad_token_id, *, padding_side="right", supervised_logits=False):
        if padding_side not in ("left", "right"):
            raise ValueError("Invalid padding side")
        self.supervised_logits = supervised_logits
        self.pad_token_id = pad_token_id
        self.padding_side = padding_side

    def __call__(self, features):
        import torch

        has_labels = ["labels" in f for f in features]
        if any(has_labels) != all(has_labels):
            raise ValueError("Cannot mix training and inference features")
        length = max(len(f["input_ids"]) for f in features)
        result = {}
        keys = ["input_ids", "attention_mask", "mm_token_type_ids"]
        if all(has_labels):
            keys.append("labels")
        for key in keys:
            fill = self.pad_token_id if key == "input_ids" else -100 if key == "labels" else 0
            out = torch.full((len(features), length), fill, dtype=torch.long)
            for row, feature in enumerate(features):
                values = feature[key]
                start = length - len(values) if self.padding_side == "left" else 0
                out[row, start : start + len(values)] = values
            result[key] = out
        if self.supervised_logits and all(has_labels):
            # Project only positions with next-token supervision.
            shifted = torch.nn.functional.pad(result["labels"][:, 1:], (0, 1), value=-100)
            positions = torch.nonzero((shifted != -100).any(dim=0), as_tuple=True)[0]
            result["logits_to_keep"] = positions
        for key in ("pixel_values", "image_grid_thw"):
            values = [f[key] for f in features if key in f]
            if values:
                result[key] = torch.cat(values, dim=0)
        return result


def load_numeric_training_dataset(data_cfg, *, do_eval):
    """Bind only the reviewed train partition; evaluation references remain isolated."""
    if do_eval:
        raise ValueError("Numeric val/test/HVA contain prompts only; use separate generation evaluation, do_eval=false")
    if data_cfg.get("train_split", "train") != "train":
        raise ValueError("Numeric SFT only accepts the train partition")
    for key in ("train_file", "eval_file", "sampling_plan", "train_shards", "eval_shards"):
        if data_cfg.get(key):
            raise ValueError(f"Numeric training does not accept {key}; use the packaged replay indices")
    if data_cfg.get("max_train_samples") or data_cfg.get("max_eval_samples"):
        raise ValueError("Numeric release training does not support implicit subset selection")
    dataset = PretokenizedDataset(data_cfg["numeric_root"], "train", replay=bool(data_cfg.get("replay", True)))
    if dataset.manifest["source_release"] != data_cfg.get("source_release"):
        raise ValueError("Numeric source release differs from the configured authority")
    if dataset.manifest["splits"]["train"]["max_tokens"] > int(data_cfg["max_length"]):
        raise ValueError("Numeric training sequences exceed max_length; truncation is forbidden")
    return dataset, None


def numeric_training_collator(dataset, processor):
    tokenizer = processor.tokenizer
    manifest = dataset.manifest
    if len(tokenizer) != manifest["vocab_size"] or tokenizer.pad_token_id != manifest["pad_token_id"]:
        raise ValueError("Processor vocabulary/padding differs from the exported data")
    if tokenizer.convert_tokens_to_ids("<|image_pad|>") != manifest["image_token_id"]:
        raise ValueError("Processor image token differs from the exported data")
    if processor.image_processor.merge_size != manifest["image_merge_size"]:
        raise ValueError("Processor image merge size differs from the exported data")
    return PretokenizedCollator(tokenizer.pad_token_id, supervised_logits=True)


def numeric_training_preflight(dataset, collator, report_path):
    """Inspect actual train tensors through the same dataset/collator used by Trainer."""
    import torch

    rows = [0]
    images = sorted((dataset.root / "vision").glob("train_*.npz"))
    if images:
        if dataset.indices is None:
            source_row = int(images[0].stem.split("_")[1])
            if 0 <= source_row < len(dataset):
                rows.append(source_row)
        else:
            active_rows = set(dataset.indices.tolist())
            for image in images:
                source_row = int(image.stem.split("_")[1])
                if source_row in active_rows:
                    rows.append(int(np.flatnonzero(dataset.indices == source_row)[0]))
                    break
    features = [dataset[row] for row in rows]
    batch = collator(features)
    for i, feature in enumerate(features):
        length = len(feature["input_ids"])
        for key in ("input_ids", "attention_mask", "mm_token_type_ids", "labels"):
            if not torch.equal(batch[key][i, :length], feature[key]):
                raise ValueError(f"Batch changed actual source tensor: {key}")
        labels = feature["labels"]
        supervised = labels != -100
        if (
            not supervised.any()
            or supervised.all()
            or not torch.equal(labels[supervised], feature["input_ids"][supervised])
        ):
            raise ValueError("Invalid assistant-only supervision")
        if not torch.all(batch["labels"][i, length:] == -100):
            raise ValueError("Padding exposes loss targets")
    shifted = torch.nn.functional.pad(batch["labels"][:, 1:], (0, 1), value=-100)
    selected = shifted[:, batch["logits_to_keep"]]
    if int((selected != -100).sum()) != int((shifted != -100).sum()):
        raise ValueError("Selective logits dropped supervised tokens")
    report = {
        "selective_logits_preserve_all_supervised_tokens": True,
        "status": "NUMERIC_TRAINING_ENTRY_DATA_PREFLIGHT_PASSED",
        "authority": dataset.authority_record(),
        "actual_batch_shapes": {key: list(value.shape) for key, value in batch.items()},
        "assistant_and_padding_masks_checked": True,
        "weights_loaded": False,
        "training_started": False,
        "gpu_compute_started": False,
        "code_test_suites_run": False,
    }
    path = Path(report_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


def numeric_sft_loss(outputs, labels, num_items_in_batch=None):
    """Next-token cross entropy for every unmasked target, normalized by Trainer."""
    import torch

    shifted = torch.nn.functional.pad(labels[:, 1:], (0, 1), value=-100)
    positions = torch.nonzero((shifted != -100).any(dim=0), as_tuple=True)[0]
    targets = shifted[:, positions].contiguous()
    logits = outputs.logits
    if logits.shape[:2] != targets.shape:
        raise ValueError("Selected logits and next-token targets have different shapes")
    loss = torch.nn.functional.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100, reduction="sum"
    )
    denominator = num_items_in_batch if num_items_in_batch is not None else (targets != -100).sum()
    return loss / denominator

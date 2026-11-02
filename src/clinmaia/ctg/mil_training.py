import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from clinmaia.ctg.data import observable_metadata, page_batches, read_page_array, read_records, write_membership
from clinmaia.ctg.metrics import metrics
from clinmaia.ctg.models import CTGTaskMIL


@dataclass
class BagInputs:
    frozen: torch.Tensor
    signal: torch.Tensor | None
    indices: torch.Tensor
    mask: torch.Tensor
    metadata: torch.Tensor
    mean: torch.Tensor
    std: torch.Tensor
    target: torch.Tensor
    lengths: list[int]


def prepare_inputs(records, features, signals, train_indices, no_metadata):
    used = sorted({i for record in records for i in record["pages"]})
    lookup = {v: i for i, v in enumerate(used)}
    frozen = torch.tensor(np.array(features[used]), device="cuda")
    signal = torch.tensor(np.array(signals[used]), device="cuda") if signals is not None else None
    lengths = [len(record["pages"]) for record in records]
    max_pages = max(lengths)
    indices = torch.zeros((len(records), max_pages), device="cuda", dtype=torch.long)
    mask = torch.zeros((len(records), max_pages), device="cuda", dtype=torch.bool)
    for i, record in enumerate(records):
        indices[i, : lengths[i]] = torch.tensor([lookup[k] for k in record["pages"]], device="cuda")
        mask[i, : lengths[i]] = True
    metadata = observable_metadata(records, "cuda")
    if no_metadata:
        metadata.zero_()
    mean = metadata[train_indices].mean(0)
    std = metadata[train_indices].std(0).clamp_min(1)
    metadata = (metadata - mean) / std
    target = torch.tensor([record["target"] for record in records], device="cuda", dtype=torch.long)
    return BagInputs(frozen, signal, indices, mask, metadata, mean, std, target, lengths)


def forward_batch(model, inputs: BagInputs, ids, metadata_mode=None):
    max_pages = max(inputs.lengths[i] for i in ids)
    page_indices = inputs.indices[ids, :max_pages]
    page_mask = inputs.mask[ids, :max_pages]
    features = inputs.frozen[page_indices] * page_mask[:, :, None, None]
    signals = inputs.signal[page_indices].float() * page_mask[:, :, None, None] if inputs.signal is not None else None
    metadata = inputs.metadata[ids]
    if metadata_mode is not None:
        raw = metadata * inputs.std + inputs.mean
        raw = raw.clone()
        if metadata_mode == "train":
            factors = torch.tensor([0.25, 1.0, 4.0], device="cuda")[torch.randint(0, 3, (len(ids),), device="cuda")]
            raw[:, 0] = torch.log1p(torch.expm1(raw[:, 0]) * factors)
            missing = torch.rand(len(ids), device="cuda") < 0.35
            raw[missing, 0] = 0
            raw[missing, 3] = 0
        elif metadata_mode == "missing":
            raw[:, 0] = 0
            raw[:, 3] = 0
        elif metadata_mode == "lowrate":
            raw[:, 0] = torch.log1p(torch.expm1(raw[:, 0]) * 0.25)
        metadata = (raw - inputs.mean) / inputs.std
    return model(features, page_mask, signals, metadata)


def parser():
    pa = argparse.ArgumentParser(description="Train CTG/Apgar MIL on explicit development records")
    pa.add_argument("--task", choices=("M4-03", "M5-01"), required=True)
    pa.add_argument("--output", "--name", dest="output", type=Path, required=True)
    pa.add_argument("--records", type=Path, required=True)
    pa.add_argument("--feature-array", type=Path, required=True)
    pa.add_argument("--signal-array", type=Path)
    pa.add_argument("--physical", action="store_true")
    pa.add_argument("--seed", type=int, default=42)
    pa.add_argument("--batch", type=int, default=128)
    pa.add_argument("--epochs", type=int, default=60)
    pa.add_argument("--balance", type=float, default=0.5)
    pa.add_argument("--lr", type=float, default=0.0003)
    pa.add_argument("--features", choices=["original", "canonical"], default="original")
    pa.add_argument("--hidden", type=int, default=256)
    pa.add_argument("--no-metadata", action="store_true")
    pa.add_argument("--metadata-augment", action="store_true")
    return pa


def train(args):
    if args.batch < 1 or args.epochs < 1 or args.lr <= 0 or args.hidden < 1 or args.hidden % 8:
        raise ValueError("Require positive batch/epochs/lr and hidden size divisible by 8")
    if args.physical and args.signal_array is None:
        raise ValueError("--physical requires --signal-array")
    if args.output.exists():
        raise FileExistsError("Use a new training output directory")
    records = read_records(args.records, (args.task,))
    features = read_page_array(args.feature_array, records)
    signals = read_page_array(args.signal_array, records, signals=True) if args.physical else None
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    write_membership(output, args.records, records, args.feature_array, args.signal_array if args.physical else None)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    train_indices = [i for i, row in enumerate(records) if row["split"] == "train"]
    validation_indices = [i for i, row in enumerate(records) if row["split"] == "validation"]
    inputs = prepare_inputs(records, features, signals, train_indices, args.no_metadata)
    target, mean, std = inputs.target, inputs.mean, inputs.std
    tokens = inputs.frozen.shape[1]
    truth = target.cpu().numpy()
    model = CTGTaskMIL(args.task, args.physical, tokens=tokens, hidden=args.hidden).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.03, fused=True)
    counts = torch.bincount(target[train_indices], minlength=3 if args.task == "M4-03" else 11).float()
    weights = (counts.sum() / counts.clamp_min(1)).pow(args.balance)
    weights /= weights.mean()
    config = {
        **{name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()},
        "tokens": tokens,
        "train_n": len(train_indices),
        "validation_n": len(validation_indices),
        "parameters": sum(p.numel() for p in model.parameters()),
        "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    (output / "config.json").write_text(json.dumps(config, indent=2))
    print(json.dumps(config), flush=True)

    def batches(ids, shuffle=False):
        return page_batches(ids, inputs.lengths, args.batch, shuffle_blocks=shuffle, shuffle_rows=shuffle)

    best = -1e9
    stale = 0
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = torch.zeros((), device="cuda")
        epoch_started = time.time()
        for g in optimizer.param_groups:
            g["lr"] = args.lr * (0.2 + 0.8 * (1 + math.cos(math.pi * (epoch - 1) / args.epochs)) / 2)
        for ids in batches(train_indices, True):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                probabilities = forward_batch(
                    model,
                    inputs,
                    ids,
                    "train" if args.metadata_augment else None,
                ).clamp_min(1e-7)
                chosen = probabilities[torch.arange(len(ids), device="cuda"), target[ids]]
                loss = (
                    -chosen.log() * weights[target[ids]] * ((1 - chosen) ** 1.5 if args.task == "M4-03" else 1)
                ).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2)
            optimizer.step()
            total += loss.detach() * len(ids)
        model.eval()
        allp = torch.zeros((len(records), 3 if args.task == "M4-03" else 11), device="cuda")
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for ids in batches(validation_indices):
                allp[ids] = forward_batch(model, inputs, ids)
        probabilities = allp[validation_indices].cpu().numpy()
        rule = "median"
        validation_metrics = metrics(truth[validation_indices], probabilities, args.task, rule)
        if args.task == "M5-01":
            other = metrics(truth[validation_indices], probabilities, args.task, "mean")
            if other["mae"] < validation_metrics["mae"]:
                validation_metrics = other
                rule = "mean"
        score = validation_metrics["macro_f1"] if args.task == "M4-03" else -validation_metrics["mae"]
        nll = -np.log(probabilities[np.arange(len(validation_indices)), truth[validation_indices]].clip(1e-7)).mean()
        score -= 1e-7 * nll
        metadata_stress = {}
        if args.metadata_augment:
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                for mode in ["missing", "lowrate"]:
                    for ids in batches(validation_indices):
                        allp[ids] = forward_batch(model, inputs, ids, mode)
                    pm = allp[validation_indices].cpu().numpy()
                    metadata_stress[mode] = metrics(truth[validation_indices], pm, args.task, rule)
            score = (
                np.mean([validation_metrics["macro_f1"]] + [v["macro_f1"] for v in metadata_stress.values()])
                - 1e-7 * nll
                if args.task == "M4-03"
                else -np.mean([validation_metrics["mae"]] + [v["mae"] for v in metadata_stress.values()]) - 1e-7 * nll
            )
        epoch_result = {
            "epoch": epoch,
            "validation": validation_metrics,
            "metadata_stress": metadata_stress,
            "selection_score": float(score),
            "decision_rule": rule,
            "loss": float(total) / len(train_indices),
            "seconds": time.time() - epoch_started,
            "elapsed": time.time() - start,
            "gpu_peak_gib": torch.cuda.max_memory_allocated() / 2**30,
        }
        print(json.dumps(epoch_result), flush=True)
        with (output / "history.jsonl").open("a") as f:
            f.write(json.dumps(epoch_result) + "\n")
        if score > best:
            best = score
            stale = 0
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "config": config,
                    "metadata_mean": mean.cpu(),
                    "metadata_std": std.cpu(),
                    "validation": validation_metrics,
                    "decision_rule": rule,
                    "epoch": epoch,
                },
                output / "best.pt",
            )
            np.save(output / "validation_probabilities.npy", probabilities)
            (output / "validation_sample_ids.json").write_text(
                json.dumps([records[i]["sample_id"] for i in validation_indices])
            )
            (output / "best.json").write_text(json.dumps(epoch_result, indent=2))
        else:
            stale += 1
        if stale >= 15 and epoch >= 25:
            break
    (output / "COMPLETE").write_text("complete\n")


def main(argv=None):
    train(parser().parse_args(argv))


if __name__ == "__main__":
    main()

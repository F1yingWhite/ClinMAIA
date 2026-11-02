import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional

from clinmaia.ctg.data import page_batches, read_page_array, read_records, write_membership
from clinmaia.ctg.metrics import metrics
from clinmaia.ctg.models import JointCTGApgar


def forward_batch(model, features, records, task):
    lengths = [len(record["pages"]) for record in records]
    max_pages = max(lengths)
    page_indices = torch.zeros((len(records), max_pages), device="cuda", dtype=torch.long)
    mask = torch.zeros_like(page_indices, dtype=torch.bool)
    for i, record in enumerate(records):
        page_indices[i, : lengths[i]] = torch.tensor(record["pages"], device="cuda")
        mask[i, : lengths[i]] = True
    metadata = torch.zeros((len(records), 6), device="cuda")
    return model(features[page_indices] * mask[:, :, None, None], mask, metadata, task)


def parser():
    pa = argparse.ArgumentParser(description="Joint CTG/Apgar training using development partitions")
    pa.add_argument("--output", "--name", dest="output", type=Path, required=True)
    pa.add_argument("--records", type=Path, required=True)
    pa.add_argument("--feature-array", type=Path, required=True)
    pa.add_argument("--seed", type=int, required=True)
    pa.add_argument("--epochs", type=int, default=70)
    pa.add_argument("--batch", type=int, default=256)
    return pa


def train(args):
    if args.batch < 1 or args.epochs < 1:
        raise ValueError("Batch size and epochs must be positive")
    if args.output.exists():
        raise FileExistsError("Use a new training output directory")
    records = read_records(args.records, ("task5", "task9"))
    source_features = read_page_array(args.feature_array, records)
    if source_features.shape[1] != 33:
        raise ValueError("The joint model requires 33 tokens per page")
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    write_membership(output, args.records, records, args.feature_array)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    features = torch.tensor(np.array(source_features), device="cuda")
    targets = {task: [row for row in records if row["task"] == task] for task in ("task5", "task9")}
    model = JointCTGApgar().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.03, fused=True)
    counts = {
        t: torch.bincount(
            torch.tensor([int(record["target"]) for record in targets[t] if record["split"] == "train"]),
            minlength=3 if t == "task5" else 11,
        )
        .float()
        .cuda()
        for t in targets
    }
    weights = {
        "task5": (counts["task5"].sum() / counts["task5"].clamp_min(1)).pow(0.5),
        "task9": (counts["task9"].sum() / counts["task9"].clamp_min(1)).pow(0.3),
    }
    for w in weights.values():
        w /= w.mean()

    def batches(task, split, shuffle=False):
        selected = [row for row in targets[task] if row["split"] == split]
        lengths = [len(row["pages"]) for row in selected]
        for indices in page_batches(range(len(selected)), lengths, args.batch, shuffle_blocks=shuffle):
            yield [selected[index] for index in indices]

    best = 1e9
    stale = 0
    start = time.time()
    config = {
        **{name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()},
        "task5_train": sum(record["split"] == "train" for record in targets["task5"]),
        "task9_train": sum(record["split"] == "train" for record in targets["task9"]),
        "parameters": sum(p.numel() for p in model.parameters()),
        "apgar_balance_exponent": 0.3,
        "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    (output / "config.json").write_text(json.dumps(config, indent=2))
    for epoch in range(1, args.epochs + 1):
        model.train()
        jobs = [(t, b) for t in ["task5", "task9"] for b in batches(t, "train", True)]
        np.random.shuffle(jobs)
        total = torch.zeros((), device="cuda")
        n = 0
        epoch_started = time.time()
        for task, batch_records in jobs:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = forward_batch(model, features, batch_records, task)
                truth = torch.tensor([int(record["target"]) for record in batch_records], device="cuda")
                loss = functional.cross_entropy(logits.float(), truth, weight=weights[task])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2)
            optimizer.step()
            total += loss.detach() * len(batch_records)
            n += len(batch_records)
        model.eval()
        val = []
        probabilities = []
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for batch_records in batches("task9", "validation"):
                val.extend(batch_records)
                probabilities.append(
                    forward_batch(model, features, batch_records, "task9").float().softmax(-1).cpu().numpy()
                )
        probabilities = np.concatenate(probabilities)
        truth = np.array([record["target"] for record in val])
        choices = [(metrics(truth, probabilities, "task9", rule), rule) for rule in ["median", "mean"]]
        validation_metrics, rule = min(choices, key=lambda x: x[0]["mae"])
        record = {
            "epoch": epoch,
            "validation": validation_metrics,
            "decision_rule": rule,
            "loss": float(total) / n,
            "seconds": time.time() - epoch_started,
            "elapsed": time.time() - start,
            "gpu_peak_gib": torch.cuda.max_memory_allocated() / 2**30,
        }
        print(json.dumps(record), flush=True)
        with (output / "history.jsonl").open("a") as f:
            f.write(json.dumps(record) + "\n")
        if validation_metrics["mae"] < best:
            best = validation_metrics["mae"]
            stale = 0
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "config": config,
                    "validation": validation_metrics,
                    "decision_rule": rule,
                    "epoch": epoch,
                },
                output / "best.pt",
            )
            np.save(output / "validation_probabilities.npy", probabilities)
            (output / "validation_sample_ids.json").write_text(json.dumps([record["sample_id"] for record in val]))
            (output / "best.json").write_text(json.dumps(record, indent=2))
        else:
            stale += 1
        if stale >= 15 and epoch >= 25:
            break
    (output / "COMPLETE").write_text("complete\n")


def main(argv=None):
    train(parser().parse_args(argv))


if __name__ == "__main__":
    main()

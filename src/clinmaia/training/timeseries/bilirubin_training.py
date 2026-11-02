"Architecture selection using nested patient-group CV within the original training split."

import argparse
import collections
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .bilirubin_data import pack
from .bilirubin_model import Model, predict
from .development_selection import metrics, patient_cv_indices, selection_score
from .timeseries_data import (
    patient_key as key,
    read_dataset_manifest,
    read_development_rows,
    require_disjoint_patients,
    require_internal_rows,
)

CONFIGS = [
    {"architecture": "time_rope_ema", "width": 32, "relative_weight": w, "ema_decay": e, "seed": 42}
    for w in [0.25, 0.75]
    for e in [0.95, 0.995]
]


def data(rows, device="cpu"):
    return tuple(tensor.to(device) for tensor in pack(rows))


def fit(train, stop, c, maxepochs=120, device="cpu"):
    require_internal_rows(train, "train", "M5-04")
    if not stop or stop[0]["split"] not in ("train", "validation"):
        raise ValueError("Early stopping requires original train-CV or validation rows")
    require_internal_rows(stop, stop[0]["split"], "M5-04")
    require_disjoint_patients(train, stop)
    if maxepochs < 1:
        raise ValueError("At least one training epoch is required")
    torch.manual_seed(c["seed"])
    m = Model(c["width"]).to(device)
    averaged = copy.deepcopy(m)
    for p in averaged.parameters():
        p.requires_grad_(False)
    tr = data(train, device)
    va = data(stop, device)
    vy = va[-1].cpu().numpy()
    counts = collections.Counter(key(r) for r in train)
    w = torch.tensor([1 / counts[key(r)] for r in train], device=device)
    w /= w.mean()
    bm = metrics(vy, np.array([r["input"]["history"][-1]["value"] for r in stop]))
    opt = torch.optim.AdamW(m.parameters(), lr=0.0007, weight_decay=0.03)
    best = float("inf")
    stall = 0
    for epoch in range(1, maxepochs + 1):
        m.train()
        for ids in torch.randperm(len(train), device=device).split(128):
            p = m(*(t[ids] for t in tr[:-1]))
            y = tr[-1][ids]
            e = abs(p - y)
            loss = ((1 - c["relative_weight"]) * e / 200 + c["relative_weight"] * e / y.abs().clamp_min(1)) * w[ids]
            opt.zero_grad()
            loss.mean().backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1)
            opt.step()
            with torch.no_grad():
                for mean, current in zip(averaged.parameters(), m.parameters(), strict=True):
                    mean.mul_(c["ema_decay"]).add_(current, alpha=1 - c["ema_decay"])
        pp = predict(averaged, va)
        mm = metrics(vy, pp)
        score = selection_score(mm, bm)
        if score < best - 1e-5:
            best = score
            stall = 0
            state = copy.deepcopy(averaged.state_dict())
            record = {"epoch": epoch, "validation": mm, "selection_score": score}
        else:
            stall += 1
        if stall >= 15:
            break
    m.load_state_dict(state)
    return m, record


def parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(
        description="Fit M5-04 EMA candidates with nested patient CV on original train only."
    )
    parser.add_argument(
        "--data-dir",
        required=True,
        type=Path,
        help="Protected train.jsonl, val.jsonl and adjacent .source_rows.jsonl ledgers",
    )
    parser.add_argument(
        "--output-dir", required=True, type=Path, help="New protected directory for folds, predictions and checkpoints"
    )
    parser.add_argument(
        "--device", default="cpu", help="Explicit Torch device; CUDA jobs require resource admission beforehand"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None):
    args = parse_args(argv)
    torch.set_num_threads(4)
    output = args.output_dir
    train = read_development_rows(args.data_dir, "train.jsonl", "M5-04")
    train_manifest = read_dataset_manifest(args.data_dir / "train.jsonl", train, "M5-04")
    output.mkdir(parents=True, exist_ok=False)
    patients = sorted({key(r) for r in train})
    rng = np.random.default_rng(20260930)
    rng.shuffle(patients)
    folds = {p: i % 3 for i, p in enumerate(patients)}
    assert all(r["cohort"] == "internal" and r["split"] == "train" for r in train)
    (output / "FOLDS.json").write_text(
        json.dumps(
            {
                "seed": 20260930,
                "source": "original internal training only",
                "patient_folds": folds,
                "dataset_manifests": {"train": train_manifest},
            },
            indent=2,
        )
        + "\n"
    )
    y = np.array([r["target"] for r in train])
    last = np.array([r["input"]["history"][-1]["value"] for r in train])
    bm = metrics(y, last)
    results = []
    for ci, c in enumerate(CONFIGS):
        predictions = np.full(len(train), np.nan)
        records = []
        for fold in range(3):
            fit_ids, stop_ids, outer_ids = patient_cv_indices(train, folds, fold)
            fitrows = [train[i] for i in fit_ids]
            stoprows = [train[i] for i in stop_ids]
            fit_patients = {key(row) for row in fitrows}
            stop_patients = {key(row) for row in stoprows}
            m, record = fit(fitrows, stoprows, c, device=args.device)
            predictions[outer_ids] = predict(m, data([train[i] for i in outer_ids], args.device))
            record.update(
                fold=fold,
                fit_patients=len(fit_patients),
                stop_patients=len(stop_patients),
                outer_patients=len({key(train[i]) for i in outer_ids}),
            )
            records.append(record)
            del m
            torch.cuda.empty_cache()
            print(json.dumps({"config": c, "fold": fold, "record": record}), flush=True)
        assert np.isfinite(predictions).all()
        mm = metrics(y, predictions)
        score = selection_score(mm, bm)
        result = {"config": c, "outer_cv": mm, "cv_selection_score": score, "folds": records}
        results.append(result)
        (output / f"oof_{ci}.jsonl").write_text(
            "".join(
                json.dumps({"sample_id": r["sample_id"], "prediction": float(p), "fold": folds[key(r)]}) + "\n"
                for r, p in zip(train, predictions, strict=True)
            )
        )
        (output / "CV_PROGRESS.json").write_text(
            json.dumps({"completed_configs": len(results), "total_configs": 4, "results": results}, indent=2) + "\n"
        )
    chosen = min(results, key=lambda r: r["cv_selection_score"])
    c = chosen["config"]
    # Architecture is fixed before reading original validation. Only epoch stopping uses it.
    (output / "CV_SELECTION.json").write_text(
        json.dumps(
            {
                "chosen": chosen,
                "candidates": results,
                "selection": "nested patient-group CV inside original train; outer folds never used for early stopping",
                "historical_development_test_observation_disclosed": True,
            },
            indent=2,
        )
        + "\n"
    )
    val = read_development_rows(args.data_dir, "val.jsonl", "M5-04")
    validation_manifest = read_dataset_manifest(args.data_dir / "val.jsonl", val, "M5-04")
    require_disjoint_patients(train, val)
    m, record = fit(train, val, c, device=args.device)
    record.update(config=c, parameters=sum(p.numel() for p in m.parameters()))
    torch.save(
        {
            "state": m.state_dict(),
            "config": c,
            "record": record,
            "cv_selection": chosen,
            "dataset_manifests": {"train": train_manifest, "validation": validation_manifest},
            "fitting_manifest": train_manifest,
        },
        output / "model.pt",
    )
    (output / "SELECTION.json").write_text(
        json.dumps(
            {
                "chosen": record,
                "candidates": [record],
                "architecture_selected_by": "CV_SELECTION.json",
                "epoch_selected_by": "original internal validation only",
                "selection": "CV-selected architecture refit on original train; no test-based adoption gate",
            },
            indent=2,
        )
        + "\n"
    )
    (output / "COMPLETE").write_text("fit and validation selection complete\n")


if __name__ == "__main__":
    main()

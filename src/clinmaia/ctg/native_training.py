from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset

from clinmaia.ctg.models import (
    CTG_LABELS,
    CTGApgarOrdinalMIL,
    CTGGradeMIL,
    ModelConfig,
    apgar_group,
    apgar_loss,
    collate_feature_records,
    ctg_grade_loss,
)


def load_feature_files(
    paths: list[Path],
    *,
    center: str | None = None,
    split: str | None = None,
) -> list[dict[str, Any]]:
    records = []
    for path in paths:
        loaded = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(loaded, list) or any(not isinstance(row, dict) for row in loaded):
            raise ValueError(f"Expected feature record objects: {path}")
        for number, row in enumerate(loaded, 1):
            if row.get("task") not in {"M4-03", "M5-01"}:
                raise ValueError(f"Feature record {number} must use task ID M4-03 or M5-01: {path}")
            records.append({**row, "feature_source": str(path.resolve()), "feature_record_number": number})
    if center is not None:
        records = [row for row in records if row["center"] == center]
    if split is not None:
        records = [row for row in records if row["split"] == split]
    seen = set()
    for row in records:
        sample_id = row.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id or not row.get("patient_id"):
            raise ValueError("Feature record lacks sample or patient identity")
        if sample_id in seen:
            raise ValueError("Feature files contain duplicate sample membership")
        seen.add(sample_id)
        features = row.get("features")
        if (
            not isinstance(features, torch.Tensor)
            or features.ndim != 3
            or features.shape[1:] != (33, 4096)
            or not 1 <= len(features) <= 64
        ):
            raise ValueError("Feature record must contain 1–64 pages of 33×4096 tokens")
        metadata = torch.as_tensor(row.get("metadata_raw"), dtype=torch.float32)
        if metadata.shape != (6,) or not torch.isfinite(metadata).all():
            raise ValueError("Feature metadata must contain six finite values")
    records.sort(key=lambda item: item["sample_id"])
    if not records:
        raise ValueError(f"no feature records matched center={center!r}, split={split!r}")
    return records


def fit_metadata(train: list[dict[str, Any]]) -> tuple[torch.Tensor, torch.Tensor]:
    values = torch.tensor([row["metadata_raw"] for row in train], dtype=torch.float32)
    mean = values.mean(dim=0)
    std = values.std(dim=0, unbiased=False).clamp_min(1e-5)
    # Presence flags are already on a meaningful scale.
    mean[3:] = 0.0
    std[3:] = 1.0
    return mean, std


def apply_metadata(records: list[dict[str, Any]], mean: torch.Tensor, std: torch.Tensor) -> None:
    for row in records:
        row["metadata"] = (torch.tensor(row["metadata_raw"], dtype=torch.float32) - mean) / std


class FeatureDataset(Dataset):
    def __init__(self, records: list[dict[str, Any]], repeat_indices: list[int] | None = None) -> None:
        self.records = records
        self.indices = list(range(len(records))) + (repeat_indices or [])

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.records[self.indices[index]]


def class_weights(task: str, records: list[dict[str, Any]], device: torch.device) -> torch.Tensor:
    if task not in {"M4-03", "M5-01"}:
        raise ValueError("CTG training requires task ID M4-03 or M5-01")
    if task == "M4-03":
        targets = torch.tensor([int(row["target"]) for row in records])
        count = torch.bincount(targets, minlength=3).float()
    else:
        targets = torch.tensor([row["target"] for row in records])
        count = torch.bincount(apgar_group(targets).long(), minlength=5).float()
    weight = count.clamp_min(1).pow(-0.35)
    return (weight / weight.mean()).to(device)


def train_epoch(model, loader, optimizer, weights, task, device):
    if task not in {"M4-03", "M5-01"}:
        raise ValueError("CTG training requires task ID M4-03 or M5-01")
    model.train()
    running = 0.0
    for batch in loader:
        feature_dtype = torch.float32 if torch.device(device).type != "cuda" else None
        features = batch["features"].to(device, dtype=feature_dtype, non_blocking=True)
        mask = batch["page_mask"].to(device, non_blocking=True)
        metadata = batch["metadata"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=torch.device(device).type == "cuda"
        ):
            output = model(features, mask, metadata)
            loss = (
                ctg_grade_loss(output, target.long(), weights)
                if task == "M4-03"
                else apgar_loss(output, target.float(), weights)
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        running += float(loss.detach())
    return running / len(loader)


def train(args: argparse.Namespace) -> None:
    if args.task not in {"M4-03", "M5-01"}:
        raise ValueError("CTG training requires task ID M4-03 or M5-01")
    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1 or args.learning_rate <= 0 or args.workers < 0:
        raise ValueError("Epochs, batch size, patience and learning rate must be positive, and workers non-negative")
    outputs = [args.output, args.output.with_suffix(".json"), args.output.with_suffix(".validation_probabilities.json")]
    if any(path.exists() for path in outputs):
        raise FileExistsError("Use an unused model and sidecar output path")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    train_records = load_feature_files(args.train_features, center=args.train_center, split=args.train_split)
    validation_records = load_feature_files(
        args.validation_features,
        center=args.validation_center,
        split=args.validation_split,
    )
    if args.train_split != "train" or args.validation_split != "validation":
        raise ValueError("Fitting only accepts train and validation partitions")
    if {row["patient_id"] for row in train_records} & {row["patient_id"] for row in validation_records}:
        raise ValueError("Training and validation share patients")
    maximum = 2 if args.task == "M4-03" else 10
    for row in train_records + validation_records:
        target = row.get("target")
        if isinstance(target, bool) or not isinstance(target, (int, float)) or target not in range(maximum + 1):
            raise ValueError("Missing or invalid task target in feature record")
        if row["task"] != args.task:
            raise ValueError("Feature record belongs to a different task")
    mean, std = fit_metadata(train_records)
    apply_metadata(train_records, mean, std)
    apply_metadata(validation_records, mean, std)
    rare = []
    if args.task == "M4-03":
        rare = [i for i, row in enumerate(train_records) if int(row["target"]) == 2] * 3
    else:
        rare = [i for i, row in enumerate(train_records) if row["target"] < 10] * 2
    loader = DataLoader(
        FeatureDataset(train_records, rare),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_feature_records,
        num_workers=args.workers,
        persistent_workers=args.workers > 0,
        pin_memory=torch.device(args.device).type == "cuda",
    )
    config = ModelConfig(metadata_dim=6, dropout=args.dropout)
    model = (CTGGradeMIL(config) if args.task == "M4-03" else CTGApgarOrdinalMIL(config)).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    weights = class_weights(args.task, train_records, torch.device(args.device))
    best: tuple[float, int, dict[str, torch.Tensor], dict[str, Any]] | None = None
    patience = 0
    for epoch in range(1, args.epochs + 1):
        mean_loss = train_epoch(model, loader, optimizer, weights, args.task, args.device)
        metrics, validation_outputs = evaluate_records(
            model, validation_records, args.task, args.device, args.batch_size
        )
        if args.task == "M4-03":
            score = metrics["macro_f1"]
        else:
            calibrated, calibration = calibrate_apgar_outputs(validation_outputs)
            calibrated_metrics = score_outputs(args.task, calibrated)
            metrics["calibration"] = calibration
            metrics["calibrated_mae"] = calibrated_metrics["mae"]
            metrics["calibrated_r2"] = calibrated_metrics["r2"]
            score = -calibrated_metrics["mae"] + 1e-3 * float(metrics.get("low_apgar_ap") or 0.0)
        print(
            json.dumps({"epoch": epoch, "loss": mean_loss, "validation": metrics}, ensure_ascii=False),
            flush=True,
        )
        if best is None or score > best[0] + args.min_delta:
            best = (
                score,
                epoch,
                {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
                metrics,
            )
            patience = 0
        else:
            patience += 1
            if patience >= args.patience:
                break
    if best is None:
        raise RuntimeError("No training checkpoint was selected")
    artifact = {
        "task": args.task,
        "seed": args.seed,
        "selected_epoch": best[1],
        "validation_metrics": best[3],
        "model_config": config.__dict__,
        "metadata_mean": mean,
        "metadata_std": std,
        "state_dict": best[2],
        "input_membership": [
            {key: row[key] for key in ("sample_id", "patient_id", "split", "feature_source", "feature_record_number")}
            for row in train_records + validation_records
        ],
        "clinical_source_audit_completed": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, args.output)
    model.load_state_dict(best[2])
    _, saved_validation = evaluate_records(model, validation_records, args.task, args.device, args.batch_size)
    args.output.with_suffix(".validation_probabilities.json").write_text(
        json.dumps(saved_validation, ensure_ascii=False)
    )
    args.output.with_suffix(".json").write_text(
        json.dumps(
            {
                key: value
                for key, value in artifact.items()
                if key not in {"state_dict", "metadata_mean", "metadata_std"}
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def evaluate_records(
    model: torch.nn.Module, records: list[dict[str, Any]], task: str, device: str, batch_size: int
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if task not in {"M4-03", "M5-01"}:
        raise ValueError("CTG evaluation requires task ID M4-03 or M5-01")
    loader = DataLoader(
        FeatureDataset(records), batch_size=batch_size, shuffle=False, collate_fn=collate_feature_records
    )
    outputs = []
    was_training = model.training
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            with torch.autocast(
                device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=torch.device(device).type == "cuda"
            ):
                feature_dtype = torch.float32 if torch.device(device).type != "cuda" else None
                result = model(
                    batch["features"].to(device, dtype=feature_dtype),
                    batch["page_mask"].to(device),
                    batch["metadata"].to(device),
                )
            for index, sample_id in enumerate(batch["sample_id"]):
                if task == "M4-03":
                    probabilities = result["probabilities"][index].float().cpu().tolist()
                    outputs.append(
                        {
                            "sample_id": sample_id,
                            "truth": int(batch["target"][index]),
                            "prediction": int(np.argmax(probabilities)),
                            "probabilities": probabilities,
                        }
                    )
                else:
                    outputs.append(
                        {
                            "sample_id": sample_id,
                            "truth": float(batch["target"][index]),
                            "prediction": float(result["expected"][index]),
                            "low_probability": float(torch.sigmoid(result["low_logit"][index])),
                            "group_probabilities": result["group_probabilities"][index].float().cpu().tolist(),
                        }
                    )
    if was_training:
        model.train()
    return score_outputs(task, outputs), outputs


def score_outputs(task: str, outputs: list[dict[str, Any]]) -> dict[str, Any]:
    if task not in {"M4-03", "M5-01"}:
        raise ValueError("CTG scoring requires task ID M4-03 or M5-01")
    truth = np.array([row["truth"] for row in outputs])
    prediction = np.array([row["prediction"] for row in outputs])
    if task == "M4-03":
        return {
            "n": len(outputs),
            "accuracy": float(accuracy_score(truth, prediction)),
            "balanced_accuracy": float(balanced_accuracy_score(truth, prediction)),
            "macro_f1": float(f1_score(truth, prediction, labels=[0, 1, 2], average="macro", zero_division=0)),
            "per_class_f1": dict(
                zip(
                    CTG_LABELS,
                    f1_score(truth, prediction, labels=[0, 1, 2], average=None, zero_division=0).tolist(),
                    strict=True,
                )
            ),
            "confusion": confusion_matrix(truth, prediction, labels=[0, 1, 2]).tolist(),
            "prediction_counts": dict(Counter(CTG_LABELS[int(value)] for value in prediction)),
        }
    low_truth = truth < 10
    low_probability = np.array([row["low_probability"] for row in outputs])
    metrics = {
        "n": len(outputs),
        "mae": float(mean_absolute_error(truth, prediction)),
        "rmse": float(mean_squared_error(truth, prediction) ** 0.5),
        "r2": float(r2_score(truth, prediction)) if len(set(truth)) > 1 else None,
        "prediction_mean": float(prediction.mean()),
        "truth_mean": float(truth.mean()),
    }
    if 0 < low_truth.sum() < len(low_truth):
        metrics["low_apgar_auroc"] = float(roc_auc_score(low_truth, low_probability))
        metrics["low_apgar_ap"] = float(average_precision_score(low_truth, low_probability))
    else:
        metrics["low_apgar_auroc"] = None
        metrics["low_apgar_ap"] = None
    return metrics


def apply_apgar_calibration(outputs: list[dict[str, Any]], calibration: dict[str, Any]) -> list[dict[str, Any]]:
    mode = calibration["mode"]
    calibrated = []
    for row in outputs:
        item = dict(row)
        raw = float(item["prediction"])
        probability = float(item["low_probability"])
        if mode == "constant_10":
            prediction = 10.0
        elif mode == "raw_shrinkage":
            prediction = 10.0 - float(calibration["alpha"]) * (10.0 - raw)
        elif mode == "risk_linear":
            prediction = 10.0 - float(calibration["alpha"]) * probability
        elif mode == "risk_gate":
            prediction = 10.0 - float(calibration["deficit"]) * float(probability >= float(calibration["threshold"]))
        else:
            raise ValueError(f"unknown Apgar calibration mode {mode!r}")
        item["raw_prediction"] = raw
        item["prediction"] = float(np.clip(prediction, 0.0, 10.0))
        calibrated.append(item)
    return calibrated


def calibrate_apgar_outputs(outputs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    truth = np.array([row["truth"] for row in outputs], dtype=float)
    prediction = np.array([row["prediction"] for row in outputs], dtype=float)
    probability = np.array([row["low_probability"] for row in outputs], dtype=float)
    candidate_predictions: list[tuple[dict[str, Any], np.ndarray]] = [
        ({"mode": "constant_10"}, np.full_like(truth, 10.0))
    ]
    for alpha in np.linspace(0.05, 1.5, 30):
        candidate_predictions.append(
            ({"mode": "raw_shrinkage", "alpha": float(alpha)}, np.clip(10.0 - alpha * (10.0 - prediction), 0.0, 10.0))
        )
    for alpha in np.linspace(0.25, 5.0, 20):
        candidate_predictions.append(
            ({"mode": "risk_linear", "alpha": float(alpha)}, np.clip(10.0 - alpha * probability, 0.0, 10.0))
        )
    for threshold in np.linspace(0.1, 0.9, 17):
        for deficit in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0):
            candidate_predictions.append(
                (
                    {"mode": "risk_gate", "threshold": float(threshold), "deficit": float(deficit)},
                    10.0 - deficit * (probability >= threshold),
                )
            )
    scored = []
    for config, candidate in candidate_predictions:
        mae = float(mean_absolute_error(truth, candidate))
        r2 = float(r2_score(truth, candidate)) if len(set(truth)) > 1 else float("-inf")
        scored.append((mae, -r2, config))
    mae, negative_r2, selected = min(scored, key=lambda item: (item[0], item[1], json.dumps(item[2], sort_keys=True)))
    calibration = {**selected, "validation_mae": mae, "validation_r2": -negative_r2}
    return apply_apgar_calibration(outputs, calibration), calibration


def parser():
    result = argparse.ArgumentParser()
    sub = result.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("train")
    fit.add_argument("--task", choices=("M4-03", "M5-01"), required=True)
    fit.add_argument("--train-features", type=Path, nargs="+", required=True)
    fit.add_argument("--validation-features", type=Path, nargs="+", required=True)
    fit.add_argument("--train-center", default=None)
    fit.add_argument("--train-split", choices=["train"], default="train")
    fit.add_argument("--validation-center", default=None)
    fit.add_argument("--validation-split", choices=["validation"], default="validation")
    fit.add_argument("--output", type=Path, required=True)
    fit.add_argument("--device", default="cuda")
    fit.add_argument("--seed", type=int, default=42)
    fit.add_argument("--epochs", type=int, default=60)
    fit.add_argument("--patience", type=int, default=10)
    fit.add_argument("--min-delta", type=float, default=1e-4)
    fit.add_argument("--batch-size", type=int, default=16)
    fit.add_argument("--workers", type=int, default=4)
    fit.add_argument("--learning-rate", type=float, default=3e-4)
    fit.add_argument("--weight-decay", type=float, default=1e-3)
    fit.add_argument("--dropout", type=float, default=0.15)
    return result


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments or arguments[0] != "train":
        arguments.insert(0, "train")
    train(parser().parse_args(arguments))


if __name__ == "__main__":
    main()

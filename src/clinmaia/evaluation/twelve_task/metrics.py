"""Twelve-task metrics use successful outputs as their denominator.

The three-task protocol separately includes failures and continuous scores."""

from __future__ import annotations

import math
from typing import Any

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)


def valid_pairs(records: list[dict[str, Any]], key: str) -> tuple[list[float], list[float]]:
    y_true: list[float] = []
    y_pred: list[float] = []
    for record in records:
        true_v = record["true"].get(key)
        pred_v = record["pred"].get(key)
        if true_v is None or pred_v is None:
            continue
        y_true.append(float(true_v))
        y_pred.append(float(pred_v))
    return y_true, y_pred


def binary_pairs(records: list[dict[str, Any]], key: str) -> tuple[list[int], list[int]]:
    y_true: list[int] = []
    y_pred: list[int] = []
    for record in records:
        true_v = record["true"].get(key)
        pred_v = record["pred"].get(key)
        if true_v is None or pred_v is None:
            continue
        y_true.append(int(true_v))
        y_pred.append(int(pred_v))
    return y_true, y_pred


def metric_round(value: float | None) -> float | None:
    if value is None:
        return None
    return round(float(value), 6)


def regression_metrics(records: list[dict[str, Any]], key: str, prefix: str) -> dict[str, Any]:
    y_true, y_pred = valid_pairs(records, key)
    if not y_true:
        return {
            f"mae_{prefix}": None,
            f"rmse_{prefix}": None,
            f"r2_{prefix}": None,
            f"valid_samples_{prefix}": 0,
        }
    r2_value = r2_score(y_true, y_pred) if len(set(y_true)) > 1 else None
    return {
        f"mae_{prefix}": metric_round(mean_absolute_error(y_true, y_pred)),
        f"rmse_{prefix}": metric_round(math.sqrt(mean_squared_error(y_true, y_pred))),
        f"r2_{prefix}": metric_round(r2_value),
        f"valid_samples_{prefix}": len(y_true),
    }


def binary_metrics(records: list[dict[str, Any]], key: str, prefix: str) -> dict[str, Any]:
    y_true, y_pred = binary_pairs(records, key)
    if not y_true:
        return {
            f"accuracy_{prefix}": None,
            f"precision_{prefix}": None,
            f"recall_{prefix}": None,
            f"f1_{prefix}": None,
            f"valid_samples_{prefix}": 0,
        }
    return {
        f"accuracy_{prefix}": metric_round(accuracy_score(y_true, y_pred)),
        f"precision_{prefix}": metric_round(precision_score(y_true, y_pred, zero_division=0)),
        f"recall_{prefix}": metric_round(recall_score(y_true, y_pred, zero_division=0)),
        f"f1_{prefix}": metric_round(f1_score(y_true, y_pred, zero_division=0)),
        f"valid_samples_{prefix}": len(y_true),
    }


def multiclass_metrics(records: list[dict[str, Any]], key: str, labels: list[str], prefix: str) -> dict[str, Any]:
    y_true = [str(record["true"][key]) for record in records]
    y_pred = [str(record["pred"][key]) for record in records]
    return {
        f"accuracy_{prefix}": metric_round(accuracy_score(y_true, y_pred)),
        f"macro_f1_{prefix}": metric_round(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        f"valid_samples_{prefix}": len(y_true),
    }


def compute_task_metrics(task_key: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    metrics: dict[str, Any] = {"successful_samples": len(records)}
    if task_key == "task1":
        metrics.update(regression_metrics(records, "target_sbp", "sbp"))
        metrics.update(regression_metrics(records, "target_dbp", "dbp"))
        return metrics
    if task_key == "task2":
        metrics.update(regression_metrics(records, "predicted_glucose", "glucose"))
        metrics.update(binary_metrics(records, "need_insulin_start", "insulin_start"))
        return metrics
    if task_key == "task3":
        metrics.update(regression_metrics(records, "target_bpd", "bpd"))
        metrics.update(regression_metrics(records, "target_hc", "hc"))
        metrics.update(regression_metrics(records, "target_ac", "ac"))
        metrics.update(regression_metrics(records, "target_fl", "fl"))
        return metrics
    if task_key == "task4":
        metrics.update(regression_metrics(records, "target_sd", "sd"))
        metrics.update(regression_metrics(records, "target_pi", "pi"))
        return metrics
    if task_key == "task5":
        metrics.update(multiclass_metrics(records, "ctg_grade", ["I类", "II类", "III类"], "ctg_grade"))
        return metrics
    if task_key == "task6":
        metrics.update(regression_metrics(records, "target_ph", "ph"))
        return metrics
    if task_key == "task7":
        labels = sorted({str(record["true"]["delivery_outcome_type"]) for record in records})
        metrics.update(multiclass_metrics(records, "delivery_outcome_type", labels, "delivery_outcome_type"))
        return metrics
    if task_key == "task8":
        metrics.update(regression_metrics(records, "next_bleeding_amount_ml", "bleeding_ml"))
        return metrics
    if task_key == "task9":
        metrics.update(regression_metrics(records, "apgar_1m", "apgar_1m"))
        return metrics
    if task_key == "task10":
        labels = sorted({str(record["true"]["asphyxia_risk_label"]) for record in records})
        metrics.update(multiclass_metrics(records, "asphyxia_risk_label", labels, "asphyxia_risk_label"))
        return metrics
    if task_key == "task11":
        metrics.update(regression_metrics(records, "next_bilirubin", "bilirubin"))
        return metrics
    if task_key == "task12":
        metrics.update(regression_metrics(records, "target_weight_kg", "weight_kg"))
        metrics.update(regression_metrics(records, "target_length_height_cm", "length_height_cm"))
        metrics.update(regression_metrics(records, "target_head_circumference_cm", "head_circumference_cm"))
        return metrics
    raise ValueError(f"Unsupported task {task_key}")


def compare_metric_dict(base_metrics: dict[str, Any], lora_metrics: dict[str, Any]) -> dict[str, Any]:
    deltas: dict[str, Any] = {}
    for key, base_value in base_metrics.items():
        lora_value = lora_metrics.get(key)
        if isinstance(base_value, (int, float)) and isinstance(lora_value, (int, float)):
            deltas[key] = metric_round(lora_value - base_value)
    return deltas


def build_model_comparison(model_results: dict[str, Any]) -> dict[str, Any]:
    names = list(model_results)
    if len(names) < 2:
        return {}
    baseline_name = names[0]
    baseline = model_results[baseline_name]
    comparison: dict[str, Any] = {"baseline": baseline_name, "models": {}}
    for model_name in names[1:]:
        current = model_results[model_name]
        shared_tasks = sorted(set(baseline["tasks"]) & set(current["tasks"]))
        comparison["models"][model_name] = {}
        for task_key in shared_tasks:
            base_task = baseline["tasks"][task_key]
            current_task = current["tasks"][task_key]
            comparison["models"][model_name][task_key] = {
                "task_name": base_task["task_name"],
                "requested_samples": base_task["requested_samples"],
                "baseline_metrics": base_task["metrics"],
                "model_metrics": current_task["metrics"],
                "delta_model_minus_baseline": compare_metric_dict(base_task["metrics"], current_task["metrics"]),
            }
    return comparison

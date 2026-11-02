"Full-page signal/image models, Zhejiang validation-only selection."

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
)


def metrics(truth, probabilities, task, rule="median"):
    """Legacy development selection metrics; low Apgar here specifically means score < 10."""
    if task not in {"task5", "task9"} or rule not in {"median", "mean"}:
        raise ValueError("Unknown CTG/Apgar task or decision rule")
    truth, probabilities = np.asarray(truth), np.asarray(probabilities)
    expected_classes = 3 if task == "task5" else 11
    if truth.ndim != 1 or len(truth) == 0 or probabilities.shape != (len(truth), expected_classes):
        raise ValueError("Reference labels and class probabilities must have matching nonempty rows")
    if not np.isfinite(probabilities).all() or (probabilities < 0).any():
        raise ValueError("Nonfinite or negative class probabilities")
    if task == "task5":
        prediction = probabilities.argmax(-1)
        return {
            "n": len(truth),
            "macro_f1": float(f1_score(truth, prediction, labels=[0, 1, 2], average="macro", zero_division=0)),
            "accuracy": float(accuracy_score(truth, prediction)),
            "per_class_f1": f1_score(truth, prediction, labels=[0, 1, 2], average=None, zero_division=0).tolist(),
            "confusion": confusion_matrix(truth, prediction, labels=[0, 1, 2]).tolist(),
        }
    prediction = (probabilities.cumsum(-1) < 0.5).sum(-1) if rule == "median" else probabilities @ np.arange(11)
    low = truth < 10
    low_probability = 1 - probabilities[:, 10]
    return {
        "n": len(truth),
        "mae": float(mean_absolute_error(truth, prediction)),
        "r2": float(r2_score(truth, prediction)),
        "prediction_std": float(prediction.std()),
        "low_auc": float(roc_auc_score(low, low_probability)) if len(set(low)) == 2 else None,
        "low_ap": float(average_precision_score(low, low_probability)) if low.any() else None,
        "low_mae": float(mean_absolute_error(truth[low], prediction[low])) if low.any() else None,
        "distinct_predictions": len(np.unique(prediction)),
        "constant10_mae": float(np.abs(truth - 10).mean()),
    }

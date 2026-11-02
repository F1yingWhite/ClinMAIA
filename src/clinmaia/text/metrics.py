import json
import re

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from clinmaia.text.config import SOURCE_LABEL_ALIASES

TASKS = {
    "task8_lactation": (
        ("Hypoglycaemia", "No hypoglycaemia"),
        ("Jaundice", "No jaundice"),
        ("Neonatal feeding problem", "No neonatal feeding problem"),
    ),
    "task8_preterm_gut": (
        ("Preterm infant", "No preterm infant"),
        ("Low-birthweight infant", "No low-birthweight infant"),
        ("Feeding intolerance", "No feeding intolerance"),
        ("Necrotising enterocolitis", "No necrotising enterocolitis"),
    ),
}


def div(a, b):
    return a / b if b else 0.0


def parse_jsonish(value):
    if isinstance(value, (dict, list)):
        return value
    text = str(value or "").strip()
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1].strip()
    candidates = re.findall("```(?:json)?\\s*(.*?)```", text, flags=re.I | re.S)
    match = re.search("[\\{\\[].*[\\}\\]]", text, flags=re.S)
    if match:
        candidates.append(match.group(0))
    candidates.append(text)
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    return None


def flatten(value):
    if isinstance(value, dict):
        for child in value.values():
            yield from flatten(child)
    elif isinstance(value, list):
        for child in value:
            yield from flatten(child)
    elif isinstance(value, str) and value.strip():
        yield value.strip()


def canonical_label(value):
    text = str(value).strip().strip("\"' ,.;:")
    return SOURCE_LABEL_ALIASES.get(text, text)


def parse_set(task, value):
    obj = parse_jsonish(value)
    if obj is None:
        return (None, "not_json")
    strings = [canonical_label(item) for item in flatten(obj)]
    allowed = {label for pair in TASKS[task] for label in pair}
    unknown = sorted(set(strings) - allowed)
    if unknown:
        return (None, "unknown_labels:" + "|".join(unknown[:5]))
    values = set(strings)
    negative_labels = {negative for (_, negative) in TASKS[task]}
    if not values & negative_labels:
        positives = {positive for (positive, _) in TASKS[task]}
        if not values.issubset(positives):
            return (None, "illegal_positive_only_schema")
        return ({positive if positive in values else negative for (positive, negative) in TASKS[task]}, None)
    selected = set()
    for positive, negative in TASKS[task]:
        pos = positive in values
        neg = negative in values
        if pos == neg:
            return (None, "mutual_exclusion_or_missing")
        selected.add(positive if pos else negative)
    if len(values) != len(TASKS[task]):
        return (None, "duplicate_or_extra_standard_labels")
    return (selected, None)


def binary_metrics(gold, scores, threshold=0.5):
    y = np.asarray(gold)
    p = np.asarray(scores, dtype=float)
    if y.ndim != 1 or p.shape != y.shape or (not len(y)):
        raise ValueError("Expected equal, nonempty one-dimensional arrays")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid binary gold or probability")
    if not np.isfinite(threshold):
        raise ValueError("Threshold must be finite")
    predicted = p >= threshold
    positive = y == 1
    tp = int(np.sum(predicted & positive))
    tn = int(np.sum(~predicted & ~positive))
    fp = int(np.sum(predicted & ~positive))
    fn = int(np.sum(~predicted & positive))
    return {
        "n": len(y),
        "positive_n": int(y.sum()),
        "threshold": float(threshold),
        "accuracy": (tp + tn) / len(y),
        "positive_recall": div(tp, tp + fn),
        "macro_f1": (div(2 * tp, 2 * tp + fp + fn) + div(2 * tn, 2 * tn + fp + fn)) / 2,
        "auroc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
        "auprc": float(average_precision_score(y, p)) if y.sum() else None,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def best_macro_threshold(gold, scores):
    (y, p) = (np.asarray(gold), np.asarray(scores, dtype=float))
    binary_metrics(y, p)
    order = np.argsort(-p, kind="mergesort")
    ends = np.flatnonzero(np.r_[p[order][:-1] != p[order][1:], True])
    tp = np.r_[0, np.cumsum(y[order])[ends]]
    fp = np.r_[0, np.cumsum(1 - y[order])[ends]]
    (fn, tn) = (y.sum() - tp, len(y) - y.sum() - fp)
    fpos = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros_like(tp, dtype=float), where=2 * tp + fp + fn != 0)
    fneg = np.divide(2 * tn, 2 * tn + fp + fn, out=np.zeros_like(tn, dtype=float), where=2 * tn + fp + fn != 0)
    thresholds = np.r_[np.nextafter(p.max(), np.inf), p[order][ends]]
    return float(thresholds[np.argmax((fpos + fneg) / 2)])


def decode_mask(mask, dimensions):
    if isinstance(mask, bool) or int(mask) != mask or (not 0 <= int(mask) < 2**dimensions):
        raise ValueError("Invalid label bit mask")
    return [int(mask) >> i & 1 for i in range(dimensions)]


def validate_generated_gold(task, predictions, gold):
    """Check that generated answers and continuous scores refer to the same labels."""
    if len(predictions) != len(gold):
        raise ValueError("Generated and continuous-score populations differ")
    for index, row in enumerate(predictions):
        if isinstance(row.get("target"), (int, float)):
            bits = decode_mask(row["target"], len(TASKS[task]))
        else:
            labels, error = parse_set(task, row.get("gold", row.get("output", row.get("target_text"))))
            if labels is None:
                raise ValueError(f"Invalid gold at row {index}: {error}")
            bits = [int(positive in labels) for positive, _ in TASKS[task]]
        if bits != list(gold[index]):
            raise ValueError(f"Generated and continuous-score gold differ at row {index}")


def generated_metrics(task, gold_sets, prediction_sets):
    labels = [label for pair in TASKS[task] for label in pair]
    (gold_sets, prediction_sets) = (list(gold_sets), list(prediction_sets))
    if len(gold_sets) != len(prediction_sets) or not gold_sets:
        raise ValueError("Expected equal, nonempty generated-label populations")
    per_label = []
    for label in labels:
        tp = sum(label in y and label in p for (y, p) in zip(gold_sets, prediction_sets, strict=True))
        fp = sum(label not in y and label in p for (y, p) in zip(gold_sets, prediction_sets, strict=True))
        fn = sum(label in y and label not in p for (y, p) in zip(gold_sets, prediction_sets, strict=True))
        per_label.append((tp, fp, fn))
    (tp, fp, fn) = np.asarray(per_label).sum(axis=0)
    return {
        "valid_n": len(gold_sets),
        "label_count": len(labels),
        "macro_f1": sum(div(2 * a, 2 * a + b + c) for (a, b, c) in per_label) / len(labels),
        "micro_f1": div(2 * tp, 2 * tp + fp + fn),
        "exact_match": sum(y == p for (y, p) in zip(gold_sets, prediction_sets, strict=True)) / len(gold_sets),
        "sample_jaccard": sum(div(len(y & p), len(y | p)) for (y, p) in zip(gold_sets, prediction_sets, strict=True))
        / len(gold_sets),
    }


def parse_generated_rows(task, rows):
    (gold, predictions, valid, invalid) = ([], [], [], [])
    for i, row in enumerate(rows):
        if "target" in row and isinstance(row["target"], (int, float)):
            bits = decode_mask(row["target"], len(TASKS[task]))
            truth = {pair[0] if bit else pair[1] for (bit, pair) in zip(bits, TASKS[task], strict=True)}
        else:
            value = row.get("gold", row.get("output", row.get("target_text")))
            (truth, error) = parse_set(task, value)
            if truth is None:
                raise ValueError(f"Invalid gold at row {i}: {error}")
        value = row.get("prediction", row.get("pred", row.get("generated_text")))
        (predicted, error) = parse_set(task, value)
        if predicted is None:
            invalid.append({"row": i, "reason": error})
            continue
        gold.append(truth)
        predictions.append(predicted)
        valid.append(i)
    if not valid:
        raise ValueError("No valid generated predictions")
    return (gold, predictions, valid, invalid)


def multilabel_auroc(task, gold, scores, weights=None):
    (y, p) = (np.asarray(gold), np.asarray(scores, dtype=float))
    if y.ndim != 2 or y.shape != p.shape or y.shape[1] != len(TASKS[task]) or (not len(y)):
        raise ValueError("Invalid gold/score dimensions")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid gold or continuous probabilities")
    positive = y.sum(axis=0)
    eligible = (positive > 0) & (positive < len(y))
    if weights is None:
        w = eligible.astype(float) if task == "task8_lactation" else positive.astype(float) * eligible
        if w.sum():
            w /= w.sum()
    else:
        w = np.asarray(weights, dtype=float)
        if w.shape != positive.shape or not np.isfinite(w).all() or (w < 0).any() or (not np.isclose(w.sum(), 1)):
            raise ValueError("Invalid fixed AUROC weights")
        if ((w > 0) & ~eligible).any():
            return {
                "auroc": None,
                "auroc_per_dimension": [
                    float(roc_auc_score(y[:, i], p[:, i])) if ok else None for (i, ok) in enumerate(eligible)
                ],
                "weights": w.tolist(),
            }
    aucs = [float(roc_auc_score(y[:, i], p[:, i])) if ok else None for (i, ok) in enumerate(eligible)]
    return {
        "n": len(y),
        "positive_support": positive.astype(int).tolist(),
        "eligible_dimensions": np.flatnonzero(eligible).tolist(),
        "weights": w.tolist(),
        "auroc_per_dimension": aucs,
        "auroc": float(sum(w[i] * a for (i, a) in enumerate(aucs) if a is not None)) if w.sum() else None,
    }


def bootstrap_intervals(n, statistic, repeats=1000, seed=42, algorithm="randomstate"):
    if n <= 0 or repeats <= 0:
        raise ValueError("Positive sample count and repeats required")
    if algorithm not in ("randomstate", "default_rng"):
        raise ValueError("Unknown random sampler")
    if algorithm == "randomstate":
        sample_indices = np.random.RandomState(seed).randint
    else:
        sample_indices = np.random.default_rng(seed).integers
    values = {}
    for _ in range(repeats):
        indices = sample_indices(0, n, size=n)
        for name, value in statistic(indices).items():
            values.setdefault(name, [])
            if value is not None and np.isfinite(value):
                values[name].append(float(value))
    return {
        name: {
            "lower": float(np.quantile(v, 0.025)) if v else None,
            "upper": float(np.quantile(v, 0.975)) if v else None,
            "valid_replicates": len(v),
            "requested_replicates": repeats,
        }
        for (name, v) in values.items()
    }

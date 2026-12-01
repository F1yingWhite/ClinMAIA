import argparse
import json
from pathlib import Path

import numpy as np

from clinmaia.text.config import BINARY_LABELS, SOURCE_LABEL_ALIASES, TASK_INSTRUCTIONS, resolve_text_task
from clinmaia.text.io import (
    frozen_identity,
    identity,
    index_rows_by_identity,
    read_jsonl,
    select_rows,
    source_record,
    validate_alignment,
    write_json,
)
from clinmaia.text.metrics import (
    TASKS,
    best_macro_threshold,
    binary_metrics,
    bootstrap_intervals,
    decode_mask,
    generated_metrics,
    multilabel_auroc,
    parse_generated_rows,
    parse_set,
    validate_generated_gold,
)


def join_references(rows, references, task, *, allow_subset=False):
    """Join protected labels after inference, matching exact order or stable identity."""
    if allow_subset:
        index_rows_by_identity(rows, label="snapshot", prefer_frozen=True)
        reference_index = index_rows_by_identity(references, label="references", prefer_frozen=True)
        pairs = []
        for row in rows:
            key = identity(row, prefer_frozen=True)
            typed_key = (type(key), key)
            if typed_key not in reference_index:
                raise ValueError(f"Sample {key!r} is missing from protected references")
            pairs.append((row, reference_index[typed_key]))
    else:
        validate_alignment(rows, references)
        pairs = list(zip(rows, references, strict=True))
    result = []
    for index, (row, reference) in enumerate(pairs):
        expected = task
        try:
            source_task = resolve_text_task(reference)
            resolve_text_task(row, expected=task)
            if source_task != expected:
                raise ValueError(f"Expected {expected}, received {source_task}")
        except ValueError as exc:
            raise ValueError(f"Reference task differs at row {index}: {exc}") from exc
        for field in ("input", "instruction"):
            if field in row and field in reference and row[field] != reference[field]:
                raise ValueError(f"Reference {field} differs at row {index}")
        saved_frozen, reference_frozen = frozen_identity(row), frozen_identity(reference)
        if type(saved_frozen) is not type(reference_frozen) or saved_frozen != reference_frozen:
            raise ValueError(f"Reference frozen case identity differs at row {index}")
        answer = reference["output"]
        if task in BINARY_LABELS:
            label = SOURCE_LABEL_ALIASES.get(answer, answer) if isinstance(answer, str) else None
            if label not in BINARY_LABELS[expected]:
                raise ValueError(f"Invalid binary reference at row {index}")
            labels = {"gold_positive": int(label == BINARY_LABELS[expected][0])}
            for field in ("gold", "output", "target_text"):
                if field in row:
                    saved = row[field]
                    saved_label = SOURCE_LABEL_ALIASES.get(saved, saved) if isinstance(saved, str) else None
                    if saved_label != label:
                        raise ValueError(f"Saved {field} differs from the protected reference at row {index}")
            if isinstance(row.get("target"), (int, float)) and row["target"] != labels["gold_positive"]:
                raise ValueError(f"Saved numeric target differs from the protected reference at row {index}")
        else:
            selected, error = parse_set(expected, answer)
            if selected is None:
                raise ValueError(f"Invalid multilabel reference at row {index}: {error}")
            labels = {"gold_mask": sum(1 << bit for bit, pair in enumerate(TASKS[expected]) if pair[0] in selected)}
            for field in ("gold", "output", "target_text"):
                if field in row:
                    saved, error = parse_set(expected, row[field])
                    if saved is None or saved != selected:
                        raise ValueError(f"Saved {field} differs from the protected reference at row {index}: {error}")
            if isinstance(row.get("target"), (int, float)):
                saved = decode_mask(row["target"], len(TASKS[expected]))
                reference_bits = decode_mask(labels["gold_mask"], len(TASKS[expected]))
                if saved != reference_bits:
                    raise ValueError(f"Saved numeric target differs from the protected reference at row {index}")
        if any(key in row and row[key] != value for key, value in labels.items()):
            raise ValueError(f"Saved labels differ from the protected reference at row {index}")
        result.append({**row, **labels, "gold": answer})
    return result


def main():
    parser = argparse.ArgumentParser(description="Score frozen text predictions and continuous scores.")
    parser.add_argument("--task", required=True, choices=TASK_INSTRUCTIONS)
    parser.add_argument("--scores", required=True, type=Path)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument(
        "--references",
        type=Path,
        help="Protected references in identical case order, with task, idx/original_idx and output",
    )
    parser.add_argument("--indices", type=Path)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument(
        "--best-threshold", action="store_true", help="Choose Macro-F1 threshold on the supplied evaluation cohort"
    )
    parser.add_argument("--bootstrap", type=int, default=0)
    parser.add_argument("--development", action="store_true", help="Declare a development cohort for threshold search")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sampler", choices=["randomstate", "default_rng"], default="randomstate")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.best_threshold and not args.development:
        parser.error("Threshold search requires --development; fixed evaluation uses --threshold")
    if args.bootstrap < 0:
        parser.error("--bootstrap must be nonnegative")
    indices = json.loads(args.indices.read_text(encoding="utf-8")) if args.indices else None
    rows = select_rows(read_jsonl(args.scores), indices)
    validate_alignment(rows, rows)
    for index, row in enumerate(rows):
        try:
            resolve_text_task(row, expected=args.task)
        except ValueError as exc:
            raise ValueError(f"Score task differs at row {index}: {exc}") from exc
    result = {"schema_version": "text_evaluation_v2", "task": args.task, "score_source": source_record(args.scores)}
    references = select_rows(read_jsonl(args.references), indices) if args.references else None
    if references is not None:
        rows = join_references(rows, references, args.task)
        result["reference_source"] = source_record(args.references)
    elif any(("gold_positive" if args.task in BINARY_LABELS else "gold_mask") not in row for row in rows):
        parser.error("Input-only inference outputs require --references during evaluation")
    if args.task in BINARY_LABELS:
        y = np.asarray([r["gold_positive"] for r in rows])
        p = np.asarray([r["positive_score"] for r in rows], dtype=float)
        threshold = best_macro_threshold(y, p) if args.best_threshold else args.threshold
        result.update(binary_metrics(y, p, threshold))
        result["threshold_policy"] = "evaluation_Macro-F1_search" if args.best_threshold else "supplied_fixed_threshold"
        if args.bootstrap:
            keys = ["accuracy", "positive_recall", "macro_f1", "auroc", "auprc"]
            result["ci"] = bootstrap_intervals(
                len(y),
                lambda ix: {k: v for (k, v) in binary_metrics(y[ix], p[ix], threshold).items() if k in keys},
                args.bootstrap,
                args.seed,
                args.sampler,
            )
    else:
        if not args.predictions:
            parser.error("Multilabel evaluation requires frozen generated predictions and continuous scores")
        predictions = select_rows(read_jsonl(args.predictions), indices)
        for index, row in enumerate(predictions):
            try:
                resolve_text_task(row, expected=args.task)
            except ValueError as exc:
                raise ValueError(f"Prediction task differs at row {index}: {exc}") from exc
        if references is not None:
            predictions = join_references(predictions, references, args.task)
        validate_alignment(rows, predictions)
        dims = len(TASKS[args.task])
        y = np.asarray([decode_mask(r["gold_mask"], dims) for r in rows])
        p = np.asarray([r["positive_scores"] for r in rows], dtype=float)
        validate_generated_gold(args.task, predictions, y)
        (gold, pred, valid, invalid) = parse_generated_rows(args.task, predictions)
        result["generated"] = {
            **generated_metrics(args.task, gold, pred),
            "n": len(rows),
            "parse_rate": len(valid) / len(rows),
            "invalid_rows": invalid,
            "metric_population": "valid_generated_predictions",
        }
        result["continuous"] = multilabel_auroc(args.task, y, p)
        result["prediction_source"] = source_record(args.predictions)
        if args.bootstrap:
            result["ci_generated"] = bootstrap_intervals(
                len(valid),
                lambda ix: {
                    k: v
                    for (k, v) in generated_metrics(args.task, [gold[i] for i in ix], [pred[i] for i in ix]).items()
                    if k not in ["valid_n", "label_count"]
                },
                args.bootstrap,
                args.seed,
                args.sampler,
            )
            weights = result["continuous"]["weights"]
            result["ci_auroc"] = (
                bootstrap_intervals(
                    len(y),
                    lambda ix: {"auroc": multilabel_auroc(args.task, y[ix], p[ix], weights)["auroc"]},
                    args.bootstrap,
                    args.seed,
                    args.sampler,
                )
                if sum(weights)
                else None
            )
    write_json(args.out, result)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()

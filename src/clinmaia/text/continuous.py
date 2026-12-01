import argparse
import json
from pathlib import Path

import numpy as np

from clinmaia.text.config import BINARY_LABELS, resolve_text_task
from clinmaia.text.evaluation import join_references
from clinmaia.text.io import identity, read_jsonl, source_record, write_json
from clinmaia.text.metrics import best_macro_threshold, binary_metrics


def _snapshot_case_id(row):
    return identity(row, prefer_frozen=True)


def evaluate_snapshots(snapshots, threshold=0.5, common_only=False, choose_threshold=False):
    if len(snapshots) < 2:
        raise ValueError("At least two time points required")
    (lookup, gold) = ({}, {})
    for point, rows in snapshots.items():
        indexed = {}
        for row in rows:
            try:
                identifier = _snapshot_case_id(row)
            except ValueError as exc:
                raise ValueError(f"Missing or duplicate frozen case ID at {point}") from exc
            if identifier in indexed:
                raise ValueError(f"Missing or duplicate frozen case ID at {point}")
            y = int(row["gold_positive"])
            if y not in [0, 1] or (identifier in gold and gold[identifier] != y):
                raise ValueError(f"Gold changes across time points for {identifier}")
            gold[identifier] = y
            indexed[identifier] = row
        lookup[point] = indexed
    common = set.intersection(*(set(v) for v in lookup.values()))
    if common_only and (not common):
        raise ValueError("No common cases")
    result = []
    for point, indexed in lookup.items():
        identifiers = [identifier for identifier in indexed if not common_only or identifier in common]
        y = np.asarray([gold[i] for i in identifiers])
        scores = np.asarray([indexed[i]["positive_score"] for i in identifiers], dtype=float)
        cutoff = best_macro_threshold(y, scores) if choose_threshold else threshold
        result.append(
            {
                "timepoint": point,
                **binary_metrics(y, scores, cutoff),
                "cohort_policy": "common_frozen_cases" if common_only else "available_at_each_timepoint",
                "threshold_policy": "evaluation_Macro-F1_search" if choose_threshold else "fixed",
            }
        )
    return {"common_case_n": len(common), "timepoints": result}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=BINARY_LABELS, required=True)
    parser.add_argument(
        "--manifest", type=Path, required=True, help="JSON mapping ordered time point names to score JSONL paths"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--references", type=Path, help="Protected binary references aligned to each complete score snapshot"
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--common-only", action="store_true")
    parser.add_argument("--best-threshold", action="store_true")
    parser.add_argument("--development", action="store_true", help="Declare a development cohort for threshold search")
    args = parser.parse_args()
    if args.best_threshold and not args.development:
        parser.error("Threshold search requires --development; fixed evaluation uses --threshold")
    files = json.loads(args.manifest.read_text(encoding="utf-8"))
    files = {name: (args.manifest.parent / path).resolve() for (name, path) in files.items()}
    snapshots = {name: read_jsonl(path) for name, path in files.items()}
    for point, rows in snapshots.items():
        for index, row in enumerate(rows):
            try:
                resolve_text_task(row, expected=args.task)
            except ValueError as exc:
                raise ValueError(f"Snapshot task differs at {point}, row {index}: {exc}") from exc
    if args.references:
        references = read_jsonl(args.references)
        snapshots = {
            name: join_references(rows, references, args.task, allow_subset=True) for name, rows in snapshots.items()
        }
    elif any("gold_positive" not in row for rows in snapshots.values() for row in rows):
        parser.error("Input-only score snapshots require --references during evaluation")
    result = evaluate_snapshots(
        snapshots,
        args.threshold,
        args.common_only,
        args.best_threshold,
    )
    result["task"] = args.task
    result["sources"] = {name: source_record(path) for (name, path) in files.items()}
    if args.references:
        result["reference_source"] = source_record(args.references)
    write_json(args.out, result)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()

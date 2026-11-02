import argparse
import json
from pathlib import Path

from clinmaia.text.config import ROOT
from clinmaia.text.continuous import evaluate_snapshots
from clinmaia.text.io import read_jsonl, write_json
from clinmaia.text.metrics import (
    binary_metrics,
    decode_mask,
    generated_metrics,
    multilabel_auroc,
    parse_generated_rows,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/demo_metrics.json"))
    args = parser.parse_args()
    root = ROOT / "examples" / "text"
    rows = read_jsonl(root / "binary_scores.jsonl")
    result = {
        "data_type": "synthetic_examples",
        "binary": binary_metrics([r["gold_positive"] for r in rows], [r["positive_score"] for r in rows]),
    }
    for task, stem, dims in [("task8_lactation", "task81", 3), ("task8_preterm_gut", "task82", 4)]:
        scores = read_jsonl(root / (stem + "_scores.jsonl"))
        predictions = read_jsonl(root / (stem + "_predictions.jsonl"))
        (gold, pred, valid, invalid) = parse_generated_rows(task, predictions)
        result[task] = {
            "generated": generated_metrics(task, gold, pred),
            "continuous": multilabel_auroc(
                task, [decode_mask(r["gold_mask"], dims) for r in scores], [r["positive_scores"] for r in scores]
            ),
        }
    snapshots = {"early": rows, "late": read_jsonl(root / "binary_scores_late.jsonl")}
    result["continuous"] = evaluate_snapshots(snapshots, common_only=True)
    write_json(args.out, result)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()

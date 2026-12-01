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


def _examples_text_dir() -> Path:
    checkout_dir = ROOT / "examples" / "text"
    if checkout_dir.is_dir():
        return checkout_dir
    packaged_dir = Path(__file__).resolve().parents[1] / "_examples" / "text"
    if packaged_dir.is_dir():
        return packaged_dir
    raise FileNotFoundError(f"Could not find text demo examples in {checkout_dir} or {packaged_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/demo_metrics.json"))
    args = parser.parse_args()
    root = _examples_text_dir()
    rows = read_jsonl(root / "binary_scores.jsonl")
    result = {
        "data_type": "synthetic_examples",
        "binary": binary_metrics([r["gold_positive"] for r in rows], [r["positive_score"] for r in rows]),
    }
    for task, stem, dims in [("M5-05", "M5-05", 3), ("M5-06", "M5-06", 4)]:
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

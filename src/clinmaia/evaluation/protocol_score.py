"""Score S3 protocol outputs against separate references, one partition at a time."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from clinmaia.clinical.general_obstetrics import LEGACY_PROFILE, PROFILE, validate_protocol, write_json
from clinmaia.data.builders.protocol_review import unique_index
from clinmaia.data.general_obstetrics import iter_s3_protocol_inputs
from clinmaia.evaluation.study_metrics import parse_output


def metrics(cases, catalogue):
    per_label = {}
    exact = 0
    sample_f1 = 0.0
    for truth, prediction in cases:
        if prediction is not None:
            exact += set(truth) == set(prediction)
            denominator = len(truth) + len(prediction)
            sample_f1 += 2 * len(set(truth) & set(prediction)) / denominator if denominator else 1.0
    total = {"tp": 0, "fp": 0, "fn": 0}
    for label in catalogue:
        tp = fp = fn = support = 0
        for truth, prediction in cases:
            positive = label in truth
            selected = prediction is not None and label in prediction
            support += positive
            tp += positive and selected
            fp += not positive and selected
            fn += positive and not selected
        total["tp"] += tp
        total["fp"] += fp
        total["fn"] += fn
        per_label[str(label)] = {
            "support": support,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / support if support else None,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        }
    denominator = 2 * total["tp"] + total["fp"] + total["fn"]
    active = [r["f1"] for r in per_label.values() if r["f1"] is not None]
    return {
        "scored_rows": len(cases),
        "exact_match": exact / len(cases) if cases else None,
        "sample_f1": sample_f1 / len(cases) if cases else None,
        "micro_f1": 2 * total["tp"] / denominator if denominator else None,
        "macro_f1_supported_or_predicted_labels": sum(active) / len(active) if active else None,
        "per_label": per_label,
    }


def score(root, split, predictions_file, references_file, *, profile=PROFILE):
    protocol = json.loads((root / "PROTOCOL.json").read_text())
    validate_protocol(protocol, profile=profile)
    predictions = unique_index(predictions_file, ("sample_id",))
    references = unique_index(references_file, ("sample_id",))
    seen, groups, coverage = set(), defaultdict(list), defaultdict(Counter)
    for row in iter_s3_protocol_inputs(root, split, profile=profile):
        meta = row["metadata"]
        key = (meta["sample_id"],)
        seen.add(key)
        group = f"{meta['task_type']}/{meta['task_id']}"
        cov = coverage[group]
        cov["input_rows"] += 1
        reference = references[key]
        if (
            reference["split"] != split
            or reference["task_type"] != meta["task_type"]
            or reference["task_id"] != meta["task_id"]
        ):
            raise ValueError("Reference belongs to another task or partition")
        try:
            record = predictions[key]
            if record["status"] != "completed" or record["finish_reason"] != "stop":
                raise ValueError("Model response did not complete")
            prediction = parse_output(record["output"], meta["task_type"], meta["task_id"], protocol)
            cov["valid_outputs"] += 1
        except (KeyError, ValueError, TypeError):
            prediction = None
            cov["missing_or_invalid_outputs"] += 1
        answer = reference["answer"]
        if answer is None:
            cov["unlabelled_rows"] += 1
            continue
        truth = parse_output(json.dumps(answer, ensure_ascii=False), meta["task_type"], meta["task_id"], protocol)
        if meta["task_type"] == "prediction":
            truth = [truth]
            prediction = [prediction] if prediction is not None else None
        groups[group].append((truth, prediction))
    if not predictions.keys() <= seen:
        raise ValueError("Predictions contain samples outside the selected partition")
    result = {}
    for group, cov in coverage.items():
        kind = group.split("/")[0]
        catalogue = (
            [False, True]
            if kind == "prediction"
            else (protocol["diagnosis_labels"] if kind == "diagnosis" else [t["task_name"] for t in protocol["tools"]])
        )
        result[group] = {
            **dict(cov),
            "parse_rate": cov["valid_outputs"] / cov["input_rows"],
            **metrics(groups[group], catalogue),
        }
    return {
        "split": split,
        "protocol_profile": profile,
        "protocol_version": protocol["protocol_version"],
        "scoring_interface_version": "clinmaia-protocol-scoring-v2.0.0",
        "groups": result,
        "invalid_outputs_remain_in_scored_denominators": True,
        "unlabelled_rows_excluded_from_label_metrics": True,
        "macro_policy": "Labels with neither gold nor predicted positives have undefined F1 and are excluded from macro; per-label support is reported",
        "test_and_hva_must_be_reported_separately": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--protocol-profile", choices=[PROFILE, LEGACY_PROFILE], default=PROFILE)
    parser.add_argument("--split", choices=("val", "test", "hva100"), required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Do not overwrite existing scores")
    result = score(args.root, args.split, args.predictions, args.references, profile=args.protocol_profile)
    write_json(args.output, result)


if __name__ == "__main__":
    main()

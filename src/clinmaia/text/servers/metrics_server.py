from typing import Any, cast

from clinmaia.text.metrics import (
    binary_metrics,
    generated_metrics,
    multilabel_auroc,
    parse_generated_rows,
    validate_generated_gold,
)
from clinmaia.text.servers.base import serve


def binary(gold: list[int], scores: list[float], threshold: float = 0.5) -> dict[Any, Any]:
    return cast(dict[Any, Any], binary_metrics(gold, scores, threshold))


def multilabel(task: str, prediction_rows: list[dict], gold: list[list[int]], scores: list[list[float]]) -> dict:
    validate_generated_gold(task, prediction_rows, gold)
    (truth, predicted, valid, invalid) = parse_generated_rows(task, prediction_rows)
    return {
        "generated": generated_metrics(task, truth, predicted),
        "continuous": multilabel_auroc(task, gold, scores),
        "valid_prediction_indices": valid,
        "invalid_rows": invalid,
        "metric_population": "valid_generated_predictions",
    }


def main():
    serve("Maternal text metrics", [binary, multilabel])


if __name__ == "__main__":
    main()

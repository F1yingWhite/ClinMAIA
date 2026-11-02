"""Value-only encoder contexts and the required development-cache manifest.

This module does not run an encoder. Cache writers must keep the exact rows and
reviewed source ledger in ``dataset_manifests`` beside their tensor arrays.
"""

import torch

from .timeseries_data import dataset_manifest, validate_history


def contexts(rows: list[dict], task: str) -> torch.Tensor:
    """Right-align observed values; missing padding is NaN, never a zero reading."""
    validate_history(rows, task)
    value_field = "bleeding_ml" if task == "M4-07" else "value"
    length = max(len(row["input"]["history"]) for row in rows)
    result = torch.full((len(rows), length), float("nan"))
    for row_index, row in enumerate(rows):
        values = torch.tensor([event[value_field] for event in row["input"]["history"]])
        result[row_index, -len(values) :] = values
    return result


def cache_manifests(train_rows, validation_rows, task, train_sources, validation_sources) -> dict:
    """Bind disjoint development splits to their reviewed source ledgers."""
    from .timeseries_data import require_disjoint_patients, require_internal_rows

    require_internal_rows(train_rows, "train", task)
    require_internal_rows(validation_rows, "validation", task)
    require_disjoint_patients(train_rows, validation_rows)
    return {
        "train": dataset_manifest(train_rows, task, train_sources),
        "validation": dataset_manifest(validation_rows, task, validation_sources),
    }


def require_context_rows(context: torch.Tensor, rows: list[dict], task: str) -> None:
    """Check raw cached values against their exact ordered historical source rows."""
    validate_history(rows, task)
    if not isinstance(context, torch.Tensor) or context.ndim != 2 or len(context) != len(rows):
        raise ValueError("Cached context must be a row-aligned two-dimensional tensor")
    if not torch.is_floating_point(context):
        raise ValueError("Cached context must preserve missing left padding as NaN")
    value_field = "bleeding_ml" if task == "M4-07" else "value"
    for row_index, row in enumerate(rows):
        history = row["input"]["history"]
        if context.shape[1] < len(history):
            raise ValueError(f"Cached context truncates observed history at row {row_index}")
        values = torch.tensor([event[value_field] for event in history], dtype=context.dtype, device=context.device)
        if not torch.equal(context[row_index, -len(history) :], values):
            raise ValueError(f"Cached context values or ordering differ at row {row_index}")
        if not torch.isnan(context[row_index, : -len(history)]).all():
            raise ValueError(f"Cached context has nonmissing left padding at row {row_index}")

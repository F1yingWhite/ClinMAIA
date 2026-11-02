"""Causal assistant-token supervision counts shared by SFT batching."""

from __future__ import annotations

from typing import Any


def supervised_token_count(batch: dict[str, Any]) -> int:
    """Require a causal target on every row; never replace missing supervision."""
    labels = batch.get("labels")
    if labels is None or labels.ndim != 2:
        raise ValueError("Training requires a two-dimensional labels tensor")
    # Causal LM loss shifts away the first label. A label only at position zero
    # therefore cannot make an otherwise empty target trainable.
    active = labels[:, 1:].ne(-100).any(dim=1)
    if not bool(active.all()):
        positions = (~active).nonzero(as_tuple=False).view(-1).tolist()
        raise ValueError(f"No supervised completion tokens remain after truncation/masking at batch rows {positions}")
    return int(labels.ne(-100).sum().item())

"""Pack reviewed bilirubin histories with known age and forecast conditions."""

import math

import numpy as np
import torch

from .timeseries_data import validate_history

AXES = ["measurement", "report_axis", "source_lab_clock_unverified"]


def pack(rows: list[dict]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Continuous horizon features; targets remain outside the 19 input channels."""
    validate_history(rows, "M5-04")
    n = len(rows)
    length = max(len(r["input"]["history"]) for r in rows) + 1
    x = np.zeros((n, length, 19), np.float32)
    mask = np.zeros((n, length), bool)
    sc = []
    for i, r in enumerate(rows):
        inp = r["input"]
        hs = inp["history"]
        scale = max(1, hs[-1]["value"])
        sc.append(scale)
        age = np.array(inp["index_age_hours"]) / 672
        view = inp["forecast_view"]
        planned = inp["planned_horizon_hours"]
        horizon = planned or (48 if view == "next_48h" else 168)
        for j, h in enumerate(hs):
            tm = (h["time_lower_hours"] + h["time_upper_hours"]) / 2
            x[i, j, :11] = [
                h["value"] / 200,
                np.log1p(h["value"]) / 6,
                h["value"] / scale,
                tm / 168,
                (h["time_upper_hours"] - h["time_lower_hours"]) / 24,
                *age,
                math.sin(tm / 24),
                math.cos(tm / 24),
                math.sin(tm / 168),
                math.cos(tm / 168),
            ]
            mask[i, j] = True
        j = len(hs)
        x[i, j, 5:7] = age
        x[i, j, 11] = 1
        mask[i, j] = True
        x[i, : j + 1, 12:] = query_conditions(inp, horizon, planned, scale, len(hs))
    return (
        torch.tensor(x),
        torch.tensor(mask),
        torch.tensor(sc, dtype=torch.float32),
        torch.tensor([r["target"] for r in rows], dtype=torch.float32),
    )


def query_conditions(inputs: dict, horizon: float, planned: float | None, scale: float, count: int) -> list[float]:
    """Known horizon, current scale and observed clock provenance only."""
    return [
        horizon / 168,
        math.log1p(horizon) / 6,
        float(planned is not None),
        scale / 200,
        math.log1p(scale) / 6,
        AXES.index(inputs["time_axis_kind"]) / 2,
        count / 64,
    ]

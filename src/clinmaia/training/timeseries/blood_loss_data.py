"""Pack reviewed blood-loss histories in mL at the fixed prediction anchor."""

import math

import numpy as np
import torch

from .timeseries_data import validate_history


def observation_features(observation: dict, scale: float) -> list[float]:
    value = observation["bleeding_ml"]
    hours = -observation["hours_before_index"]
    return [
        value / 100,
        np.log1p(value) / 6,
        value / scale,
        hours / 24,
        math.sin(hours),
        math.cos(hours),
        math.sin(hours / 24),
        math.cos(hours / 24),
        float(value == 0),
    ]


def pack(rows: list[dict], channels: dict[str, int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Left-align observed events and put the anchor query at the last column.

    Scale is the mean of the last value and the history mean, floored at 1 mL.
    Channel code zero leaves the historical unknown-channel representation empty.
    The target remains a separate tensor and never enters the 19 input features.
    """
    validate_history(rows, "M4-07")
    if any(not isinstance(code, int) or not 0 <= code <= 8 for code in channels.values()):
        raise ValueError("M4-07 channel codes must be integers in [0, 8]")
    length = max(len(row["input"]["history"]) for row in rows) + 1
    features = np.zeros((len(rows), length, 19), np.float32)
    mask = np.zeros((len(rows), length), bool)
    scales = []
    for row_index, row in enumerate(rows):
        history = row["input"]["history"]
        values = [observation["bleeding_ml"] for observation in history]
        scale = max(1, (values[-1] + np.mean(values)) / 2)
        scales.append(scale)
        for event_index, observation in enumerate(history):
            features[row_index, event_index, :9] = observation_features(observation, scale)
            mask[row_index, event_index] = True
        features[row_index, -1, 9] = 1
        mask[row_index, -1] = True
        channel = channels.get(row["input"]["channel"], 0)
        if channel:
            features[row_index, :, 10 + channel] = 1
    return (
        torch.tensor(features),
        torch.tensor(mask),
        torch.tensor(scales, dtype=torch.float32),
        torch.tensor([row["target"] for row in rows], dtype=torch.float32),
    )

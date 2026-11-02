"""Four-channel CTG preprocessing and the final temporal pH expert."""

from __future__ import annotations

import warnings
from concurrent.futures import ThreadPoolExecutor
from typing import cast

import numpy as np
import torch
from torch import nn

from . import io


class TemporalPHModel(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for input_channels, output_channels, dilation in [(4, 16, 1), (16, 24, 4), (24, 32, 16)]:
            layers.extend(
                [
                    nn.Conv1d(input_channels, output_channels, 7, stride=2, padding=3 * dilation, dilation=dilation),
                    nn.GroupNorm(4, output_channels),
                    nn.GELU(),
                ]
            )
        self.encoder = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Linear(96, 32), nn.GELU(), nn.Dropout(0.2), nn.Linear(32, 1))
        output = cast(nn.Linear, self.head[-1])
        nn.init.zeros_(output.weight)
        nn.init.zeros_(output.bias)

    def forward(self, sequences):
        encoded = self.encoder(sequences)
        pooled = torch.cat([encoded.mean(-1), encoded.amax(-1), encoded[:, :, -1]], 1)
        return 7.3 + 0.3 * torch.tanh(self.head(pooled).squeeze(-1))


def aggregate_channel(values, sampling_hz, *, fetal_heart_rate):
    """Return the final 1,200 three-second bins and their original validity mask."""
    values = np.asarray(values, dtype=float).copy()
    if values.ndim != 1:
        raise ValueError("Each CTG signal channel must be one-dimensional")
    lower, upper = (50, 240) if fetal_heart_rate else (0, 120)
    values[(values < lower) | (values > upper)] = np.nan
    bin_width = max(1, round(3 * sampling_hz))
    bin_count = len(values) // bin_width
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        binned = np.nanmedian(values[: bin_count * bin_width].reshape(bin_count, bin_width), axis=1)
    valid_indices = np.flatnonzero(np.isfinite(binned))
    validity = np.isfinite(binned).astype(float)
    if len(valid_indices):
        binned = np.interp(np.arange(bin_count), valid_indices, binned[valid_indices])
    else:
        binned = np.full(max(bin_count, 1), 140.0 if fetal_heart_rate else 0.0)
        validity = np.zeros(len(binned))
    binned, validity = (binned[-1200:], validity[-1200:])
    padding = 1200 - len(binned)
    if padding:
        binned = np.pad(binned, (padding, 0), mode="edge")
        validity = np.pad(validity, (padding, 0))
    normalized = (binned - 140) / 30 if fetal_heart_rate else (binned - np.median(binned)) / max(np.std(binned), 10)
    return (np.clip(normalized, -5, 5), validity)


def sequence(path):
    path = io.resolve_signal_path(path)
    with np.load(path, allow_pickle=False) as source:
        if not {"sampling_hz", "fhr", "toco"}.issubset(source.files):
            raise ValueError(f"CTG source lacks sampling_hz/fhr/toco arrays: {path}")
        sampling_hz = float(source["sampling_hz"])
        if not np.isfinite(sampling_hz) or sampling_hz <= 0:
            raise ValueError(f"CTG sampling_hz must be finite and positive: {path}")
        channels = [np.asarray(source[name], dtype=float) for name in ("fhr", "toco")]
    normalized, masks = ([], [])
    for channel_index, values in enumerate(channels):
        signal, valid = aggregate_channel(values, sampling_hz, fetal_heart_rate=channel_index == 0)
        normalized.append(signal)
        masks.append(valid)
    return np.asarray(normalized + masks, dtype=np.float32)


def extract_sequences(paths):
    if not paths:
        raise ValueError("Cannot extract an empty CTG sequence collection")
    with ThreadPoolExecutor(4) as pool:
        return np.asarray(list(pool.map(sequence, paths)))


def fit_temporal_expert(sequences, targets, query_sequences, decay, seed):
    """Fit the fixed 100-epoch schedule on the supplied training fold."""
    if (
        sequences.ndim != 3
        or sequences.shape[1:] != (4, 1200)
        or query_sequences.ndim != 3
        or (query_sequences.shape[1:] != (4, 1200))
    ):
        raise ValueError("The temporal pH model requires four channels and 1,200 bins")
    if len(sequences) != len(targets) or not len(targets) or (not np.isfinite(targets).all()) or np.any(targets == 0):
        raise ValueError("Temporal training labels must match the sequence rows and be finite/nonzero")
    device = io.device()
    if device.startswith("cuda") and (not torch.cuda.is_available()):
        raise RuntimeError(f"Requested temporal device is unavailable: {device}")
    torch.manual_seed(seed)
    random = np.random.default_rng(seed)
    model = TemporalPHModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005, weight_decay=decay)
    train_sequences = torch.as_tensor(sequences, device=device)
    targets = torch.as_tensor(targets, dtype=torch.float32, device=device)
    query_sequences = torch.as_tensor(query_sequences, device=device)
    for _epoch in range(1, 101):
        model.train()
        batches = np.array_split(random.permutation(len(targets)), max(1, int(np.ceil(len(targets) / 64))))
        for indices in batches:
            batch = train_sequences[indices].clone()
            # Perturb values only; the observed validity masks are not augmented.
            batch[:, :2] += torch.randn_like(batch[:, :2]) * 0.015
            predictions = model(batch)
            weights = 0.5 + 0.5 * 7.3 / targets[indices].abs()
            loss = ((predictions - targets[indices]).abs() * weights).mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
    model.eval()
    with torch.no_grad():
        predictions = model(query_sequences).cpu().numpy().astype(float)
    return predictions, {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}

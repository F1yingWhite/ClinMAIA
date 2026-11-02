"""Continuous-time bilirubin forecasts with a positive residual around the last observation."""

import math
from typing import cast

import torch
from torch import nn

from .temporal_attention import TimeBlock


class Model(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.embed = nn.Linear(10, d)
        self.condition = nn.Linear(7, d)
        self.blocks = nn.ModuleList([TimeBlock(d), TimeBlock(d)])
        self.head = nn.Sequential(nn.RMSNorm(d), nn.Linear(d, 1))
        output = cast(nn.Linear, self.head[-1])
        nn.init.zeros_(output.weight)
        nn.init.zeros_(output.bias)

    def clinical_features(self, x, mask, scale):
        """Return past-event features and known query conditions; clock unit is days."""
        idx = mask.sum(1) - 1
        batch = torch.arange(len(x), device=x.device)
        query = x[batch, idx]
        clock = x[:, :, 3] * 7  # days relative to anchor, supplied before forecast
        # Log ratios remove patient level while the known last level remains in conditioning.
        rel = torch.log(x[:, :, 2].clamp_min(0.005))
        age = x[:, :, 5:7] * 28
        features = torch.stack(
            [
                rel,
                rel.square().clamp_max(25) / 5,
                torch.sign(clock) * torch.log1p(abs(clock)),
                x[:, :, 4],
                torch.log1p(age[:, :, 0].clamp_min(0)) / 4,
                torch.log1p(age[:, :, 1].clamp_min(0)) / 4,
                x[:, :, 11],
                x[:, :, 14],
                x[:, :, 12],
                x[:, :, 13],
            ],
            -1,
        )
        condition = torch.stack(
            [
                torch.log1p(scale) / 6,
                scale / 200,
                query[:, 12],
                query[:, 13],
                query[:, 14],
                torch.log1p(query[:, 5].clamp_min(0) * 28) / 4,
                torch.log1p(query[:, 6].clamp_min(0) * 28) / 4,
            ],
            -1,
        )
        return features, condition, query, clock, batch, idx

    def forward(self, x, mask, scale):
        features, condition, query, clock, batch, idx = self.clinical_features(x, mask, scale)
        # No center, patient ID, TSB/TcB indicator, or clock-source categorical shortcut.
        z = self.embed(features) + self.condition(condition)[:, None]
        time = clock.clone()
        time[batch, idx] = query[:, 12] * 7 * query[:, 14]
        for block in self.blocks:
            z = block(z, mask, time)
        residual = self.head(z[batch, idx]).squeeze(-1)
        # Fixed known horizon only; next-observed views use their declared upper bound.
        horizon_scale = torch.log1p(query[:, 12] * 168) / math.log(169)
        return scale * torch.exp(2 * horizon_scale * torch.tanh(residual))


def predict(m, data):
    m.eval()
    x, mask, scale, y = data
    with torch.no_grad():
        return (
            torch.cat([m(x[i : i + 128], mask[i : i + 128], scale[i : i + 128]) for i in range(0, len(x), 128)])
            .cpu()
            .numpy()
        )

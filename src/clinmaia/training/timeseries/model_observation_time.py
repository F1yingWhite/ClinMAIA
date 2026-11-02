"Warm clinical predictor with learned observation timing and continuous correction."

from typing import cast

import torch
from torch import nn

from .bilirubin_model import Model as Clinical504
from .blood_loss_model import Model as Clinical407
from .timeseries_data import validate_task


def normalize_prior(prior: torch.Tensor) -> torch.Tensor:
    """Keep encoder coordinates and log-scale nonnegative forecast coordinates."""
    return torch.cat([prior[:, :512], torch.log1p(prior[:, 512:].clamp_min(0)) / 6], -1)


def future_features(lag: torch.Tensor, age: torch.Tensor) -> torch.Tensor:
    """Lag is in hours; the clinical head's age is in days."""
    return torch.stack([torch.log1p(lag) / 6, torch.log1p((age + lag / 24).clamp_min(0)) / 4], -1)


def observed_summary(x: torch.Tensor, mask: torch.Tensor, task: str):
    role = x[:, :, 9] if task == "M4-07" else x[:, :, 11]
    valid = mask & (role == 0)
    count = valid.sum(1)
    summary = (x * valid[:, :, None]).sum(1) / count.clamp_min(1)[:, None]
    return count, summary


class Model(nn.Module):
    def __init__(self, task, d=32, prior_dim=525):
        super().__init__()
        validate_task(task)
        self.task = task
        self.correction_scale = 1.0
        self.freeze_clinical = False
        self.clinical = Clinical407(d) if task == "M4-07" else Clinical504(d)
        self.calibration = nn.Sequential(
            nn.LayerNorm(512), nn.Linear(512, 64), nn.SiLU(), nn.Dropout(0.1), nn.Linear(64, 2)
        )
        self.lag_head = nn.Sequential(
            nn.RMSNorm(prior_dim + 12), nn.Linear(prior_dim + 12, 64), nn.SiLU(), nn.Linear(64, 1)
        )
        self.prior = nn.Sequential(
            nn.RMSNorm(prior_dim + 14), nn.Linear(prior_dim + 14, 64), nn.SiLU(), nn.Linear(64, 1)
        )
        prior_output = cast(nn.Linear, self.prior[-1])
        calibration_output = cast(nn.Linear, self.calibration[-1])
        nn.init.zeros_(prior_output.weight)
        nn.init.zeros_(prior_output.bias)
        nn.init.zeros_(calibration_output.weight)
        nn.init.zeros_(calibration_output.bias)

    def initialize_clinical(self, state, kind, freeze):
        if self.task == "M4-07":
            self.clinical.load_state_dict(
                {k.removeprefix("temporal."): v for k, v in state.items() if k.startswith("temporal.")}
            )
            if kind == "chronos":
                self.calibration.load_state_dict(
                    {k.removeprefix("adapter."): v for k, v in state.items() if k.startswith("adapter.")}
                )
        else:
            self.clinical.load_state_dict(state)
        for p in self.clinical.parameters():
            p.requires_grad_(not freeze)
        for p in self.calibration.parameters():
            p.requires_grad_(False)
        self.freeze_clinical = freeze

    def train(self, mode=True):
        super().train(mode)
        self.calibration.eval()
        if self.freeze_clinical:
            self.clinical.eval()
        return self

    def context(self, x, mask, scale, prior):
        count, summary = observed_summary(x, mask, self.task)
        if self.task == "M4-07":
            condition = torch.stack(
                [
                    torch.log1p(scale) / 6,
                    scale / 100,
                    count / 64,
                    summary[:, 3],
                    summary[:, 8],
                    summary[:, 0],
                    summary[:, 2],
                    summary[:, 10],
                    summary[:, 11],
                    summary[:, 12],
                    summary[:, 13],
                    summary[:, 14],
                ],
                -1,
            )
            bound = torch.full_like(scale, 72.0)
            base, _ = self.clinical(x, mask, scale)
            base = base * torch.exp(torch.tanh(self.calibration(prior[:, :512])[:, 0]))
            age = torch.zeros_like(scale)
        else:
            idx = mask.sum(1) - 1
            q = x[torch.arange(len(x), device=x.device), idx]
            condition = torch.stack(
                [
                    torch.log1p(scale) / 6,
                    scale / 200,
                    q[:, 12],
                    q[:, 13],
                    q[:, 14],
                    q[:, 5],
                    q[:, 6],
                    count / 64,
                    summary[:, 3],
                    summary[:, 4],
                    summary[:, 2],
                    summary[:, 0],
                ],
                -1,
            )
            bound = q[:, 12] * 168 * (1 + q[:, 14])
            base = self.clinical(x, mask, scale)
            age = (q[:, 5] + q[:, 6]) * 14
        normalized = normalize_prior(prior)
        return normalized, condition, bound, base, age

    def forward(self, x, mask, scale, prior, return_aux=False):
        normalized, condition, bound, base, age = self.context(x, mask, scale, prior)
        lag = bound * self.lag_head(torch.cat([normalized, condition], -1)).squeeze(-1).sigmoid()
        future = future_features(lag, age)
        delta = self.prior(torch.cat([normalized, condition, future], -1)).squeeze(-1)
        prediction = base * torch.exp(self.correction_scale * torch.tanh(delta))
        return (prediction, lag) if return_aux else prediction

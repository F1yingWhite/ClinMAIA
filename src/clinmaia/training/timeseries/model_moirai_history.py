"""Moirai 2 decoder and clinical heads using past observations and their masks.

Future values, reference labels, source/analyte IDs and center IDs do not enter
the pretrained decoder. Its architecture comes from the retained uni2ts core.
"""

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn.functional as functional
from torch import nn

from .model_observation_time import Model as ClinicalHead, future_features

if TYPE_CHECKING:
    from uni2ts.model.moirai2 import Moirai2Module

type HistoryInputs = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
type HistoryBatch = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


def load_foundation(initialize: bool = True, checkpoint_dir: Path | None = None) -> "Moirai2Module":
    """Read local config.json and optionally load model.safetensors strictly.

    Without weights, retain the upstream architecture initialization.
    """
    if checkpoint_dir is None:
        raise ValueError("Moirai requires an explicit checkpoint_dir containing config.json")
    directory = Path(checkpoint_dir).expanduser()
    config_path = directory / "config.json"
    weights_path = directory / "model.safetensors"
    for required_path in (config_path, weights_path) if initialize else (config_path,):
        if not required_path.is_file():
            raise FileNotFoundError(f"Moirai checkpoint file does not exist: {required_path}")
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid Moirai architecture JSON: {config_path}") from error
    if not isinstance(config, dict):
        raise ValueError(f"Moirai architecture config must be a JSON object: {config_path}")

    from uni2ts.model.moirai2 import Moirai2Module

    model = Moirai2Module(**config)
    if initialize:
        from safetensors.torch import load_file

        model.load_state_dict(load_file(str(weights_path)), strict=True)
    return model


class BalancedObservationHead(ClinicalHead):
    """Normalize pretrained and clinical features separately."""

    condition_center: torch.Tensor
    condition_scale: torch.Tensor

    def __init__(self, task):
        super().__init__(task, 32, prior_dim=521)
        self.register_buffer("condition_center", torch.zeros(12))
        self.register_buffer("condition_scale", torch.ones(12))
        self.prior_bottleneck = nn.Sequential(nn.RMSNorm(521), nn.Linear(521, 64), nn.SiLU())
        self.condition_bottleneck = nn.Sequential(nn.Linear(12, 64), nn.SiLU(), nn.Linear(64, 64))
        self.lag_head = nn.Sequential(nn.RMSNorm(128), nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 1))
        self.prior = nn.Sequential(nn.RMSNorm(130), nn.Linear(130, 64), nn.SiLU(), nn.Linear(64, 1))
        output = cast(nn.Linear, self.prior[-1])
        nn.init.zeros_(output.weight)
        nn.init.zeros_(output.bias)

    @torch.no_grad()
    def set_normalization(self, x, mask, scale):
        _, c, _, _, _ = self.context(x, mask, scale, torch.zeros(len(x), 521, device=x.device))
        self.condition_center.copy_(c.mean(0))
        self.condition_scale.copy_(c.std(0, unbiased=False).clamp_min(0.02))

    def forward(self, x, mask, scale, prior, return_aux=False):
        normalized, c, bound, base, age = self.context(x, mask, scale, prior)
        condition = (c - self.condition_center) / self.condition_scale
        z = torch.cat([self.prior_bottleneck(normalized), self.condition_bottleneck(condition)], -1)
        lag = bound * self.lag_head(z).squeeze(-1).sigmoid()
        future = future_features(lag, age)
        delta = self.prior(torch.cat([z, future], -1)).squeeze(-1)
        prediction = base * torch.exp(self.correction_scale * torch.tanh(delta))
        return (prediction, lag) if return_aux else prediction


class ContinuousDynamicsHead(BalancedObservationHead):
    """Positive production/elimination rates integrated in six steps."""

    def __init__(self, task):
        super().__init__(task)
        self.clock_frequencies = nn.Parameter(torch.tensor([0.02, 0.05, 0.1, 0.2]))
        self.rates = nn.Sequential(nn.Linear(139, 64), nn.SiLU(), nn.Linear(64, 2))
        rates_output = cast(nn.Linear, self.rates[-1])
        nn.init.zeros_(rates_output.weight)
        nn.init.zeros_(rates_output.bias)
        self.readout = nn.Sequential(nn.Linear(131, 64), nn.SiLU(), nn.Linear(64, 1))
        readout_output = cast(nn.Linear, self.readout[-1])
        nn.init.zeros_(readout_output.weight)
        nn.init.zeros_(readout_output.bias)

    def forward(self, x, mask, scale, prior, return_aux=False):
        normalized, c, bound, base, age = self.context(x, mask, scale, prior)
        z = torch.cat(
            [
                self.prior_bottleneck(normalized),
                self.condition_bottleneck((c - self.condition_center) / self.condition_scale),
            ],
            -1,
        )
        lag = bound * self.lag_head(z).squeeze(-1).sigmoid()
        level = torch.ones_like(scale)
        dt = lag / 24 / 6
        for i in range(6):
            clock = age + (i + 0.5) * dt
            phase = clock[:, None] * self.clock_frequencies[None]
            t = torch.cat([torch.log1p(clock.clamp_min(0))[:, None] / 4, phase.sin(), phase.cos()], -1)
            raw = self.rates(torch.cat([z, t, torch.log1p(level)[:, None], torch.log1p(lag)[:, None] / 6], -1))
            production, elimination = functional.softplus(raw).unbind(-1)
            survival = torch.exp(-elimination * dt)
            level = level * survival + production / elimination * (1 - survival)
        future = torch.stack(
            [torch.log1p(lag) / 6, torch.log1p((age + lag / 24).clamp_min(0)) / 4, torch.log(level.clamp_min(1e-8))], -1
        )
        delta = self.readout(torch.cat([z, future], -1)).squeeze(-1) + torch.log(level.clamp_min(1e-8))
        prediction = base * torch.exp(self.correction_scale * torch.tanh(delta))
        return (prediction, lag) if return_aux else prediction


class AdaptiveLevelHead(BalancedObservationHead):
    """Blend clinical and last-observation predictions from observed features."""

    def __init__(self, task):
        super().__init__(task)
        self.correction_scale = 3.0
        self.level_readout = nn.Sequential(nn.Linear(132, 64), nn.SiLU(), nn.Linear(64, 1))
        self.blend_readout = nn.Sequential(nn.Linear(132, 64), nn.SiLU(), nn.Linear(64, 1))
        level_output = cast(nn.Linear, self.level_readout[-1])
        blend_output = cast(nn.Linear, self.blend_readout[-1])
        nn.init.zeros_(level_output.weight)
        nn.init.zeros_(level_output.bias)
        nn.init.zeros_(blend_output.weight)
        nn.init.constant_(blend_output.bias, -4.0)

    def forward(self, x, mask, scale, prior, return_aux=False):
        normalized, c, bound, base, age = self.context(x, mask, scale, prior)
        z = torch.cat(
            [
                self.prior_bottleneck(normalized),
                self.condition_bottleneck((c - self.condition_center) / self.condition_scale),
            ],
            -1,
        )
        lag = bound * self.lag_head(z).squeeze(-1).sigmoid()
        role = x[:, :, 9] if self.task == "M4-07" else x[:, :, 11]
        count = (mask & (role == 0)).sum(1)
        last = x[torch.arange(len(x), device=x.device), count - 1, 0] * (100 if self.task == "M4-07" else 200)
        future = future_features(lag, age)
        features = torch.cat([z, future, torch.log1p(last)[:, None] / 6, torch.log1p(base)[:, None] / 6], -1)
        factor = self.correction_scale
        direct = last.clamp_min(1) * torch.exp(factor * torch.tanh(self.level_readout(features).squeeze(-1)))
        correction = self.prior(torch.cat([z, future], -1)).squeeze(-1)
        clinical = base * torch.exp(factor * torch.tanh(correction))
        blend = self.blend_readout(features).squeeze(-1).sigmoid()
        prediction = (1 - blend) * clinical + blend * direct
        return (prediction, lag) if return_aux else prediction


class Model(nn.Module):
    def __init__(self, task, scope="all", initialize=True, head_design="legacy", checkpoint_dir: Path | None = None):
        super().__init__()
        self.task = task
        self.foundation = load_foundation(initialize, checkpoint_dir)
        self.projection = nn.Sequential(nn.RMSNorm(384), nn.Linear(384, 512))
        self.head: Any
        if head_design in ["profile_geometric_level", "profile_geometric_memory"]:
            from .model_geometric_time import ProfileGeometricLevelHead, ProfileGeometricMemoryHead

            self.head = (
                ProfileGeometricMemoryHead(task)
                if head_design == "profile_geometric_memory"
                else ProfileGeometricLevelHead(task)
            )
        elif head_design in ["geometric_level", "geometric_memory"]:
            from .model_geometric_time import GeometricLevelHead, GeometricMemoryHead

            self.head = GeometricMemoryHead(task) if head_design == "geometric_memory" else GeometricLevelHead(task)
        elif head_design in ["prototype_time", "prototype_time_conditioned"]:
            from .model_prototype_time import PrototypeTimeHead, TimeConditionedPrototypeHead

            self.head = (
                TimeConditionedPrototypeHead(task)
                if head_design == "prototype_time_conditioned"
                else PrototypeTimeHead(task)
            )
        elif head_design == "adaptive_level":
            self.head = AdaptiveLevelHead(task)
        elif head_design == "dynamics":
            self.head = ContinuousDynamicsHead(task)
        elif head_design == "balanced":
            self.head = BalancedObservationHead(task)
        elif head_design == "legacy":
            self.head = ClinicalHead(task, 32, prior_dim=521)
        else:
            raise ValueError(f"Unknown clinical head design: {head_design}")
        if scope not in ("all", "last2", "frozen"):
            raise ValueError(f"Unknown foundation training scope: {scope}")
        for name, p in self.foundation.named_parameters():
            p.requires_grad_(
                scope == "all"
                or (scope == "last2" and name.startswith(("encoder.layers.4.", "encoder.layers.5.", "out_proj.")))
            )

    def initialize_clinical(self, state, freeze):
        self.head.initialize_clinical(state, "moirai", freeze)

    def prior_features(self, context, return_raw=False):
        from uni2ts.common.torch_util import packed_causal_attention_mask

        # Identical zero-left-padding and output layout to official Moirai2Forecast.
        patch = self.foundation.patch_size
        observed = torch.isfinite(context)
        values = context.nan_to_num(0.0)
        pad = (-values.shape[-1]) % patch
        values = functional.pad(values, (pad, 0)).reshape(len(context), -1, patch)
        observed = functional.pad(observed, (pad, 0)).reshape_as(values)
        # Fully padded patches must be isolated from real context, exactly as in
        # Moirai2Forecast._convert. Otherwise batch maximum length changes a case.
        sample_id = observed.any(-1).long()
        time_id = (observed.any(-1).cummax(-1).values.long().cumsum(-1) - 1).clamp_min(0)
        variate_id = torch.zeros_like(sample_id)
        loc, scale = self.foundation.scaler(values, observed, sample_id, variate_id)
        scaled = (values - loc) / scale
        z = self.foundation.in_proj(torch.cat([scaled, observed.to(values.dtype)], -1))
        z = self.foundation.encoder(
            z, packed_causal_attention_mask(sample_id, time_id), time_id=time_id, var_id=variate_id
        )
        raw = self.foundation.out_proj(z).reshape(len(context), values.shape[1], 4, 9, patch)
        native = raw[:, -1, 0, :, 0] * scale[:, -1, 0, None] + loc[:, -1, 0, None]
        if return_raw:
            return torch.cat([z[:, -1], native.clamp_min(0)], -1)
        return torch.cat([self.projection(z[:, -1]), native.clamp_min(0)], -1)

    def forward(self, x, mask, scale, context, return_aux=False, exclude_patient=None):
        from .model_prototype_time import PrototypeTimeHead

        if isinstance(self.head, PrototypeTimeHead):
            raw = self.head.memory_raw
            memory_prior = torch.cat([self.projection(raw[:, :384]), raw[:, 384:]], -1)
            return self.head(
                x,
                mask,
                scale,
                self.prior_features(context),
                return_aux=return_aux,
                memory_prior=memory_prior,
                exclude_patient=exclude_patient,
            )
        return self.head(x, mask, scale, self.prior_features(context), return_aux=return_aux)


def predict(model, data, batch_size=256):
    model.eval()
    with torch.no_grad():
        return (
            torch.cat([model(*(t[i : i + batch_size] for t in data[:-1])) for i in range(0, len(data[0]), batch_size)])
            .cpu()
            .numpy()
        )


def truncate_history(
    x: torch.Tensor,
    mask: torch.Tensor,
    scale: torch.Tensor,
    context: torch.Tensor,
    task: str,
    probability: float,
    channel_dropout: float = 0.0,
    singleton_probability: torch.Tensor | None = None,
    suffix_counts: torch.Tensor | None = None,
) -> HistoryInputs:
    """Remove earlier training observations while preserving anchor, label and last.

    Repack clinical tokens and pretrained context together, then rebuild normalization.
    """
    if probability <= 0 and channel_dropout <= 0 and suffix_counts is None and singleton_probability is None:
        return x, mask, scale, context
    role = x[:, :, 9] if task == "M4-07" else x[:, :, 11]
    count = (mask & (role == 0)).sum(1)
    b = torch.arange(len(x), device=x.device)
    keep = (torch.rand(len(x), device=x.device) * count).long() + 1
    keep = torch.where(torch.rand(len(x), device=x.device) < probability, keep, count)
    if singleton_probability is not None:
        keep = torch.where(torch.rand(len(x), device=x.device) < singleton_probability, torch.ones_like(keep), keep)
    if suffix_counts is not None:
        keep = torch.minimum(suffix_counts.to(device=x.device, dtype=torch.long).clamp_min(1), count)
    pos = torch.arange(x.shape[1], device=x.device)[None].expand(len(x), -1)
    source = (pos + count[:, None] - keep[:, None]).clamp_max(x.shape[1] - 1)
    xx = x.gather(1, source[:, :, None].expand_as(x)).clone()
    valid = pos < keep[:, None]
    query = x[:, -1] if task == "M4-07" else x[b, count]
    xx *= valid[:, :, None]
    if task == "M4-07":
        xx[:, -1] = query
        newmask = valid.clone()
        newmask[:, -1] = True
        v = xx[:, :, 0] * 100
        newscale = ((v.sum(1) / keep + v[b, keep - 1]) / 2).clamp_min(1)
    else:
        xx[b, keep] = query
        newmask = valid | (pos == keep[:, None])
        newscale = scale
        xx[:, :, 18] = keep[:, None] / 64
    xx[:, :, 2] = torch.where(valid, xx[:, :, 0] * (100 if task == "M4-07" else 200) / newscale[:, None], xx[:, :, 2])
    # Context is right aligned, while clinical tokens are left aligned.
    cp = torch.arange(context.shape[1], device=x.device)[None]
    cc = context.masked_fill(cp < context.shape[1] - keep[:, None], float("nan"))
    if task == "M4-07" and channel_dropout > 0:
        drop = torch.rand(len(x), device=x.device) < channel_dropout
        xx[:, :, 10:] *= (~drop)[:, None, None]
    return xx, newmask, newscale, cc

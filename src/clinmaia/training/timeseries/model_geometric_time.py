"Continuous learned log1p interpolation of clinical and trajectory branches."

from typing import cast

import torch
from torch import nn

from .model_moirai_history import AdaptiveLevelHead, BalancedObservationHead
from .model_observation_time import future_features, normalize_prior
from .model_prototype_time import TimeConditionedPrototypeHead, tensor_profile


def geometric_blend(clinical, direct, blend):
    return torch.expm1((1 - blend) * torch.log1p(clinical.clamp_min(0)) + blend * torch.log1p(direct.clamp_min(0)))


class GeometricLevelHead(AdaptiveLevelHead):
    def representation(self, normalized, condition, x, mask):
        return torch.cat(
            [
                self.prior_bottleneck(normalized),
                self.condition_bottleneck((condition - self.condition_center) / self.condition_scale),
            ],
            -1,
        )

    def forward(self, x, mask, scale, prior, return_aux=False):
        normalized, c, bound, base, age = self.context(x, mask, scale, prior)
        z = self.representation(normalized, c, x, mask)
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
        prediction = geometric_blend(clinical, direct, blend)
        return (prediction, lag) if return_aux else prediction


class GeometricMemoryHead(TimeConditionedPrototypeHead):
    def representation(self, normalized, condition, x, mask):
        return torch.cat(
            [
                self.prior_bottleneck(normalized),
                self.condition_bottleneck((condition - self.condition_center) / self.condition_scale),
            ],
            -1,
        )

    def forward(self, x, mask, scale, prior, return_aux=False, memory_prior=None, exclude_patient=None):
        if memory_prior is None:
            raise ValueError("Prototype predictions require patient-memory prior features")
        normalized, c, bound, base, age = self.context(x, mask, scale, prior)
        z = self.representation(normalized, c, x, mask)
        lag = bound * self.lag_head(z).squeeze(-1).sigmoid()
        profile = tensor_profile(x, mask, self.task)
        memory_normalized = normalize_prior(memory_prior)
        values, _ = self.memory_attention(profile, normalized, memory_normalized, exclude_patient, query_lag=lag)
        future = future_features(lag, age)
        features = torch.cat([z, future, profile[:, :1] / 6, values.flatten(1)], -1)
        delta = self.correction_scale * torch.tanh(self.memory_readout(features).squeeze(-1))
        direct = torch.expm1(profile[:, 0] + values[:, :, 0].mean(1) + delta).clamp_min(0)
        correction = self.prior(torch.cat([z, future], -1)).squeeze(-1)
        clinical = base * torch.exp(self.correction_scale * torch.tanh(correction))
        blend = self.memory_blend(features).squeeze(-1).sigmoid()
        prediction = geometric_blend(clinical, direct, blend)
        return (prediction, lag) if return_aux else prediction


class ProfileDynamicsMixin(BalancedObservationHead):
    """Add observed timing and dynamics to the normalized clinical representation."""

    dynamics_profile_center: torch.Tensor
    dynamics_profile_scale: torch.Tensor

    def __init__(self, task):
        super().__init__(task)
        self.register_buffer("dynamics_profile_center", torch.zeros(14))
        self.register_buffer("dynamics_profile_scale", torch.ones(14))
        self.dynamics_profile_embed = nn.Sequential(nn.Linear(14, 64), nn.SiLU(), nn.Linear(64, 64))
        output = cast(nn.Linear, self.dynamics_profile_embed[-1])
        nn.init.zeros_(output.weight)
        nn.init.zeros_(output.bias)

    @torch.no_grad()
    def set_normalization(self, x, mask, scale):
        super().set_normalization(x, mask, scale)
        p = tensor_profile(x, mask, self.task)
        self.dynamics_profile_center.copy_(p.median(0).values)
        self.dynamics_profile_scale.copy_((p.quantile(0.75, dim=0) - p.quantile(0.25, dim=0)).clamp_min(0.25))

    def representation(self, normalized, condition, x, mask):
        profile = (tensor_profile(x, mask, self.task) - self.dynamics_profile_center) / self.dynamics_profile_scale
        profile = profile / (1 + abs(profile) / 8)
        condition = self.condition_bottleneck(
            (condition - self.condition_center) / self.condition_scale
        ) + self.dynamics_profile_embed(profile)
        return torch.cat([self.prior_bottleneck(normalized), condition], -1)


class ProfileGeometricLevelHead(ProfileDynamicsMixin, GeometricLevelHead):
    pass


class ProfileGeometricMemoryHead(ProfileDynamicsMixin, GeometricMemoryHead):
    pass

"Fit-only patient memory and learned cross-attention for irregular sequences."

import collections
from typing import cast

import numpy as np
import torch
import torch.nn.functional as functional
from torch import nn

from .model_moirai_history import BalancedObservationHead, HistoryBatch, truncate_history
from .model_observation_time import future_features, normalize_prior
from .timeseries_data import require_internal_rows


def tensor_profile(x, mask, task):
    role = x[:, :, 9] if task == "M4-07" else x[:, :, 11]
    valid = mask & (role == 0)
    count = valid.sum(1)
    b = torch.arange(len(x), device=x.device)
    values = x[:, :, 0] * (100 if task == "M4-07" else 200)
    logs = torch.log1p(values)
    last = logs[b, count - 1]
    times = x[:, :, 3] * (24 if task == "M4-07" else 168)
    mean = (logs * valid).sum(1) / count
    variance = ((logs - mean[:, None]).square() * valid).sum(1) / count
    gap = torch.where(count > 1, abs(times[b, count - 1] - times[b, (count - 2).clamp_min(0)]), 0.0)
    change = torch.where(count > 1, last - logs[b, (count - 2).clamp_min(0)], 0.0)
    zero = ((values == 0) & valid).sum(1) / count
    if task == "M4-07":
        age = torch.zeros_like(last)
        horizon = torch.full_like(last, 72.0)
        known = torch.zeros_like(last)
        width = torch.zeros_like(last)
        agewidth = torch.zeros_like(last)
    else:
        q = x[b, count]
        age = (q[:, 5] + q[:, 6]) * 336
        horizon = q[:, 12] * 168
        known = q[:, 14]
        width = (x[:, :, 4] * 24 * valid).sum(1) / count
        agewidth = (q[:, 6] - q[:, 5]) * 672
    return torch.stack(
        [
            last,
            torch.log1p(count),
            torch.log1p((times[b, count - 1] - times[:, 0]).clamp_min(0)),
            torch.log1p(gap),
            change,
            mean,
            variance.clamp_min(0).sqrt(),
            zero,
            torch.log1p(age),
            torch.log1p(horizon),
            known,
            torch.log1p((-times[b, count - 1]).clamp_min(0)),
            torch.log1p(width.clamp_min(0)),
            torch.log1p(agewidth.clamp_min(0)),
        ],
        -1,
    )


class PrototypeTimeHead(BalancedObservationHead):
    """Cross-attention over fitting patients with a learned output blend."""

    profile_center: torch.Tensor
    profile_scale: torch.Tensor
    memory_raw: torch.Tensor
    memory_profile: torch.Tensor
    memory_value: torch.Tensor
    memory_patient: torch.Tensor
    memory_valid: torch.Tensor

    def __init__(self, task):
        super().__init__(task)
        self.correction_scale = 3.0
        self.register_buffer("profile_center", torch.zeros(14))
        self.register_buffer("profile_scale", torch.ones(14))
        self.register_buffer("memory_raw", torch.zeros(256, 393))
        self.register_buffer("memory_profile", torch.zeros(256, 14))
        self.register_buffer("memory_value", torch.zeros(256, 2))
        self.register_buffer("memory_patient", torch.full((256,), -1, dtype=torch.long))
        self.register_buffer("memory_valid", torch.zeros(256, dtype=torch.bool))
        self.profile_embed = nn.Sequential(nn.Linear(14, 64), nn.SiLU(), nn.Linear(64, 64))
        self.key_norm = nn.RMSNorm(64)
        self.distance_weight = nn.Parameter(torch.zeros(4, 14))
        self.log_temperature = nn.Parameter(torch.zeros(4))
        self.memory_readout = nn.Sequential(nn.RMSNorm(139), nn.Linear(139, 64), nn.SiLU(), nn.Linear(64, 1))
        self.memory_blend = nn.Sequential(nn.Linear(139, 64), nn.SiLU(), nn.Linear(64, 1))
        memory_output = cast(nn.Linear, self.memory_readout[-1])
        blend_output = cast(nn.Linear, self.memory_blend[-1])
        nn.init.zeros_(memory_output.weight)
        nn.init.zeros_(memory_output.bias)
        nn.init.zeros_(blend_output.weight)
        nn.init.constant_(blend_output.bias, -3.0)

    @torch.no_grad()
    def set_normalization(self, x, mask, scale):
        super().set_normalization(x, mask, scale)
        p = tensor_profile(x, mask, self.task)
        self.profile_center.copy_(p.median(0).values)
        self.profile_scale.copy_((p.quantile(0.75, dim=0) - p.quantile(0.25, dim=0)).clamp_min(0.25))

    @torch.no_grad()
    def set_memory(self, profiles, raw, labels, patient):
        n = len(profiles)
        assert 1 < n <= 256
        self.memory_profile[:n].copy_(profiles)
        self.memory_raw[:n].copy_(raw)
        self.memory_value[:n].copy_(torch.stack([torch.log1p(labels) - profiles[:, 0], torch.log1p(labels)], -1))
        self.memory_patient[:n].copy_(patient)
        self.memory_valid.zero_()
        self.memory_valid[:n] = True

    def normalized_profile(self, p):
        z = (p - self.profile_center) / self.profile_scale
        return z / (1 + abs(z) / 8)

    def memory_attention(self, profile, prior, memory_prior, exclude_patient=None, query_lag=None):
        assert bool(self.memory_valid.any()), "Fitting memory must be initialized"
        qp = self.normalized_profile(profile)
        kp = self.normalized_profile(self.memory_profile)
        q = self.key_norm(self.profile_embed(qp) + self.prior_bottleneck(prior)).reshape(-1, 4, 16)
        k = self.key_norm(self.profile_embed(kp) + self.prior_bottleneck(memory_prior)).reshape(-1, 4, 16)
        logits = torch.einsum("bhd,khd->bhk", functional.normalize(q, dim=-1), functional.normalize(k, dim=-1)) * 4
        difference = (qp[:, None, :] - kp[None, :, :]).square()
        distance = torch.einsum("bkd,hd->bhk", difference, functional.softplus(self.distance_weight)) / 14
        temperature = functional.softplus(self.log_temperature) + 0.1
        logits = (logits - distance) / temperature[None, :, None]
        allowed = self.memory_valid[None, :].expand(len(profile), -1)
        if exclude_patient is not None:
            excluded = exclude_patient[:, None] if exclude_patient.ndim == 1 else exclude_patient
            allowed = allowed & (self.memory_patient[None, None, :] != excluded[:, :, None]).all(1)
        assert bool(allowed.any(1).all()), "No independent donor patient"
        attention = logits.masked_fill(~allowed[:, None, :], float("-inf")).softmax(-1)
        values = torch.einsum("bhk,kd->bhd", attention, self.memory_value)
        return values, attention

    def forward(self, x, mask, scale, prior, return_aux=False, memory_prior=None, exclude_patient=None):
        if memory_prior is None:
            raise ValueError("Prototype predictions require patient-memory prior features")
        normalized, c, bound, base, age = self.context(x, mask, scale, prior)
        z = torch.cat(
            [
                self.prior_bottleneck(normalized),
                self.condition_bottleneck((c - self.condition_center) / self.condition_scale),
            ],
            -1,
        )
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
        prediction = (1 - blend) * clinical + blend * direct
        return (prediction, lag) if return_aux else prediction


class TimeConditionedPrototypeHead(PrototypeTimeHead):
    """Continuous attention compatibility with donors' real follow-up intervals."""

    memory_gap_bounds: torch.Tensor

    def __init__(self, task):
        super().__init__(task)
        self.register_buffer("memory_gap_bounds", torch.zeros(256, 2))
        self.time_weight = nn.Parameter(torch.zeros(4))
        self.time_bandwidth = nn.Parameter(torch.zeros(4))

    def memory_attention(self, profile, prior, memory_prior, exclude_patient=None, query_lag=None):
        _, attention = super().memory_attention(profile, prior, memory_prior, exclude_patient)
        assert query_lag is not None
        lower, upper = torch.log1p(self.memory_gap_bounds.clamp_min(0)).unbind(-1)
        query = torch.log1p(query_lag.clamp_min(0))[:, None]
        outside = 0.05 * (
            functional.softplus((lower[None, :] - query) / 0.05) + functional.softplus((query - upper[None, :]) / 0.05)
        )
        cost = (
            outside[:, None, :]
            * functional.softplus(self.time_weight)[None, :, None]
            / (functional.softplus(self.time_bandwidth)[None, :, None] + 0.1)
        )
        # Bounded continuous decay keeps all allowed donors at positive weight.
        attention = attention * torch.exp(-40 * torch.tanh(cost / 40))
        attention = attention / attention.sum(-1, keepdim=True)
        values = torch.einsum("bhk,kd->bhd", attention, self.memory_value)
        return values, attention


def initialize_patient_memory(model, data: HistoryBatch, rows, focus, seed, fraction, power=2.0, gap_bounds=None):
    require_internal_rows(rows, "train", model.task)
    if not 0 <= fraction <= 1 or power < 1:
        raise ValueError("Invalid patient-memory focus settings")
    if len(focus) != len(rows) or any(len(tensor) != len(rows) for tensor in data):
        raise ValueError("Patient memory tensors and focus scores must align with fitting rows")
    keys = [r["center"] + "/" + r["patient_id"] for r in rows]
    patients = sorted(set(keys))
    if len(patients) < 2:
        raise ValueError("Patient memory requires at least two independent fitting patients")
    codes = {p: i for i, p in enumerate(patients)}
    by_patient = collections.defaultdict(list)
    for i, p in enumerate(keys):
        by_patient[p].append(i)
    score = focus.cpu().numpy().clip(1e-6) ** power
    mass = np.array([score[by_patient[p]].mean() for p in patients])
    probability = (1 - fraction) / len(patients) + fraction * mass / mass.sum()
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(patients), size=min(128, len(patients)), replace=False, p=probability)
    indices = []
    for i in chosen:
        ids = by_patient[patients[i]]
        weight = score[ids]
        prob = (1 - fraction) / len(ids) + fraction * weight / weight.sum()
        indices.append(int(rng.choice(ids, p=prob)))
    device = data[0].device
    ix = torch.tensor(indices, device=device)
    original = data[0][ix], data[1][ix], data[2][ix], data[3][ix]
    suffix = truncate_history(*original, model.task, 0.0, suffix_counts=torch.ones(len(ix), device=device))
    combined = tuple(torch.cat([a, b]) for a, b in zip(original, suffix, strict=True))
    model.eval()
    with torch.no_grad():
        raw = torch.cat([model.prior_features(batch, return_raw=True) for batch in combined[3].split(64)])
    labels = torch.cat([data[-1][ix], data[-1][ix]])
    donor_ids = torch.tensor([codes[keys[i]] for i in indices] * 2, device=device)
    profiles = tensor_profile(combined[0], combined[1], model.task)
    model.head.set_memory(profiles, raw, labels, donor_ids)
    if hasattr(model.head, "memory_gap_bounds"):
        assert gap_bounds is not None and len(gap_bounds) == len(rows)
        assert torch.isfinite(gap_bounds).all() and bool((gap_bounds[:, 1] >= gap_bounds[:, 0]).all())
        model.head.memory_gap_bounds[: len(labels)].copy_(torch.cat([gap_bounds[ix], gap_bounds[ix]]))
    fit_codes = torch.tensor([codes[p] for p in keys], device=device)
    audit = {
        "fit_only": True,
        "donor_patients": len(indices),
        "memory_tokens": len(labels),
        "focused_patient_fraction": fraction,
        "focus_power": power,
        "original_training_rows": len(rows),
        "same_patient_excluded_during_fitting": True,
        "external_or_validation_cases_in_memory": False,
        "labels_original_and_unchanged": True,
        "full_and_singleton_history": True,
        "donor_followup_intervals_used": hasattr(model.head, "memory_gap_bounds"),
        "query_future_time_supplied": False,
        "fit_patient_keys": patients,
        "sources": [{"sample_id": rows[i]["sample_id"], "patient_key": keys[i]} for i in indices],
    }
    return fit_codes, audit

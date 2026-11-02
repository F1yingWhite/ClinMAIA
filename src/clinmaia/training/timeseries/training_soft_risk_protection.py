"""Adaptive training penalties over soft input neighborhoods.

Every fitting example has positive membership in every neighborhood. Neighborhoods,
labels, dual variables and teacher predictions are not used for prediction.
"""

import torch
import torch.nn.functional as functional

from .timeseries_data import require_internal_rows
from .training_profile_focus import input_features


class SoftRiskProtection:
    def __init__(self, rows, task, weights, target, reference, step=0.05):
        require_internal_rows(rows, "train", task)
        if len(weights) != len(rows) or len(target) != len(rows) or len(reference) != len(rows):
            raise ValueError("Risk protection rows, weights, targets and teacher predictions must align")
        self.task = task
        self.step = step
        self.device = target.device
        self.positive = (target != 0).float().mean().clamp_min(1e-8)
        self.weights = weights.detach()
        self.target = target.detach()
        self.reference_error = self.errors(reference.detach(), target)
        x = input_features(rows, task).to(target.device)
        dimensions = [0, 1, 4] + ([8] if task == "M5-04" else [])
        membership = [torch.ones(len(rows), device=target.device)]
        names = ["global"]
        anchors = []
        quantiles = torch.tensor([0.0, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0], device=target.device)
        for dim in dimensions:
            centers = x[:, dim].quantile(quantiles)
            bandwidth = (x[:, dim].quantile(0.75) - x[:, dim].quantile(0.25)).clamp_min(0.25)
            # Repeated quantiles still receive positive membership.
            m = torch.softmax(-0.5 * ((x[:, dim, None] - centers[None]) / bandwidth).square(), dim=1)
            membership.extend(m.unbind(1))
            names.extend(f"feature{dim}_q{float(q):.2f}" for q in quantiles)
            anchors.append({"feature": dim, "centers": centers.tolist(), "bandwidth": float(bandwidth)})
        self.membership = torch.stack(membership, 1).clamp_min(1e-12).detach()
        self.dual = torch.full((self.membership.shape[1], 2), 0.1, device=self.device)
        self.last_regret = torch.zeros_like(self.dual)
        self.epoch_numerator = torch.zeros_like(self.dual)
        self.epoch_denominator = torch.zeros(self.membership.shape[1], device=self.device)
        self.audit = {
            "fit_only": True,
            "external_or_validation_data_used": False,
            "original_fit_rows": len(rows),
            "soft_neighborhoods": len(names),
            "neighborhood_names": names,
            "anchors": anchors,
            "minimum_membership": float(self.membership.min()),
            "loss_channels": ["MAE_normalized", "MAPE_nonzero_normalized"],
            "fit_sample_ids": [row["sample_id"] for row in rows],
            "reference": "legal original-train teacher; fold-specific for M5",
            "inference_routing": False,
            "hard_gating": False,
            "dual_step": step,
        }

    def errors(self, prediction, target):
        error = abs(prediction - target)
        relative = (
            torch.where(target != 0, error / target.abs().clamp_min(1e-8), torch.zeros_like(error)) / self.positive
        )
        return torch.stack([error / (100 if self.task == "M4-07" else 200), relative], -1)

    def penalty(self, prediction, indices):
        delta = self.errors(prediction, self.target[indices]) - self.reference_error[indices]
        membership = self.membership[indices] * self.weights[indices, None]
        denominator = membership.sum(0).clamp_min(1e-12)
        regret = torch.einsum("bg,bd->gd", membership, delta) / denominator[:, None]
        # Improving on the teacher reduces the penalty even when the teacher is wrong.
        penalty = (self.dual * 0.02 * functional.softplus(regret / 0.02)).mean()
        with torch.no_grad():
            self.epoch_numerator += torch.einsum("bg,bd->gd", membership, delta.detach())
            self.epoch_denominator += membership.sum(0)
        return penalty

    @torch.no_grad()
    def end_epoch(self):
        self.last_regret.copy_(self.epoch_numerator / self.epoch_denominator[:, None].clamp_min(1e-12))
        # Increase weights for degrading neighborhoods; bound them for stability.
        self.dual.mul_(torch.exp(self.step * torch.tanh(self.last_regret))).clamp_(0.005, 20.0)
        self.epoch_numerator.zero_()
        self.epoch_denominator.zero_()
        return {
            "dual": self.dual.tolist(),
            "real_fit_regret": self.last_regret.tolist(),
            "worst_real_MAE_regret": float(self.last_regret[:, 0].max()),
            "worst_real_MAPE_regret": float(self.last_regret[:, 1].max()),
            "maximum_dual": float(self.dual.max()),
        }


def development_regret(rows, task, prediction, reference, fit_audit):
    """Original held-out outcome scoring, using fit-frozen neighborhood anchors."""
    if not rows or any(row["cohort"] != "internal" or row["split"] not in ("train", "validation") for row in rows):
        raise ValueError("Development regret accepts original internal train/validation rows only")
    target = torch.tensor([r["target"] for r in rows])
    p = torch.as_tensor(prediction, dtype=target.dtype)
    r = torch.as_tensor(reference, dtype=target.dtype)
    positive = (target != 0).float().mean().clamp_min(1e-8)

    def errors(v):
        e = abs(v - target)
        return torch.stack(
            [
                e / (100 if task == "M4-07" else 200),
                torch.where(target != 0, e / target.abs().clamp_min(1e-8), 0.0) / positive,
            ],
            -1,
        )

    delta = errors(p) - errors(r)
    x = input_features(rows, task)
    membership = [torch.ones(len(rows))]
    for anchor in fit_audit["anchors"]:
        m = torch.softmax(
            -0.5
            * ((x[:, anchor["feature"], None] - torch.tensor(anchor["centers"])[None]) / anchor["bandwidth"]).square(),
            dim=1,
        )
        membership.extend(m.unbind(1))
    m = torch.stack(membership, 1).clamp_min(1e-12)
    regret = torch.einsum("bg,bd->gd", m, delta) / m.sum(0)[:, None]
    # Smooth worst-neighborhood excess, with zero excess yielding zero surcharge.
    excess = 0.05 * (
        torch.logsumexp(regret / 0.05, dim=0) - torch.log(torch.tensor(regret.shape[0], dtype=torch.float32))
    )
    surcharge = (0.02 * functional.softplus(excess / 0.02) - 0.02 * torch.log(torch.tensor(2.0))).mean().clamp_min(0)
    return float(surcharge), {
        "worst_MAE_regret": float(regret[:, 0].max()),
        "worst_MAPE_regret": float(regret[:, 1].max()),
        "surcharge": float(surcharge),
        "original_development_only": True,
    }

"Smooth fitting-input density weights; no labels, centers, or hard regions."

import torch


def input_density_features(x, mask, scale, task):
    """Seven past-only summaries in the original model coordinate system."""
    role = x[:, :, 9] if task == "M4-07" else x[:, :, 11]
    valid = mask & (role == 0)
    count = valid.sum(1)
    mean = (x[:, :, 2] * valid).sum(1) / count.clamp_min(1)
    variance = (((x[:, :, 2] - mean[:, None]) ** 2) * valid).sum(1) / count.clamp_min(1)
    clock = x[:, :, 3] * (24 if task == "M4-07" else 168)
    duration = -(clock * valid).sum(1) / count.clamp_min(1)
    if task == "M5-04":
        q = x[torch.arange(len(x), device=x.device), mask.sum(1) - 1]
        age = (q[:, 5] + q[:, 6]) * 336
        horizon = q[:, 12] * 168
    else:
        age = torch.zeros_like(scale)
        horizon = torch.zeros_like(scale)
    values = (
        torch.stack(
            [
                torch.log1p(scale),
                torch.log1p(count),
                mean,
                torch.log1p(variance),
                torch.log1p(duration),
                torch.log1p(age),
                torch.log1p(horizon),
            ],
            -1,
        )
        .detach()
        .cpu()
    )
    if not torch.isfinite(values).all():
        raise ValueError("Nonfinite observed input profile for density weighting")
    return values


def density_weights(x, mask, scale, task, exponent, seed):
    values = input_density_features(x, mask, scale, task)
    if len(values) < 2:
        raise ValueError("Density weighting requires at least two fitting histories")
    center = values.mean(0)
    spread = values.std(0).clamp_min(1e-4)
    z = (values - center) / spread
    rng = torch.Generator().manual_seed(seed)
    prototypes = z[torch.randperm(len(z), generator=rng)[:256]]
    dist = torch.cdist(prototypes, prototypes).square()
    bandwidth = dist[dist > 0].median()
    if not torch.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError("Fitting histories have no positive density distance bandwidth")
    density = torch.cat(
        [torch.exp(-torch.cdist(batch, prototypes).square() / (2 * bandwidth)).mean(1) for batch in z.split(1024)]
    )
    raw = (density.mean() / density.clamp_min(1e-8)) ** exponent
    weights = raw / (1 + raw / 8)
    weights /= weights.mean()
    audit = {
        "rows": len(z),
        "prototype_count": len(prototypes),
        "density_bandwidth": float(bandwidth),
        "density_range": [float(density.min()), float(density.max())],
        "weight_quantiles": weights.quantile(torch.tensor([0.0, 0.1, 0.5, 0.9, 1.0])).tolist(),
        "centering": center.tolist(),
        "scaling": spread.tolist(),
        "labels_used": False,
        "centers_used": False,
        "only_inner_fit_inputs": True,
        "hard_regions": False,
    }
    return weights.to(x.device), audit

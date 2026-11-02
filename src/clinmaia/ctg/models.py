from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.nn import functional

# Class order is unchanged from the historical Chinese category labels.
CTG_LABELS = ("Category I", "Category II", "Category III")
APGAR_GROUP_VALUES = torch.tensor([5.5, 7.0, 8.0, 9.0, 10.0])


@dataclass(frozen=True)
class ModelConfig:
    input_dim: int = 4096
    hidden_dim: int = 256
    spatial_tokens: int = 33
    max_pages: int = 64
    dropout: float = 0.15
    metadata_dim: int = 6

    def __post_init__(self) -> None:
        dimensions = (self.input_dim, self.hidden_dim, self.spatial_tokens, self.max_pages, self.metadata_dim)
        if any(type(value) is not int or value < 1 for value in dimensions):
            raise ValueError("CTG model dimensions must be positive integers")
        if self.hidden_dim % 8:
            raise ValueError("hidden_dim must be divisible by the eight attention heads")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must lie in [0, 1)")


class CTGBagEncoder(nn.Module):
    """Encode every page and aggregate an ordered CTG examination without dropping pages."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.projection = nn.Sequential(
            nn.LayerNorm(config.input_dim),
            nn.Linear(config.input_dim, config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )
        self.spatial_position = nn.Parameter(torch.zeros(1, config.spatial_tokens, config.hidden_dim))
        spatial_layer = nn.TransformerEncoderLayer(
            d_model=config.hidden_dim,
            nhead=8,
            dim_feedforward=config.hidden_dim * 2,
            dropout=config.dropout,
            batch_first=True,
            norm_first=True,
        )
        self.spatial_encoder = nn.TransformerEncoder(spatial_layer, num_layers=1)
        self.spatial_gate = nn.Linear(config.hidden_dim, 1)
        self.page_position = nn.Parameter(torch.zeros(1, config.max_pages, config.hidden_dim))
        temporal_layer = nn.TransformerEncoderLayer(
            d_model=config.hidden_dim,
            nhead=8,
            dim_feedforward=config.hidden_dim * 3,
            dropout=config.dropout,
            batch_first=True,
            norm_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(temporal_layer, num_layers=2)
        self.page_gate = nn.Linear(config.hidden_dim, 1)
        self.metadata = nn.Sequential(
            nn.LayerNorm(config.metadata_dim),
            nn.Linear(config.metadata_dim, 32),
            nn.GELU(),
        )
        self.output_dim = config.hidden_dim * 3 + 32
        nn.init.trunc_normal_(self.spatial_position, std=0.02)
        nn.init.trunc_normal_(self.page_position, std=0.02)

    def forward(
        self,
        features: torch.Tensor,
        page_mask: torch.Tensor,
        metadata: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # features: [batch, pages, spatial_tokens, input_dim]
        batch, pages, tokens, _ = features.shape
        if pages > self.config.max_pages:
            raise ValueError(f"page count {pages} exceeds configured maximum {self.config.max_pages}")
        if tokens != self.config.spatial_tokens:
            raise ValueError(f"expected {self.config.spatial_tokens} spatial tokens, got {tokens}")
        encoded = self.projection(features).reshape(batch * pages, tokens, -1)
        encoded = self.spatial_encoder(encoded + self.spatial_position)
        spatial_weight = torch.softmax(self.spatial_gate(encoded).squeeze(-1), dim=-1)
        page_features = (encoded * spatial_weight.unsqueeze(-1)).sum(dim=1).reshape(batch, pages, -1)
        page_features = self.temporal_encoder(
            page_features + self.page_position[:, :pages],
            src_key_padding_mask=~page_mask,
        )
        masked_gate = self.page_gate(page_features).squeeze(-1).masked_fill(~page_mask, -1e4)
        page_weight = torch.softmax(masked_gate, dim=-1)
        attended = (page_features * page_weight.unsqueeze(-1)).sum(dim=1)
        maximum = page_features.masked_fill(~page_mask.unsqueeze(-1), -1e4).amax(dim=1)
        denominator = page_mask.sum(dim=1, keepdim=True).clamp_min(1)
        mean = (page_features * page_mask.unsqueeze(-1)).sum(dim=1) / denominator
        bag = torch.cat((attended, maximum, mean, self.metadata(metadata)), dim=-1)
        return bag, page_features, page_weight


class CTGGradeMIL(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.encoder = CTGBagEncoder(config)
        self.global_head = nn.Linear(self.encoder.output_dim, 2)
        self.page_head = nn.Linear(config.hidden_dim, 2)

    def forward(
        self, features: torch.Tensor, page_mask: torch.Tensor, metadata: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        bag, pages, attention = self.encoder(features, page_mask, metadata)
        page_logits = self.page_head(pages).masked_fill(~page_mask.unsqueeze(-1), -1e4)
        smooth_max = torch.logsumexp(page_logits, dim=1) - page_mask.sum(dim=1, keepdim=True).clamp_min(1).log()
        logits = self.global_head(bag) + smooth_max
        p_ge2 = torch.sigmoid(logits[:, 0])
        p_ge3 = p_ge2 * torch.sigmoid(logits[:, 1])
        probabilities = torch.stack((1.0 - p_ge2, p_ge2 - p_ge3, p_ge3), dim=-1)
        return {"logits": logits, "probabilities": probabilities, "attention": attention}


class CTGApgarOrdinalMIL(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.encoder = CTGBagEncoder(config)
        self.group_head = nn.Linear(self.encoder.output_dim, 5)
        self.low_head = nn.Linear(self.encoder.output_dim, 1)
        self.severe_head = nn.Linear(self.encoder.output_dim, 1)

    def forward(
        self, features: torch.Tensor, page_mask: torch.Tensor, metadata: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        bag, _, attention = self.encoder(features, page_mask, metadata)
        group_logits = self.group_head(bag)
        group_probabilities = torch.softmax(group_logits, dim=-1)
        severe_value = torch.sigmoid(self.severe_head(bag).squeeze(-1)) * 6.0
        values = APGAR_GROUP_VALUES.to(features.device).expand(features.shape[0], -1).clone()
        values[:, 0] = severe_value
        expected = (group_probabilities * values).sum(dim=-1)
        return {
            "group_logits": group_logits,
            "group_probabilities": group_probabilities,
            "low_logit": self.low_head(bag).squeeze(-1),
            "severe_value": severe_value,
            "expected": expected,
            "attention": attention,
        }


def ctg_grade_loss(output: dict[str, torch.Tensor], target: torch.Tensor, class_weights: torch.Tensor) -> torch.Tensor:
    probabilities = output["probabilities"].clamp(1e-6, 1.0 - 1e-6)
    focal = (1.0 - probabilities[torch.arange(target.numel(), device=target.device), target]).pow(1.5)
    nll = functional.nll_loss(probabilities.log(), target, weight=class_weights, reduction="none")
    return (focal * nll).mean()


def apgar_group(target: torch.Tensor) -> torch.Tensor:
    return torch.where(
        target <= 6, 0, torch.where(target <= 7, 1, torch.where(target <= 8, 2, torch.where(target <= 9, 3, 4)))
    )


def apgar_loss(output: dict[str, torch.Tensor], target: torch.Tensor, class_weights: torch.Tensor) -> torch.Tensor:
    group = apgar_group(target)
    classification = functional.cross_entropy(output["group_logits"], group, weight=class_weights)
    low_target = target.lt(10).float()
    low_probability = torch.sigmoid(output["low_logit"])
    low_focal = functional.binary_cross_entropy_with_logits(output["low_logit"], low_target, reduction="none")
    low_focal = (
        (low_target * (1.0 - low_probability).pow(1.5) * 2.0) + ((1.0 - low_target) * low_probability.pow(2.0))
    ) * low_focal
    regression = functional.smooth_l1_loss(output["expected"], target, beta=0.5)
    severe = target.le(6)
    severe_loss = (
        functional.smooth_l1_loss(output["severe_value"][severe], target[severe], beta=1.0)
        if severe.any()
        else target.new_tensor(0.0)
    )
    return classification + 0.75 * low_focal.mean() + 0.5 * regression + 0.25 * severe_loss


def collate_feature_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        raise ValueError("Cannot collate an empty CTG batch")
    for record in records:
        values = record["features"]
        if values.ndim != 3 or any(size < 1 for size in values.shape):
            raise ValueError("Each CTG record requires nonempty page/token/feature axes")
        if values.shape[1:] != records[0]["features"].shape[1:]:
            raise ValueError("CTG records have different spatial-token or embedding dimensions")
    max_pages = max(record["features"].shape[0] for record in records)
    tokens = records[0]["features"].shape[1]
    width = records[0]["features"].shape[2]
    features = torch.zeros(len(records), max_pages, tokens, width, dtype=torch.float16)
    mask = torch.zeros(len(records), max_pages, dtype=torch.bool)
    for index, record in enumerate(records):
        count = record["features"].shape[0]
        features[index, :count] = record["features"]
        mask[index, :count] = True
    return {
        "sample_id": [record["sample_id"] for record in records],
        "features": features,
        "page_mask": mask,
        "metadata": torch.stack([record["metadata"] for record in records]),
        "target": torch.tensor([record["target"] for record in records]),
    }


class CurveEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(4, 64, 7, stride=2, padding=3), nn.GELU())
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(64, 64, 5, padding=2 * d, dilation=d, groups=64), nn.Conv1d(64, 64, 1), nn.GELU()
                )
                for d in [1, 2, 4, 8]
            ]
        )
        self.out = nn.Sequential(nn.Linear(192 + 18, 128), nn.GELU(), nn.Dropout(0.2))

    def forward(self, x):
        z = self.stem(x)
        for b in self.blocks:
            z = z + b(z)
        stat = []
        for c in [0, 2]:
            v = x[:, c]
            mask = x[:, c + 1]
            den = mask.sum(1).clamp_min(1)
            mean = (v * mask).sum(1) / den
            std = (((v - mean[:, None]).square() * mask).sum(1) / den + 1e-6).sqrt()
            adjacent = mask[:, 1:] * mask[:, :-1]
            diff = ((v[:, 1:] - v[:, :-1]).abs() * adjacent).sum(1) / adjacent.sum(1).clamp_min(1)
            stat.extend([mean, std, diff, mask.mean(1)])
            for threshold in [-1.0, -0.8, -0.6, 0.4, 0.8] if c == 0 else [0.2, 0.5, 1.0, 1.5, 1.8]:
                stat.append(((v < threshold) * mask).sum(1) / den)
        features = torch.cat([z.mean(-1), z.amax(-1), z.std(-1), torch.stack(stat, 1)], 1)
        return self.out(features)


class CTGTaskMIL(nn.Module):
    def __init__(self, task, physical=False, dropout=0.25, tokens=33, hidden=256):
        if task not in {"M4-03", "M5-01"}:
            raise ValueError("CTG models require task ID M4-03 or M5-01")
        super().__init__()
        self.task = task
        self.physical = physical
        self.encoder = CTGBagEncoder(ModelConfig(dropout=dropout, spatial_tokens=tokens, hidden_dim=hidden))
        if physical:
            self.curve = CurveEncoder()
            self.curve_case = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 128), nn.GELU())
        dim = self.encoder.output_dim + (128 if physical else 0)
        self.head = nn.Linear(dim, 2 if task == "M4-03" else 11)
        if task == "M4-03":
            self.page_head = nn.Linear(hidden, 2)

    def forward(self, features, mask, signal, metadata):
        bag, pages, _ = self.encoder(features, mask, metadata)
        if self.physical:
            b, p = signal.shape[:2]
            s = signal.reshape(b * p, 4, 1024)
            if self.training:
                s = s.clone()
                drop = torch.rand(b * p, 1, device=s.device) < 0.12
                s[:, 2:] *= (~drop)[:, :, None]
            encoded = self.curve(s).reshape(b, p, 128)
            mean = (encoded * mask[..., None]).sum(1) / mask.sum(1).clamp_min(1)[:, None]
            maximum = encoded.masked_fill(~mask[..., None], -1e4).amax(1)
            bag = torch.cat([bag, self.curve_case(torch.cat([mean, maximum], 1))], 1)
        logits = self.head(bag)
        if self.task == "M4-03":
            pl = self.page_head(pages).masked_fill(~mask[..., None], -1e4)
            logits = logits + torch.logsumexp(pl, 1) - mask.sum(1).clamp_min(1).log()[:, None]
            p2 = logits[:, 0].sigmoid()
            p3 = p2 * logits[:, 1].sigmoid()
            prob = torch.stack([1 - p2, p2 - p3, p3], 1)
        else:
            prob = logits.softmax(-1)
        return prob.float()


class JointCTGApgar(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = CTGBagEncoder(ModelConfig(dropout=0.2))
        self.ctg = nn.Linear(self.encoder.output_dim, 3)
        self.apgar = nn.Linear(self.encoder.output_dim, 11)

    def forward(self, x, mask, metadata, task):
        if task not in {"M4-03", "M5-01"}:
            raise ValueError("CTG models require task ID M4-03 or M5-01")
        bag, _, _ = self.encoder(x, mask, metadata)
        return (self.ctg if task == "M4-03" else self.apgar)(bag)

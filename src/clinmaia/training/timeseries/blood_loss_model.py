"""Blood-loss prediction from clinical histories pooled at three resolutions."""

import torch
import torch.nn.functional as functional
from torch import nn

from .temporal_attention import Block


class Model(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.embed = nn.Linear(19, d)
        self.scale_embed = nn.Embedding(3, d)
        self.blocks = nn.ModuleList([Block(d), Block(d)])
        self.head = nn.Sequential(nn.RMSNorm(d), nn.Linear(d, 2))

    def history_patches(self, history, observed):
        tokens, masks = [], []
        for resolution, patch_size in enumerate((1, 2, 4)):
            padding = (-history.shape[1]) % patch_size
            padded = functional.pad(history, (0, 0, 0, padding))
            valid = functional.pad(observed, (0, padding))
            batch, _, width = padded.shape
            counts = valid.reshape(batch, -1, patch_size).sum(-1)
            pooled = (padded * valid[:, :, None]).reshape(batch, -1, patch_size, width).sum(2)
            pooled = pooled / counts.clamp_min(1)[:, :, None]
            tokens.append(self.embed(pooled) + self.scale_embed.weight[resolution])
            masks.append(counts > 0)
        return tokens, masks

    def forward(self, x, mask, scale):
        tokens, masks = self.history_patches(x[:, :-1], mask[:, :-1])
        hidden = torch.cat(tokens + [self.embed(x[:, -1:])], 1)
        valid = torch.cat(masks + [mask[:, -1:]], 1)
        for block in self.blocks:
            hidden = block(hidden, valid)
        output = self.head(hidden[:, -1])
        positive_logit = output[:, 0]
        magnitude = functional.softplus(output[:, 1]) * scale
        return positive_logit.sigmoid() * magnitude, positive_logit

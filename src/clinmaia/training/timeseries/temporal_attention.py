"""Masked attention blocks for clinical event sequences and continuous time."""

import math

import torch
import torch.nn.functional as functional
from torch import nn


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        if d <= 0 or d % 4:
            raise ValueError("Attention width must be a positive multiple of four")
        self.n1 = nn.RMSNorm(d)
        self.n2 = nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.up = nn.Linear(d, 4 * d)
        self.down = nn.Linear(2 * d, d)
        self.d = d

    def forward(self, x, mask):
        batch, length, width = x.shape
        query, key, value = (
            self.qkv(self.n1(x)).reshape(batch, length, 3, 4, width // 4).permute(2, 0, 3, 1, 4).unbind(0)
        )
        query = functional.normalize(query, dim=-1) * math.sqrt(width // 4)
        key = functional.normalize(key, dim=-1)
        attention = functional.scaled_dot_product_attention(
            query, key, value, attn_mask=mask[:, None, None, :], scale=1.0
        )
        hidden = attention.transpose(1, 2).reshape(batch, length, width)
        x = x + self.out(hidden)
        activation, gate = self.up(self.n2(x)).chunk(2, -1)
        return x + self.down(functional.silu(gate) * activation)


class TimeBlock(nn.Module):
    frequencies: torch.Tensor

    def __init__(self, d):
        super().__init__()
        if d <= 0 or d % 8:
            raise ValueError("Rotary attention width must be a positive multiple of eight")
        self.norm = nn.RMSNorm(d)
        self.ffnorm = nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.up = nn.Linear(d, 4 * d)
        self.down = nn.Linear(2 * d, d)
        self.register_buffer("frequencies", torch.logspace(-2, 0, d // 8))
        self.decay = nn.Parameter(torch.tensor([-3.0, -2.0, -1.0, 0.0]))

    def rotate(self, x, time):
        phase = time[:, None, :, None] * self.frequencies[None, None, None, :]
        a, b = x.chunk(2, -1)
        return torch.cat((a * phase.cos() - b * phase.sin(), a * phase.sin() + b * phase.cos()), -1)

    def forward(self, x, mask, time):
        batch, length, width = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(batch, length, 3, 4, width // 4).permute(2, 0, 3, 1, 4).unbind(0)
        q = self.rotate(functional.normalize(q, dim=-1) * math.sqrt(width // 4), time)
        k = self.rotate(functional.normalize(k, dim=-1), time)
        distance = torch.log1p(abs(time[:, :, None] - time[:, None, :]))
        bias = -functional.softplus(self.decay)[None, :, None, None] * distance[:, None]
        bias = bias.masked_fill(~mask[:, None, None, :], float("-inf"))
        z = (
            functional.scaled_dot_product_attention(q, k, v, attn_mask=bias, scale=1.0)
            .transpose(1, 2)
            .reshape(batch, length, width)
        )
        x = x + self.out(z)
        a, g = self.up(self.ffnorm(x)).chunk(2, -1)
        return x + self.down(a * functional.silu(g))

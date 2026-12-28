"""Upcast before reduction to prevent squaring overflow and mantissa loss over long vectors."""

import torch
from torch import nn


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6, zero_centered=False):
        super().__init__()
        self.eps = eps
        self.zero_centered = zero_centered
        self.weight = nn.Parameter(torch.zeros(dim) if zero_centered else torch.ones(dim))

    def forward(self, x):
        y = x.float()
        scale = torch.rsqrt(y.square().mean(-1, keepdim=True) + self.eps)
        weight = self.weight.float() + 1 if self.zero_centered else self.weight.float()
        return (y * scale * weight).to(x.dtype)


class QKRMSNorm(nn.Module):
    """Normalize along head_dim with separate Q/K scales, supporting H != H_kv."""

    def __init__(self, head_dim, eps=1e-6):
        super().__init__()
        self.q_norm = RMSNorm(head_dim, eps)
        self.k_norm = RMSNorm(head_dim, eps)

    def forward(self, q, k):
        return self.q_norm(q), self.k_norm(k)

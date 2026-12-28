"""Decoupled RoPE/content MLA; decode absorbs W_uk into Q and applies W_uv after pooling."""

import torch
from torch import nn

from ..attention import gate_projection, gated_output, sdpa, visibility
from ..norm import RMSNorm
from ..rope import RotaryEmbedding


class MultiHeadLatentAttention(nn.Module):
    def __init__(self, config, layer_idx=0):
        super().__init__()
        c = self.config = config
        d, h, r, n, v, latent = (
            c.d_model,
            c.n_heads,
            c.mla_d_rope,
            c.mla_d_nope,
            c.mla_d_v,
            c.mla_d_c_kv,
        )
        self.w_dkv = nn.Linear(d, latent, bias=False)
        self.kv_norm = RMSNorm(latent, c.norm_eps)
        self.w_uk = nn.Linear(latent, h * n, bias=False)
        self.w_uv = nn.Linear(latent, h * v, bias=False)
        self.w_kr = nn.Linear(d, r, bias=False)
        self.w_q = nn.Linear(d, h * (n + r), bias=False)
        self.gate_proj = gate_projection(c, h * v)
        self.w_o = nn.Linear(h * v, d, bias=False)
        self.rope = RotaryEmbedding(
            r, c.global_rope_theta, 1.0, yarn_scale=c.yarn_scale, max_seq_len=c.max_seq_len
        )
        # Apply YaRN temperature scaling mscale for long context (1.0 when yarn_scale=1).
        self.scale = self.rope.mscale * (n + r) ** -0.5

    def _absorbed(self, qc, qr, latent, kr, mask):
        h = self.config.n_heads
        # [B,H,1,d_nope] × [H,d_nope,d_c_kv] -> [B,H,1,d_c_kv]
        q = torch.einsum("bhtn,hnc->bhtc", qc, self.w_uk.weight.view(h, -1, latent.size(-1)))
        scores = q @ latent[:, None].transpose(-1, -2) + qr @ kr[:, None].transpose(-1, -2)
        if mask is not None:
            scores = scores.masked_fill(~mask, -torch.inf)
        weights = (scores.float() * self.scale).softmax(-1)
        pooled = weights.to(latent.dtype) @ latent[:, None]
        return torch.einsum("bhtc,hvc->bhtv", pooled, self.w_uv.weight.view(h, -1, latent.size(-1)))

    def forward(self, x, position_ids=None, doc_ids=None, cache=None):
        c = self.config
        h = c.n_heads
        start = cache.seq_len if cache is not None else 0
        end = start + x.size(1)
        queries = torch.arange(start, end, device=x.device)
        if position_ids is None:
            position_ids = queries[None]
        latent = self.kv_norm(self.w_dkv(x))  # [B,T,D] -> [B,T,d_c_kv]
        qc, qr = (
            self.w_q(x)
            .unflatten(-1, (h, -1))
            .transpose(1, 2)
            .split((c.mla_d_nope, c.mla_d_rope), -1)
        )
        qr, kr = self.rope(qr, self.w_kr(x)[:, None], position_ids, capacity=end)
        kr = kr.squeeze(1)
        if cache is not None:
            latent, kr = cache.update(latent, kr)
        mask = None
        if doc_ids is not None or start:
            mask = visibility(queries, torch.arange(end, device=x.device)[None], doc_ids)
        if cache is not None and x.size(1) == 1:
            y = self._absorbed(qc, qr, latent, kr, mask)
        else:
            kc = self.w_uk(latent).unflatten(-1, (h, -1)).transpose(1, 2)
            v = self.w_uv(latent).unflatten(-1, (h, -1)).transpose(1, 2)
            k = torch.cat((kc, kr[:, None].expand(-1, h, -1, -1)), -1)
            y = sdpa(torch.cat((qc, qr), -1), k, v, mask, self.scale)
        return self.w_o(gated_output(y, x, self.gate_proj))

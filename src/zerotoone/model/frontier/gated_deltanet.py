"""Gated DeltaNet: parallel triangular solve within chunks and fixed-size state across chunks."""

import torch
from torch import nn
from torch.nn import functional as F

from ..norm import RMSNorm
from ..rope import document_starts, local_positions


class GatedDeltaNetAttention(nn.Module):
    def __init__(self, config, layer_idx=0):
        super().__init__()
        c = self.config = config
        self.q_proj = nn.Linear(c.d_model, c.q_dim, bias=False)
        self.k_proj = nn.Linear(c.d_model, c.q_dim, bias=False)
        self.v_proj = nn.Linear(c.d_model, c.q_dim, bias=False)
        self.alpha_proj = nn.Linear(c.d_model, c.n_heads, bias=False)
        self.beta_proj = nn.Linear(c.d_model, c.n_heads, bias=False)
        self.o_gate_proj = nn.Linear(c.d_model, c.q_dim, bias=False)
        self.o_proj = nn.Linear(c.q_dim, c.d_model, bias=False)
        self.conv = nn.Conv1d(
            3 * c.q_dim, 3 * c.q_dim, c.gdn_conv_kernel, groups=3 * c.q_dim, bias=False
        )
        self.norm = RMSNorm(c.head_dim, c.norm_eps)

    def _project(self, x, position_ids, cache):
        c = self.config
        width = c.gdn_conv_kernel
        qkv = torch.cat((self.q_proj(x), self.k_proj(x), self.v_proj(x)), -1).transpose(1, 2)
        history = (
            F.pad(qkv, (width - 1, 0)) if cache is None else torch.cat((cache.conv_state, qkv), 2)
        )
        if position_ids is None:
            y = self.conv(history)
        else:
            # [B, 3*H*d_head, T, kernel]: zero conv taps reaching past the start of the document.
            offsets = torch.arange(width - 1, -1, -1, device=x.device)
            windows = history.unfold(2, width, 1)
            valid = position_ids[:, None, :, None] >= offsets
            y = (windows.masked_fill(~valid, 0) * self.conv.weight).sum(-1)
        if cache is not None and width > 1:
            cache.conv_state.copy_(history[:, :, 1 - width :].detach())
        q, k, v = (
            F.silu(y.transpose(1, 2))
            .unflatten(-1, (3, c.n_heads, c.head_dim))
            .transpose(1, 3)
            .unbind(2)
        )
        # Unit-norm keys give I - beta*k*k^T eigenvalue 1 - beta along k, avoiding write blowup.
        q = F.normalize(q.float(), p=2, dim=-1)
        k = F.normalize(k.float(), p=2, dim=-1)
        alpha = self.alpha_proj(x).float().sigmoid().transpose(1, 2)
        beta = self.beta_proj(x).float().sigmoid().transpose(1, 2)
        if position_ids is not None:
            alpha = alpha.masked_fill(position_ids[:, None] == 0, 0.0)
        return q, k, v.float(), alpha, beta  # [B,H,T,d_head] × 3, [B,H,T] × 2

    @staticmethod
    def _recurrent(q, k, v, alpha, beta, state):
        """Decay state, apply delta correction for the current key only, then read updated state."""
        outputs = []
        for i in range(q.size(2)):
            key = k[:, :, i : i + 1]
            state = state * alpha[:, :, i, None, None]
            delta = beta[:, :, i, None, None] * (v[:, :, i : i + 1] - key @ state)
            state = state + key.transpose(-1, -2) @ delta
            outputs.append(q[:, :, i : i + 1] @ state)
        return torch.cat(outputs, 2), state

    def _chunkwise(self, q, k, v, alpha, beta, state):
        """WY form: each write U depends only on strictly earlier writes (one triangular solve)."""
        outputs = []
        size = self.config.gdn_chunk_size
        for start in range(0, q.size(2), size):
            sl = slice(start, start + size)
            query, key, value = q[:, :, sl], k[:, :, sl], v[:, :, sl]
            a, b = alpha[:, :, sl], beta[:, :, sl, None]
            # A_ij = prod_{j<s<=i} alpha_s. Per-column cumprod past j crosses an exact zero
            # at doc boundaries, keeping backward strictly zero without prefix-sum drift.
            n = a.size(-1)
            below = torch.ones((n, n), device=a.device, dtype=torch.bool).tril(-1)
            decay = torch.where(below, a[..., None], 1.0).cumprod(-2).tril()
            initial = a.cumprod(-1)[..., None]
            # (I + tril(β A ⊙ KKᵀ,-1)) U = β(V - diag(initial) K S_in)
            kt = key.transpose(-1, -2)
            lower = (b * decay * (key @ kt)).tril(-1)
            rhs = b * (value - initial * (key @ state))
            writes = torch.linalg.solve_triangular(lower, rhs, upper=False, unitriangular=True)
            outputs.append(initial * (query @ state) + ((query @ kt) * decay) @ writes)
            state = initial[:, :, -1:] * state + kt @ (decay[:, :, -1, :, None] * writes)
        return torch.cat(outputs, 2), state

    def _run(self, x, position_ids, doc_ids, cache, kernel):
        if position_ids is None and doc_ids is not None:
            position_ids = local_positions(document_starts(doc_ids))[:, -x.size(1) :]
        q, k, v, a, b = self._project(x, position_ids, cache)
        state = (
            cache.state if cache is not None else q.new_zeros(*q.shape[:2], q.size(-1), v.size(-1))
        )
        with torch.autocast(x.device.type, enabled=False):
            y, state = kernel(q, k, v, a, b, state)
        if cache is not None:
            cache.state.copy_(state.detach())
            cache.seq_len += x.size(1)
        y = self.norm(y.to(x.dtype)).transpose(1, 2).flatten(2)  # [B,H,T,d_head] -> [B,T,H*d_head]
        return self.o_proj(y * self.o_gate_proj(x).sigmoid())

    def forward_chunkwise(self, x, position_ids=None, doc_ids=None, cache=None):
        return self._run(x, position_ids, doc_ids, cache, self._chunkwise)

    def forward_recurrent(self, x, position_ids=None, doc_ids=None, cache=None):
        return self._run(x, position_ids, doc_ids, cache, self._recurrent)

    def forward(self, x, position_ids=None, doc_ids=None, cache=None):
        run = self.forward_recurrent if x.size(1) == 1 else self.forward_chunkwise
        return run(x, position_ids, doc_ids, cache)

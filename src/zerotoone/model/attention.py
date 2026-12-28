"""Visibility uses absolute positions; RoPE uses document-local positions."""

import torch
from torch import nn
from torch.nn import functional as F

from ..kernels.attention import attention as _kernel_attention
from .cache import RingBufferSWACache
from .norm import QKRMSNorm
from .rope import RotaryEmbedding


def visibility(queries, keys, doc_ids=None, window=None):
    """Broadcast [T_q] and [B, T_kv] to [B, 1, T_q, T_kv]; True means visible."""
    delta = queries[:, None] - keys[:, None, :]
    mask = delta >= 0
    if window is not None:
        mask = mask & (delta < window)
    if doc_ids is not None:
        # Doc history may keep only the latest W entries; anchor at the last query
        # to translate absolute key positions into local buffer indices.
        keys = keys - (queries[-1] + 1 - doc_ids.size(1))
        mask = mask & (
            doc_ids[:, -queries.numel() :, None]
            == doc_ids.gather(1, keys.expand(doc_ids.size(0), -1))[:, None, :]
        )
    return mask[:, None]


def sdpa(q, k, v, mask, scale):
    # Non-square native causal SDPA aligns top-left, so single-step decode would see only key 0.
    causal = mask is None and q.size(2) == k.size(2)
    grouped = q.size(1) != k.size(1)
    try:
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=causal, scale=scale, enable_gqa=grouped
        )
    except (TypeError, RuntimeError) as error:
        if isinstance(error, torch.OutOfMemoryError) or not grouped:
            raise
        repeat = q.size(1) // k.size(1)
        return F.scaled_dot_product_attention(
            q,
            k.repeat_interleave(repeat, 1),
            v.repeat_interleave(repeat, 1),
            attn_mask=mask,
            is_causal=causal,
            scale=scale,
        )


def gate_projection(c, width):
    if c.gate_granularity == "none":
        return None
    return nn.Linear(
        c.d_model, c.n_heads if c.gate_granularity == "headwise" else width, bias=False
    )


def gated_output(y, x, gate_proj):
    # Gate is applied after attention aggregation; broadcast last dim is 1 or per-head value width.
    y = y.transpose(1, 2)  # [B,H,T,d_head] -> [B,T,H,d_head]
    if gate_proj is not None:
        y = y * gate_proj(x).unflatten(-1, (y.size(2), -1)).sigmoid()
    return y.flatten(2)


class GatedGQA(nn.Module):
    """Grouped-query attention keeps H query heads while caching only H_kv key/value groups."""

    def __init__(self, config, layer_idx=0):
        super().__init__()
        c = self.config = config
        self.window = c.window(layer_idx)
        self.q_proj = nn.Linear(c.d_model, c.q_dim, bias=False)
        self.k_proj = nn.Linear(c.d_model, c.kv_dim, bias=False)
        self.v_proj = nn.Linear(c.d_model, c.kv_dim, bias=False)
        self.o_proj = nn.Linear(c.q_dim, c.d_model, bias=False)
        self.gate_proj = gate_projection(c, c.q_dim)
        self.qk_norm = QKRMSNorm(c.head_dim, c.norm_eps) if c.qk_norm else None
        glob = c.is_global_layer(layer_idx)
        self.rope = RotaryEmbedding(
            c.head_dim,
            c.global_rope_theta if glob else c.local_rope_theta,
            c.global_rotary_fraction if glob else c.local_rotary_fraction,
            c.partial_rope_mode,
            yarn_scale=c.yarn_scale if glob else 1.0,
            max_seq_len=c.max_seq_len,
            original_max_position_embeddings=c.original_max_position_embeddings or c.max_seq_len,
        )

    def forward(
        self,
        x,
        position_ids,
        doc_ids=None,
        cache=None,
        *,
        v0=None,
        value_residual=None,
        block_masks=None,
    ):
        c = self.config
        start = cache.seq_len if cache is not None else 0
        end = start + x.size(1)
        q = (
            self.q_proj(x).unflatten(-1, (c.n_heads, c.head_dim)).transpose(1, 2)
        )  # [B,T,D] -> [B,H,T,d_head]
        k = self.k_proj(x).unflatten(-1, (c.n_kv_heads, c.head_dim)).transpose(1, 2)
        v = self.v_proj(x).unflatten(-1, (c.n_kv_heads, c.head_dim)).transpose(1, 2)
        if value_residual is not None and v0 is not None:
            v = value_residual(v, v0)
        if c.use_value_residual and v0 is None:
            v0 = v  # Pass only V for the current tokens; cached prefix values were already mixed.
        if self.qk_norm is not None:
            q, k = self.qk_norm(q, k)
        q, k = self.rope(q, k, position_ids, capacity=end)
        if isinstance(cache, RingBufferSWACache):
            k, v, keys = cache.update(k, v)
        else:
            if cache is not None:
                k, v = cache.update(k, v)
            keys = torch.arange(end, device=x.device)[None]
        scale = self.rope.mscale * c.head_dim**-0.5
        if block_masks is not None and cache is None:
            y = _kernel_attention(
                q, k, v, doc_ids=doc_ids, window=self.window, scale=scale, block_masks=block_masks
            )
        elif not start and doc_ids is None and (not self.window or end <= self.window):
            y = sdpa(q, k, v, None, scale)
        else:
            y = self._masked_attention(q, k, v, keys, doc_ids, start, end, scale)
        return self.o_proj(gated_output(y, x, self.gate_proj)), v0

    def _masked_attention(self, q, k, v, keys, doc_ids, start, end, scale):
        """Tile mask construction so long local prefill takes O(T*W) pairs instead of O(T^2)."""
        outputs = []
        tile = max(128, self.window) if self.window else 1024
        prefix = k.size(2) - q.size(2)
        for i in range(0, q.size(2), tile):
            j = min(i + tile, q.size(2))
            # First tile reads the full (possibly wrapped) ring; subsequent tiles have
            # their entire window inside the newly appended contiguous keys.
            left = prefix + i - self.window + 1 if i and self.window else 0
            right = prefix + j
            docs = (
                doc_ids[:, : doc_ids.size(1) - (end - start - j)] if doc_ids is not None else None
            )
            mask = visibility(
                torch.arange(start + i, start + j, device=q.device),
                keys[:, left:right],
                docs,
                self.window,
            )
            outputs.append(
                sdpa(q[:, :, i:j], k[:, :, left:right], v[:, :, left:right], mask, scale)
            )
        return torch.cat(outputs, 2) if len(outputs) > 1 else outputs[0]

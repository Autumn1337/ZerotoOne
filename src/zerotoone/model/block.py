"""The residual stream carries cross-layer state; mixer and FFN own separate norm parameters."""

import torch
from torch import nn

from .attention import GatedGQA
from .ffn import make_ffn
from .moe import DeepSeekMoE
from .norm import RMSNorm


class ValueResidual(nn.Module):
    """Per-KV-head mix weight with layer-0 values; zero logit gives an equal 50/50 blend."""

    def __init__(self, n_kv_heads):
        super().__init__()
        self.logit = nn.Parameter(torch.zeros(n_kv_heads))

    def forward(self, current_v, first_v):
        alpha = self.logit.sigmoid()[None, :, None, None].to(current_v.dtype)
        return torch.lerp(current_v, first_v, alpha)


class TransformerBlock(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        c = self.config = config
        self.attn_norm = RMSNorm(c.d_model, c.norm_eps)
        self.ffn_norm = RMSNorm(c.d_model, c.norm_eps)
        if c.norm_placement == "peri":
            self.post_attn_norm = RMSNorm(c.d_model, c.norm_eps)
            self.post_ffn_norm = RMSNorm(c.d_model, c.norm_eps)
        self.value_residual = None
        match c.layer_mixer_type(layer_idx):
            case "mla":
                from .frontier.mla import MultiHeadLatentAttention

                self.mixer = MultiHeadLatentAttention(c, layer_idx)
            case "gdn":
                from .frontier.gated_deltanet import GatedDeltaNetAttention

                self.mixer = GatedDeltaNetAttention(c, layer_idx)
            case "gqa":
                self.mixer = GatedGQA(c, layer_idx)
                first = c.local_global_ratio if c.attn_type == "hybrid_gdn" else 0
                if c.use_value_residual and layer_idx > first:
                    self.value_residual = ValueResidual(c.n_kv_heads)
        self.ffn = (
            DeepSeekMoE(c)
            if c.use_moe and layer_idx >= c.n_dense_first_layers
            else make_ffn(c, c.d_ff)
        )

    def forward(
        self,
        x,
        position_ids,
        doc_ids=None,
        cache=None,
        v0=None,
        *,
        block_masks=None,
        moe_backend=None,
    ):
        h = self.attn_norm(x)
        if isinstance(self.mixer, GatedGQA):
            y, v0 = self.mixer(
                h,
                position_ids,
                doc_ids,
                cache,
                v0=v0,
                value_residual=self.value_residual,
                block_masks=block_masks,
            )
        else:
            # Without packing, use native causal conv to avoid unfolding [B, 3*H*d_head, T, kernel].
            pos = position_ids if doc_ids is not None or self.config.attn_type == "mla" else None
            y = self.mixer(h, pos, doc_ids, cache)
        # Peri-norm normalizes only the new branch, leaving the identity residual path unscaled.
        peri = self.config.norm_placement == "peri"
        x = x + (self.post_attn_norm(y) * self.config.post_norm_scale if peri else y)
        h = self.ffn_norm(x)
        if isinstance(self.ffn, DeepSeekMoE):
            if moe_backend is None:
                y, aux, stats = self.ffn(h)
            else:
                y, aux, stats, _ = self.ffn.forward_with_counts(h, grouped_backend=moe_backend)
        else:
            y, aux, stats = self.ffn(h), x.new_zeros((), dtype=torch.float32), None
        x = x + (self.post_ffn_norm(y) * self.config.post_norm_scale if peri else y)
        return x, v0, aux, stats

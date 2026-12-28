"""Sequential multi-token prediction; depth d starts at 1 and sees inputs at most up to x[t+d]."""

from dataclasses import replace

import torch
from torch import nn

from ..block import TransformerBlock
from ..norm import RMSNorm
from ..rope import document_starts, local_positions


class SequentialMTPModule(nn.Module):
    def __init__(self, config, depth=0):
        super().__init__()
        d = config.d_model
        self.hidden_norm = RMSNorm(d, config.norm_eps)
        self.token_norm = RMSNorm(d, config.norm_eps)
        self.proj = nn.Linear(2 * d, d, bias=False)
        # Draft blocks start from hidden states without carrying layer-0 V from the trunk.
        self.block = TransformerBlock(
            replace(config, use_value_residual=False), config.n_layers + depth
        )

    def forward(self, h_prev, next_embeddings, position_ids, doc_ids=None, cache=None):
        fused = torch.cat((self.hidden_norm(h_prev), self.token_norm(next_embeddings)), -1)
        h, _, aux, _ = self.block(
            self.proj(fused), position_ids, doc_ids, cache
        )  # [B,T,2D] -> [B,T,D]
        return h, aux

    def draft_step(self, h_prev, next_token_id, model, cache=None):
        """Each draft depth owns its cache while sharing embeddings and lm_head with the trunk."""
        start = cache.seq_len if cache is not None else 0
        ids = next_token_id.view(h_prev.size(0), -1)
        pos = torch.arange(start, start + ids.size(1), device=ids.device)[None]
        h, _ = self(h_prev, model.embed_tokens(ids), pos, cache=cache)
        return h, model.lm_head(h)


def mtp_targets(input_ids, doc_ids, depth):
    """Keep only positions where [t, t+1+d] stays in one doc segment, even when doc IDs repeat."""
    shift = depth + 1
    target = input_ids[:, shift:]
    if doc_ids is None:
        return target
    segments = document_starts(doc_ids).cumsum(1)
    return target.masked_fill(segments[:, shift:] != segments[:, :-shift], -100)


def compute_mtp_loss(model, hidden_states, input_ids, doc_ids=None, *, chunk_size=1024):
    """Trim targetless tails per depth, average across depths, and apply mtp_loss_weight."""
    h = hidden_states
    loss = h.new_zeros((), dtype=torch.float32)
    for depth, module in enumerate(model.mtp_modules, 1):
        targets = mtp_targets(input_ids, doc_ids, depth)
        t = targets.size(1)
        if not t:
            break
        docs = None if doc_ids is None else doc_ids[:, :t]
        pos = (
            torch.arange(t, device=h.device)[None]
            if docs is None
            else local_positions(document_starts(docs))
        )
        # Bind position t to its original doc so invalid tail states never leak into the next doc.
        h, aux = module(h[:, :t], model.embed_tokens(input_ids[:, depth:-1]), pos, docs)
        loss = loss + model.compute_loss(h, targets, aux, chunk_size=chunk_size).loss
    return loss * (model.config.mtp_loss_weight / max(1, len(model.mtp_modules)))

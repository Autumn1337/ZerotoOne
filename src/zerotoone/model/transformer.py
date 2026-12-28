"""Causal language model and chunked linear cross-entropy reduced over valid tokens."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .block import TransformerBlock
from .cache import KVCache
from .config import ModelConfig
from .initialization import apply_model_init
from .moe import DeepSeekMoE, MoERouterStats
from .norm import RMSNorm
from .rope import PackedLayout, document_starts, local_positions


@dataclass(frozen=True)
class LossOutput:
    loss: Tensor
    ce_loss: Tensor
    z_loss: Tensor
    aux_loss: Tensor
    valid_tokens: int


def prepare_positions(input_ids, doc_ids, packed_layout, cache):
    """Compute position and document IDs for standard or packed decoding.

    In packed decoding only the leading segment may continue the cached prefix;
    local coordinates reset after the first document boundary in the chunk.
    """
    b, t = input_ids.shape
    if not t:
        raise ValueError("input sequence must be non-empty")
    start = cache.seq_len if cache is not None else 0
    if cache is not None and cache.capacity is not None and start + t > cache.capacity:
        raise ValueError("input length exceeds global cache capacity")
    if packed_layout is not None:
        doc_ids = packed_layout.doc_ids
    if doc_ids is None:
        if cache is not None and cache.docs is not None:
            doc_ids = cache.docs[:, -1:].expand(-1, t)
        else:
            return torch.arange(start, start + t, device=input_ids.device).expand(b, -1), None
    if doc_ids.shape != input_ids.shape:
        raise ValueError("doc_ids must match input_ids shape")
    doc_ids = doc_ids.int()
    positions = (
        packed_layout.position_ids
        if packed_layout is not None
        else local_positions(document_starts(doc_ids))
    )
    if cache is not None:
        if start:
            if cache.docs is None:
                raise ValueError(
                    "packed inference requires passing doc_ids starting from the prefix"
                )
            continued = cache.docs[:, -1:] == doc_ids[:, :1]
            first = doc_ids == doc_ids[:, :1]
            positions = positions + (continued & first) * (cache.local_pos[:, -1:] + 1)
            doc_ids = torch.cat((cache.docs, doc_ids), 1)
            history = torch.cat((cache.local_pos, positions), 1)
        else:
            history = positions
        cache.local_pos = history[:, -cache.doc_history :].clone()
        cache.docs = doc_ids[:, -cache.doc_history :].clone()
    return positions, doc_ids


class _LanguageModel(nn.Module):
    """Shared embedding, LM head, and loss contract; subclasses define depth unrolling."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.d_model)
        self.final_norm = RMSNorm(config.d_model, config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight
        self.latest_moe_stats: list[MoERouterStats] = []

    def forward(
        self, input_ids, doc_ids=None, kv_cache=None, *, packed_layout=None, logits_to_keep=None
    ):
        h, aux, cache = self.forward_hidden(
            input_ids, doc_ids, kv_cache, packed_layout=packed_layout
        )
        return self._project_logits(h, aux, cache, logits_to_keep)

    def _project_logits(self, h, aux, cache, logits_to_keep):
        if logits_to_keep is not None and logits_to_keep < 0:
            raise ValueError("logits_to_keep must be non-negative")
        if logits_to_keep:
            h = h[:, -logits_to_keep:]
        logits = self.lm_head(h)  # [B,T,D] -> [B,T,V]
        if self.config.z_loss_coeff:
            aux = aux + self.config.z_loss_coeff * logits.float().logsumexp(-1).square().mean()
        return logits, aux, cache

    def compute_loss(
        self,
        hidden_states,
        target_ids,
        aux_loss=None,
        *,
        z_loss_coeff=None,
        chunk_size=1024,
        reduction="mean",
    ) -> LossOutput:
        """Compute CE, z-loss, and auxiliary loss from forward_hidden outputs.

        Under reduction='sum', aux_loss is weighted by valid_tokens so microbatches divide once.
        """
        if (
            reduction not in ("mean", "sum")
            or chunk_size <= 0
            or target_ids.shape != hidden_states.shape[:-1]
        ):
            raise ValueError("invalid reduction, chunk_size, or target_ids shape")
        from ..kernels.linear_ce import fused_chunked_linear_cross_entropy

        coeff = self.config.z_loss_coeff if z_loss_coeff is None else z_loss_coeff
        result = fused_chunked_linear_cross_entropy(
            hidden_states,
            self.lm_head.weight,
            target_ids,
            z_loss_coeff=coeff,
            chunk_size=chunk_size,
        )
        valid = int(result.valid_tokens)
        div = max(1, valid) if reduction == "mean" else 1
        ce, z = result.ce_sum / div, result.z_sum / div
        aux = ce.new_zeros(()) if aux_loss is None else aux_loss * (valid / div)
        return LossOutput((result.ce_sum + result.z_sum) / div + aux, ce, z, aux, valid)

    @torch.no_grad()
    def step_moe_biases(self, gamma=1e-3, global_counts=None):
        """Accepts [E] or [microbatches, E] per layer; cross-rank reduce is done by trainer."""
        counts = (
            global_counts
            if global_counts is not None
            else [s.expert_counts for s in self.latest_moe_stats]
        )
        experts = [
            m
            for name, m in self.named_modules()
            if isinstance(m, DeepSeekMoE) and not name.startswith("mtp_modules.")
        ]
        if len(counts) != len(experts):
            raise ValueError("expected one count tensor per MoE layer")
        for moe, count in zip(experts, counts, strict=True):
            moe.update_expert_bias(count.reshape(-1, self.config.n_routed_experts).sum(0), gamma)


class ZerotoOneForCausalLM(_LanguageModel):
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.layers = nn.ModuleList(TransformerBlock(config, i) for i in range(config.n_layers))
        self.mtp_modules = nn.ModuleList()
        if config.mtp_depth:
            from .frontier.mtp import SequentialMTPModule

            self.mtp_modules.extend(SequentialMTPModule(config, i) for i in range(config.mtp_depth))
        apply_model_init(self, config)

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse)
        # Materializing meta submodules with to_empty can break shared parameter references.
        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight
        return self

    def forward_hidden(
        self,
        input_ids: Tensor,
        doc_ids: Tensor | None = None,
        kv_cache: KVCache | None = None,
        *,
        packed_layout: PackedLayout | None = None,
    ):
        positions, docs = prepare_positions(input_ids, doc_ids, packed_layout, kv_cache)
        x = self.embed_tokens(input_ids)  # [B,T] -> [B,T,D]
        aux = x.new_zeros((), dtype=torch.float32)
        v0 = None
        self.latest_moe_stats = []
        for i, block in enumerate(self.layers):
            state = kv_cache.layers[i] if kv_cache is not None else None
            x, v0, loss, stats = block(x, positions, docs, state, v0)
            aux = aux + loss
            if stats is not None:
                self.latest_moe_stats.append(stats)
        return self.final_norm(x), aux, kv_cache

from typing import NamedTuple

import torch
from torch import nn

from ..kernels.attention import build_block_masks
from ..kernels.linear_ce import fused_chunked_linear_cross_entropy
from ..model.transformer import prepare_positions
from .config import TrainConfig


class TrainStepOutput(NamedTuple):
    ce_sum: torch.Tensor
    z_sum: torch.Tensor
    valid_tokens: torch.Tensor
    aux_sum: torch.Tensor
    num_sequences: int
    log_z_mean: torch.Tensor
    expert_counts_gpu: torch.Tensor


class TrainLM(nn.Module):
    """Compute loss inside the root forward so FSDP keeps the tied embedding unsharded across the head."""

    def __init__(self, model, config=None):
        super().__init__()
        self.model = model
        self.config = config or TrainConfig()

    def forward(self, input_ids, target_ids, doc_ids=None, packed_layout=None, block_masks=None):
        with torch.autocast(
            input_ids.device.type, dtype=torch.bfloat16, enabled=self.config.precision == "bf16"
        ):
            return self._compute(input_ids, target_ids, doc_ids, packed_layout, block_masks)

    def _compute(self, input_ids, target_ids, doc_ids, packed_layout, block_masks):
        model, c = self.model, self.config
        pos, docs = prepare_positions(input_ids, doc_ids, packed_layout, None)
        masks = block_masks or build_block_masks(
            docs,
            model.config.sliding_window,
            input_ids=input_ids,
            packed_layout=packed_layout,
            backend=c.attention_backend,
        )
        h = model.embed_tokens(input_ids)
        if c.precision == "bf16":
            h = h.bfloat16()
        aux = h.new_zeros((), dtype=torch.float32)
        counts = []
        v0 = None
        for block in model.layers:
            if c.regional_compile and hasattr(block.mixer, "rope"):
                block.mixer.rope.prepare_cache(h.device, h.size(1))
            h, v0, a, n = block(h, pos, docs, v0=v0, block_masks=masks, moe_backend=c.moe_backend)
            aux = aux + a
            if n is not None:
                counts.append(n.detach())
        loss = fused_chunked_linear_cross_entropy(
            model.final_norm(h),
            model.lm_head.weight,
            target_ids,
            z_loss_coeff=c.z_loss_coeff,
            chunk_size=c.ce_chunk_size,
            backend=c.ce_backend,
        )
        total = torch.stack(counts) if counts else aux.new_empty(0, model.config.n_routed_experts)
        return TrainStepOutput(
            loss.ce_sum, loss.z_sum, loss.valid_tokens, aux, len(input_ids), loss.log_z_mean, total
        )

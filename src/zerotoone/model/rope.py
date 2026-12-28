"""Document-local positions drive RoPE; absolute cached positions govern attention causality."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class PackedLayout:
    doc_ids: Tensor
    position_ids: Tensor
    cu_seqlens: Tensor | None
    max_seqlen: int
    valid_tokens: int


def document_starts(doc_ids):
    # Every row starts a fresh segment even if adjacent rows share the same doc ID.
    starts = torch.ones_like(doc_ids, dtype=torch.bool)
    starts[:, 1:] = doc_ids[:, 1:] != doc_ids[:, :-1]
    return starts


def local_positions(starts):
    # Running cummax broadcasts the latest document start index to every token in that document.
    t = torch.arange(starts.size(1), device=starts.device)
    return t - torch.where(starts, t, 0).cummax(1).values


def build_packed_layout(doc_ids, target_ids=None, compute_cu_seqlens=True) -> PackedLayout:
    if (
        doc_ids.ndim != 2
        or not doc_ids.numel()
        or (target_ids is not None and target_ids.shape != doc_ids.shape)
    ):
        raise ValueError(
            "doc_ids and target_ids must be non-empty [B, T] tensors of the same shape"
        )
    starts = document_starts(doc_ids)
    pos = local_positions(starts)
    cu = None
    if compute_cu_seqlens:
        offsets = starts.flatten().nonzero().flatten()
        cu = torch.cat((offsets, offsets.new_tensor([doc_ids.numel()]))).int()
    valid = doc_ids.numel() if target_ids is None else int((target_ids != -100).sum())
    return PackedLayout(doc_ids.int(), pos, cu, int(pos.max()) + 1, valid)


class RotaryEmbedding(nn.Module):
    """Adjacent channels form complex pairs; freq tables stay FP32 and rebuild on device change."""

    def __init__(
        self,
        head_dim,
        base,
        rotary_fraction,
        partial_mode="proportional",
        yarn_scale=1.0,
        max_seq_len=4096,
        original_max_position_embeddings: int | None = None,
    ):
        super().__init__()
        if (
            not 0 <= rotary_fraction <= 1
            or head_dim * rotary_fraction % 2
            or partial_mode not in ("proportional", "truncated")
            or yarn_scale < 1
            or base <= 1
        ):
            raise ValueError("invalid rotary dimension, base, partial_mode, or yarn_scale")
        self.d_rot = int(head_dim * rotary_fraction)
        self.denominator = head_dim if partial_mode == "proportional" else self.d_rot
        self.base = base
        self.max_seq_len = max_seq_len
        self.original_max_position_embeddings = (
            max_seq_len
            if original_max_position_embeddings is None
            else original_max_position_embeddings
        )
        if (
            type(self.original_max_position_embeddings) is not int
            or self.original_max_position_embeddings <= 0
        ):
            raise ValueError("original_max_position_embeddings must be a positive int")
        self.yarn_scale = yarn_scale
        # Pass temperature to SDPA so scaling the rotary subspace does not alter Q/K norms.
        self.mscale = 1 + 0.1 * math.log(yarn_scale) if self.d_rot else 1.0
        self.cos_cached = self.sin_cached = None

    def frequencies(self, device):
        pairs = torch.arange(self.d_rot // 2, dtype=torch.float32, device=device)
        freq = self.base ** (-2 * pairs / self.denominator)
        if self.yarn_scale > 1:
            # Keep high frequencies (>=32 turns in the original context) unscaled and
            # linearly interpolate low frequencies (<1 turn).
            def boundary(turns):
                return (
                    self.denominator
                    * math.log(self.original_max_position_embeddings / (2 * math.pi * turns))
                    / (2 * math.log(self.base))
                )

            lo = max(0, math.floor(boundary(32)))
            hi = min(self.d_rot // 2 - 1, math.ceil(boundary(1)))
            ramp = ((pairs - lo) / max(hi - lo, 1e-3)).clamp(0, 1)
            freq = freq * (1 - ramp + ramp / self.yarn_scale)
        return freq

    def prepare_cache(self, device, needed):
        """Share one freq table across compile and recompute so fwd/bwd trace identical graphs."""
        if not self.d_rot:
            return
        table = self.cos_cached
        if table is None or table.device != device or len(table) < needed:
            size = max(needed, 2 * len(table) if table is not None else 16)
            # Tables warmed up under inference may be reused in backward; allocate normal tensors.
            with torch.inference_mode(False):
                phase = torch.outer(
                    torch.arange(size, device=device, dtype=torch.float32),
                    self.frequencies(device),
                )
                self.cos_cached, self.sin_cached = phase.cos(), phase.sin()
                if not torch.compiler.is_compiling():
                    # Prevent differing local/global d_rot from causing Dynamo to generalize
                    # the rotary dim as SymInt, which degrades FlexAttention backward strides.
                    torch._dynamo.mark_static(self.cos_cached, 1)
                    torch._dynamo.mark_static(self.sin_cached, 1)

    def forward(self, q, k, position_ids, *, capacity=None):
        if not self.d_rot:
            return q, k
        needed = capacity if capacity is not None else int(position_ids.max()) + 1
        self.prepare_cache(q.device, needed)
        cos = self.cos_cached[position_ids][:, None]  # [B,1,T,d_rot/2]
        sin = self.sin_cached[position_ids][:, None]

        def rotate(x):
            a, b = x[..., : self.d_rot].float().unflatten(-1, (-1, 2)).unbind(-1)
            rotated = (
                torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2).to(x.dtype)
            )
            if self.d_rot == x.size(-1):
                return rotated
            return torch.cat((rotated, x[..., self.d_rot :]), -1)

        return rotate(q), rotate(k)

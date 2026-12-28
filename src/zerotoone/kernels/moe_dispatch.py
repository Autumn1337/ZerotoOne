from typing import NamedTuple

import torch

from .dispatch import optional, use_triton

_TritonCombine = optional("zerotoone.kernels.triton_ops.moe_permute", "Combine")


class MoEDispatchPlan(NamedTuple):
    perm: torch.Tensor
    inv_perm: torch.Tensor
    expert_counts: torch.Tensor
    expert_offsets: torch.Tensor


def prepare_moe_dispatch(topk_idx, n_experts):
    """Fixed-size scatter replaces dynamic bincount to avoid CUDA host sync on max index."""
    ids = topk_idx.flatten().long()
    perm = ids.argsort(stable=True)
    inv = torch.empty_like(perm).scatter_(0, perm, torch.arange(len(ids), device=ids.device))
    counts = ids.new_zeros(n_experts, dtype=torch.int32)
    counts.scatter_add_(0, ids, torch.ones_like(ids, dtype=torch.int32))
    return MoEDispatchPlan(perm, inv, counts, counts.cumsum(0, dtype=torch.int32))


def moe_unpermute_combine_reference(y_sorted, inv_perm, topk_weights, *, backend="pytorch"):
    ordered = y_sorted[inv_perm].view(*topk_weights.shape, -1)
    return (ordered.float() * topk_weights.float()[..., None]).sum(1).to(y_sorted.dtype)


def moe_unpermute_combine(y_sorted, inv_perm, topk_weights, *, backend="auto"):
    if use_triton(y_sorted, backend) and _TritonCombine is not None:
        return _TritonCombine.apply(
            y_sorted.contiguous(), inv_perm.contiguous(), topk_weights.contiguous()
        )
    return moe_unpermute_combine_reference(y_sorted, inv_perm, topk_weights)

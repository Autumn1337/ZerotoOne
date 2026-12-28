import math
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, Shard

from .distributed import shard_group


def compute_global_grad_norm(parameters, *, dp_group=None, norm_type=2.0):
    """Reduce only sharded squared norms so replicated gradients are counted once."""
    if norm_type != 2:
        raise ValueError("Only L2 norm is supported")
    params = list(parameters)
    sums = torch.zeros(2, device=params[0].device if params else "cpu")
    energy_group = None
    for p in params:
        if energy_group is None and isinstance(p, DTensor) and p.device_mesh.ndim > 1:
            energy_group = shard_group(p)
        g = p.grad
        if g is None:
            continue
        sharded = isinstance(g, DTensor) and any(isinstance(place, Shard) for place in g.placements)
        local = g.to_local() if isinstance(g, DTensor) else g
        sums[int(sharded)] += local.float().square().sum()
    if dist.is_initialized() and dp_group is not False:
        dist.all_reduce(sums[1], group=energy_group if energy_group is not None else dp_group)
    norm = sums.sum().sqrt()
    finite = torch.isfinite(norm).int()
    if dist.is_initialized() and dp_group is not False:
        # If any replica has a non-finite norm, all replicas must skip the update together.
        dist.all_reduce(finite, op=dist.ReduceOp.MIN, group=dp_group)
    return norm, bool(finite)


@dataclass(frozen=True)
class ClipResult:
    global_norm: torch.Tensor
    all_finite: bool
    clip_coef: float


def clip_grad_norm(parameters, max_norm, *, dp_group=None):
    params = list(parameters)
    norm, ok = compute_global_grad_norm(params, dp_group=dp_group)
    if not ok:
        return ClipResult(norm, False, 1.0)
    limit = max_norm.threshold(float(norm)) if isinstance(max_norm, ZClip) else max_norm
    if limit <= 0:
        raise ValueError("Clipping threshold must be positive")
    coef = min(1.0, limit / max(float(norm), 1e-30))
    if coef < 1:
        for p in params:
            if p.grad is not None:
                p.grad.mul_(coef)
    return ClipResult(norm, True, coef)


class ZClip:
    def __init__(self, alpha=0.97, z_thresh=2.5, warmup_steps=25, warmup_max_norm=1.0):
        if not 0 <= alpha < 1 or z_thresh <= 0 or warmup_steps < 0 or warmup_max_norm <= 0:
            raise ValueError("Invalid ZClip parameters")
        self.alpha, self.z_thresh, self.warmup_steps, self.warmup_max_norm = (
            alpha,
            z_thresh,
            warmup_steps,
            warmup_max_norm,
        )
        self.steps = 0
        self.mean = self.variance = 0.0

    def threshold(self, norm):
        limit = (
            self.warmup_max_norm
            if self.steps < self.warmup_steps or not self.mean
            else self.mean + self.z_thresh * math.sqrt(self.variance)
        )
        if math.isfinite(norm):
            # Update the EMA with the clipped norm so a single spike does not corrupt subsequent thresholds.
            delta = min(norm, limit) - self.mean
            a = self.alpha if self.steps else 0.0
            self.mean += (1 - a) * delta
            self.variance = a * (self.variance + (1 - a) * delta**2)
            self.steps += 1
        return limit

    def clip_grad_norm(self, parameters, *, dp_group=None):
        return clip_grad_norm(parameters, self, dp_group=dp_group)

    def state_dict(self):
        return vars(self).copy()

    def load_state_dict(self, state):
        vars(self).update(state)

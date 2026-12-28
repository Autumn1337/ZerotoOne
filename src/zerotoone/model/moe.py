"""Router bias affects only top-k selection; the trainer updates it after reducing global counts."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..kernels.grouped_mm import grouped_gemm
from ..kernels.moe_dispatch import moe_unpermute_combine, prepare_moe_dispatch
from .ffn import make_ffn


@dataclass
class MoERouterStats:
    expert_counts: Tensor
    max_to_mean_load: float
    routing_entropy: float
    dead_experts: int
    shared_rms: float
    routed_rms: float
    bias_range: float


class DeepSeekMoE(nn.Module):
    def __init__(self, config):
        super().__init__()
        c = self.config = config
        e, d, f = c.n_routed_experts, c.d_model, c.d_ff_expert
        self.router = nn.Linear(d, e, bias=False)
        self.register_buffer("expert_bias", torch.zeros(e, dtype=torch.float32))
        self.shared = make_ffn(c, c.d_ff_shared) if c.d_ff_shared else None
        if c.ffn_type == "swiglu":
            self.w_gate_up = nn.Parameter(torch.empty(e, 2 * f, d))
        else:
            self.w_up = nn.Parameter(torch.empty(e, f, d))
        self.w_down = nn.Parameter(torch.empty(e, d, f))
        for weight in self.parameters(recurse=False):
            nn.init.normal_(weight, std=c.init_std)

    def _apply(self, fn, recurse=True):
        # .bfloat16() must not quantize small cross-step accumulated router biases.
        bias = self.expert_bias
        super()._apply(fn, recurse)
        if bias.is_meta or self.expert_bias.is_meta:
            self.expert_bias = self.expert_bias.float()
            return self
        self.expert_bias = bias.to(device=self.expert_bias.device, dtype=torch.float32)
        return self

    def route(self, flat_x):
        c = self.config
        with torch.autocast(flat_x.device.type, enabled=False):
            scores = F.linear(flat_x.float(), self.router.weight.float()).sigmoid()  # [B*T,E]
        idx = (scores + self.expert_bias).topk(c.n_active_experts, -1).indices
        weights = scores.gather(-1, idx)
        weights = weights / (weights.sum(-1, keepdim=True) + 1e-9) * c.moe_routed_scaling_factor
        return scores, idx, weights

    def _experts(self, x, expert):
        # [E, capacity, D] @ [E, D, D_ff]; in the reference path, expert is a single int.
        if self.config.ffn_type == "swiglu":
            gate, up = (x @ self.w_gate_up[expert].transpose(-1, -2)).chunk(2, -1)
            h = F.silu(gate) * up
        else:
            h = F.relu(x @ self.w_up[expert].transpose(-1, -2)).square()
        return h @ self.w_down[expert].transpose(-1, -2)

    def _forward_routed_reference(self, x, idx, weights):
        """Per-expert accumulation reference for checking sorting, unpermuting, and weights."""
        out = torch.zeros_like(x)
        for e in range(self.config.n_routed_experts):
            rows, slots = (idx == e).nonzero(as_tuple=True)
            y = self._experts(x[rows], e)
            out.index_add_(0, rows, (y * weights[rows, slots, None]).to(x.dtype))
        return out

    def _forward_routed(self, x, idx, weights, *, static=False):
        """Pack tokens contiguously per expert with zero-padded slots.

        Avoids duplicating full expert weight matrices for every selected token.
        """
        e, k = self.config.n_routed_experts, idx.size(1)
        ids, order = idx.flatten().sort()
        if static:
            # Each token selects an expert at most once, so static capacity needs no histogram sync.
            capacity = len(x)
            counts = ids.new_zeros(e).scatter_add_(0, ids, torch.ones_like(ids))
        else:
            counts = torch.bincount(ids, minlength=e)
            capacity = int(counts.max())
        rank = torch.arange(ids.numel(), device=x.device) - (counts.cumsum(0) - counts)[ids]
        # Small-batch decode typically activates only K experts; skip empty groups
        # to avoid reading all E weight matrices.
        active = slice(None)
        if not static and ids.numel() < e:
            active, ids = ids.unique_consecutive(return_inverse=True)
            e = active.numel()
        packed = x.new_zeros(e, capacity, x.size(-1))
        packed[ids, rank] = x[order // k]
        values = self._experts(packed, active)[ids, rank]
        # Restore [B*T, K, D] order before reducing with unbiased FP32 routing weights.
        ordered = torch.empty_like(values)
        ordered[order] = values
        return (ordered.view(*idx.shape, -1) * weights[..., None]).sum(1).to(x.dtype)

    def _dropless(self, flat, idx, weights, backend):
        plan = prepare_moe_dispatch(idx, self.config.n_routed_experts)
        x = flat[plan.perm // idx.size(1)]

        def project(x, w):
            return grouped_gemm(x, w, plan.expert_offsets, backend=backend)

        if self.config.ffn_type == "swiglu":
            gate, up = project(x, self.w_gate_up).chunk(2, -1)
            h = F.silu(gate) * up
        else:
            h = F.relu(project(x, self.w_up)).square()
        return moe_unpermute_combine(
            project(h, self.w_down), plan.inv_perm, weights, backend=backend
        )

    def forward(self, x):
        out, aux, _, stats = self.forward_with_counts(
            x, collect_host_stats=True, grouped_backend="padded_bmm"
        )
        return out, aux / x.size(0), stats

    def forward_with_counts(self, x, *, collect_host_stats=False, grouped_backend=None):
        b, t, d = x.shape
        c = self.config
        flat = x.reshape(-1, d)
        scores, idx, weights = self.route(flat)
        if grouped_backend == "padded_bmm":
            routed = self._forward_routed(flat, idx, weights, static=not collect_host_stats)
        else:
            backend = {
                "dropless_pytorch": "pytorch",
                "dropless_triton": "triton",
            }.get(grouped_backend, grouped_backend or "auto")
            routed = self._dropless(flat, idx, weights, backend)
        routed = routed.view_as(x)
        shared = self.shared(x) if self.shared is not None else x.new_zeros(())
        counts = scores.new_zeros(b, c.n_routed_experts)
        counts.scatter_add_(1, idx.view(b, -1), torch.ones_like(weights).view(b, -1))
        probs = scores / scores.sum(1, keepdim=True).clamp_min(1e-9)
        # Compute per-sequence discrete load f_i and mean differentiable prob P_i
        # (inner product equals 1 under uniform routing).
        load = counts * (c.n_routed_experts / (t * c.n_active_experts))
        aux = (load * probs.view(b, t, -1).mean(1)).sum() * c.moe_seq_aux_loss_coeff
        with torch.no_grad():
            total = counts.sum(0)
            if not collect_host_stats:
                stats = None
            else:
                metrics = torch.stack(
                    (
                        total.max() / total.mean(),
                        -torch.special.xlogy(probs, probs).sum(1).mean(),
                        (total == 0).sum(),
                        shared.float().square().mean().sqrt(),
                        routed.float().square().mean().sqrt(),
                        self.expert_bias.max() - self.expert_bias.min(),
                    )
                ).tolist()
                metrics[2] = int(metrics[2])
                stats = MoERouterStats(total, *metrics)
        return shared + routed, aux, total, stats

    @torch.no_grad()
    def update_expert_bias(self, global_expert_counts: Tensor, gamma: float = 1e-3) -> None:
        counts = global_expert_counts.float()
        if counts.shape != self.expert_bias.shape:
            raise ValueError("expected one global load count per expert")
        self.expert_bias.add_(gamma * torch.sign(counts.mean() - counts))
        # Zero-centering preserves top-k order and prevents one-sided bias drift over long runs.
        self.expert_bias.sub_(self.expert_bias.mean())

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

from .distributed import (
    needs_owner,
    orthogonalize_dtensor_direction,
    orthogonalize_owner_wave,
    owner_waves,
    shard_group,
)


def _options(group):
    return dict(
        logical_split_sizes=group.get("logical_split_sizes"),
        moe_expert_dim=group.get("moe_expert_dim"),
        method=group["ortho_method"],
        steps=group["ns_steps"],
        compute_dtype=group["ns_dtype"],
        target_rms=group["target_rms"],
    )


def _apply_update(p, group, update):
    lr = group["lr"]
    p.mul_(1 - lr * group["weight_decay"]).add_(update, alpha=-lr)


class Muon(torch.optim.Optimizer):
    def __init__(
        self,
        params,
        lr=0.02,
        momentum=0.95,
        weight_decay=0.0,
        nesterov=True,
        ns_dtype=torch.float32,
        ortho_method="ns5",
        ns_steps=5,
        target_rms=0.2,
    ):
        if isinstance(ns_dtype, str):
            ns_dtype = getattr(torch, ns_dtype)
        if not 0 <= momentum < 1 or lr < 0 or weight_decay < 0:
            raise ValueError("Invalid optimizer parameters")
        super().__init__(
            params,
            dict(
                lr=lr,
                momentum=momentum,
                weight_decay=weight_decay,
                nesterov=nesterov,
                ns_dtype=ns_dtype,
                ortho_method=ortho_method,
                ns_steps=ns_steps,
                target_rms=target_rms,
            ),
        )

    def init_state(self):
        for group in self.param_groups:
            for p in group["params"]:
                if "momentum" not in self.state[p]:
                    self.state[p]["momentum"] = torch.zeros_like(p, dtype=torch.float32)

    def _direction(self, p, group):
        beta = group["momentum"]
        g = p.grad.float() if p.grad is not None else torch.zeros_like(p, dtype=torch.float32)
        state = self.state[p]
        if "momentum" not in state:
            state["momentum"] = torch.zeros_like(p, dtype=torch.float32)
        m = state["momentum"].mul_(beta).add_(g, alpha=1 - beta)
        return g.mul(1 - beta).add_(m, alpha=beta) if group["nesterov"] else m

    def _step_wave(self, wave):
        updates = orthogonalize_owner_wave(
            [self._direction(p, group) for p, group in wave],
            [_options(group) for _, group in wave],
        )
        for (p, group), update in zip(wave, updates, strict=True):
            _apply_update(p, group, update)

    @torch.no_grad()
    def step(self, closure=None):
        with torch.enable_grad():
            loss = closure() if closure else None
        meshes = {}
        owner_groups = {}
        for group in self.param_groups:
            for p in group["params"]:
                if not isinstance(p, DTensor):
                    continue
                if needs_owner(p, group.get("logical_split_sizes")):
                    pg = owner_groups[p] = shard_group(p)
                elif p.device_mesh.ndim == 1:
                    pg = p.device_mesh.get_group()
                else:
                    # Complete experts and replicated matrices under HSDP can update independently.
                    continue
                meshes.setdefault(pg, []).append(p)

        # Coordinate missing-grad shards per process group via a bitmask; globally inactive params skip weight decay too.
        active = {}
        for pg, params in meshes.items():
            flags = torch.tensor(
                [p.grad is not None for p in params], device=params[0].device, dtype=torch.int32
            )
            dist.all_reduce(flags, op=dist.ReduceOp.MAX, group=pg)
            active.update(zip(params, flags.tolist(), strict=True))

        pending = {}
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None and not active.get(p):
                    continue
                if p in owner_groups:
                    pending.setdefault(owner_groups[p], []).append((p, group))
                    continue
                update = orthogonalize_dtensor_direction(
                    self._direction(p, group), **_options(group)
                )
                _apply_update(p, group, update)

        # Materialize directions one wave at a time to avoid holding Nesterov temporaries for the whole model.
        for pg, jobs in pending.items():
            for wave in owner_waves(jobs, dist.get_world_size(pg)):
                self._step_wave(wave)
        return loss


class HybridOptimizer:
    def __init__(self, muon, adamw):
        self.muon, self.adamw = muon, adamw
        self.optimizers = tuple(o for o in (muon, adamw) if o is not None)

    @property
    def param_groups(self):
        return [g for o in self.optimizers for g in o.param_groups]

    def zero_grad(self, set_to_none=True):
        for o in self.optimizers:
            o.zero_grad(set_to_none=set_to_none)

    def step(self):
        for o in self.optimizers:
            o.step()

    def state_dict(self):
        return {type(o).__name__: o.state_dict() for o in self.optimizers}

    def load_state_dict(self, state):
        for o in self.optimizers:
            o.load_state_dict(state[type(o).__name__])

    @torch.no_grad()
    def snapshot(self):
        return [p.detach().clone() for g in self.param_groups for p in g["params"]]

    @torch.no_grad()
    def compute_update_rms_stats(self, before):
        params = [p for g in self.param_groups for p in g["params"]]

        # Aggregate sharded squared norms on device; calling full_tensor per parameter would trigger hundreds of collectives.
        energies = torch.zeros(2, 2, device=params[0].device)
        pg = None
        for p, w in zip(params, before, strict=True):
            group = shard_group(p)
            sharded = group is not None
            if sharded:
                pg = group
            if isinstance(p, DTensor):
                p, w = p.to_local(), w.to_local()
            energies[int(sharded), 0] += (p - w).float().square().sum()
            energies[int(sharded), 1] += w.float().square().sum()
        if pg is not None:
            dist.all_reduce(energies[1], group=pg)
        delta, base = energies.sum(0)
        return dict(
            update_rms=float((delta / sum(p.numel() for p in params)).sqrt()),
            update_ratio=float((delta / base.clamp_min(1e-30)).sqrt()),
        )

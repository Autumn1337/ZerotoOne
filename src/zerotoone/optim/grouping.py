import inspect
from dataclasses import dataclass

import torch

from ..model.initialization import ParamRole as R
from ..model.initialization import describe_parameter_roles
from .muon import HybridOptimizer, Muon


@dataclass(frozen=True)
class OptimizerGroupingPolicy:
    muon_router: bool = False
    muon_gate: bool = False
    decay_embeddings: bool = False
    decay_router: bool = True
    decay_gate: bool = True

    @property
    def muon_roles(self):
        roles = {R.MATRIX_QKV, R.MATRIX_STANDARD, R.MATRIX_GATE_UP, R.MATRIX_MOE_3D}
        if self.muon_router:
            roles.add(R.ROUTER)
        if self.muon_gate:
            roles.add(R.GATE)
        return roles

    @property
    def adamw_roles(self):
        return set(R) - self.muon_roles

    def decay(self, role):
        if role in (R.EMBEDDING, R.TIED_EMBEDDING, R.LM_HEAD):
            return self.decay_embeddings
        if role == R.GATE:
            return self.decay_gate
        if role == R.ROUTER:
            return self.decay_router
        return role not in (R.NORM, R.VALUE_RESIDUAL, R.CONV_1D)


def parameter_groups(
    model, config, weight_decay=0.1, policy=OptimizerGroupingPolicy(), hybrid=True
):
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    groups = ({}, {})
    for s in describe_parameter_roles(model, config):
        if s.name not in params:
            continue
        bucket = groups[0 if hybrid and s.role in policy.muon_roles else 1]
        key = (s.role, s.logical_split_sizes, s.moe_expert_dim)
        group = bucket.setdefault(
            key,
            dict(
                params=[],
                role=s.role.name,
                weight_decay=weight_decay if policy.decay(s.role) else 0.0,
                logical_split_sizes=s.logical_split_sizes,
                moe_expert_dim=s.moe_expert_dim,
            ),
        )
        group["params"].append(params[s.name])
    flat = [p for b in groups for g in b.values() for p in g["params"]]
    assert len(flat) == len(params) and set(flat) == set(params.values())
    return tuple(list(b.values()) for b in groups)


def build_optimizers(model, config, optim_config):
    c = optim_config
    policy = OptimizerGroupingPolicy(
        **{k: getattr(c, k) for k in OptimizerGroupingPolicy.__annotations__}
    )
    m, a = parameter_groups(model, config, c.weight_decay, policy, c.optimizer == "hybrid_muon")
    muon = (
        Muon(
            m,
            lr=c.muon_lr if c.muon_lr is not None else c.lr,
            momentum=c.momentum,
            ns_steps=c.ns_steps,
            ortho_method=c.ortho_method,
            target_rms=c.target_rms,
            ns_dtype=c.ns_dtype,
            nesterov=c.nesterov,
        )
        if m
        else None
    )
    kwargs = {}
    if (
        a
        and a[0]["params"][0].is_cuda
        and "fused" in inspect.signature(torch.optim.AdamW).parameters
    ):
        kwargs["fused"] = True
    adam = torch.optim.AdamW(a, lr=c.lr, betas=c.betas, eps=c.eps, **kwargs) if a else None
    return HybridOptimizer(muon, adam)

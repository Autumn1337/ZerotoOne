"""Separates physical parameter storage from logical optimizer splits; tied weights appear once."""

from dataclasses import dataclass
from enum import Enum, auto

import torch
from torch import nn

from .norm import RMSNorm


class ParamRole(Enum):
    EMBEDDING = auto()
    TIED_EMBEDDING = auto()
    LM_HEAD = auto()
    NORM = auto()
    ROUTER = auto()
    GATE = auto()
    VALUE_RESIDUAL = auto()
    MATRIX_QKV = auto()
    MATRIX_GATE_UP = auto()
    MATRIX_STANDARD = auto()
    MATRIX_MOE_3D = auto()
    CONV_1D = auto()


@dataclass(frozen=True)
class ParamSpec:
    name: str
    role: ParamRole
    weight_decay_exempt: bool
    muon_eligible: bool
    logical_split_sizes: tuple[int, ...] | None = None
    moe_expert_dim: int | None = None


def describe_parameter_roles(model, config) -> list[ParamSpec]:
    specs = []
    for name, p in model.named_parameters():
        path, _, leaf = name.rpartition(".")
        owner = model.get_submodule(path)
        attr = path.split(".")[-1]
        split = None
        if isinstance(owner, nn.Embedding):
            role = ParamRole.TIED_EMBEDDING if config.tie_word_embeddings else ParamRole.EMBEDDING
        elif attr == "lm_head":
            role = ParamRole.LM_HEAD
        elif isinstance(owner, RMSNorm):
            role = ParamRole.NORM
        elif isinstance(owner, nn.Conv1d):
            role = ParamRole.CONV_1D
        elif leaf == "logit":
            role = ParamRole.VALUE_RESIDUAL
        elif p.ndim == 3:
            role = ParamRole.MATRIX_MOE_3D
        elif attr == "router":
            role = ParamRole.ROUTER
        elif attr in ("gate_proj", "alpha_proj", "beta_proj", "o_gate_proj"):
            role = ParamRole.GATE
        elif attr in ("q_proj", "k_proj", "v_proj", "w_q", "w_dkv", "w_uk", "w_uv", "w_kr"):
            role = ParamRole.MATRIX_QKV
        elif attr == "gate_up":
            role = ParamRole.MATRIX_GATE_UP
        else:
            role = ParamRole.MATRIX_STANDARD
        if role == ParamRole.MATRIX_GATE_UP or leaf == "w_gate_up":
            split = (p.size(-2) // 2,) * 2
        exempt = p.ndim < 2 or role in (
            ParamRole.EMBEDDING,
            ParamRole.TIED_EMBEDDING,
            ParamRole.LM_HEAD,
        )
        expert = role == ParamRole.MATRIX_MOE_3D
        specs.append(
            ParamSpec(
                name,
                role,
                exempt,
                (p.ndim == 2 and not exempt) or expert,
                split,
                0 if expert else None,
            )
        )
    return specs


@torch.no_grad()
def apply_model_init(model, config):
    """Two residual adds per layer: GPT-2 bounds variance; CompleteP scales with alpha=1."""
    factor = {
        "gpt2": (2 * config.n_layers) ** -0.5,
        "completep": config.base_n_layers / config.n_layers,
        "none": 1.0,
    }[config.residual_scale_mode]
    for name, p in model.named_parameters():
        path, _, leaf = name.rpartition(".")
        owner = model.get_submodule(path)
        if leaf in ("bias", "logit"):
            p.zero_()
        elif isinstance(owner, RMSNorm):
            p.fill_(0 if owner.zero_centered else 1)
        else:
            output = leaf == "w_down" or path.split(".")[-1] in ("o_proj", "w_o", "down")
            nn.init.normal_(p, std=config.init_std * (factor if output else 1))
    for name, buffer in model.named_buffers():
        if name.split(".")[-1] == "expert_bias":
            buffer.zero_()

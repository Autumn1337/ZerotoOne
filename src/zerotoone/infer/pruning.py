"""Training-free SwiGLU neuron pruning on inference traces. Selects and refits columns on calibration data; measures error on validation data."""

import math
from copy import deepcopy
from dataclasses import dataclass, replace

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from zerotoone.model import ModelConfig
from zerotoone.model.ffn import SwiGLUFFN
from zerotoone.model.moe import DeepSeekMoE

from .quant import _collect_inputs, _expert_inputs


@dataclass(frozen=True)
class PruningReport:
    prune_ratio: float
    orig_params: int
    pruned_params: int
    avg_rel_chol: float
    per_layer_rel_chol: dict[str, float]


def _width(width, ratio):
    return max(1, round(width * (1 - ratio))) if width else 0


def _check(prune_ratio, ridge):
    if not 0 <= prune_ratio <= 0.97 or not 0 <= ridge < math.inf:
        raise ValueError("prune_ratio must be in [0, 0.97] and ridge must be finite and non-negative")


def _fit(w, train, val, ratio, ridge):
    """Materialize the Gram matrix for one expert at a time in CPU FP64 for MPS compatibility."""
    width = w.size(1)
    k = _width(width, ratio)
    weight = w.cpu().double()
    if k == width:
        keep, fitted = torch.arange(width), weight
    else:
        gram = torch.zeros(width, width, dtype=torch.float64)
        energy = 0.0
        for batch in train:
            h = batch.reshape(-1, width).cpu().double()
            gram.addmm_(h.T, h)
            energy += (h @ weight.T).square().sum().item()
        magnitude = weight.square().sum(0)
        # Cold experts lack calibration activations; keep highest-norm columns and their original weights.
        salience = magnitude * gram.diagonal() if energy else magnitude
        keep = salience.topk(k).indices.sort().values
        columns = gram.index_select(1, keep)
        sub = columns.index_select(0, keep)
        scale = sub.diagonal().mean().item()
        if energy and scale:
            sub.diagonal().add_(ridge * scale)
            try:
                chol = torch.linalg.cholesky(sub)
            except torch.linalg.LinAlgError:
                # Restore positive definiteness with relative machine epsilon when ridge=0 and columns are collinear.
                sub.diagonal().add_(torch.finfo(sub.dtype).eps * k * scale)
                chol = torch.linalg.cholesky(sub)
            fitted = torch.cholesky_solve(columns.T @ weight.T, chol).T
        else:
            fitted = weight[:, keep]
    # Include deployment-dtype rounding error in the validation residual.
    fitted = fitted.to(w.dtype).contiguous()
    estimate = fitted.double()
    residual = reference = 0.0
    for batch in val:
        h = batch.reshape(-1, width).cpu().double()
        y = h @ weight.T
        residual += (y - h[:, keep] @ estimate.T).square().sum().item()
        reference += y.square().sum().item()
    return keep.to(w.device), fitted.to(w.device), residual, reference


def _relative(residual, reference):
    if reference:
        return math.sqrt(residual / reference)
    return math.inf if residual else 0.0


@torch.no_grad()
def rel_chol(
    w_down: Tensor, h_calib: Tensor, h_val: Tensor, prune_ratio: float, *, ridge: float = 1e-5
) -> tuple[Tensor, Tensor, float]:
    """Prune one down-projection [D, F] using disjoint calibration and validation activations [..., F]."""
    _check(prune_ratio, ridge)
    if w_down.ndim != 2 or any(
        not h.numel() or h.size(-1) != w_down.size(1) for h in (h_calib, h_val)
    ):
        raise ValueError("Calibration and validation activations must be non-empty and match w_down width")
    keep, fitted, err, ref = _fit(w_down, [h_calib], [h_val], prune_ratio, ridge)
    return keep, fitted, _relative(err, ref)


def _blocks(model):
    """Yield native fused SwiGLU blocks, HF split projections (including ModuleList experts), and HF stacked experts."""
    for name, m in model.named_modules():
        if isinstance(m, DeepSeekMoE):
            if m.config.ffn_type != "swiglu" or not isinstance(
                getattr(m, "w_gate_up", None), Tensor
            ):
                raise ValueError("Prune SwiGLU models before quantization")
            yield name, m, m, ("w_gate_up", "w_down")
        elif isinstance(m, SwiGLUFFN):
            yield name, m, m.down, None
        elif all(
            isinstance(getattr(m, attr, None), nn.Linear)
            for attr in ("gate_proj", "up_proj", "down_proj")
        ):
            yield name, m, m.down_proj, None
        elif isinstance(getattr(m, "gate_up_proj", None), Tensor) and m.gate_up_proj.ndim == 3:
            yield name, m, m, ("gate_up_proj", "down_proj")


def _parameter(x, original):
    return nn.Parameter(x.contiguous(), requires_grad=original.requires_grad)


def _select_rows(linear, rows):
    linear.weight = _parameter(linear.weight[rows], linear.weight)
    if linear.bias is not None:
        linear.bias = _parameter(linear.bias[rows], linear.bias)
    linear.out_features = len(rows)


def _dense(module, down, train, val, ratio, ridge):
    keep, fitted, err, ref = _fit(down.weight, train, val, ratio, ridge)
    if isinstance(module, SwiGLUFFN):
        _select_rows(module.gate_up, torch.cat((keep, keep + down.in_features)))
    else:
        _select_rows(module.gate_proj, keep)
        _select_rows(module.up_proj, keep)
        module.intermediate_size = len(keep)
    down.weight = _parameter(fitted, down.weight)
    down.in_features = len(keep)
    return err, ref


def _stacked(module, names, train, val, ratio, ridge):
    gate_up, down = (getattr(module, key) for key in names)
    width = down.size(-1)
    k = _width(width, ratio)
    new_gate = gate_up.new_empty(len(down), 2 * k, down.size(1))
    new_down = down.new_empty(len(down), down.size(1), k)
    err = ref = 0.0

    def hidden(x, w):
        gate, up = F.linear(x.to(w.device), w).chunk(2, -1)
        return F.silu(gate) * up

    for e, (x, v) in enumerate(zip(train, val, strict=True)):
        keep, fitted, residual, energy = _fit(
            down[e], [hidden(x, gate_up[e])], [hidden(v, gate_up[e])], ratio, ridge
        )
        new_gate[e] = gate_up[e, torch.cat((keep, keep + width))]
        new_down[e] = fitted
        err += residual
        ref += energy
    setattr(module, names[0], _parameter(new_gate, gate_up))
    setattr(module, names[1], _parameter(new_down, down))
    if hasattr(module, "intermediate_dim"):
        module.intermediate_dim = k
    return err, ref


def _update_config(model, ratio):
    # MTP heads and recurrent cores may hold distinct frozen configs; preserve their remaining fields.
    updated = {}
    for m in model.modules():
        c = getattr(m, "config", None)
        if c is None:
            continue
        if id(c) not in updated:
            if isinstance(c, ModelConfig):
                fields = ("d_ff", "d_ff_expert", "d_ff_shared")
                updated[id(c)] = replace(c, **{k: _width(getattr(c, k), ratio) for k in fields})
            else:
                for key in (
                    "intermediate_size",
                    "moe_intermediate_size",
                    "shared_expert_intermediate_size",
                ):
                    value = getattr(c, key, None)
                    if value:
                        setattr(c, key, _width(value, ratio))
                updated[id(c)] = c
        m.config = updated[id(c)]


@torch.no_grad()
def prune_model_rel_chol(
    model,
    calib_loader,
    val_loader,
    prune_ratio: float = 0.5,
    *,
    ridge: float = 1e-5,
    inplace: bool = False,
) -> tuple[nn.Module, PruningReport]:
    """Collect both activation splits in one pass and compact per expert; pool error by output energy within layers and average across layers."""
    _check(prune_ratio, ridge)
    blocks = list(_blocks(model))
    if not blocks:
        raise ValueError("No prunable SwiGLU layers found")
    if not inplace:
        # Shallow-share only matrices that will be replaced wholesale with new Parameters.
        memo = {}
        for _, m, _, names in blocks:
            if names:
                for key in names:
                    p = getattr(m, key)
                    memo[id(p)] = p
            else:
                memo.update({id(p): p for p in m.parameters() if p.ndim == 2})
        model = deepcopy(model, memo)
        blocks = list(_blocks(model))
        del memo
    model.eval()
    orig = sum(p.numel() for p in model.parameters())
    targets = [target for _, _, target, _ in blocks]
    train = _collect_inputs(model, calib_loader, targets)
    val = _collect_inputs(model, val_loader, targets)
    errors = {}
    for name, module, target, names in blocks:
        observed = target in val
        if names:
            err, ref = _stacked(
                module,
                names,
                _expert_inputs(module, train),
                _expert_inputs(module, val),
                prune_ratio,
                ridge,
            )
        else:
            err, ref = _dense(
                module, target, train.pop(target, []), val.pop(target, []), prune_ratio, ridge
            )
        if observed:
            errors[name or type(module).__name__] = _relative(err, ref)
    _update_config(model, prune_ratio)
    total = sum(p.numel() for p in model.parameters())
    return model, PruningReport(
        prune_ratio, orig, total, sum(errors.values()) / len(errors), errors
    )

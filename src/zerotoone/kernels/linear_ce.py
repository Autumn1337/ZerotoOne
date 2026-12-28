"""Uses a [chunk, V] workspace; standard CE+Z backward scales forward-accumulated grads."""

from typing import NamedTuple

import torch
from torch.nn import functional as F

from .dispatch import use_triton


class LinearCELossResult(NamedTuple):
    ce_sum: torch.Tensor
    z_sum: torch.Tensor
    valid_tokens: torch.Tensor
    log_z_mean: torch.Tensor


def row_ce_reference(logits, y, ignore, coeff, dc, dz):
    z = logits.float()
    valid = y != ignore
    target = y.masked_fill(~valid, 0)[:, None]
    lz = z.logsumexp(1)
    ce = lz - z.gather(1, target).squeeze(1)
    grad = (z - lz[:, None]).exp_()
    grad.mul_((dc + 2 * coeff * dz * lz)[:, None])
    grad.scatter_add_(1, target, (-dc).expand_as(target))
    grad.masked_fill_(~valid[:, None], 0)
    logits.copy_(grad)
    return torch.stack((ce, coeff * lz.square(), lz)).masked_fill_(~valid, 0)


def _chunks(h, w, y, size, ignore, coeff, op, dc, dz, need_grad):
    # Input dtype selects the Tensor Core path; cast master weights only once.
    proj = w.to(h.dtype)
    dh = torch.empty_like(h) if need_grad else None
    dw = torch.zeros_like(w, dtype=torch.float32) if need_grad else None
    sums = torch.zeros(3, device=h.device)
    for i in range(0, len(h), size):
        x = h[i : i + size]
        logits = F.linear(x, proj)
        sums += op(logits, y[i : i + size], ignore, coeff, dc, dz).sum(1)
        if need_grad:
            dh[i : i + size] = logits @ proj
            if x.dtype == torch.float32:
                dw.addmm_(logits.T, x)
            else:
                dw.add_(logits.T @ x)
    return sums, dh, dw


class _LinearCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, w, y, size, ignore, coeff, op, need_grad):
        ctx.options = (size, ignore, coeff, op)
        one = torch.ones((), device=h.device)
        sums, dh, dw = _chunks(h, w, y, *ctx.options, one, one, need_grad)
        ctx.save_for_backward(h, w, y, dh, dw)
        ce, z, lz = (value.clone() for value in sums.unbind())
        ctx.mark_non_differentiable(lz)
        return ce, z, lz

    @staticmethod
    def backward(ctx, dc, dz, _):
        h, w, y, dh, dw = ctx.saved_tensors
        with torch.autocast(h.device.type, enabled=False):
            if dc is dz or not ctx.options[2]:
                dh = dh * dc
                dw = dw * dc
            else:
                # When CE and Z are weighted separately, upstream grads differ; recompute chunks.
                _, dh, dw = _chunks(h, w, y, *ctx.options, dc, dz, True)
        return dh, dw, None, None, None, None, None, None


def fused_chunked_linear_cross_entropy(
    hidden,
    lm_head_weight,
    targets,
    *,
    z_loss_coeff=0.0,
    chunk_size=1024,
    ignore_index=-100,
    backend="auto",
):
    if targets.shape != hidden.shape[:-1] or chunk_size < 1:
        raise ValueError("invalid target shape or chunk_size")
    h = hidden.reshape(-1, hidden.size(-1))
    w = lm_head_weight
    y = targets.reshape(-1).long().contiguous()
    op = row_ce_reference
    if use_triton(h, backend):
        from .triton_ops.linear_ce import row_ce

        op = row_ce
    n = (y != ignore_index).sum()
    with torch.autocast(h.device.type, enabled=False):
        ce, z, lz = _LinearCE.apply(
            h,
            w,
            y,
            chunk_size,
            ignore_index,
            z_loss_coeff,
            op,
            torch.is_grad_enabled() and (h.requires_grad or w.requires_grad),
        )
    return LinearCELossResult(ce, z, n, lz / n.clamp_min(1))


def linear_ce_reference(
    hidden,
    lm_head_weight,
    targets,
    *,
    z_loss_coeff=0.0,
    chunk_size=1024,
    ignore_index=-100,
    backend="pytorch",
):
    return fused_chunked_linear_cross_entropy(
        hidden,
        lm_head_weight,
        targets,
        z_loss_coeff=z_loss_coeff,
        chunk_size=chunk_size,
        ignore_index=ignore_index,
        backend="pytorch",
    )

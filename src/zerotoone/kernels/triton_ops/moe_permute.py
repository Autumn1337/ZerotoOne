import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

if triton:

    @triton.jit
    def _combine(
        X, Inv, W, Y, DX, DW, D: tl.constexpr, K: tl.constexpr, B: tl.constexpr, BWD: tl.constexpr
    ):
        i = tl.program_id(0)
        col = tl.program_id(1) * B + tl.arange(0, B)
        acc = tl.zeros((B,), tl.float32)
        if BWD:
            dy = tl.load(Y + i * D + col, col < D, 0.0).to(tl.float32)
        for j in range(K):
            slot = i * K + j
            offset = tl.load(Inv + slot) * D + col
            value = tl.load(X + offset, col < D, 0.0).to(tl.float32)
            weight = tl.load(W + slot).to(tl.float32)
            if BWD:
                tl.store(DX + offset, dy * weight, col < D)
                tl.atomic_add(DW + slot, tl.sum(dy * value, 0))
            else:
                acc += value * weight
        if not BWD:
            tl.store(Y + i * D + col, acc, col < D)


@torch.library.custom_op("zerotoone::moe_combine", mutates_args=())
def _combine_fwd(x: torch.Tensor, inv: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    y = x.new_empty(len(w), x.size(1))
    _combine[(len(w), triton.cdiv(x.size(1), 256))](
        x, inv, w, y, None, None, x.size(1), w.size(1), 256, False
    )
    return y


@_combine_fwd.register_fake
def _combine_fwd_fake(x, inv, w):
    return x.new_empty(w.size(0), x.size(1))


@torch.library.custom_op("zerotoone::moe_combine_bwd", mutates_args=())
def _combine_bwd_op(
    grad: torch.Tensor, x: torch.Tensor, inv: torch.Tensor, w: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    dx = torch.empty_like(x)
    dw = torch.zeros_like(w, dtype=torch.float32)
    _combine[(len(w), triton.cdiv(x.size(1), 256))](
        x, inv, w, grad.contiguous(), dx, dw, x.size(1), w.size(1), 256, True
    )
    return dx, dw


@_combine_bwd_op.register_fake
def _combine_bwd_fake(grad, x, inv, w):
    return torch.empty_like(x), torch.empty_like(w, dtype=torch.float32)


def _combine_setup(ctx, inputs, output):
    x, inv, w = inputs
    ctx.save_for_backward(x, inv, w)


def _combine_bwd(ctx, grad):
    x, inv, w = ctx.saved_tensors
    dx, dw = _combine_bwd_op(grad, x, inv, w)
    return dx, None, dw


_combine_fwd.register_autograd(_combine_bwd, setup_context=_combine_setup)


class Combine:
    apply = staticmethod(_combine_fwd)

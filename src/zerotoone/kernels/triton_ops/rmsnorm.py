import torch

from ..dispatch import use_triton

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

if triton:

    @triton.jit
    def _norm(
        X, W, Y, R, DY, DW, D: tl.constexpr, EPS: tl.constexpr, B: tl.constexpr, BWD: tl.constexpr
    ):
        row = tl.program_id(0)
        col = tl.arange(0, B)
        idx = row * D + col
        mask = col < D
        x = tl.load(X + idx, mask, 0.0).to(tl.float32)
        w = tl.load(W + col, mask, 0.0).to(tl.float32)
        if BWD:
            r = tl.load(R + row)
            dy = tl.load(DY + idx, mask, 0.0).to(tl.float32)
            h = x * r
            g = dy * w
            value = (g - h * tl.sum(h * g, 0) / D) * r
            tl.atomic_add(DW + col, h * dy, mask)
        else:
            r = tl.rsqrt(tl.sum(x * x, 0) / D + EPS)
            tl.store(R + row, r)
            value = x * r * w
        tl.store(Y + idx, value, mask)


class _Norm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, eps):
        d = x.size(-1)
        r = x.new_empty(x.numel() // d, dtype=torch.float32)
        y = torch.empty_like(x)
        _norm[(len(r),)](x, w, y, r, None, None, d, eps, triton.next_power_of_2(d), False)
        ctx.save_for_backward(x, w, r)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, w, r = ctx.saved_tensors
        d = x.size(-1)
        dw = torch.zeros_like(w, dtype=torch.float32)
        dx = torch.empty_like(x)
        _norm[(len(r),)](x, w, dx, r, dy.contiguous(), dw, d, 0.0, triton.next_power_of_2(d), True)
        return dx, dw, None


def rmsnorm_reference(x, weight, eps=1e-6, *, backend="pytorch"):
    h = x.float()
    return (h * torch.rsqrt(h.square().mean(-1, keepdim=True) + eps) * weight.float()).to(x.dtype)


def fused_rmsnorm(x, weight, eps=1e-6, *, backend="auto"):
    if x.size(-1) <= 16384 and use_triton(x, backend):
        return _Norm.apply(x.contiguous(), weight.contiguous(), eps)
    return rmsnorm_reference(x, weight, eps)

"""Persistent CTAs across experts; each tile owns a full reduction and zeros empty-expert dW."""

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

if triton:

    @triton.jit
    def _grouped(
        A,
        B,
        Ends,
        C,
        E: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        MODE: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        GROUP_M: tl.constexpr,
        CAST_B: tl.constexpr,
    ):
        tile = tl.program_id(0)
        start = 0
        for e in range(E):
            end = tl.load(Ends + e)
            if MODE == 2:
                rows = N
                cols = K
                inner = end - start
            elif MODE == 1:
                rows = end - start
                cols = K
                inner = N
            else:
                rows = end - start
                cols = N
                inner = K
            width = tl.cdiv(cols, BN)
            height = tl.cdiv(rows, BM)
            count = height * width
            while tile < count:
                # Adjacent row tiles in a column reuse B; tail groups swizzle only live rows.
                first = tile // (GROUP_M * width) * GROUP_M
                group = tl.minimum(GROUP_M, height - first)
                local = tile - first * width
                i = (first + local % group) * BM + tl.arange(0, BM)
                j = local // group * BN + tl.arange(0, BN)
                acc = tl.zeros((BM, BN), tl.float32)
                for pos in range(0, inner, BK):
                    k = pos + tl.arange(0, BK)
                    if MODE == 2:
                        # dW = dY^T @ X; empty experts skip the loop and still store zero tiles.
                        pa = A + (start + k[None, :]) * N + i[:, None]
                        pb = B + (start + k[:, None]) * K + j[None, :]
                    elif MODE == 1:
                        pa = A + (start + i[:, None]) * N + k[None, :]
                        pb = B + e * N * K + k[:, None] * K + j[None, :]
                    else:
                        pa = A + (start + i[:, None]) * K + k[None, :]
                        pb = B + e * N * K + j[None, :] * K + k[:, None]
                    if MODE == 2 and N % BM == 0 and K % BN == 0:
                        a = tl.load(pa, k[None, :] < inner, 0.0)
                        b = tl.load(pb, k[:, None] < inner, 0.0)
                    elif (MODE == 0 and K % BK == 0 and N % BN == 0) or (
                        MODE == 1 and N % BK == 0 and K % BN == 0
                    ):
                        a = tl.load(pa, i[:, None] < rows, 0.0)
                        b = tl.load(pb)
                    else:
                        a = tl.load(pa, (i[:, None] < rows) & (k[None, :] < inner), 0.0)
                        b = tl.load(pb, (k[:, None] < inner) & (j[None, :] < cols), 0.0)
                    if CAST_B:
                        b = b.to(a.dtype)
                    acc = tl.dot(a, b, acc, input_precision="ieee")
                if MODE == 2:
                    pc = C + e * N * K + i[:, None] * K + j[None, :]
                else:
                    pc = C + (start + i[:, None]) * cols + j[None, :]
                tl.store(pc, acc, (i[:, None] < rows) & (j[None, :] < cols))
                tile += tl.num_programs(0)
            tile -= count
            start = end


def _config(sm, dtype, mode):
    # (BM, BN, BK, stages, warps); on SM80 the dual-input pipeline uses 72/64 KiB SMEM per CTA.
    if dtype == torch.float32:
        return (64 if sm == (8, 0) else 32), 64, 32, 2, 4
    if sm == (8, 0):
        if mode == 2:
            return 128, 128, 32, 4, 8
        return 64, 128, 64, 3, 8
    return 64, 64, 64, 2, 4


def launch(a, b, ends, out, shape, mode):
    prop = torch.cuda.get_device_properties(a.device)
    sm = prop.major, prop.minor
    bm, bn, bk, stages, warps = _config(sm, a.dtype, mode)
    smem = stages * bk * (bm * a.element_size() + bn * b.element_size())
    ctas = 2 if 2 * smem <= prop.shared_memory_per_multiprocessor else 1
    _grouped[(ctas * prop.multi_processor_count,)](
        a,
        b,
        ends,
        out,
        *shape,
        mode,
        bm,
        bn,
        bk,
        8,
        a.dtype != b.dtype,
        num_stages=stages,
        num_warps=warps,
    )
    return out


# Use custom_op + register_autograd for torch.compile and Op-SAC with no MoE graph breaks.
@torch.library.custom_op("zerotoone::grouped_mm", mutates_args=())
def _forward(x: torch.Tensor, w: torch.Tensor, ends: torch.Tensor) -> torch.Tensor:
    return launch(x, w, ends, x.new_empty(len(x), w.size(1)), w.shape, 0)


@_forward.register_fake
def _fake(x, w, ends):
    return x.new_empty(x.size(0), w.size(1))


@torch.library.custom_op("zerotoone::grouped_mm_bwd", mutates_args=())
def _backward_op(
    dy: torch.Tensor, x: torch.Tensor, w: torch.Tensor, ends: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    dy = dy.contiguous()
    dx = launch(dy, w, ends, torch.empty_like(x), w.shape, 1)
    dw = launch(dy, x, ends, torch.empty_like(w), w.shape, 2)
    return dx, dw


@_backward_op.register_fake
def _fake_bwd(dy, x, w, ends):
    return torch.empty_like(x), torch.empty_like(w)


def _setup_context(ctx, inputs, output):
    x, w, ends = inputs
    ctx.save_for_backward(x, w, ends)


def _backward(ctx, dy):
    x, w, ends = ctx.saved_tensors
    dx, dw = _backward_op(dy, x, w, ends)
    return dx, dw, None


_forward.register_autograd(_backward, setup_context=_setup_context)


class GroupedGEMM:
    apply = staticmethod(_forward)

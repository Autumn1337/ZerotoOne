import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

if triton:

    @triton.jit
    def _rows(
        X,
        Y,
        Out,
        DC,
        DZ,
        N,
        V: tl.constexpr,
        IGNORE: tl.constexpr,
        C: tl.constexpr,
        B: tl.constexpr,
    ):
        i = tl.program_id(0)
        row = X + i * V
        y = tl.load(Y + i)
        valid = y != IGNORE
        tl.device_assert((~valid) | ((y >= 0) & (y < V)), "target outside vocabulary")
        target = tl.load(row + y, mask=valid & (y >= 0) & (y < V), other=0.0).to(tl.float32)
        m = -float("inf")
        s = 0.0
        # Online max update with rescaled running sum; vocab size is unbounded by block capacity.
        for j in range(0, V, B):
            col = j + tl.arange(0, B)
            z = tl.load(row + col, mask=col < V, other=-float("inf")).to(tl.float32)
            mx = tl.maximum(m, tl.max(z, 0))
            s = s * tl.exp(m - mx) + tl.sum(tl.exp(z - mx), 0)
            m = mx
        lz = m + tl.log(s)
        tl.store(Out + i, tl.where(valid, lz - target, 0.0))
        tl.store(Out + N + i, tl.where(valid, C * lz * lz, 0.0))
        tl.store(Out + 2 * N + i, tl.where(valid, lz, 0.0))
        a = tl.load(DC)
        b = a + 2 * C * tl.load(DZ) * lz
        for j in range(0, V, B):
            col = j + tl.arange(0, B)
            z = tl.load(row + col, mask=col < V, other=0.0).to(tl.float32)
            grad = b * tl.exp(z - lz) - tl.where(col == y, a, 0.0)
            tl.store(row + col, tl.where(valid, grad, 0.0), mask=col < V)


def row_ce(logits, y, ignore, coeff, dc, dz):
    n, v = logits.shape
    out = torch.empty((3, n), device=y.device)
    _rows[(n,)](logits, y, out, dc, dz, n, v, ignore, coeff, 2048)
    return out

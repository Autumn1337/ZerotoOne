"""Apply an odd quintic polynomial to singular values, always forming the Gram matrix on the shorter axis."""

import math

import torch

NS5 = (3.4445, -4.7750, 2.0315)
# Initial Remez interval [0.01, 1]. Each iteration equioscillates around 1 at the endpoints and
# two interior stationary points, narrowing the next interval to [1-error, 1+error].
# 3- and 4-step schedules simply slice the prefix.
POLAR_COEFFICIENTS = (
    (8.093368512548258, -23.620430328824273, 17.446151749836247),
    (3.6365855542590393, -2.721926746608906, 0.536546288327361),
    (2.6612999857771, -1.9771545218846251, 0.452616406996401),
    (1.9561716388844532, -1.3375077459440705, 0.3838527013298788),
    (1.875165562736353, -1.25018394629343, 0.37501839510557633),
)


def _iterate(g, coeffs, eps, dtype, safety):
    if g.ndim < 2 or eps <= 0 or safety < 1 or not coeffs:
        raise ValueError("Invalid matrix, step count, or normalization parameters")
    tall = g.size(-2) > g.size(-1)
    x = (g.mT if tall else g).float()
    x = (x / (x.norm(dim=(-2, -1), keepdim=True).clamp_min(eps) * safety)).to(dtype)
    fused = torch.addmm if x.ndim == 2 else (torch.baddbmm if x.ndim == 3 else None)
    for a, b, c in coeffs:
        gram = x @ x.mT
        if fused is not None:
            poly = fused(gram, gram, gram, beta=b, alpha=c)
            x = fused(x, poly, x, beta=a, alpha=1.0)
        else:
            x = a * x + (b * gram + c * (gram @ gram)) @ x
    return x.mT if tall else x


def newton_schulz_5(g, steps=5, eps=1e-7, compute_dtype=torch.float32):
    return _iterate(g, [NS5] * steps, eps, compute_dtype, 1.0)


def polar_express(g, steps=5, safety_factor=1.02, eps=1e-7, compute_dtype=torch.float32):
    if steps not in (3, 4, 5):
        raise ValueError("Polar Express supports only 3, 4, or 5 steps")
    return _iterate(g, POLAR_COEFFICIENTS[:steps], eps, compute_dtype, safety_factor)


def moonlight_rms_scale(rows: int, cols: int, target_rms: float = 0.2) -> float:
    return target_rms * math.sqrt(max(rows, cols))


def orthogonalize_logical_matrix(
    direction,
    *,
    logical_split_sizes=None,
    moe_expert_dim=None,
    global_shape=None,
    method="ns5",
    steps=5,
    target_rms=0.2,
    compute_dtype=torch.float32,
):
    if direction.ndim not in (2, 3) or moe_expert_dim not in (None, 0):
        raise ValueError("Expected tensor shape [A, B] or [E, A, B]")
    rows, cols = (global_shape or direction.shape)[-2:]
    op = {"ns5": newton_schulz_5, "polar_express": polar_express}[method]

    def update(x, r):
        return op(x, steps=steps, compute_dtype=compute_dtype).float() * moonlight_rms_scale(
            r, cols, target_rms
        )

    if not logical_split_sizes:
        return update(direction, rows)
    parts = direction.split(logical_split_sizes, -2)
    if len(set(logical_split_sizes)) == 1:
        # View contiguous [E, 2F, D] as [2E, F, D] so both halves share one batched GEMM.
        f = logical_split_sizes[0]
        return update(direction.reshape(-1, f, cols), f).reshape_as(direction)
    return torch.cat([update(x, x.size(-2)) for x in parts], -2)

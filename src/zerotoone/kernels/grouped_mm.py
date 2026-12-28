import torch
from torch.nn import functional as F

from .dispatch import capabilities, optional, use_triton

_TritonGroupedGEMM = optional("zerotoone.kernels.triton_ops.grouped_mm", "GroupedGEMM")


def _padded_bmm(x, w, ends):
    starts = F.pad(ends[:-1], (1, 0))
    capacity = len(x) if torch.compiler.is_compiling() else int((ends - starts).max())
    rows = torch.arange(len(x), device=x.device)
    experts = torch.searchsorted(ends, rows, right=True)
    slots = rows - starts[experts]
    packed = x.new_zeros(len(w), capacity, x.size(1))
    packed[experts, slots] = x
    return torch.bmm(packed, w.mT)[experts, slots]


@torch.library.custom_op("zerotoone::cutlass_grouped_mm", mutates_args=())
def _cutlass(x: torch.Tensor, w: torch.Tensor, ends: torch.Tensor) -> torch.Tensor:
    # Official PyTorch 2.8 CUDA builds only support SM90; let the active build
    # decide support when requested explicitly.
    if not hasattr(torch, "_grouped_mm"):
        raise RuntimeError("Current PyTorch build does not provide torch._grouped_mm")
    if not (
        x.is_cuda
        and x.dtype == w.dtype == torch.bfloat16
        and ends.dtype == torch.int32
        and 0 < len(w) < 1024
        and x.is_contiguous()
        and w.is_contiguous()
        and ends.is_contiguous()
        and x.data_ptr() % 16 == w.data_ptr() % 16 == 0
        and x.size(1) % 8 == w.size(1) % 8 == 0
    ):
        raise RuntimeError(
            "cutlass requires contiguous 16-byte aligned CUDA BF16 matrices and int32 offsets"
        )
    torch._assert_async(ends[-1] == len(x), "invalid final expert offset")
    # x is row-sliced; dW multiplies col-major dY^T by row-major X.
    # Row strides are already aligned, so per-group row counts need no padding.
    return torch._grouped_mm(x, w.mT, offs=ends)


@_cutlass.register_fake
def _fake_cutlass(x, w, ends):
    return x.new_empty(x.size(0), w.size(1))


def _save_cutlass(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def _cutlass_backward(ctx, dy):
    x, w, ends = ctx.saved_tensors
    dy = dy.contiguous()
    dx = torch._grouped_mm(dy, w, offs=ends)
    dw = torch._grouped_mm(dy.mT, x, offs=ends)
    return dx, dw, None


_cutlass.register_autograd(_cutlass_backward, setup_context=_save_cutlass)


def grouped_gemm_reference(x_sorted, weights, expert_offsets, *, backend="pytorch"):
    """[N, K_in] x [E, N_out, K_in].

    Uses contiguous slices on CPU and fixed-shape masks on device to avoid sync.
    """
    if x_sorted.device.type == "cpu" and not torch.compiler.is_compiling():
        start = 0
        pieces = []
        for end, w in zip(expert_offsets.unbind(), weights.unbind(), strict=True):
            pieces.append(F.linear(x_sorted[start:end], w))
            start = end
        return torch.cat(pieces)
    idx = torch.searchsorted(
        expert_offsets,
        torch.arange(len(x_sorted), device=x_sorted.device, dtype=torch.int32),
        right=True,
    )
    return sum(
        F.linear(x_sorted, w).masked_fill((idx != i)[:, None], 0) for i, w in enumerate(weights)
    )


def grouped_gemm(x_sorted, weights, expert_offsets, *, backend="auto"):
    """auto prefers Triton; cutlass strictly invokes torch._grouped_mm without silent fallback."""
    x, w, ends = x_sorted, weights, expert_offsets
    if w.ndim != 3 or x.ndim != 2 or x.size(1) != w.size(2) or ends.shape != (len(w),):
        raise ValueError("grouped GEMM tensor shapes do not match")
    if (
        x.device != w.device
        or x.device != ends.device
        or ends.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("grouped GEMM tensors and integer offsets must be on the same device")
    if backend == "cutlass":
        return _cutlass(x, w, ends)
    if backend == "padded_bmm":
        return _padded_bmm(x, w, ends)
    if backend == "native":
        if (
            x.is_cuda
            and capabilities(x.device).has_native_grouped_mm_fast_path
            and x.dtype == w.dtype == torch.bfloat16
            and x.size(1) % 16 == w.size(1) % 16 == 0
            and ends.dtype == torch.int32
            and x.is_contiguous()
            and w.is_contiguous()
            and ends.is_contiguous()
            and x.data_ptr() % 16 == w.data_ptr() % 16 == 0
        ):
            torch._assert_async(ends[-1] == len(x), "invalid final expert offset")
            try:
                # Some versions require the final offset to be strictly less than input rows;
                # pad one sentinel row.
                return F.grouped_mm(F.pad(x, (0, 0, 0, 1)), w.mT, offs=ends)[: len(x)]
            except (TypeError, RuntimeError) as exc:
                if isinstance(exc, torch.OutOfMemoryError):
                    raise
        backend = "auto"
    if use_triton(x, backend) and _TritonGroupedGEMM is not None and w.is_contiguous() and len(x):
        return _TritonGroupedGEMM.apply(x.contiguous(), w, ends.contiguous())
    return grouped_gemm_reference(x, w, ends)

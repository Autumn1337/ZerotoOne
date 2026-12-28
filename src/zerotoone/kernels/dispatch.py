from dataclasses import dataclass
from importlib import import_module

import torch
from torch.nn import functional as F


def optional(module, name):
    try:
        return getattr(import_module(module), name, None)
    except (ImportError, OSError, RuntimeError):
        return None


@dataclass(frozen=True)
class KernelCapabilities:
    has_cuda: bool
    compute_capability: tuple[int, int] | None
    has_triton: bool
    triton_version: str | None
    has_varlen_attn: bool
    has_flex_attn: bool
    has_native_grouped_mm_fast_path: bool
    shared_mem_per_block_kb: int
    has_linear_cross_entropy: bool


_CAP_CACHE: dict[object, KernelCapabilities] = {}
_TRITON_VERSION = optional("triton", "__version__")
_HAS_VARLEN = optional("torch.nn.attention.varlen", "varlen_attn") is not None
_HAS_FLEX = optional("torch.nn.attention.flex_attention", "flex_attention") is not None


def capabilities(device=None):
    key = device
    if key in _CAP_CACHE:
        return _CAP_CACHE[key]
    cuda = torch.cuda.is_available() and (device is None or torch.device(device).type == "cuda")
    sm = torch.cuda.get_device_capability(device) if cuda else None
    caps = KernelCapabilities(
        cuda,
        sm,
        _TRITON_VERSION is not None,
        _TRITON_VERSION,
        _HAS_VARLEN,
        _HAS_FLEX,
        bool(sm and sm >= (9, 0) and hasattr(F, "grouped_mm")),
        {(8, 0): 163, (8, 9): 99}.get(sm, 0),
        hasattr(F, "linear_cross_entropy"),
    )
    _CAP_CACHE[key] = caps
    return caps


def use_triton(x, backend):
    if backend not in ("auto", "pytorch", "triton"):
        raise ValueError(backend)
    if backend == "pytorch" or not x.is_cuda:
        return False
    caps = capabilities(x.device)
    return (
        caps.has_triton
        and caps.compute_capability >= (8, 0)
        and x.dtype in (torch.float32, torch.bfloat16, torch.float16)
    )

"""Masks live for one microbatch, shared across layers and not rebuilt on recompute."""

from dataclasses import dataclass
from functools import cache
from inspect import signature
from itertools import count
from typing import Literal
from weakref import WeakValueDictionary

import torch
from torch._higher_order_ops.effects import _EffectType, _register_effectful_op

from .dispatch import optional

AttentionBackend = Literal["sdpa", "varlen", "flex", "auto"]
_flex = optional("torch.nn.attention.flex_attention", "flex_attention")
_create = optional("torch.nn.attention.flex_attention", "create_block_mask")
_BlockMask = optional("torch.nn.attention.flex_attention", "BlockMask")
_has_seq_lengths = _BlockMask and "seq_lengths" in signature(_BlockMask).parameters
_BLOCK = 128
_varlen = optional("torch.nn.attention.varlen", "varlen_attn")


@cache
def _compiled_flex():
    return torch.compile(_flex, fullgraph=True)


def _packed_indices(doc_ids, window):
    # Compare only per-block doc ID ranges: skip only disjoint ranges, and mark full
    # only when both blocks belong to the same single doc. Remaining candidates are
    # filtered exactly by mask_mod even with out-of-order, repeated, or trailing -1 IDs.
    b, t = doc_ids.shape
    n = (t + _BLOCK - 1) // _BLOCK
    if t % _BLOCK:
        doc_ids = torch.cat((doc_ids, doc_ids[:, -1:].expand(b, n * _BLOCK - t)), dim=1)
    blocks = doc_ids.view(b, 1, n, _BLOCK)
    lo = blocks.amin(-1, keepdim=True)
    hi = blocks.amax(-1, keepdim=True)
    start = torch.arange(n, device=doc_ids.device) * _BLOCK
    delta = start[:, None] - start
    possible = (delta >= 0) & (lo <= hi.mT) & (hi >= lo.mT)
    full = (delta > 0) & (lo == hi.mT) & (hi == lo.mT)
    tables = [possible & ~full, full]
    if window is not None:
        local = possible & (delta - (_BLOCK - 1) < window)
        local_full = full & (delta + (_BLOCK - 1) < window)
        tables.extend((local & ~local_full, local_full))

    # Forward sorts along KV, backward along Q; both windows and partial/full blocks share one sort.
    pairs = torch.stack(tables)
    flags = torch.stack((pairs, pairs.mT)).int()
    counts = flags.sum(-1, dtype=torch.int32)
    indices = flags.argsort(dim=-1, descending=True, stable=True).int()
    return counts, indices


@cache
def _compiled_indices():
    return torch.compile(_packed_indices, fullgraph=True)


def _packed_mask(doc_ids, window, indices):
    b, t = doc_ids.shape

    def visible(batch, head, q, kv):
        mask = q >= kv
        if window is not None:
            mask = mask & (q - kv < window)
        return mask & (doc_ids[batch, q.clamp_max(t - 1)] == doc_ids[batch, kv.clamp_max(t - 1)])

    if indices is None:  # Older BlockMask versions do not take seq_lengths.
        return _create(visible, b, None, t, t, device=str(doc_ids.device))
    counts, order = indices
    i = 0 if window is None else 2
    return _BlockMask(
        (t, t),
        counts[0, i],
        order[0, i],
        counts[0, i + 1],
        order[0, i + 1],
        counts[1, i],
        order[1, i],
        counts[1, i + 1],
        order[1, i + 1],
        (_BLOCK, _BLOCK),
        visible,
    )


@cache
def _static_block_mask(b, t, window, device_str):
    def visible(batch, head, q, kv):
        mask = q >= kv
        if window is not None:
            mask = mask & (q - kv < window)
        return mask

    return _create(visible, b, None, t, t, device=device_str)


_plans = WeakValueDictionary()
_plan_ids = count()


@dataclass
class BlockMasks:
    global_mask: object = None
    local_swa_mask: object = None
    layout: object = None
    backend: AttentionBackend = "auto"
    samples: list | None = None

    def __post_init__(self):
        # Only plans created outside layers have sampling enabled by the trainer.
        # Weak references avoid extending the microbatch lifetime.
        self._sample_key = None
        if not torch.compiler.is_compiling():
            key = next(_plan_ids)
            _plans[key] = self
            self._sample_key = torch.tensor([key], device="cpu")


def build_block_masks(doc_ids, window, *, input_ids=None, packed_layout=None, backend="auto"):
    if backend not in ("auto", "varlen", "sdpa", "flex"):
        raise ValueError(backend)
    if packed_layout is not None:
        doc_ids = packed_layout.doc_ids
    ids = doc_ids if doc_ids is not None else input_ids
    b, t = ids.shape
    plan = BlockMasks(layout=packed_layout, backend=backend)
    varlen = packed_layout is not None and packed_layout.cu_seqlens is not None and _varlen
    if not _create or not (backend == "flex" or (backend == "auto" and ids.is_cuda and not varlen)):
        return plan

    if doc_ids is not None:
        indices = None
        if _has_seq_lengths:
            build = (
                _compiled_indices()
                if ids.is_cuda and not torch.compiler.is_compiling()
                else _packed_indices
            )
            indices = build(doc_ids, window)
        plan.global_mask = _packed_mask(doc_ids, None, indices)
        if window is not None:
            plan.local_swa_mask = _packed_mask(doc_ids, window, indices)
    else:
        if backend == "flex":
            plan.global_mask = _static_block_mask(b, t, None, str(ids.device))
        if window is not None and (window < t or backend == "flex"):
            plan.local_swa_mask = _static_block_mask(b, t, window, str(ids.device))
    return plan


def _tiled(q, k, v, doc_ids, window, scale):
    from ..model.attention import sdpa

    t = q.size(2)
    if doc_ids is None and (window is None or window >= t):
        return sdpa(q, k, v, None, scale)
    idx = torch.arange(t, device=q.device)
    parts = []
    for i in range(0, t, 512):
        j = min(i + 512, t)
        lo = max(0, i + 1 - window) if window else 0
        delta = idx[i:j, None] - idx[None, lo:j]
        mask = delta >= 0
        if window:
            mask = mask & (delta < window)
        if doc_ids is not None:
            mask = mask & (doc_ids[:, None, i:j, None] == doc_ids[:, None, None, lo:j])
        parts.append(sdpa(q[:, :, i:j], k[:, :, lo:j], v[:, :, lo:j], mask, scale))
    return torch.cat(parts, 2)


def attention(
    q,
    k,
    v,
    *,
    doc_ids=None,
    window=None,
    scale=None,
    block_masks=None,
    packed_layout=None,
    backend="auto",
):
    scale = q.size(-1) ** -0.5 if scale is None else scale
    if packed_layout is not None:
        doc_ids = packed_layout.doc_ids
    plan = block_masks or build_block_masks(
        doc_ids, window, input_ids=q[:, 0, :, 0], packed_layout=packed_layout, backend=backend
    )
    layout = plan.layout
    if layout is not None:
        doc_ids = layout.doc_ids
    grouped = q.size(1) != k.size(1)
    mask = plan.local_swa_mask if window else plan.global_mask
    if torch.compiler.is_compiling():
        if plan._sample_key is not None:
            _record_logit(q.detach(), k.detach(), doc_ids, window, scale, plan._sample_key)
    elif plan.samples is not None:
        plan.samples.append(
            sample_max_attn_logit(q, k, doc_ids=doc_ids, window=window, scale=scale)
        )
    if (
        plan.backend in ("auto", "varlen")
        and q.is_cuda
        and q.dtype in (torch.bfloat16, torch.float16)
        and _varlen
        and layout is not None
        and layout.cu_seqlens is not None
    ):
        cu, m = layout.cu_seqlens, layout.max_seqlen
        try:
            out = _varlen(
                *(x.transpose(1, 2).flatten(0, 1) for x in (q, k, v)),
                cu,
                cu,
                m,
                m,
                scale=scale,
                window_size=(window - 1 if window else -1, 0),
                enable_gqa=grouped,
            )
            return out.view(q.size(0), q.size(2), q.size(1), -1).transpose(1, 2)
        except (TypeError, RuntimeError) as exc:
            if isinstance(exc, torch.OutOfMemoryError):
                raise
    if q.is_cuda and mask is not None and _flex:
        # Inside an outer regional compile graph, call the primitive directly to avoid
        # nested torch.compile conflicting with SAC.
        flex_fn = _flex if torch.compiler.is_compiling() else _compiled_flex()
        try:
            return flex_fn(q, k, v, block_mask=mask, scale=scale, enable_gqa=grouped)
        except (TypeError, RuntimeError) as exc:
            if isinstance(exc, torch.OutOfMemoryError):
                raise
    return _tiled(q, k, v, doc_ids, window, scale)


@torch.no_grad()
def sample_max_attn_logit(
    q, k, *, doc_ids=None, window=None, scale=None, sample_size=64, block_mask=None
):
    scale = q.size(-1) ** -0.5 if scale is None else scale
    with torch.autocast(q.device.type, enabled=False):
        t = q.size(2)
        rows = torch.linspace(0, t - 1, min(64, t, sample_size), device=q.device).long()
        cols = torch.arange(t, device=q.device)
        delta = rows[:, None] - cols
        valid = delta >= 0
        if window:
            valid = valid & (delta < window)
        if doc_ids is not None:
            valid = valid & (doc_ids[:, None, rows, None] == doc_ids[:, None, None, :])
        elif block_mask is not None:
            batch = torch.arange(q.size(0), device=q.device)[:, None, None, None]
            head = torch.arange(q.size(1), device=q.device)[:, None, None]
            valid = valid & block_mask.mask_mod(batch, head, rows[:, None], cols)
        # Merge query rows sharing a KV head to avoid repeating K by the GQA group factor.
        queries = q.index_select(2, rows).float().reshape(q.size(0), k.size(1), -1, q.size(-1))
        scores = (queries @ k.float().mT).view(q.size(0), q.size(1), -1, t)
        return scores.masked_fill(~valid, -torch.inf).amax() * scale


@torch.library.custom_op("zerotoone::record_logit", mutates_args=())
def _record_logit(
    q: torch.Tensor,
    k: torch.Tensor,
    doc_ids: torch.Tensor | None,
    window: int | None,
    scale: float,
    key: torch.Tensor,
) -> None:
    # CPU key avoids CUDA sync; reading the toggle at runtime stops Dynamo from
    # specializing on the type or length of samples.
    plan = _plans.get(key.item())
    if plan is not None and plan.samples is not None:
        plan.samples.append(
            sample_max_attn_logit(q, k, doc_ids=doc_ids, window=window, scale=scale)
        )


@_record_logit.register_fake
def _fake_record_logit(*args):
    return None


# Mark logging as an ordered side effect so the compiler keeps it without mutating SAC-saved inputs.
_register_effectful_op(torch.ops.zerotoone.record_logit.default, _EffectType.ORDERED)

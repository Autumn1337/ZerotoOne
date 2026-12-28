from functools import partial

import pytest
import torch
from torch._dynamo.testing import CompileCounterWithBackend
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint, create_selective_checkpoint_contexts

from zerotoone.kernels import attention as attn
from zerotoone.kernels import (
    fused_chunked_linear_cross_entropy,
    fused_rmsnorm,
    grouped_gemm,
    moe_unpermute_combine,
    prepare_moe_dispatch,
    rmsnorm_reference,
)
from zerotoone.kernels.attention import attention, build_block_masks, sample_max_attn_logit
from zerotoone.kernels.dispatch import capabilities
from zerotoone.train.activation import sac_policy

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() and capabilities().has_triton else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("separate", [False, True])
def test_linear_ce(device, dtype, separate):
    torch.manual_seed(1)
    w = (0.1 * torch.randn(257, 16, device=device)).requires_grad_()
    x = torch.randint(257, (3, 7), device=device)
    h = F.embedding(x, w).to(dtype)
    y = x.roll(1, 1)
    y[0] = -100
    out = fused_chunked_linear_cross_entropy(h, w, y, z_loss_coeff=0.03, chunk_size=4)
    logits = F.linear(h.float(), w)
    ce = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="sum")
    z = 0.03 * logits.logsumexp(-1)[y != -100].square().sum()
    assert out.valid_tokens == 14
    a = 0.3 if separate else 1.0
    actual = torch.autograd.grad(out.ce_sum + a * out.z_sum, (h, w), retain_graph=True)
    ref = torch.autograd.grad(ce + a * z, (h, w))
    assert not actual[0][0].any()
    for val, expected in zip((out.ce_sum, out.z_sum, *actual), (ce, z, *ref), strict=True):
        torch.testing.assert_close(
            val,
            expected,
            atol=0.005 if dtype == torch.bfloat16 else 3e-6,
            rtol=0.01 if dtype == torch.bfloat16 else 1e-5,
        )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", ["balanced", "random", "skew", "empty", "collapsed"])
def test_dispatch(device, mode):
    torch.manual_seed(2)
    ids = torch.arange(142, device=device).view(-1, 2) % 60
    if mode == "random":
        ids = torch.randint(60, ids.shape, device=device)
    if mode == "skew":
        ids[:55, 0] = 0
    if mode == "empty":
        ids %= 4
    if mode == "collapsed":
        ids.zero_()
    plan = prepare_moe_dispatch(ids, 60)
    assert plan.expert_offsets.dtype == torch.int32
    x = torch.randn(len(ids), 17, device=device, requires_grad=True)
    w = torch.randn(60, 13, 17, device=device, requires_grad=True)
    scores = torch.rand(ids.shape, device=device, requires_grad=True)
    y = grouped_gemm(x[plan.perm // 2], w, plan.expert_offsets)
    out = moe_unpermute_combine(y, plan.inv_perm, scores)
    oracle = ((w[ids] @ x[:, None, :, None]).squeeze(-1) * scores[..., None]).sum(1)
    dy = torch.randn_like(out)
    grads = [torch.autograd.grad(z, (x, w, scores), dy) for z in (out, oracle)]
    torch.testing.assert_close(out, oracle, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(*grads, atol=3e-5, rtol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("backend", ["auto", "padded_bmm"])
@pytest.mark.parametrize(
    "sizes,k,n", [([0, 3, 0, 581, 5, 0], 67, 139), ([0, 9, 0, 2], 128, 256), ([0, 0], 16, 32)]
)
def test_grouped_gemm(device, dtype, backend, sizes, k, n):
    torch.manual_seed(21)
    ends = torch.tensor(sizes, device=device).cumsum(0, dtype=torch.int32)

    def sample(*shape):
        return torch.randint(-4, 5, shape, device=device).to(dtype) / 64

    x = sample(sum(sizes), k).requires_grad_()
    w = sample(len(sizes), n, k).requires_grad_()
    dy = sample(n, len(x)).T
    y = grouped_gemm(x, w, ends, backend=backend)
    ref = torch.cat(
        [F.linear(a.float(), b.float()) for a, b in zip(x.split(sizes), w, strict=True)]
    )
    actual = torch.autograd.grad(y, (x, w), dy)
    expected = torch.autograd.grad(ref, (x, w), dy.float())
    torch.testing.assert_close((y, *actual), (ref.to(dtype), *expected), rtol=0, atol=0)


def test_grouped_gemm_rejects_invalid_backend_inputs():
    x, w = torch.randn(5, 8), torch.randn(2, 16, 8)
    ends = torch.tensor([2, 5], dtype=torch.int32)
    with pytest.raises(RuntimeError, match="cutlass|_grouped_mm"):
        grouped_gemm(x, w, ends, backend="cutlass")
    with pytest.raises(ValueError):
        grouped_gemm(x, w, ends.float())
    with pytest.raises(ValueError):
        grouped_gemm(x, w, ends, backend="unknown")


@pytest.mark.parametrize("device", DEVICES)
def test_grouped_gemm_compile_sac(device):
    backend = "triton" if device == "cuda" else "padded_bmm"
    ends = torch.tensor([0, 9, 9, 13], dtype=torch.int32, device=device)

    # Eager and compiled padding capacities may differ; use exact-summable inputs to isolate
    # recompute error.
    def sample(*shape):
        return torch.randint(-4, 5, shape, device=device).float() / 64

    x = sample(13, 32).requires_grad_()
    w = sample(4, 64, 32).requires_grad_()
    dy = sample(13, 64)
    ctx = partial(create_selective_checkpoint_contexts, sac_policy)

    def project(x, w, ends):
        return grouped_gemm(x, w, ends, backend=backend).square()

    @torch.compile(backend="aot_eager", fullgraph=True)
    def compiled(x, w, ends):
        return checkpoint(project, x, w, ends, use_reentrant=False, context_fn=ctx)

    ref = project(x, w, ends)
    y = compiled(x, w, ends)
    torch.testing.assert_close(
        (y, *torch.autograd.grad(y, (x, w), dy)),
        (ref, *torch.autograd.grad(ref, (x, w), dy)),
        rtol=0,
        atol=0,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_grouped_gemm_cutlass():
    ends = torch.tensor([0, 7, 7, 15], device="cuda", dtype=torch.int32)
    x = torch.randn(15, 24, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(4, 40, 24, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    with pytest.raises(RuntimeError, match="cutlass|_grouped_mm"):
        grouped_gemm(x, w, ends.long(), backend="cutlass")
    if torch.cuda.get_device_capability() != (9, 0) or not hasattr(torch, "_grouped_mm"):
        pytest.skip("Official PyTorch 2.8 native grouped_mm backend requires SM90")
    y = grouped_gemm(x, w, ends, backend="cutlass")
    ref = grouped_gemm(x, w, ends, backend="pytorch")
    dy = torch.randn_like(y)
    torch.testing.assert_close(y, ref)
    torch.testing.assert_close(
        torch.autograd.grad(y, (x, w), dy), torch.autograd.grad(ref, (x, w), dy)
    )


@pytest.mark.parametrize("device", DEVICES)
def test_norm(device):
    x = torch.randn(3, 7, 79, device=device, requires_grad=True)
    w = torch.randn(79, device=device, requires_grad=True)
    vals = [op(x, w) for op in (fused_rmsnorm, rmsnorm_reference)]
    torch.testing.assert_close(*vals)
    torch.testing.assert_close(
        *(torch.autograd.grad(v.sum(), (x, w)) for v in vals), atol=1e-5, rtol=1e-5
    )


@pytest.mark.parametrize("backend", ["sdpa", "flex", "varlen"])
def test_attention(backend):
    q, k, v = torch.randn(3, 2, 2, 9, 8)
    docs = torch.arange(9).expand(2, -1) // 5
    masks = build_block_masks(docs, 3, backend=backend)
    for window in (None, 3):
        delta = torch.arange(9)[:, None] - torch.arange(9)
        valid = (
            (delta >= 0)
            & (delta < (window or 10))
            & (docs[:, None, :, None] == docs[:, None, None, :])
        )
        logits = (q @ k.mT * 0.25).masked_fill(~valid, -torch.inf)
        result = attention(q, k, v, doc_ids=docs, window=window, scale=0.25, block_masks=masks)
        torch.testing.assert_close(result, logits.softmax(-1) @ v)
        torch.testing.assert_close(
            sample_max_attn_logit(q, k, doc_ids=docs, window=window, scale=0.25), logits.max()
        )


def test_ce_single_projection_per_chunk(monkeypatch):
    from unittest.mock import Mock

    proj = Mock(wraps=F.linear)
    monkeypatch.setattr(F, "linear", proj)
    h = torch.randn(13, 8, requires_grad=True)
    w = torch.randn(128, 8, requires_grad=True)
    result = fused_chunked_linear_cross_entropy(
        h, w, torch.arange(13), chunk_size=4, z_loss_coeff=1e-4
    )
    ((result.ce_sum + result.z_sum) / 13).backward()
    assert proj.call_count == 4


def test_mask_rule():
    docs = torch.arange(16).reshape(2, 8) // 5
    plan = build_block_masks(docs, 3, backend="flex")
    if plan.global_mask is None:
        pytest.skip("FlexAttention is unavailable in this PyTorch build")
    for mask, w in ((plan.global_mask, 8), (plan.local_swa_mask, 3)):
        i = torch.arange(8)
        actual = mask.mask_mod(0, 0, i[:, None], i[None, :])
        delta = i[:, None] - i[None, :]
        assert torch.equal(
            actual, (delta >= 0) & (delta < w) & (docs[0, :, None] == docs[0, None, :])
        )


def test_packed_block_indices():
    # CPU FlexAttention math fallback only evaluates mask_mod; separately verify the
    # bidirectional block tables actually used on CUDA.
    docs = torch.arange(640).expand(2, -1) // 320
    docs[1, 384:] = 2
    plan = build_block_masks(docs, 256, backend="flex")
    if plan.global_mask is None:
        pytest.skip("FlexAttention is unavailable in this PyTorch build")
    for mask in (plan.global_mask, plan.local_swa_mask):
        ref = attn._create(mask.mask_mod, 2, None, 640, 640, device="cpu")
        for name in ("kv", "q", "full_kv", "full_q"):
            for suffix in ("num_blocks", "indices"):
                field = f"{name}_{suffix}"
                assert torch.equal(getattr(mask, field), getattr(ref, field))


@pytest.mark.parametrize("device", DEVICES)
def test_packed_flex_reuse(device, monkeypatch):
    flex = pytest.importorskip("torch.nn.attention.flex_attention")
    torch.manual_seed(17)
    builds = CompileCounterWithBackend("aot_eager")
    calls = CompileCounterWithBackend("aot_eager")
    indices = torch.compile(attn._packed_indices, backend=builds, fullgraph=True)
    monkeypatch.setattr(attn, "_packed_indices", indices)
    monkeypatch.setattr(attn, "_compiled_indices", lambda: indices)

    @torch.compile(backend=calls, fullgraph=True)
    def run(q, k, v, block_mask):
        return flex.flex_attention(q, k, v, block_mask=block_mask, enable_gqa=True)

    args = [torch.randn(2, h, 257, 16, device=device, requires_grad=True) for h in (4, 2, 2)]
    # PyTorch 2.8 supports CPU math-backend backward; newer builds only allow CPU forward.
    if hasattr(flex, "_validate_device"):
        try:
            flex._validate_device(*args)
        except NotImplementedError:
            if device != "cpu":
                raise
            args = [x.detach() for x in args]

    for step in range(16):
        starts = torch.rand(2, 257, device=device) < 0.025
        starts[:, 128] = True
        docs = starts.cumsum(-1, dtype=torch.int32)
        plan = build_block_masks(docs, 97, backend="flex")
        for mask, window in ((plan.global_mask, None), (plan.local_swa_mask, 97)):
            actual = run(*args, mask)
            ref = attn._tiled(*args, docs, window, 0.25)
            torch.testing.assert_close(actual, ref, atol=1e-5, rtol=1e-5)
            if args[0].requires_grad:
                grads = torch.autograd.grad(actual[:, :, -1].sum(), args)
                expected = torch.autograd.grad(ref[:, :, -1].sum(), args)
                torch.testing.assert_close(grads, expected, atol=1e-5, rtol=1e-5)
                other = docs != docs[:, -1:]
                for grad in grads:
                    assert not grad.transpose(1, 2)[other].any()
        if step == 0:
            warmup = calls.frame_count
            assert 1 <= warmup <= 2
        assert calls.frame_count == warmup
        assert builds.frame_count == int(attn._has_seq_lengths)


def test_compiled_attention_telemetry():
    counter = CompileCounterWithBackend("aot_eager")
    ctx = partial(create_selective_checkpoint_contexts, sac_policy)

    def layer(q, k, v, docs, plan):
        return attention(q, k, v, doc_ids=docs, window=17, block_masks=plan)

    @torch.compile(backend=counter, fullgraph=True)
    def run(q, k, v, docs, plan):
        return checkpoint(layer, q, k, v, docs, plan, use_reentrant=False, context_fn=ctx)

    torch.manual_seed(23)
    docs = torch.arange(129)[None] // 37
    k, v = [torch.randn(1, 2, 129, 16, requires_grad=True) for _ in range(2)]
    rows = torch.linspace(0, 128, 64).long()
    delta = rows[:, None] - torch.arange(129)
    valid = (delta >= 0) & (delta < 17) & (docs[0, rows, None] == docs[0])
    for detailed in (False, True, False):
        plan = build_block_masks(docs, 17, backend="flex")
        samples = []
        if detailed:
            plan.samples = samples
        refs, losses = [], []
        for _ in range(12):
            q = torch.randn(1, 4, 129, 16, requires_grad=True)
            losses.append(run(q, k, v, docs, plan).sum())
            with torch.no_grad():
                scores = q[:, :, rows] @ k.repeat_interleave(2, 1).mT
                refs.append(scores.masked_fill(~valid, -torch.inf).max() / 4)
        torch.stack(losses).sum().backward()
        if detailed:
            torch.testing.assert_close(samples, refs)
            if plan.local_swa_mask is not None:
                torch.testing.assert_close(
                    sample_max_attn_logit(q, k, block_mask=plan.local_swa_mask), refs[-1]
                )
        else:
            assert not samples
        assert counter.frame_count == 1


@pytest.mark.parametrize("backend", ["flex", "varlen"])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA attention backend required")
def test_packed_cuda_attention(backend):
    from zerotoone.model import build_packed_layout

    torch.manual_seed(9)
    docs = torch.arange(129, device="cuda").expand(2, -1) // 47
    layout = build_packed_layout(docs)
    args = [
        torch.randn(2, h, 129, 64, dtype=torch.bfloat16, device="cuda", requires_grad=True)
        for h in (4, 2, 2)
    ]
    plan = build_block_masks(docs, 17, backend=backend, packed_layout=layout)
    for window in (None, 17):
        actual = attention(*args, window=window, block_masks=plan)
        expected = attention(*args, window=window, doc_ids=docs, backend="sdpa")
        dy = torch.randn_like(actual)
        torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)
        torch.testing.assert_close(
            torch.autograd.grad(actual, args, dy),
            torch.autograd.grad(expected, args, dy),
            atol=0.04,
            rtol=0.04,
        )

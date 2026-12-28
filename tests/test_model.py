"""Verify model contracts against recurrence, explicit matmuls, and parameter audits."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from zerotoone.model import (
    KVCache,
    ModelConfig,
    ZerotoOneForCausalLM,
    build_packed_layout,
    get_preset,
    list_presets,
)
from zerotoone.model.accounting import average_visible_keys, summarize_config
from zerotoone.model.attention import GatedGQA, visibility
from zerotoone.model.block import TransformerBlock, ValueResidual
from zerotoone.model.cache import GDNLayerCache, MLALayerCache, RingBufferSWACache
from zerotoone.model.frontier.gated_deltanet import GatedDeltaNetAttention
from zerotoone.model.frontier.looped import RecurrentDepthLM
from zerotoone.model.frontier.mtp import compute_mtp_loss, mtp_targets
from zerotoone.model.initialization import ParamRole, describe_parameter_roles
from zerotoone.model.moe import DeepSeekMoE
from zerotoone.model.norm import QKRMSNorm, RMSNorm
from zerotoone.model.rope import RotaryEmbedding

BASE = ModelConfig(
    32,
    4,
    4,
    2,
    64,
    vocab_size=128,
    head_dim=16,
    sliding_window=5,
    mla_d_c_kv=24,
    mla_d_nope=12,
    mla_d_rope=8,
    mla_d_v=16,
    gdn_chunk_size=5,
)
MOE = replace(
    BASE,
    use_moe=True,
    n_routed_experts=7,
    n_active_experts=2,
    d_ff_expert=16,
    d_ff_shared=32,
    n_dense_first_layers=1,
)
LOOP = replace(
    BASE, loop_prelude_layers=1, loop_core_layers=2, loop_coda_layers=1, loop_bptt_window=2
)
ARMS = [
    BASE,
    MOE,
    replace(BASE, attn_type="mla"),
    replace(BASE, attn_type="hybrid_gdn"),
    replace(BASE, mtp_depth=2),
    LOOP,
    replace(
        BASE,
        use_value_residual=True,
        gate_granularity="elementwise",
        norm_placement="peri",
        tie_word_embeddings=False,
    ),
    replace(MOE, ffn_type="relu_squared", d_ff_shared=0, qk_norm=False, gate_granularity="none"),
]


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(42)


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def model_for(c):
    return RecurrentDepthLM(c) if c.loop_core_layers else ZerotoOneForCausalLM(c)


def make_cache(c, t, b=2, dtype=torch.float32):
    return KVCache.from_config(c, b, t, "cpu", dtype)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(n_kv_heads=3),
        dict(global_rotary_fraction=1.1),
        dict(local_global_ratio=-1),
        dict(sliding_window=0),
        dict(use_moe=True),
        dict(mla_d_rope=3),
        dict(norm_eps=float("nan")),
        dict(ffn_type="gelu"),
        dict(loop_default_iters=0),
    ],
)
def test_config_validation(kwargs):
    with pytest.raises(ValueError):
        replace(BASE, **kwargs)


@pytest.mark.parametrize("name", list_presets())
@torch.no_grad()
def test_presets(name, tmp_path):
    c = get_preset(name)
    path = tmp_path / "config.json"
    c.to_json(path)
    assert ModelConfig.from_json(path) == c
    if name != "tiny_moe_debug":
        assert ModelConfig.from_json(Path(__file__).parents[1] / "configs" / f"{name}.json") == c
    with torch.device("meta"):
        m = model_for(c)
    report = summarize_config(c)
    assert report.params.total_params == sum(p.numel() for p in m.parameters())
    # Run large presets on CPU with original shapes and depth; reuse one weight buffer
    # after parameter accounting to avoid a 20 GB allocation.
    storage = torch.empty(max(p.numel() for p in m.parameters()))
    storage.view(-1, 65536).copy_(torch.randn(65536) * 0.01)
    for module in m.modules():
        for key, p in module.named_parameters(recurse=False):
            value = torch.ones(p.shape) if p.ndim == 1 else storage[: p.numel()].view(p.shape)
            setattr(module, key, nn.Parameter(value, requires_grad=False))
        if isinstance(module, DeepSeekMoE):
            module.expert_bias = torch.zeros(c.n_routed_experts)
    m.lm_head.weight = m.embed_tokens.weight
    ids = torch.tensor([[1, 65535]])
    h, aux, cache = m.forward_hidden(ids)
    y, a, new = m(ids, logits_to_keep=1)
    assert cache is new is None and aux.shape == a.shape == ()
    assert h.shape == (1, 2, c.d_model) and y.shape == (1, 1, 65536)
    torch.testing.assert_close(y, m.lm_head(h[:, -1:]))
    torch.testing.assert_close(a, aux)


def test_packed_layout():
    docs = torch.tensor([[0, 0, 1, 1, 2], [0, 1, 1, 1, 1]])
    layout = build_packed_layout(docs, docs.masked_fill(docs == 2, -100))
    assert layout.cu_seqlens.tolist() == [0, 2, 4, 5, 6, 10]
    assert layout.position_ids.tolist() == [[0, 1, 0, 1, 0], [0, 0, 1, 2, 3]]
    assert (
        layout.position_ids.dtype == torch.long
        and layout.doc_ids.dtype == layout.cu_seqlens.dtype == torch.int32
    )
    assert layout.max_seqlen == 4 and layout.valid_tokens == 9
    assert build_packed_layout(docs, compute_cu_seqlens=False).cu_seqlens is None


@pytest.mark.parametrize("c", ARMS)
@torch.no_grad()
def test_contract_and_accounting(c):
    m = model_for(c)
    p = summarize_config(c, 17)
    assert p.params.total_params == sum(x.numel() for x in m.parameters())
    off = sum(
        (c.n_routed_experts - c.n_active_experts)
        * s.w_down[0].numel()
        * (3 if c.ffn_type == "swiglu" else 2)
        for s in m.modules()
        if isinstance(s, DeepSeekMoE)
    )
    assert p.params.active_params == p.params.total_params - off
    assert p.memory.training_state_bytes == p.params.total_params * 18
    assert p.memory.kv_cache_bytes == make_cache(c, 17, 1, torch.bfloat16).memory_bytes()
    ids = torch.randint(128, (2, 17))
    docs = torch.arange(17)[None] // torch.tensor([[6], [9]])
    h, a, k = m.forward_hidden(ids, packed_layout=build_packed_layout(docs))
    y, aux, cache = m(ids, docs)
    assert k is cache is None and a.dtype == aux.dtype == torch.float32 and aux.ndim == 0
    torch.testing.assert_close(a, aux)
    torch.testing.assert_close(m.lm_head(h), y)
    torch.testing.assert_close(m(ids, docs, logits_to_keep=2)[0], y[:, -2:])
    cache = make_cache(c, 17)
    chunks = []
    for i, j in ((0, 8), (8, 13), (13, 16), (16, 17)):
        part, _, updated = m(ids[:, i:j], docs[:, i:j], cache)
        assert updated is cache and cache.seq_len == j
        chunks.append(part)
    torch.testing.assert_close(torch.cat(chunks, 1), y, atol=1e-5, rtol=1e-5)
    cache.reset()
    assert cache.seq_len == 0
    torch.testing.assert_close(m(ids, docs, cache)[0], y)


@pytest.mark.parametrize(("kind", "ratio"), [("gqa", 0), ("gqa", 3), ("mla", 0), ("hybrid_gdn", 3)])
def test_no_cross_doc_gradient(kind, ratio):
    c = replace(BASE, attn_type=kind, local_global_ratio=ratio, n_layers=2)
    m = model_for(c)
    ids = torch.arange(15)[None]
    docs = (ids >= 7).int()
    h = m.forward_hidden(ids, docs)[0]
    h[:, 7:, 0].sum().backward()
    grad = m.embed_tokens.weight.grad
    assert grad[:7].abs().max() == 0 and grad[7:15].abs().max() > 0


@pytest.mark.parametrize("length", [4, 5, 6, 22])
@torch.no_grad()
def test_ring_wrap(length):
    c = replace(BASE, n_layers=1)
    m = model_for(c)
    ids = torch.randint(128, (2, length))
    full = m(ids)[0]
    for prefill in (1, min(8, length), length):
        cache = make_cache(c, 100)
        ring = cache.layers[0]
        assert isinstance(ring, RingBufferSWACache)
        size = cache.memory_bytes()
        pieces = [m(ids[:, :prefill], kv_cache=cache)[0]]
        for i in range(prefill, length):
            pieces.append(m(ids[:, i : i + 1], kv_cache=cache)[0])
        torch.testing.assert_close(torch.cat(pieces, 1), full, atol=1e-6, rtol=1e-5)
        assert ring.total_seen == length and ring.write_pos == length % 5 and ring.k.size(2) == 5
        assert ring.positions[0].sort().values.tolist() == [-1] * max(0, 5 - length) + list(
            range(max(0, length - 5), length)
        )
        assert cache.memory_bytes() == size
    mask = visibility(torch.tensor([5]), torch.arange(6)[None], window=5)
    assert mask.flatten().tolist() == [False, True, True, True, True, True]


@torch.no_grad()
def test_non_square_decode():
    c = replace(BASE, n_layers=1, local_global_ratio=0, gate_granularity="none")
    layer = GatedGQA(c)
    layer.q_proj.weight.zero_()
    cache = make_cache(c, 17, 1)
    x = torch.randn(1, 17, 32)
    layer(x[:, :16], torch.arange(16)[None], cache=cache.layers[0])
    result, _ = layer(x[:, 16:], torch.tensor([[16]]), cache=cache.layers[0])
    mean = layer.v_proj(x).mean(1).view(1, 1, 2, 16).repeat_interleave(2, 2).flatten(2)
    torch.testing.assert_close(result, layer.o_proj(mean))
    cache.truncate(13)
    assert cache.seq_len == 13


@pytest.mark.parametrize("mode", ["none", "headwise", "elementwise"])
@pytest.mark.parametrize("norm", ["pre", "peri"])
def test_gate_and_residual(mode, norm):
    c = replace(BASE, gate_granularity=mode, norm_placement=norm, post_norm_scale=0.4)
    block = TransformerBlock(c, 0)
    layer = block.mixer
    x = torch.randn(2, 4, 32)
    pos = torch.arange(4)[None]
    a = block.attn_norm(x)
    q, k, v = [
        proj(a).view(2, 4, -1, 16).transpose(1, 2)
        for proj in (layer.q_proj, layer.k_proj, layer.v_proj)
    ]
    q, k = layer.qk_norm(q, k)
    for part in (q, k):
        torch.testing.assert_close(
            part.square().mean(-1), torch.ones_like(part[..., 0]), atol=1e-4, rtol=0
        )
    q, k = layer.rope(q, k, pos)
    scores = q @ k.repeat_interleave(2, 1).transpose(-1, -2) / 4
    probs = scores.masked_fill(torch.ones(4, 4).triu(1).bool(), -torch.inf).softmax(-1)
    y = (probs @ v.repeat_interleave(2, 1)).transpose(1, 2)
    if mode != "none":
        assert layer.gate_proj.weight.numel() == 32 * (4 if mode == "headwise" else 64)
        y = y * layer.gate_proj(a).sigmoid().view(2, 4, 4, -1)
    else:
        assert layer.gate_proj is None
    y = layer.o_proj(y.flatten(2))
    s = x + (0.4 * block.post_attn_norm(y) if norm == "peri" else y)
    z = block.ffn(block.ffn_norm(s))
    torch.testing.assert_close(
        block(x, pos)[0], s + (0.4 * block.post_ffn_norm(z) if norm == "peri" else z)
    )


def test_rope_precision_modes():
    x = torch.randn(2, 4, 3, 16)
    pos = torch.tensor([[0, 1, 0], [3, 31, 9999]])
    for mode, denom in (("proportional", 16), ("truncated", 8)):
        rope = RotaryEmbedding(16, 10000, 0.5, mode)
        torch.testing.assert_close(
            rope.frequencies("cpu"), 10000 ** (-torch.arange(0, 8, 2) / denom)
        )
        y, _ = rope(x, x, pos)
        assert torch.equal(y[..., 8:], x[..., 8:]) and torch.equal(y[0, :, [0, 2]], x[0, :, [0, 2]])
        torch.testing.assert_close(y.norm(dim=-1), x.norm(dim=-1))
        low = x.bfloat16()
        torch.testing.assert_close(
            rope.bfloat16()(low, low, pos)[0],
            rope(low.float(), low.float(), pos)[0].bfloat16(),
            atol=0,
            rtol=0,
        )
        assert rope.cos_cached.dtype == torch.float32
    assert RotaryEmbedding(16, 10000, 0)(x, x, pos)[0] is x
    yarn = RotaryEmbedding(16, 10000, 1.0, yarn_scale=4)
    assert (
        yarn.mscale > 1
        and yarn.frequencies("cpu")[-1] < RotaryEmbedding(16, 10000, 1.0).frequencies("cpu")[-1]
    )
    torch.testing.assert_close(yarn(x, x, pos)[0].norm(dim=-1), x.norm(dim=-1))
    assert RMSNorm(16, zero_centered=True)(x.bfloat16()).dtype == torch.bfloat16
    norm = QKRMSNorm(16)
    assert norm.q_norm.weight is not norm.k_norm.weight


def test_value_residual_and_roles():
    x, y = torch.randn(2, 2, 2, 3, 16, requires_grad=True).unbind(0)
    vr = ValueResidual(2)
    torch.testing.assert_close(vr(x, y), (x + y) / 2)
    m = model_for(replace(MOE, use_value_residual=True))
    ids = torch.randint(128, (2, 7))
    m(ids)[0].sum().backward()
    assert m.layers[0].mixer.v_proj.weight.grad.abs().max() > 0
    assert m.layers[1].value_residual.logit.grad.abs().max() > 0
    specs = describe_parameter_roles(m, m.config)
    assert len(specs) == len(list(m.parameters()))
    roles = {s.name: s for s in specs}
    assert roles["embed_tokens.weight"].role == ParamRole.TIED_EMBEDDING
    assert roles["layers.0.ffn.gate_up.weight"].logical_split_sizes == (64, 64)
    spec = roles["layers.1.ffn.w_gate_up"]
    assert spec.muon_eligible and spec.moe_expert_dim == 0 and spec.logical_split_sizes == (16, 16)
    assert roles["layers.1.value_residual.logit"].weight_decay_exempt


@pytest.mark.parametrize("ffn", ["swiglu", "relu_squared"])
def test_moe_dispatch_and_bias(ffn):
    c = replace(MOE, ffn_type=ffn, moe_routed_scaling_factor=1.7)
    moe = DeepSeekMoE(c)
    x = torch.randn(2, 12, 32, requires_grad=True)
    with torch.no_grad():
        moe.expert_bias[:2].fill_(2)
    bias = moe.expert_bias.clone()
    y, aux, stats = moe(x)
    assert torch.equal(bias, moe.expert_bias) and not bias.requires_grad
    assert stats.dead_experts == 5 and stats.expert_counts.tolist() == [24, 24, 0, 0, 0, 0, 0]
    assert not stats.expert_counts.requires_grad and aux.dtype == torch.float32
    flat = x.flatten(0, 1)
    scores, idx, weights = moe.route(flat)
    picked = moe.router(flat).sigmoid().gather(1, idx)
    torch.testing.assert_close(weights, picked / picked.sum(1, keepdim=True) * 1.7)
    expected = moe._forward_routed_reference(flat, idx, weights).view_as(x) + moe.shared(x)
    assert (expected - y).abs().max() < 1e-5
    (y.sum() + aux).backward()
    assert moe.router.weight.grad.abs().max() > 0
    moe.update_expert_bias(stats.expert_counts, 0.1)
    expected_bias = bias + torch.tensor([-0.1] * 2 + [0.1] * 5)
    expected_bias = expected_bias - expected_bias.mean()
    torch.testing.assert_close(moe.expert_bias, expected_bias)
    assert abs(moe.expert_bias.mean().item()) < 1e-6
    m = model_for(c)
    m(torch.randint(128, (2, 6)))
    counts = [s.expert_counts for s in m.latest_moe_stats]
    m.step_moe_biases(global_counts=[torch.stack((n, n)) for n in counts])
    for block, n in zip(m.layers[1:], counts, strict=True):
        delta = 0.001 * (n.mean() - n).sign()
        torch.testing.assert_close(block.ffn.expert_bias, delta - delta.mean())


def test_gdn_wy_and_recurrent():
    c = replace(BASE, attn_type="hybrid_gdn", n_layers=1)
    g = GatedDeltaNetAttention(c)
    x = torch.randn(2, 23, 32, requires_grad=True)
    docs = torch.arange(23)[None] // torch.tensor([[8], [11]])
    pos = build_packed_layout(docs).position_ids
    q, k, _, alpha, _ = g._project(x, pos, None)
    for tensor in (q, k):
        torch.testing.assert_close(tensor.norm(dim=-1), torch.ones_like(alpha))
    assert torch.count_nonzero(alpha.transpose(1, 2)[pos == 0]) == 0
    parallel = g.forward_chunkwise(x, pos)
    recurrent = g.forward_recurrent(x, pos)
    assert (parallel - recurrent).abs().max() < 1e-4
    grad1 = torch.autograd.grad(parallel.sum(), x)[0]
    grad2 = torch.autograd.grad(recurrent.sum(), x)[0]
    torch.testing.assert_close(grad1, grad2, atol=1e-4, rtol=1e-4)
    cache = make_cache(c, 23)
    assert cache.memory_bytes() == make_cache(c, 4096).memory_bytes()
    layer = cache.layers[0]
    size = layer.memory_bytes()
    assert isinstance(layer, GDNLayerCache) and layer.state.dtype == torch.float32
    with torch.no_grad():
        steps = [
            g.forward_recurrent(x[:, i : i + 1], pos[:, i : i + 1], cache=layer) for i in range(23)
        ]
    torch.testing.assert_close(torch.cat(steps, 1), parallel, atol=1e-5, rtol=1e-5)
    assert layer.memory_bytes() == size and layer.seq_len == 23
    with pytest.raises(NotImplementedError, match="snapshot"):
        cache.truncate(3)


@torch.no_grad()
def test_mla_absorbed_decode():
    c = replace(BASE, attn_type="mla", n_layers=1, mla_d_v=7, gate_granularity="elementwise")
    m = model_for(c)
    x = torch.randint(128, (2, 19))
    full = m(x)[0]
    cache = make_cache(c, 19)
    state = cache.layers[0]
    assert isinstance(state, MLALayerCache)
    assert state.c_kv.shape == (2, 19, 24) and state.k_r.shape == (2, 19, 8)
    pieces = [m(x[:, :7], kv_cache=cache)[0]]

    # Absorbed decode reads weights directly; calling up-projections would materialize
    # full KV history and must be intercepted.
    def reject(*args):
        pytest.fail("decode materialized full historical KV projections")

    for proj in (m.layers[0].mixer.w_uk, m.layers[0].mixer.w_uv):
        proj.register_forward_pre_hook(reject)
    for i in range(7, 19):
        pieces.append(m(x[:, i : i + 1], kv_cache=cache)[0])
    assert (torch.cat(pieces, 1) - full).abs().max() < 1e-4
    assert state.k_r.abs().sum() > 0 and state.c_kv.abs().sum() > 0
    mla_yarn = model_for(replace(c, yarn_scale=4.0)).layers[0].mixer
    assert mla_yarn.scale > (c.mla_d_nope + c.mla_d_rope) ** -0.5


def test_mtp_alignment_and_mask():
    c = replace(BASE, mtp_depth=2)
    m = model_for(c)
    ids = torch.arange(1, 11)[None]
    docs = torch.tensor([[0] * 5 + [1] * 5])
    h = m.forward_hidden(ids, docs)[0]
    assert mtp_targets(ids, docs, 1).tolist() == [[3, 4, 5, -100, -100, 8, 9, 10]]
    assert mtp_targets(ids, docs, 2).tolist() == [[4, 5, -100, -100, -100, 9, 10]]
    loss = compute_mtp_loss(m, h, ids, docs, chunk_size=3)
    expected = []
    for start in (0, 5):
        prev = h[:, start : start + 5]
        for depth, module in enumerate(m.mtp_modules, 1):
            length = 4 - depth
            tokens = ids[:, start + depth : start + 4]
            target = ids[:, start + depth + 1 : start + 5]
            prev, logits = module.draft_step(prev[:, :length], tokens, m)
            expected.append(F.cross_entropy(logits.transpose(1, 2), target))
    torch.testing.assert_close(loss, torch.stack(expected).mean() * c.mtp_loss_weight)
    loss.backward()
    assert all(mod.proj.weight.grad.norm() > 0 for mod in m.mtp_modules)


def test_loop_truncates_gradient():
    m = model_for(LOOP)
    ids = torch.randint(128, (2, 9))
    seen = []

    def capture(module, args, out):
        seen.append(out[0])
        if out[0].requires_grad:
            out[0].retain_grad()

    handle = m.core[-1].register_forward_hook(capture)
    y = m(ids, num_iters=5, bptt_window=2)[0]
    y.sum().backward()
    handle.remove()
    assert [t.grad is not None for t in seen] == [False] * 3 + [True] * 2
    assert m.prelude[0].mixer.q_proj.weight.grad.norm() > 0
    assert m.core[0].config.norm_placement == "peri"
    with torch.no_grad():
        torch.testing.assert_close(m(ids, num_iters=5, bptt_window=5)[0], y)
        assert torch.isfinite(m(ids, num_iters=32)[0]).all()


def test_flops_and_cache():
    c = BASE
    r = summarize_config(c, 19)
    assert average_visible_keys(19, 5) == sum(min(i, 5) for i in range(1, 20)) / 19
    assert r.flops.active_matmul_params == r.params.total_params - r.params.norm_params
    assert r.flops.training_flops_per_token == pytest.approx(
        6 * r.flops.active_matmul_params + 12 * c.q_dim * (3 * average_visible_keys(19, 5) + 10)
    )
    assert r.memory.kv_breakdown["full"] == 4 * c.kv_dim * 19
    assert r.memory.kv_breakdown["swa"] == 4 * c.kv_dim * 5 * 3
    assert r.memory.kv_by_length[131072] == make_cache(c, 131072, 1, torch.bfloat16).memory_bytes()


def test_chunked_ce_z_loss_and_accumulation():
    m = model_for(BASE)
    h = torch.randn(3, 7, 32, requires_grad=True)
    targets = torch.randint(128, (3, 7))
    targets[0, :6] = -100
    targets[1, :2] = -100
    result = m.compute_loss(h, targets, chunk_size=4)
    logits = m.lm_head(h)
    torch.testing.assert_close(result.loss, F.cross_entropy(logits.transpose(1, 2), targets))
    ref = m.compute_loss(h, targets, z_loss_coeff=0.02, chunk_size=4)
    torch.testing.assert_close(
        ref.z_loss, 0.02 * logits.logsumexp(-1)[targets != -100].square().mean()
    )
    assert result.valid_tokens == 13
    grads = torch.autograd.grad(ref.loss, (h, m.lm_head.weight))
    for x, y in zip(h.split([1, 2]), targets.split([1, 2]), strict=True):
        part = m.compute_loss(x, y, z_loss_coeff=0.02, chunk_size=3, reduction="sum")
        (part.loss / ref.valid_tokens).backward()
    torch.testing.assert_close(h.grad, grads[0])
    torch.testing.assert_close(m.lm_head.weight.grad, grads[1])
    with torch.no_grad():
        # Adding the same vector to every class row shifts per-position logits by a constant.
        m.lm_head.weight[:, 0].add_(3.0)
        shifted = m.compute_loss(h, targets, z_loss_coeff=0.02, chunk_size=3)
        torch.testing.assert_close(ref.ce_loss, shifted.ce_loss)
        assert not torch.isclose(ref.z_loss, shifted.z_loss)
        ignored = m.compute_loss(h, torch.full_like(targets, -100))
        assert ignored.valid_tokens == 0 and ignored.loss == 0


@pytest.mark.parametrize("kind", ["gqa", "hybrid_gdn"])
@torch.no_grad()
def test_bounded_packed_history(kind):
    c = replace(BASE, n_layers=1, attn_type=kind)
    m = model_for(c)
    cache = make_cache(c, 300)
    ids = torch.randint(128, (2, 300))
    docs = torch.arange(300)[None] // torch.tensor([[19], [41]])
    y = m(ids, docs)[0]
    parts = []
    sizes = []
    for i, j in ((0, 9), (9, 141), (141, 296), (296, 299), (299, 300)):
        parts.append(m(ids[:, i:j], docs[:, i:j], cache)[0])
        sizes.append(cache.memory_bytes())
    assert len(set(sizes)) == 1
    torch.testing.assert_close(torch.cat(parts, 1), y, rtol=1e-5, atol=1e-5)


def test_mixed_precision_router_and_loss():
    m = model_for(MOE).bfloat16()
    ids = torch.randint(128, (2, 11))
    hidden, aux, _ = m.forward_hidden(ids)
    assert hidden.dtype == torch.bfloat16
    loss = m.compute_loss(hidden, ids, aux, chunk_size=6, z_loss_coeff=0.01)
    assert loss.loss.dtype == torch.float32 and torch.isfinite(loss.loss)
    loss.loss.backward()
    for layer in m.layers[1:]:
        assert layer.ffn.expert_bias.dtype == torch.float32
        assert torch.isfinite(layer.ffn.router.weight.grad).all()


def test_tokenizer_to_packed_loss():
    from zerotoone.tokenizer import ByteLevelBPEScratch

    texts = ["<|bos|>从零训练语言模型。<|eos|>", "<|bos|>def add(x, y):\n    return x + y<|eos|>"]
    tokenizer = ByteLevelBPEScratch.train(texts, vocab_size=512, pad_to_multiple=128)
    encoded = [torch.tensor(tokenizer.encode(text)) for text in texts]
    ids = torch.cat(encoded)[None]
    docs = torch.cat([torch.full_like(row, i) for i, row in enumerate(encoded)])[None]
    targets = F.pad(ids[:, 1:], (0, 1), value=-100)
    targets[:, len(encoded[0]) - 1] = -100
    layout = build_packed_layout(docs, targets)
    m = model_for(replace(BASE, vocab_size=512))
    h, aux, _ = m.forward_hidden(ids, packed_layout=layout)
    result = m.compute_loss(h, targets, aux, chunk_size=7)
    assert result.valid_tokens == layout.valid_tokens == ids.numel() - 2
    separate = torch.cat([m.forward_hidden(row[None])[0] for row in encoded], 1)
    torch.testing.assert_close(h, separate, rtol=1e-5, atol=1e-5)
    result.loss.backward()
    assert torch.isfinite(m.embed_tokens.weight.grad).all()

"""Verify local inference against token-by-token generation, uncompressed caches, and held-out sets."""

import math
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from zerotoone.eval import evaluate_bpb_texts, greedy_generate
from zerotoone.infer import (
    GenerationConfig,
    LocalInferenceEngine,
    QuantConfig,
    QuantizedKVCache,
    W4A16Linear,
    W4A16MoEWrapper,
    calibrate_awq_scales,
    pack_int4,
    prune_model_rel_chol,
    quantize_model_w4a16,
    rel_chol,
    unpack_int4,
)
from zerotoone.infer.engine import _distribution, _verify
from zerotoone.model import KVCache, ModelConfig, ZerotoOneForCausalLM
from zerotoone.model.cache import RingBufferSWACache
from zerotoone.model.moe import DeepSeekMoE
from zerotoone.tokenizer import ByteLevelBPEScratch

BASE = ModelConfig(
    32, 4, 4, 2, 64, vocab_size=128, head_dim=8, sliding_window=5, tie_word_embeddings=False
)
MOE = replace(
    BASE,
    use_moe=True,
    n_routed_experts=4,
    n_active_experts=2,
    d_ff_expert=32,
    d_ff_shared=32,
    n_dense_first_layers=1,
)
DEVICES = ["cpu"]
if torch.backends.mps.is_available():
    DEVICES.append("mps")
if torch.cuda.is_available():
    DEVICES.append("cuda")


class _Chars:
    """Bijective ASCII char-to-ID tokenizer so UTF-8 replacement characters cannot mask distinct predictions."""

    bos_id = 0
    eos_id = None
    vocab_size = 128

    def encode(self, text, *, allowed_special):
        assert allowed_special == "none"
        return list(text.encode("ascii"))

    def decode(self, ids):
        return bytes(ids).decode("ascii")


@pytest.fixture(autouse=True)
def seed():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        yield


@pytest.mark.parametrize("cfg", [BASE, MOE])
def test_greedy_stream_prefill_and_metrics(cfg):
    m = ZerotoOneForCausalLM(cfg)
    tok = _Chars()
    prompt = "abc12345" * 3
    expected = greedy_generate(m, tok, prompt, max_new_tokens=13)
    engine = LocalInferenceEngine(m, tok)
    config = GenerationConfig(max_new_tokens=13, prefill_chunk_size=7)
    calls = []
    with m.embed_tokens.register_forward_pre_hook(
        lambda layer, args: calls.append(args[0].size(1))
    ):
        text, stats = engine.generate(prompt, config)
    assert calls == [7, 7, 7, 3] + [1] * 12
    assert expected == text == "".join(engine.stream_generate(prompt, config))
    assert stats.prompt_tokens == len(prompt) and stats.generated_tokens == 13
    assert stats.ttft_ms + stats.decode_ms == pytest.approx(stats.total_ms)
    assert stats.decode_tps * stats.decode_ms == pytest.approx(12000)
    assert stats.prefill_tps * stats.ttft_ms == pytest.approx(1000 * len(prompt))
    assert stats.peak_memory_mib > 0 and stats.kv_cache_mib > 0
    assert engine.generate(prompt, replace(config, stop_token_ids=(ord(text[0]),)))[0] == ""
    assert engine.generate("", replace(config, max_new_tokens=0))[0] == ""
    assert engine.generate("", config)[0] == greedy_generate(m, tok, "", max_new_tokens=13)


def test_streaming_multibyte_eos_and_incomplete_tail():
    tok = ByteLevelBPEScratch.train(["abc"], vocab_size=384, pad_to_multiple=128)
    m = ZerotoOneForCausalLM(replace(BASE, vocab_size=384))
    engine = LocalInferenceEngine(m, tok)
    ids = tok.encode("中文", allowed_special="none")
    assert len(ids) == 6

    def run(stream):
        seq = iter([*ids, ids[0], tok.eos_id])

        def force(module, args, out):
            return out.fill_(-10).index_fill_(-1, torch.tensor([next(seq)]), 10)

        with m.lm_head.register_forward_hook(force):
            if stream:
                return list(engine.stream_generate("xyz"))
            return engine.generate("xyz")

    assert run(True) == ["中", "文", "�"]
    text, stats = run(False)
    assert text == "中文�" and stats.generated_tokens == 7


@pytest.mark.parametrize(("window", "bits"), [(1, None), (5, None), (3, 8)])
def test_mtp_greedy_rejection_and_ring_rollback(window, bits, monkeypatch):
    model = ZerotoOneForCausalLM(replace(BASE, mtp_depth=3, sliding_window=window))
    engine = LocalInferenceEngine(model, _Chars(), kv_quant_bits=bits)
    config = GenerationConfig(max_new_tokens=22, prefill_chunk_size=4, repetition_penalty=1.2)
    prompt = "hello: world"
    expected = engine.generate(prompt, config)[0]
    truncated = []
    original = KVCache.truncate

    def track(cache, end):
        truncated.append(end)
        original(cache, end)

    monkeypatch.setattr(KVCache, "truncate", track)
    steps = []
    with model.mtp_modules[0].register_forward_hook(lambda m, a, y: steps.append(y[0].size(1))):
        result, stats = engine.generate_speculative(prompt, config)
    assert steps and max(truncated) > window
    assert result == expected
    assert 0 <= stats.accepted_draft_tokens < stats.total_draft_tokens
    assert 0 <= stats.acceptance_rate < 1
    assert stats.generated_tokens == len(expected)
    assert engine.generate_speculative("a", config, draft_model=model)[1].acceptance_rate == 1


def test_external_partial_acceptance_and_bonus():
    model = ZerotoOneForCausalLM(BASE)
    engine = LocalInferenceEngine(model, _Chars(), kv_quant_bits=8)
    cfg = GenerationConfig(max_new_tokens=28)
    prompt = "12345678"
    expected = engine.generate(prompt, cfg)[0]
    with pytest.raises(ValueError, match="MTP"):
        engine.generate_speculative(prompt, cfg)
    draft = deepcopy(model)
    calls = 0

    def perturb(module, args, out):
        nonlocal calls
        calls += 1
        return out.roll(1, -1) if calls % 7 == 0 else out

    with draft.lm_head.register_forward_hook(perturb):
        text, stats = engine.generate_speculative(prompt, cfg, draft_model=draft, draft_tokens=3)
    assert text == expected
    assert 0 < stats.acceptance_rate < 1
    assert stats.accepted_draft_tokens < stats.total_draft_tokens == calls


def test_sampling_truncation_penalty_and_residual():
    cfg = GenerationConfig(temperature=1, top_p=0.85, min_p=0.15, repetition_penalty=2)
    scores = torch.tensor([2.0, 0.9, 0.0, -2.0])
    p = _distribution(scores, [0, 0], cfg)
    torch.testing.assert_close(p, torch.tensor([1.0, 0.9, 0.0, -torch.inf]).softmax(0))
    narrower = _distribution(scores, [0, 0], replace(cfg, top_p=0.8))
    torch.testing.assert_close(
        narrower, torch.tensor([1.0, 0.9, -torch.inf, -torch.inf]).softmax(0)
    )
    # Forced rejection: all remaining positive residual mass lies on token 2.
    assert _verify(torch.tensor([0.0, 0.3, 0.7]), torch.tensor([0.6, 0.3, 0.1]), 0) == (False, 2)
    m = ZerotoOneForCausalLM(replace(BASE, mtp_depth=2))
    engine = LocalInferenceEngine(m, _Chars())
    _, stats = engine.generate_speculative("A", replace(cfg, max_new_tokens=12))
    assert stats.generated_tokens == 12 and stats.total_draft_tokens > 0


@pytest.mark.parametrize("shape", [(7, 14), (6, 17), (3, 8, 32), (4, 19, 33), (1,), (2, 4, 3, 7)])
def test_int4_roundtrip(shape):
    q = torch.randint(16, shape, dtype=torch.uint8)
    packed = pack_int4(q)
    assert packed.shape == (*shape[:-1], (shape[-1] + 1) // 2)
    assert torch.equal(q, unpack_int4(packed, shape[-1]))
    assert pack_int4(torch.tensor([1, 15, 9], dtype=torch.uint8)).tolist() == [241, 9]


@pytest.mark.parametrize("symmetric", [False, True])
@pytest.mark.parametrize("device", DEVICES)
def test_linear_bias_tail_and_constant_weights(device, symmetric):
    linear = nn.Linear(129, 64).to(device)
    with torch.no_grad():
        linear.weight[0].zero_()
        linear.weight[1].fill_(0.05)
    q = W4A16Linear.from_linear(linear, QuantConfig(group_size=32, symmetric=symmetric))
    x = torch.randn(2, 7, 129, device=device)
    assert q.packed_weight.dtype == torch.uint8 and q.scales.dtype == torch.float16
    assert q.scales.shape == q.zeros.shape == (64, 5)
    assert torch.isfinite(q(x)).all()
    torch.testing.assert_close(q(x), F.linear(x, q.weight, linear.bias))
    assert (q(x) - linear(x)).norm() / linear(x).norm() < 0.14
    assert sum(t.nbytes for t in q.buffers()) < linear.weight.nbytes / 2.5


def test_awq_skewed_channel_heldout_mse():
    layer = nn.Linear(128, 64, bias=False)
    scale = torch.ones(128)
    scale[::16] = 40
    x = torch.randn(512, 128) * scale
    val = torch.randn(256, 128) * scale
    cfg = QuantConfig(group_size=64)
    scales = calibrate_awq_scales(layer, x.split(128), cfg)
    awq = W4A16Linear(layer, cfg, scales)
    rtn = W4A16Linear(layer, cfg)
    assert awq.awq_inv_scale is not None and scales[0] > scales[1]
    assert F.mse_loss(awq(val), layer(val)) < F.mse_loss(rtn(val), layer(val))
    torch.testing.assert_close(awq(val), F.linear(val, awq.weight), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("cfg", [BASE, MOE])
def test_model_w4a16_awq_and_decode(cfg, device):
    cfg = replace(
        cfg,
        d_model=64,
        head_dim=16,
        d_ff=192,
        d_ff_expert=64,
        d_ff_shared=64,
        tie_word_embeddings=True,
    )
    model = ZerotoOneForCausalLM(cfg).to(device=device, dtype=torch.bfloat16)
    x = torch.randint(128, (1, 16), device=device)
    q, summary = quantize_model_w4a16(model, QuantConfig(group_size=64), [{"input_ids": x}])
    assert summary.compression_ratio > 2.5
    assert (
        summary.quant_bytes
        == sum(t.nbytes for t in q.state_dict().values()) - q.lm_head.weight.nbytes
    )
    assert summary.layers_quantized >= cfg.n_layers * 6
    assert isinstance(model.layers[0].ffn.down, nn.Linear)
    assert isinstance(q.layers[0].ffn.down, W4A16Linear)
    assert q.layers[0].ffn.down.awq_inv_scale is not None
    assert q.lm_head.weight is q.embed_tokens.weight
    if cfg.use_moe:
        ffn = q.layers[-1].ffn
        assert isinstance(ffn, W4A16MoEWrapper) and isinstance(ffn.router, nn.Linear)
        assert ffn.w_down.packed_weight.shape == (4, 64, 32)
        assert ffn.w_gate_up.awq_inv_scale.shape == (4, 64)
        assert not list(ffn.parameters(recurse=False))
    logits = q(x)[0]
    assert torch.isfinite(logits).all() and logits.dtype == torch.bfloat16
    engine = LocalInferenceEngine(q, _Chars(), kv_quant_bits=8)
    assert engine.generate("example", GenerationConfig(max_new_tokens=5))[1].generated_tokens == 5


def test_only_nonempty_experts_dequantized():
    moe = DeepSeekMoE(MOE)
    q = W4A16MoEWrapper(moe)
    x = torch.randn(1, 32)
    _, ids, weights = moe.route(x)
    hits = []
    with q.w_down.register_forward_pre_hook(lambda m, a: hits.append(a[1].tolist())):
        out = q._forward_routed(x, ids, weights)
    assert hits == [ids[0].tolist()]
    torch.testing.assert_close(out, q._forward_routed_reference(x, ids, weights))
    active = ids.repeat(7, 1)
    hits.clear()
    with q.w_gate_up.register_forward_pre_hook(lambda m, a: hits.extend(a[1].tolist())):
        q._forward_routed(x.expand(7, -1), active, weights.expand(7, -1))
    assert sorted(hits) == sorted(ids[0].tolist())


@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_int8_cache_logits_capacity_and_wrap(device):
    cfg = replace(BASE, head_dim=32, d_model=64)
    model = ZerotoOneForCausalLM(cfg).to(device=device, dtype=torch.float16)
    plain = KVCache.from_config(cfg, 1, 48, device, torch.float16)
    compressed = QuantizedKVCache.from_config(cfg, 1, 48, device, torch.float16)
    size = compressed.memory_bytes()
    assert 0.5 < size / plain.memory_bytes() < 0.6
    assert sum(isinstance(c, RingBufferSWACache) for c in compressed.layers) == 3
    assert compressed.layers[0].k.shape[2] == 5
    x = torch.randint(128, (1, 24), device=device)
    for chunk in x.split([3, 6, 11, 1, 1, 1, 1], dim=1):
        a = model(chunk, kv_cache=plain)[0].float()
        b = model(chunk, kv_cache=compressed)[0].float()
        assert (a - b).norm() / a.norm() < 0.025
        assert compressed.seq_len == plain.seq_len and compressed.memory_bytes() == size
        assert torch.equal(compressed.layers[0].positions, plain.layers[0].positions)
    compressed.reset()
    assert compressed.seq_len == 0
    model(x[:, :4], kv_cache=compressed)
    compressed.truncate(2)
    assert all(c.seq_len == 2 for c in compressed.layers)
    assert compressed.layers[0].positions.tolist() == [[0, 1, -1, -1, -1]]


def test_quantized_existing_prefix_and_head_scales():
    cfg = replace(BASE, local_global_ratio=0, n_layers=1)
    original = KVCache.from_config(cfg, 1, 16, "cpu", torch.float32)
    x = torch.randn(1, 2, 5, 8) * torch.tensor([0.01, 100.0])[None, :, None, None]
    original.layers[0].update(x, torch.zeros_like(x))
    cache = QuantizedKVCache(original)
    state = cache.layers[0]
    assert state.k.dtype == state.v.dtype == torch.int8
    torch.testing.assert_close(
        state.k_scale[:, :, :5].float(), x.abs().amax(-1, True) / 127, rtol=0.001, atol=1e-7
    )
    k, v = state.update(x[:, :, :1], x[:, :, :1])
    assert k.shape[2] == 6 and torch.isfinite(v).all() and not v[:, :, :5].any()
    assert (k[:, :, :5] - x).abs().amax(-1).le(x.abs().amax(-1) * 0.005).all()
    assert original.seq_len == 5


def test_closed_form_against_independent_solve():
    w = torch.randn(6, 16, dtype=torch.float64)
    h = torch.randn(50, 16, dtype=torch.float64)
    val = torch.randn(20, 16, dtype=torch.float64)
    idx, fit, err = rel_chol(w, h, val, 0.5, ridge=0.01)
    g = h.T @ h
    expect = (g.diag() * w.square().sum(0)).topk(8).indices.sort().values
    assert torch.equal(idx, expect)
    sub = g[idx][:, idx]
    reg = sub.diag().mean() * 0.01 * torch.eye(8, dtype=sub.dtype)
    actual = torch.linalg.solve(sub + reg, g[idx] @ w.T).T
    torch.testing.assert_close(fit, actual)
    y = val @ w.T
    assert err == pytest.approx(float((y - val[:, idx] @ fit.T).norm() / y.norm()))
    assert rel_chol(w, h, val, 0)[2] < 1e-5
    assert math.isfinite(rel_chol(w, h[:1], val, 0.5, ridge=0)[2])
    assert len(rel_chol(w, h, val, 0.97)[0]) == 1
    with pytest.raises(ValueError):
        rel_chol(w, h, val, 0.98)


@pytest.mark.parametrize("moe", [False, True])
@torch.no_grad()
def test_pruning_beats_magnitude_on_heldout_and_reloads(moe):
    cfg = replace(
        MOE if moe else BASE,
        n_layers=1,
        n_dense_first_layers=0,
        d_ff=16,
        d_ff_expert=16,
        d_ff_shared=0,
    )
    m = ZerotoOneForCausalLM(cfg)
    ffn = m.layers[0].ffn
    gate = ffn.w_gate_up if moe else ffn.gate_up.weight[None]
    down = ffn.w_down if moe else ffn.down.weight[None]
    # Neurons within each expert share correlated features without being exact duplicates.
    gate.mul_(0.08).add_(
        torch.randn(len(gate), 2, 1, 32).expand(-1, -1, 16, -1).reshape_as(gate) * 0.02
    )
    train = torch.arange(80).view(4, 20)
    val = torch.arange(80, 128).view(3, 16)
    original = sum(p.numel() for p in m.parameters())
    zero, report = prune_model_rel_chol(m, [train], [val], 0)
    assert report.avg_rel_chol < 1e-5 and report.pruned_params == original
    torch.testing.assert_close(zero(val)[0], m(val)[0])
    inputs = []
    with ffn.register_forward_pre_hook(lambda m, args: inputs.append(args[0].flatten(0, 1))):
        m(val)
    x = inputs[0]
    routes = ffn.route(x)[1] if moe else torch.zeros(len(x), 1, dtype=torch.long)
    q, report = prune_model_rel_chol(m, train, val, 0.5)
    compact = q.layers[0].ffn
    err = naive = energy = 0
    for e, w in enumerate(down):
        inp = x[(routes == e).any(-1)]
        a, b = F.linear(inp, gate[e]).chunk(2, -1)
        h = F.silu(a) * b
        y = h @ w.T
        idx = w.square().sum(0).topk(8).indices
        naive += (y - h[:, idx] @ w[:, idx].T).square().sum()
        fitted = compact._experts(inp, e) if moe else compact(inp)
        err += (y - fitted).square().sum()
        energy += y.square().sum()
    assert report.avg_rel_chol == pytest.approx(float((err / energy).sqrt()), abs=1e-6)
    assert report.avg_rel_chol < float((naive / energy).sqrt())
    assert report.orig_params == original == sum(p.numel() for p in m.parameters())
    assert report.pruned_params == sum(p.numel() for p in q.parameters()) < original
    assert (q.config.d_ff_expert if moe else q.config.d_ff) == 8
    reloaded = ZerotoOneForCausalLM(q.config)
    reloaded.load_state_dict(q.state_dict())
    torch.testing.assert_close(reloaded(val)[0], q(val)[0])


def test_pruned_shared_mtp_and_cold_experts():
    m = ZerotoOneForCausalLM(replace(MOE, mtp_depth=1))
    x = torch.arange(8)[None]
    q, report = prune_model_rel_chol(m, [x], [x + 1], 0.97)
    assert "layers.1.ffn.shared" in report.per_layer_rel_chol
    assert "mtp_modules.0.block.ffn" in report.per_layer_rel_chol
    assert torch.isfinite(q(x)[0]).all()
    ZerotoOneForCausalLM(q.config).load_state_dict(q.state_dict())


@pytest.mark.parametrize("name", ["Qwen2", "Qwen3", "Qwen2Moe", "Qwen3Moe"])
def test_hf_qwen_offline(name):
    hf = pytest.importorskip("transformers")
    config = getattr(hf, name + "Config")(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=64,
        vocab_size=128,
        moe_intermediate_size=24,
        shared_expert_intermediate_size=32,
        num_experts=4,
        num_experts_per_tok=2,
    )
    m = getattr(hf, name + "ForCausalLM")(config)
    x = torch.randint(128, (2, 48))
    q, report = prune_model_rel_chol(m, x[:1], x[1:], 0.5)
    assert report.pruned_params < report.orig_params and math.isfinite(report.avg_rel_chol)
    restored = type(m)(q.config).eval()
    restored.load_state_dict(q.state_dict())
    torch.testing.assert_close(q(x).logits, restored(x).logits)


def test_bench_cached_bpb_matches_eval(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts.bench_local_infer import _bpb

    tok = ByteLevelBPEScratch.train(["ab"], vocab_size=384, pad_to_multiple=128)
    m = ZerotoOneForCausalLM(replace(BASE, vocab_size=384))
    texts = ["这里有中文和 English 分词片段。", "12345 abc"]
    reference = evaluate_bpb_texts(m, tok, {"test": texts}, seq_len=16).overall.bpb
    actual = _bpb(LocalInferenceEngine(m, tok), tok, texts, 7, 16)
    assert actual == pytest.approx(reference, rel=1e-6)
    compressed = _bpb(LocalInferenceEngine(m, tok, kv_quant_bits=8), tok, texts, 7, 16)
    assert compressed != actual and abs(compressed - actual) < 0.05

from copy import deepcopy
from dataclasses import replace

import pytest
import torch

from zerotoone.model import ZerotoOneForCausalLM, build_packed_layout
from zerotoone.model.accounting import (
    packed_attention_pairs,
    packed_training_flops,
    summarize_config,
)
from zerotoone.model.initialization import apply_model_init
from zerotoone.train import TrainConfig, Trainer, TrainLM
from zerotoone.train.accounting import (
    checkpoint_bytes,
    fsdp_communication_bytes,
    ns5_flops,
    training_state_bytes,
)
from zerotoone.train.metrics import bits_per_byte


@pytest.mark.parametrize("moe", [False, True])
@pytest.mark.parametrize("checkpoint", ["none", "sac", "full"])
def test_split(small_config, moe, checkpoint):
    torch.manual_seed(42)
    m = ZerotoOneForCausalLM(replace(small_config, use_moe=moe))
    x = torch.randint(128, (6, 9))
    y = x.roll(-1, 1)
    y[:1] = -100
    y[2, 3:] = -100
    docs = torch.arange(9).expand(6, -1) // 4
    a = Trainer(deepcopy(m), TrainConfig(max_norm=100))
    b = Trainer(m, TrainConfig(max_norm=100, grad_accum_steps=3, checkpointing=checkpoint))
    full = a.train_step([(x, y, docs)])
    split = b.train_step(list(zip(*(v.split((1, 3, 2)) for v in (x, y, docs)), strict=True)))
    assert split["loss"] == pytest.approx(full["loss"], abs=1e-6)
    for p, q in zip(a.model.parameters(), b.model.parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad, atol=1e-6, rtol=1e-5)
    for p, q in zip(a.experts, b.experts, strict=True):
        assert torch.equal(p.expert_bias, q.expert_bias)


def test_meta_and_bias(small_config):
    with torch.device("meta"):
        m = ZerotoOneForCausalLM(small_config)
    m.to_empty(device="cpu")
    apply_model_init(m, small_config)
    assert m.lm_head.weight is m.embed_tokens.weight
    x = torch.ones(2, 8, dtype=torch.long)
    out = TrainLM(m)(x, x, packed_layout=build_packed_layout(x))
    assert out.expert_counts_gpu.shape == (2, 5)
    t = Trainer(m, TrainConfig(moe_bias_freeze_step=1, telemetry_every=1))
    assert not t.experts[0].expert_bias.any()
    assert t.train_step([(x, x - 101)])["skipped"]
    assert t.step == t.scheduler.steps == 0 and t.cursor.global_sample_offset == 2
    metrics = t.train_step([(x, x)])
    assert metrics["update_ratio"] > 0 and "sampled_max_attn_logit" in metrics
    bias = t.experts[0].expert_bias.clone()
    assert bias.abs().max() > 0
    t.train_step([(x, x)])
    assert torch.equal(t.experts[0].expert_bias, bias)


def test_nonfinite(small_config):
    m = ZerotoOneForCausalLM(small_config)
    t = Trainer(m, TrainConfig(mode="zclip"))
    x = torch.ones(2, 8, dtype=torch.long)
    m.lm_head.weight.register_hook(lambda grad: grad * torch.nan)
    assert t.train_step([(x, x)])["reason"] == "nonfinite"
    assert t.zclip.steps == t.step == 0 and not t.experts[0].expert_bias.any()


def test_packed_mfu(small_config):
    c = small_config
    assert packed_attention_pairs([2, 5], 3) == 15
    expected = sum(n * summarize_config(c, n).flops.training_flops_per_token for n in [2, 5])
    assert packed_training_flops(c, [0, 2, 7]) == expected
    assert bits_per_byte(12, 5) == pytest.approx(3.462468)
    assert training_state_bytes(10, 20) == 440 and checkpoint_bytes(10, 20) == 320
    assert fsdp_communication_bytes(100, 2, True, root_params=10) == 390
    assert ns5_flops((3, 4, 8)) == 15 * (4 * 4 * 4 * 8 + 2 * 4**3)


@pytest.mark.parametrize("backend", ["padded_bmm", "dropless_pytorch", "auto"])
def test_moe_fast_path(small_config, backend, monkeypatch):
    torch.manual_seed(3)
    layer = ZerotoOneForCausalLM(small_config).layers[0].ffn
    x = torch.randn(3, 9, 16, requires_grad=True)
    baseline, mean, stats = layer(x)

    def forbid(*args, **kwargs):
        raise AssertionError("Training path triggered host readback of expert counts")

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "tolist", forbid)
        fast, total, counts, host = layer.forward_with_counts(x, grouped_backend=backend)
    assert host is None and not counts.requires_grad
    torch.testing.assert_close(counts, stats.expert_counts)
    torch.testing.assert_close(fast, baseline)
    torch.testing.assert_close(total, 3 * mean)
    inputs = (x, *layer.parameters())
    torch.testing.assert_close(
        torch.autograd.grad(fast.sum() + total, inputs),
        torch.autograd.grad(baseline.sum() + mean * 3, inputs),
    )


def test_bf16_adapter(small_config):
    m = ZerotoOneForCausalLM(small_config)
    ids = torch.arange(16).view(2, 8)
    result = TrainLM(m, TrainConfig(precision="bf16"))(ids, ids)
    (result.ce_sum + result.z_sum + result.aux_sum).backward()
    assert m.lm_head.weight.grad.dtype == torch.float32
    assert all(torch.isfinite(p.grad).all() for p in m.parameters())


def test_regional_compile_isolates_heterogeneous_blocks(small_config):
    from zerotoone.train.activation import apply_activation_checkpointing, apply_regional_compile

    cfg = replace(
        small_config,
        n_layers=4,
        local_global_ratio=3,
        local_rotary_fraction=1.0,
        global_rotary_fraction=0.5,
        use_moe=True,
        n_dense_first_layers=1,
    )
    m = ZerotoOneForCausalLM(cfg)
    apply_activation_checkpointing(m, "sac")
    apply_regional_compile(m)
    codes = [blk.forward._torchdynamo_orig_callable.__func__.__code__ for blk in m.layers]
    # Layer 0 (Dense SWA), Layer 1-2 (MoE SWA), Layer 3 (MoE Global partial RoPE)
    assert codes[1] is codes[2]
    assert codes[0] is not codes[1]
    assert codes[3] is not codes[1]
    # Keyword-only defaults preserved on compiled unbound forward
    m2 = ZerotoOneForCausalLM(cfg)
    apply_regional_compile(m2)
    codes2 = [blk.forward._torchdynamo_orig_callable.__func__.__code__ for blk in m2.layers]
    assert codes2[1] is codes2[2] and codes2[3] is not codes2[1]
    assert m2.layers[3].forward._torchdynamo_orig_callable.__func__.__kwdefaults__ == {
        "block_masks": None,
        "moe_backend": None,
    }

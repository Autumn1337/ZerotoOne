import math

import pytest
import torch

from zerotoone.model import ZerotoOneForCausalLM
from zerotoone.optim import Muon, ZClip, build_optimizers, clip_grad_norm
from zerotoone.optim.distributed import owner_waves, shard_plan, simulate_sharded_muon
from zerotoone.optim.orthogonal import (
    moonlight_rms_scale,
    newton_schulz_5,
    orthogonalize_logical_matrix,
    polar_express,
)
from zerotoone.optim.schedules import (
    LRScheduler,
    cosine_lr_multiplier,
    merge_checkpoints_fp32,
    wsd_lr_multiplier,
)
from zerotoone.train import TrainConfig


@pytest.mark.parametrize("toggle", [False, True])
def test_groups(small_config, toggle):
    model = ZerotoOneForCausalLM(small_config)
    c = TrainConfig(optimizer="hybrid_muon", muon_gate=toggle, muon_router=toggle, muon_lr=0.01)
    opt = build_optimizers(model, small_config, c)
    params = [p for g in opt.param_groups for p in g["params"]]
    assert len(params) == len(set(params)) == len(list(model.parameters()))
    assert sum(p is model.lm_head.weight for p in params) == 1
    roles = {g["role"] for g in opt.muon.param_groups}
    assert (roles & {"ROUTER", "GATE"}) == ({"ROUTER", "GATE"} if toggle else set())
    assert all(
        not g["weight_decay"]
        for g in opt.adamw.param_groups
        if g["role"] in ("TIED_EMBEDDING", "NORM")
    )
    sch = LRScheduler(opt, c)
    sch.step()
    assert opt.param_groups[0]["lr"] / opt.param_groups[-1]["lr"] == pytest.approx(0.01 / c.lr)


@pytest.mark.parametrize(
    "shape,world,splits",
    [
        ((60, 16, 8), 8, (8, 8)),
        ((60, 7, 8), 8, None),
        ((16, 5), 2, (8, 8)),
        ((17, 5), 8, None),
        ((10, 5), 8, (5, 5)),
        ((3, 5), 8, None),
        ((3, 4, 8), 8, None),
    ],
)
def test_shards(shape, world, splits):
    torch.manual_seed(7)
    g = torch.randn(shape)
    opts = dict(logical_split_sizes=splits, moe_expert_dim=0 if len(shape) == 3 else None)
    full = orthogonalize_logical_matrix(g, **opts)
    result = simulate_sharded_muon(g, world, **opts)
    torch.testing.assert_close(result, full, atol=1e-6, rtol=0)
    if shape[0] == 60:
        assert shard_plan(shape, 8, 7, splits, 0)[:3] == (56, 60, True)
    if splits:
        expected = torch.cat([orthogonalize_logical_matrix(part) for part in g.chunk(2, -2)], -2)
        torch.testing.assert_close(full, expected, atol=1e-6, rtol=0)
    if g.ndim == 3:
        expected = torch.stack(
            [orthogonalize_logical_matrix(e, logical_split_sizes=splits) for e in g]
        )
        # 5 quintic Newton-Schulz iterations do 15 matmuls; batched vs. per-block accumulation differs by ~1e-6 across x86/ARM.
        torch.testing.assert_close(full, expected, atol=5e-6, rtol=1e-5)


def test_owner_waves():
    # For the same physical shape, two 4x8 logical blocks require fewer FLOPs than one 8x8 matrix.
    matrix = torch.empty(8, 8)
    split = (matrix, dict(ns_steps=5, logical_split_sizes=(4, 4)))
    short = (matrix, dict(ns_steps=3))
    full = [(torch.empty_like(matrix), dict(ns_steps=5)) for _ in range(15)]
    jobs = [split, short, *full]
    waves = list(owner_waves(jobs, 8))
    assert [len(wave) for wave in waves] == [8, 8, 1]
    assert [id(job) for wave in waves for job in wave] == [id(job) for job in [*full, short, split]]
    assert not list(owner_waves([], 8))


@pytest.mark.parametrize("world", [2, 8])
def test_shard_plan_consensus(world):
    for rows in range(1, 2 * world + 2):
        stride = math.ceil(rows / world)
        for splits in [None, (1,) * rows]:
            plans = [shard_plan((rows, 4), world, r, splits) for r in range(world)]
            assert {aligned for _, _, aligned, _ in plans} == {rows == 1 or bool(splits)}
            assert [b - a for a, b, _, _ in plans] == [
                max(0, min(stride, rows - r * stride)) for r in range(world)
            ]


def test_quintic_and_polar():
    g = torch.diag(torch.tensor([0.15, 0.25, 0.6, 0.9]))
    x = g / g.norm()
    for _ in range(5):
        x = 3.4445 * x - 4.775 * x**3 + 2.0315 * x**5
    torch.testing.assert_close(newton_schulz_5(g), x)
    for steps, error in [(3, 0.27), (4, 0.013), (5, 2e-5)]:
        torch.testing.assert_close(polar_express(g, steps), torch.eye(4), atol=error, rtol=0)
    for op in (polar_express, newton_schulz_5):
        assert not op(torch.zeros_like(g)).any()
    assert moonlight_rms_scale(8, 16) == 0.8


def test_muon_step():
    p = torch.nn.Parameter(torch.randn(6, 4))
    opt = Muon([p], lr=0.1, momentum=0.5, weight_decay=0.2)
    opt.step()
    assert not opt.state
    p.grad = torch.randn_like(p)
    expected = p.detach() * 0.98 - 0.1 * orthogonalize_logical_matrix(0.75 * p.grad)
    opt.step()
    torch.testing.assert_close(expected, p)
    torch.testing.assert_close(opt.state[p]["momentum"], 0.5 * p.grad)


def test_clipping():
    p = torch.nn.Parameter(torch.zeros(2))
    p.grad = torch.tensor([3.0, 4.0])
    assert clip_grad_norm([p], 1.0).global_norm == 5
    torch.testing.assert_close(p.grad, torch.tensor([0.6, 0.8]))
    z = ZClip(warmup_steps=2)
    for _ in range(2):
        z.threshold(0.5)
    assert z.threshold(1e6) == 0.5 and z.mean == 0.5
    state = z.state_dict()
    p.grad.fill_(torch.inf)
    assert not z.clip_grad_norm([p]).all_finite and state == z.state_dict()


def test_schedule_soup():
    for style in ("1-sqrt", "linear", "cosine"):
        assert [wsd_lr_multiplier(i, 2, 3, 4, decay_style=style) for i in (0, 1, 2, 5, 9, 10)] == [
            0,
            0.5,
            1,
            1,
            0,
            0,
        ]
    assert math.isclose(cosine_lr_multiplier(5, 0, 10), 0.55)
    assert wsd_lr_multiplier(0, 0, 0, 3) == 1
    with pytest.raises(ValueError):
        wsd_lr_multiplier(-1, 0, 0, 3)
    d = merge_checkpoints_fp32(
        dict(w=torch.tensor(i, dtype=torch.bfloat16), n=torch.tensor(i)) for i in range(4)
    )
    assert d["w"] == 1.5 and d["w"].dtype == torch.float32 and d["n"] == 0
    with pytest.raises(ValueError):
        merge_checkpoints_fp32([{}, d])

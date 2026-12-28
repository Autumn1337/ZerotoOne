"""ZEROTOONE_HSDP_SHARD_SIZE=2 torchrun --nproc-per-node=4 -m pytest tests/distributed/test_hsdp.py"""

import os
from contextlib import ContextDecorator
from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Replicate, Shard, distribute_tensor
from torch.utils._python_dispatch import TorchDispatchMode

from zerotoone.model import ZerotoOneForCausalLM
from zerotoone.optim import Muon, compute_global_grad_norm
from zerotoone.optim.distributed import orthogonalize_dtensor_direction
from zerotoone.optim.orthogonal import orthogonalize_logical_matrix
from zerotoone.train import TrainConfig, Trainer
from zerotoone.train.checkpoint import CheckpointManager


@pytest.fixture(scope="module", autouse=True)
def device():
    # Override the same-named 2-process fixture from conftest.
    if int(os.getenv("WORLD_SIZE", "1")) != 4:
        pytest.skip("Requires 4-process torchrun")
    dist.init_process_group("gloo")
    yield torch.device("cpu")
    dist.destroy_process_group()


class MuonComm(TorchDispatchMode, ContextDecorator):
    """Inspect Muon collectives at the c10d layer, including those triggered implicitly by DTensor."""

    def __init__(self, mesh):
        super().__init__()
        self.ranks = dist.get_process_group_ranks(mesh.get_group("dp_shard"))
        self.calls = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if "c10d" in func.namespace:
            positions = {
                torch.ops.c10d.allreduce_.default: 1,
                torch.ops.c10d.alltoall_base_.default: 2,
            }
            assert func in positions, func
            group = dist.ProcessGroup.unbox(args[positions[func]])
            assert dist.get_process_group_ranks(group) == self.ranks
            self.calls.append(func)
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("moe", [False, True])
def test_hsdp_step_and_resume(small_config, compare, tmp_path, monkeypatch, moe):
    monkeypatch.setenv("ZEROTOONE_HSDP_SHARD_SIZE", "2")
    torch.manual_seed(41)
    model = ZerotoOneForCausalLM(replace(small_config, use_moe=moe))
    cfg = TrainConfig(
        optimizer="hybrid_muon",
        max_norm=0.05,
        telemetry_every=1,
        seq_len=8,
        attention_backend="sdpa",
    )
    ref = Trainer(deepcopy(model), cfg)
    config = replace(cfg, parallelism="fsdp2", fsdp_reshard_after_forward=moe)
    trainer = Trainer(model, config)
    paths = [str(tmp_path)]
    dist.broadcast_object_list(paths, src=0)
    manager = CheckpointManager(paths[0])

    rng = torch.Generator().manual_seed(123)
    for step in range(2):
        x = torch.randint(128, (8, 8), generator=rng)
        y = x.roll(-1, 1)
        y[-1, 3:] = -100
        expected = ref.train_step([(x, y)])
        local = [(x.chunk(4)[dist.get_rank()], y.chunk(4)[dist.get_rank()])]
        mesh = next(trainer.model.parameters()).device_mesh
        assert mesh.shape == (2, 2) and mesh.mesh_dim_names == ("dp_replicate", "dp_shard")
        muon = trainer.optimizer.muon
        trace = MuonComm(mesh)
        gather = (
            "all_gather_single" if hasattr(dist, "all_gather_single") else "all_gather_into_tensor"
        )
        with (
            patch.object(muon, "step", trace(muon.step)),
            patch.object(dist, gather, wraps=getattr(dist, gather)) as gathers,
        ):
            actual = trainer.train_step(local)
        assert gathers.call_count >= small_config.n_layers + 1
        for call in gathers.call_args_list:
            assert dist.get_process_group_ranks(call.kwargs["group"]) == trace.ranks
        assert torch.ops.c10d.alltoall_base_.default in trace.calls
        assert 0 < actual["clip_coef"] < 1
        for key in ("loss", "grad_norm", "clip_coef", "update_rms", "update_ratio"):
            assert actual[key] == pytest.approx(expected[key], abs=1e-5)
        compare(ref, trainer)
        for p, q in zip(trainer.model.parameters(), ref.model.parameters(), strict=True):
            assert p.placements == (Replicate(), Shard(0))
            torch.testing.assert_close(p.full_tensor(), q, atol=1e-5, rtol=0)
            torch.testing.assert_close(
                p.grad.full_tensor() / actual["clip_coef"],
                q.grad / expected["clip_coef"],
                atol=1e-5,
                rtol=0,
            )
        weights = torch.cat([p.detach().to_local().flatten() for p in trainer.model.parameters()])
        replica = weights.clone()
        dist.broadcast(replica, src=mesh.get_local_rank(1), group=mesh.get_group(0))
        assert torch.equal(weights.view(torch.int32), replica.view(torch.int32))

        if step == 0:
            path = manager.save(trainer)
            assert (path / "dcp" / ".metadata").is_file()
            # On resume, infer the same mesh automatically from torchrun's multi-node env.
            monkeypatch.delenv("ZEROTOONE_HSDP_SHARD_SIZE")
            monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
            resumed = Trainer(ZerotoOneForCausalLM(model.config), config)
            manager.load(resumed)
            compare(trainer, resumed)
            trainer = resumed


@pytest.mark.parametrize(
    "shape,placement,opts",
    [
        ((17, 8), Shard(0), {}),
        ((5, 16, 8), Shard(0), dict(moe_expert_dim=0, logical_split_sizes=(8, 8))),
        ((4, 8), Replicate(), {}),
    ],
)
def test_muon_direction_and_step(shape, placement, opts):
    mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("dp_replicate", "dp_shard"))
    g = torch.randn(shape, generator=torch.Generator().manual_seed(23))
    p = torch.nn.Parameter(distribute_tensor(torch.zeros_like(g), mesh, [Replicate(), placement]))
    p.grad = distribute_tensor(g, mesh, p.placements)
    norm, finite = compute_global_grad_norm([p])
    assert finite
    torch.testing.assert_close(norm, g.norm())
    opt = Muon([dict(params=[p], **opts)], momentum=0.0, lr=1.0)
    with MuonComm(mesh) as trace:
        update = orthogonalize_dtensor_direction(p.grad, **opts)
        opt.step()
    if shape == (17, 8):
        assert trace.calls.count(torch.ops.c10d.alltoall_base_.default) == 4
    else:
        assert not trace.calls
    expected = orthogonalize_logical_matrix(g, **opts)
    torch.testing.assert_close(update.full_tensor(), expected, atol=1e-6, rtol=0)
    torch.testing.assert_close(p.full_tensor(), -expected, atol=1e-6, rtol=0)

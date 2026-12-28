from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor

from zerotoone.optim import Muon, compute_global_grad_norm, distributed
from zerotoone.optim.orthogonal import orthogonalize_logical_matrix


def test_dtensor_update(device):
    mesh = init_device_mesh(device.type, (2,))
    for shape, split, expert in [
        ((17, 8), None, None),
        ((16, 8), (8, 8), None),
        ((5, 16, 8), (8, 8), 0),
    ]:
        g = torch.randn(
            shape, device=device, generator=torch.Generator(device=device).manual_seed(12)
        )
        p = torch.nn.Parameter(distribute_tensor(torch.zeros_like(g), mesh, [Shard(0)]))
        p.grad = distribute_tensor(g, mesh, [Shard(0)])
        opts = dict(logical_split_sizes=split, moe_expert_dim=expert)
        opt = Muon([dict(params=[p], **opts)], momentum=0.0, lr=1.0)
        opt.step()
        torch.testing.assert_close(
            p.full_tensor(), -orthogonalize_logical_matrix(g, **opts), atol=1e-6, rtol=0
        )
        q = torch.nn.Parameter(
            distribute_tensor(torch.zeros(3, device=device), mesh, [Replicate()])
        )
        q.grad = torch.ones_like(q)
        norm, finite = compute_global_grad_norm([p, q])
        assert finite
        torch.testing.assert_close(norm, (g.square().sum() + 3).sqrt())
        if dist.get_rank() == 1:
            q.grad.to_local().fill_(torch.nan)
        assert not compute_global_grad_norm([p, q])[1]


@pytest.mark.parametrize("ns_dtype", [torch.float32, torch.bfloat16])
def test_owner_waves_match_unsharded(device, ns_dtype):
    mesh = init_device_mesh(device.type, (2,))
    rank = mesh.get_local_rank()
    rng = torch.Generator(device=device).manual_seed(123)
    # Sorted by FLOPs across groups: wave 1 runs 18x8 and 17x8; wave 2 runs only 14x6.
    specs = [
        ((14, 6), Shard(0), torch.float32, dict(logical_split_sizes=(5, 9), lr=0.08)),
        ((5, 16, 8), Shard(0), torch.float32, dict(logical_split_sizes=(8, 8), moe_expert_dim=0)),
        ((17, 8), Shard(0), ns_dtype, dict(nesterov=False, target_rms=0.3)),
        ((16, 8), Shard(0), torch.float32, dict(logical_split_sizes=(8, 8))),
        ((18, 8), Shard(0), torch.float32, dict(momentum=0.75)),
        ((4, 6), Replicate(), torch.float32, {}),
        ((20, 9), Shard(0), torch.float32, {}),  # Globally no grad
    ]
    params, refs = [], []
    for shape, placement, dtype, _ in specs:
        w = torch.randn(shape, generator=rng, dtype=dtype, device=device)
        refs.append(torch.nn.Parameter(w.clone()))
        params.append(torch.nn.Parameter(distribute_tensor(w, mesh, [placement])))

    def optimizer(weights):
        groups = [
            dict(params=[p], **opts) for p, (_, _, _, opts) in zip(weights, specs, strict=True)
        ]
        return Muon(groups, lr=0.1, weight_decay=0.04, ns_dtype=ns_dtype)

    opt, reference = optimizer(params), optimizer(refs)
    for step in range(2):
        for p, ref in zip(params[:-1], refs[:-1], strict=True):
            g = torch.randn(ref.shape, device=device, dtype=ref.dtype, generator=rng)
            p.grad = distribute_tensor(g, mesh, p.placements)
            if step == 1 and ref.shape == (17, 8):
                if rank == 1:
                    p.grad = None
                g[9:] = 0
            ref.grad = g
        reference.step()
        with (
            patch.object(DTensor, "full_tensor", side_effect=AssertionError("unexpected gather")),
            patch.object(dist, "all_to_all_single", wraps=dist.all_to_all_single) as exchange,
            patch.object(
                distributed, "orthogonalize_logical_matrix", wraps=orthogonalize_logical_matrix
            ) as ortho,
        ):
            opt.step()
        assert exchange.call_count == 4
        shapes = [tuple(call.args[0].shape) for call in ortho.call_args_list]
        assert sorted(shapes) == sorted(
            [
                (3 - rank, 16, 8),
                (8, 8),
                (4, 6),
                *([(18, 8), (14, 6)] if rank == 0 else [(17, 8)]),
            ]
        )
        assert params[-1] not in opt.state
        for p, ref in zip(params, refs, strict=True):
            assert p.dtype == ref.dtype
            atol = 1e-2 if ns_dtype == torch.bfloat16 else 1e-5
            torch.testing.assert_close(p.full_tensor(), ref, atol=atol, rtol=0)
            if p in opt.state:
                m = opt.state[p]["momentum"]
                assert m.dtype == torch.float32
                torch.testing.assert_close(
                    m.full_tensor(), reference.state[ref]["momentum"], atol=1e-6, rtol=0
                )

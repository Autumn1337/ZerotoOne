"""Logical block alignment must be decided from the global shape so all ranks enter matching collectives."""

from itertools import accumulate

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, Replicate, Shard

from .orthogonal import orthogonalize_logical_matrix


def shard_plan(shape, world, rank, splits=None, expert_dim=None):
    n = shape[0]
    stride = (n + world - 1) // world
    start = min(rank * stride, n)
    end = min(start + stride, n)
    if len(shape) == 3 and expert_dim == 0:
        return start, end, True, splits
    boundaries = [0, *accumulate(splits or (n,))]
    aligned = all(i in boundaries for i in range(stride, n, stride))
    local = tuple(
        b - a
        for a, b in zip(boundaries[:-1], boundaries[1:], strict=True)
        if a >= start and b <= end
    )
    return start, end, aligned, local


def shard_group(tensor):
    """FSDP2 has a single sharded dimension; the HSDP replicate dimension does not participate in shard collectives."""
    if isinstance(tensor, DTensor):
        for dim, placement in enumerate(tensor.placements):
            if isinstance(placement, Shard):
                return tensor.device_mesh.get_group(dim)
    return None


def _row_sharded(p):
    return p.placements in ((Shard(0),), (Replicate(), Shard(0)))


def needs_owner(p, splits):
    return (
        isinstance(p, DTensor)
        and p.ndim == 2
        and _row_sharded(p)
        and not shard_plan(p.shape, p.device_mesh.shape[-1], 0, splits)[2]
    )


def owner_waves(jobs, world):
    """Group jobs into waves by process-group rank; stable sorting uses only metadata shared across ranks."""

    def cost(job):
        p, group = job
        rows, cols = p.shape
        # Two rectangular matmuls and one square matmul per step, omitting the common factor of 2.
        return group["ns_steps"] * sum(
            min(r, cols) ** 2 * (2 * max(r, cols) + min(r, cols))
            for r in group.get("logical_split_sizes") or (rows,)
        )

    ordered = sorted(jobs, key=cost, reverse=True)
    for i in range(0, len(ordered), world):
        yield ordered[i : i + world]


def _from_local(out, direction):
    return DTensor.from_local(
        out,
        direction.device_mesh,
        direction.placements,
        shape=direction.shape,
        stride=direction.stride(),
    )


def orthogonalize_owner_wave(directions, options):
    """Pack local row shards by owner, gather via one all-to-all, and scatter updates back with the reverse."""
    group = shard_group(directions[0])
    world, rank = dist.get_world_size(group), dist.get_rank(group)
    sizes = [((d.size(0) + world - 1) // world) * d.size(1) for d in directions]
    packed = torch.empty(sum(sizes), device=directions[0].device, dtype=torch.float32)
    views = []
    for d, slot in zip(directions, packed.split(sizes), strict=True):
        local = d.to_local()
        view = slot[: local.numel()].view_as(local)
        view.copy_(local)
        if slot.numel() > local.numel():
            slot[local.numel() :].zero_()
        views.append(view)

    # Receive order matches global row order; idle ranks in the tail wave still participate in both collectives.
    sizes.extend([0] * (world - len(sizes)))
    owned = packed.new_empty(world * sizes[rank])
    received = [sizes[rank]] * world
    dist.all_to_all_single(owned, packed, received, sizes, group=group)
    if rank < len(directions):
        d = directions[rank]
        matrix = owned[: d.numel()].view(d.shape)
        update = orthogonalize_logical_matrix(matrix, **options[rank])
        if owned.numel() == d.numel() and update.is_contiguous():
            owned = update.view(-1)
        else:
            matrix.copy_(update)
    dist.all_to_all_single(packed, owned, sizes, received, group=group)
    return [_from_local(view, d) for view, d in zip(views, directions, strict=True)]


def _shard_update(
    local, full, shape, world, rank, logical_split_sizes=None, moe_expert_dim=None, **kwargs
):
    start, end, aligned, splits = shard_plan(
        shape, world, rank, logical_split_sizes, moe_expert_dim
    )
    if end - start != len(local):
        raise ValueError("Shard(0) length mismatch")
    if aligned:
        return orthogonalize_logical_matrix(
            local,
            logical_split_sizes=splits,
            moe_expert_dim=moe_expert_dim,
            global_shape=shape,
            **kwargs,
        )
    return orthogonalize_logical_matrix(
        full(), logical_split_sizes=logical_split_sizes, moe_expert_dim=moe_expert_dim, **kwargs
    )[start:end].contiguous()


def orthogonalize_dtensor_direction(direction, **kwargs):
    if not isinstance(direction, DTensor):
        return orthogonalize_logical_matrix(direction, **kwargs)
    mesh = direction.device_mesh
    placements = direction.placements
    if all(isinstance(p, Replicate) for p in placements):
        out = orthogonalize_logical_matrix(direction.to_local(), **kwargs)
    elif needs_owner(direction, kwargs.get("logical_split_sizes")):
        return orthogonalize_owner_wave([direction], [kwargs])[0]
    elif _row_sharded(direction):
        dim = mesh.ndim - 1
        out = _shard_update(
            direction.to_local(),
            direction.full_tensor,
            direction.shape,
            mesh.size(dim),
            mesh.get_local_rank(dim),
            **kwargs,
        )
    else:
        out = orthogonalize_logical_matrix(direction.full_tensor(), **kwargs)
        return DTensor.from_local(out, mesh, [Replicate()] * mesh.ndim).redistribute(
            placements=placements
        )
    return _from_local(out, direction)


def simulate_sharded_muon(direction, world_size, **kwargs):
    chunks = torch.tensor_split(
        direction,
        [(direction.size(0) + world_size - 1) // world_size * i for i in range(1, world_size)],
    )
    return torch.cat(
        [
            _shard_update(x, lambda: direction, direction.shape, world_size, r, **kwargs)
            for r, x in enumerate(chunks)
        ]
    )

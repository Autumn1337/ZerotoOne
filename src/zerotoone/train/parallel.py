import inspect
import os
from contextlib import nullcontext
from itertools import pairwise

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel


def setup_parallel(train_lm, c):
    if c.parallelism == "single":
        return train_lm
    device = next(train_lm.parameters()).device
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if not dist.is_initialized():
        pg_kwargs = (
            {"device_id": device}
            if device.type == "cuda"
            and "device_id" in inspect.signature(dist.init_process_group).parameters
            else {}
        )
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo", **pg_kwargs)
    if c.parallelism == "ddp":
        key = (
            "forward_sync_buffers"
            if "forward_sync_buffers" in inspect.signature(DistributedDataParallel).parameters
            else "broadcast_buffers"
        )
        return DistributedDataParallel(
            train_lm,
            device_ids=[device.index] if device.type == "cuda" else None,
            **{key: False},
        )
    from torch.distributed.device_mesh import init_device_mesh

    try:
        from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    except ImportError:
        from torch.distributed._composable.fsdp import MixedPrecisionPolicy, fully_shard
    world = dist.get_world_size()
    override = os.getenv("ZEROTOONE_HSDP_SHARD_SIZE")
    shard_size = int(override if override is not None else os.getenv("LOCAL_WORLD_SIZE", world))
    if override is not None and (shard_size <= 0 or world % shard_size):
        raise ValueError("ZEROTOONE_HSDP_SHARD_SIZE must be a positive divisor of world size")
    if 0 < shard_size < world and world % shard_size == 0:
        mesh = init_device_mesh(
            device.type,
            (world // shard_size, shard_size),
            mesh_dim_names=("dp_replicate", "dp_shard"),
        )
    else:
        mesh = init_device_mesh(device.type, (world,))
    model = train_lm.model
    dtype = torch.bfloat16 if c.precision == "bf16" else torch.float32

    def shard(module, reshard):
        kwargs = {}
        if (
            c.router_fp32_override
            and "param_dtype_override_fn" in inspect.signature(MixedPrecisionPolicy).parameters
        ):
            routers = {
                id(p) for name, p in module.named_parameters() if name.endswith("router.weight")
            }
            kwargs["param_dtype_override_fn"] = lambda p: (
                torch.float32 if id(p) in routers else None
            )
        policy = MixedPrecisionPolicy(param_dtype=dtype, reduce_dtype=torch.float32, **kwargs)
        fully_shard(module, mesh=mesh, reshard_after_forward=reshard, mp_policy=policy)

    for block in model.layers:
        shard(block, c.fsdp_reshard_after_forward)
    shard(train_lm, False)
    for current, following in pairwise(model.layers):
        if hasattr(current, "set_modules_to_forward_prefetch"):
            current.set_modules_to_forward_prefetch([following])
        if hasattr(following, "set_modules_to_backward_prefetch"):
            following.set_modules_to_backward_prefetch([current])
    if model.config.tie_word_embeddings:
        assert model.embed_tokens.weight is model.lm_head.weight
    return train_lm


def sync_context(model, last, *, reshard_after_forward=True):
    if isinstance(model, DistributedDataParallel) and not last:
        return model.no_sync()
    if hasattr(model, "set_requires_gradient_sync"):
        model.set_requires_gradient_sync(last)
        if hasattr(model, "set_is_last_backward"):
            model.set_is_last_backward(last)
        if not reshard_after_forward and hasattr(model, "set_reshard_after_backward"):
            model.set_reshard_after_backward(last)
    return nullcontext()


def local_device(name="auto"):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda":
        rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(rank)
        return torch.device("cuda", rank)
    return torch.device(name)

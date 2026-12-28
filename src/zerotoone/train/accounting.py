from math import prod


def training_state_bytes(p_muon, p_adamw):
    return 12 * p_muon + 16 * p_adamw


def checkpoint_bytes(p_muon, p_adamw):
    return 8 * p_muon + 12 * p_adamw


def fsdp_communication_bytes(
    params,
    world_size,
    reshard_after_forward=False,
    *,
    root_params=0,
    muon_gather_params=0,
    param_bytes=2,
    reduce_bytes=4,
):
    """Per-rank unidirectional ring communication volume. Root params stay resident; Muon gathers only FP32 directions of split logical matrices."""
    gather = params + (params - root_params if reshard_after_forward else 0)
    return (
        (gather * param_bytes + params * reduce_bytes + 4 * muon_gather_params)
        * (world_size - 1)
        / world_size
    )


def ns5_flops(shape, steps=5, splits=None):
    """Per-step FLOPs for X @ X^T, Gram^2, and Gram @ X, ignoring elementwise ops like normalization."""
    n = shape[-1]
    return (
        prod(shape[:-2])
        * steps
        * sum(4 * min(m, n) * m * n + 2 * min(m, n) ** 3 for m in splits or (shape[-2],))
    )


def amortization_table(optimizer, flops_per_token, world_size=1):
    from ..optim.distributed import shard_plan

    work = 0
    if optimizer.muon:
        for group in optimizer.muon.param_groups:
            for p in group["params"]:
                splits = group.get("logical_split_sizes")
                local = shard_plan(p.shape, world_size, 0, splits, group.get("moe_expert_dim"))[2]
                work += ns5_flops(p.shape, group["ns_steps"], splits) / (world_size if local else 1)
    return {2**i: work / (flops_per_token * 2**i) for i in range(12, 18)}


def optimizer_budget(model, optimizer, config, world_size):
    """Master weights, gradients, and optimizer states are FP32. Communication assumes one micro-batch and one direction gather."""
    from ..model.accounting import summarize_config
    from ..optim.distributed import shard_plan

    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    muon = gather = 0
    if optimizer.muon:
        for group in optimizer.muon.param_groups:
            for p in group["params"]:
                muon += p.numel()
                if not shard_plan(
                    p.shape,
                    world_size,
                    0,
                    group.get("logical_split_sizes"),
                    group.get("moe_expert_dim"),
                )[2]:
                    gather += p.numel()
    adam = total - muon
    root = total - sum(p.numel() for p in model.layers.parameters() if p.requires_grad)
    flops = summarize_config(model.config, config.seq_len).flops.training_flops_per_token
    return dict(
        muon_params=muon,
        adamw_params=adam,
        training_state_bytes=training_state_bytes(muon, adam),
        checkpoint_bytes=checkpoint_bytes(muon, adam),
        fsdp_bytes_per_rank=fsdp_communication_bytes(
            total,
            world_size,
            config.fsdp_reshard_after_forward,
            root_params=root,
            muon_gather_params=gather,
            param_bytes=2 if config.precision == "bf16" else 4,
        )
        if config.parallelism == "fsdp2"
        else 0,
        ortho_flop_fraction=amortization_table(
            optimizer, flops, world_size if config.parallelism == "fsdp2" else 1
        ),
    )

from functools import partial
from types import FunctionType, MethodType

import torch
from torch.utils.checkpoint import (
    CheckpointPolicy,
    checkpoint,
    create_selective_checkpoint_contexts,
)


def sac_policy(ctx, op, *args, **kwargs):
    """Decide by op and concrete shape so recompute order changes never mismatch saved activations."""
    name = str(op)
    if any(
        key in name
        for key in (
            "flash_attention",
            "efficient_attention",
            "flex_attention",
            "grouped_mm",
            "cudnn_attention",
        )
    ):
        return CheckpointPolicy.MUST_SAVE
    if op in (torch.ops.aten.mm.default, torch.ops.aten.bmm.default, torch.ops.aten.addmm.default):
        x, w = args[1:3] if op == torch.ops.aten.addmm.default else args[:2]
        if x.numel() * w.shape[-1] >= 65536:
            return CheckpointPolicy.MUST_SAVE
    return CheckpointPolicy.PREFER_RECOMPUTE


def apply_activation_checkpointing(model, mode="sac"):
    if mode not in ("sac", "full", "none"):
        raise ValueError(mode)
    if mode == "none":
        return model
    ctx_fn = partial(create_selective_checkpoint_contexts, sac_policy) if mode == "sac" else None

    # Bind as a method calling the class forward so layers share one code object without hitting Dynamo's recompile_limit.
    def _ckpt_forward(self, *args, **kwargs):
        if ctx_fn is None:
            return checkpoint(type(self).forward, self, *args, use_reentrant=False, **kwargs)
        return checkpoint(
            type(self).forward, self, *args, use_reentrant=False, context_fn=ctx_fn, **kwargs
        )

    for block in model.layers:
        block.forward = MethodType(_ckpt_forward, block)
    return model


def _block_archetype(block):
    """Bucket layers by structure so homogeneous blocks share compile caches while heterogeneous blocks isolate dynamic-shape heuristics."""
    mixer = getattr(block, "mixer", None)
    rope = getattr(mixer, "rope", None)
    return (
        type(block),
        type(mixer),
        getattr(mixer, "window", None),
        getattr(rope, "d_rot", None),
        type(getattr(block, "ffn", None)),
        getattr(block, "value_residual", None) is not None,
    )


def _clone_function(fn, name):
    cloned = FunctionType(
        fn.__code__.replace(co_name=name),
        fn.__globals__,
        name,
        fn.__defaults__,
        fn.__closure__,
    )
    cloned.__kwdefaults__ = fn.__kwdefaults__
    return cloned


def apply_regional_compile(model, fullgraph=False):
    # Compile the bound method instead of module __call__ to preserve outer FSDP2 hooks and state_dict keys.
    # Give heterogeneous blocks (local SWA / global partial RoPE / Dense / MoE) distinct code objects so shared
    # FrameState does not let automatic_dynamic_shapes generalize partial RoPE dims to SymInt or hit recompile_limit.
    archetypes: dict[tuple, FunctionType] = {}
    for block in model.layers:
        forward = block.forward
        if isinstance(forward, MethodType) and forward.__self__ is block:
            key = _block_archetype(block)
            fn = archetypes.get(key)
            if fn is None:
                fn = _clone_function(forward.__func__, f"_regional_block_{len(archetypes)}")
                archetypes[key] = fn
            forward = MethodType(fn, block)
        block.forward = torch.compile(forward, fullgraph=fullgraph)
    return model

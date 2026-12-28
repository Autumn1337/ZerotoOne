"""Last-dim group-wise W4A16, activation-aware calibration, and per-head INT8 incremental KV cache."""

from collections import defaultdict
from collections.abc import Mapping
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass
from weakref import ref

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from zerotoone.model import KVCache
from zerotoone.model.cache import FullGQACache, GDNLayerCache, MLALayerCache, RingBufferSWACache
from zerotoone.model.moe import DeepSeekMoE
from zerotoone.model.rope import document_starts, local_positions


@dataclass(frozen=True)
class QuantConfig:
    bits: int = 4
    group_size: int = 128
    symmetric: bool = False
    awq_alpha: float = 0.5

    def __post_init__(self):
        if self.bits != 4 or self.group_size < 1 or not 0 <= self.awq_alpha <= 1:
            raise ValueError("Only 4-bit weights are supported; group_size must be positive and awq_alpha in [0, 1]")


@dataclass(frozen=True)
class QuantSummary:
    orig_bytes: int
    quant_bytes: int
    compression_ratio: float
    layers_quantized: int


def pack_int4(q_uint8: Tensor) -> Tensor:
    """Pack adjacent channels into low and high nibbles, zero-padding only the trailing odd element."""
    if q_uint8.dtype != torch.uint8 or q_uint8.ndim == 0:
        raise ValueError("Expected a uint8 tensor with at least 1 dimension")
    if q_uint8.size(-1) % 2:
        q_uint8 = F.pad(q_uint8, (0, 1))
    return q_uint8[..., ::2] | (q_uint8[..., 1::2] << 4)


def unpack_int4(packed: Tensor, orig_last_dim: int) -> Tensor:
    if (
        packed.dtype != torch.uint8
        or orig_last_dim < 0
        or packed.size(-1) != (orig_last_dim + 1) // 2
    ):
        raise ValueError("Invalid packed tensor dtype or shape")
    return torch.stack((packed & 15, packed >> 4), -1).flatten(-2)[..., :orig_last_dim]


def _group(x, size):
    pad = -x.size(-1) % size
    if pad:
        x = F.pad(x, (0, pad))
    return x.unflatten(-1, (-1, size))


def _quantize(weight, config, scale=None):
    x = weight.float()
    if scale is not None:
        x = x * scale.float()
    g = _group(x, min(config.group_size, x.size(-1)))
    if config.symmetric:
        scales = (g.abs().amax(-1) / 7).clamp_min_(2**-24)
        zeros = torch.full_like(scales, 8)
    else:
        low = g.amin(-1).clamp_max_(0)
        high = g.amax(-1).clamp_min_(0)
        scales = ((high - low) / 15).clamp_min_(2**-24)
        zeros = (-low / scales).round_()
    q = (g / scales[..., None]).round_().add_(zeros[..., None]).clamp_(0, 15)
    dtype = torch.bfloat16 if weight.dtype == torch.bfloat16 else torch.float16
    return pack_int4(q.flatten(-2)[..., : x.size(-1)].byte()), scales.to(dtype), zeros.to(dtype)


def _dequantize(packed, scales, zeros, width, size, dtype):
    q = _group(unpack_int4(packed, width), min(size, width)).to(dtype)
    w = q.sub_(zeros.to(dtype).unsqueeze(-1)).mul_(scales.to(dtype).unsqueeze(-1))
    return w.flatten(-2)[..., :width]


class _PackedWeight(nn.Module):
    """Stores only quantized buffers; indexes stacked experts before unpacking to avoid materializing the full expert bank."""

    @torch.no_grad()
    def __init__(self, weight, config, act_scales=None):
        super().__init__()
        self.out_features, self.in_features = weight.shape[-2:]
        self.group_size = config.group_size
        if act_scales is not None:
            act_scales = act_scales.to(device=weight.device, dtype=torch.float32)
            if act_scales.shape != weight.shape[:-2] + (self.in_features,):
                raise ValueError("Expected one AWQ scale per input channel")
        if weight.ndim == 3:
            # Cap peak workspace to a single expert so converting 4.6B models does not hold full-layer FP32 buffers.
            rows = [
                _quantize(w, config, None if act_scales is None else act_scales[e])
                for e, w in enumerate(weight.unbind())
            ]
            packed, scales, zeros = (torch.stack(items) for items in zip(*rows, strict=True))
        else:
            packed, scales, zeros = _quantize(weight, config, act_scales)
        self.register_buffer("packed_weight", packed)
        self.register_buffer("scales", scales)
        self.register_buffer("zeros", zeros)
        inv = None if act_scales is None else act_scales.reciprocal().to(scales.dtype)
        self.register_buffer("awq_inv_scale", inv)

    def dequantize(self, dtype=None, expert=None):
        args = self.packed_weight, self.scales, self.zeros
        if expert is not None:
            args = tuple(t[expert] for t in args)
        return _dequantize(*args, self.in_features, self.group_size, dtype or self.scales.dtype)

    def forward(self, x, expert):
        if self.awq_inv_scale is not None:
            x = x * self.awq_inv_scale[expert].to(x.dtype).unsqueeze(-2)
        return x @ self.dequantize(x.dtype, expert).transpose(-1, -2)


class W4A16Linear(_PackedWeight):
    """Keeps inputs in their original dtype and dequantizes on the fly; exposes .weight for MLA callers."""

    def __init__(self, linear: nn.Linear, config=QuantConfig(), act_scales=None):
        super().__init__(linear.weight, config, act_scales)
        self.register_buffer("bias", None if linear.bias is None else linear.bias.detach().clone())
        # Tracks .to(dtype=...) without storing an extra weight copy.
        self.register_buffer("_like", linear.weight.new_empty(0), persistent=False)

    @classmethod
    def from_linear(cls, linear, config=QuantConfig(), act_scales=None):
        return cls(linear, config, act_scales)

    @property
    def weight(self):
        w = self.dequantize(self._like.dtype)
        return w if self.awq_inv_scale is None else w * self.awq_inv_scale.to(w.dtype)

    def forward(self, x):
        if self.awq_inv_scale is not None:
            x = x * self.awq_inv_scale.to(x.dtype)
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, self.dequantize(x.dtype), bias)


class W4A16MoEWrapper(DeepSeekMoE):
    """Reuses original routing, shared experts, and auxiliary loss while quantizing only routed expert GEMMs."""

    def __init__(self, moe, config=QuantConfig(), act_scales=None):
        nn.Module.__init__(self)
        self.config = moe.config
        self.router, self.shared = moe.router, moe.shared
        self.register_buffer("expert_bias", moe.expert_bias)
        act_scales = act_scales or {}
        up = "w_gate_up" if self.config.ffn_type == "swiglu" else "w_up"
        setattr(self, up, _PackedWeight(getattr(moe, up), config, act_scales.get(up)))
        self.w_down = _PackedWeight(moe.w_down, config, act_scales.get("w_down"))

    def _experts(self, x, expert):
        if self.config.ffn_type == "swiglu":
            gate, up = self.w_gate_up(x, expert).chunk(2, -1)
            h = F.silu(gate) * up
        else:
            h = self.w_up(x, expert).relu().square()
        return self.w_down(h, expert)

    def _forward_routed(self, x, idx, weights, *, static=False):
        k = idx.size(1)
        if len(x) == 1:
            y = self._experts(x.expand(k, 1, -1), idx[0]).squeeze(1)
            return (y * weights[0, :, None]).sum(0, keepdim=True).to(x.dtype)
        ids, order = idx.flatten().sort()
        active, groups, counts = torch.unique_consecutive(
            ids, return_inverse=True, return_counts=True
        )
        rank = torch.arange(len(ids), device=x.device) - (counts.cumsum(0) - counts)[groups]
        packed = x.new_zeros(len(active), int(counts.max()), x.size(1))
        packed[groups, rank] = x[order // k]
        # Bound the number of experts dequantized simultaneously during prefill.
        out = torch.cat(
            [
                self._experts(part, experts)
                for part, experts in zip(packed.split(8), active.split(8), strict=True)
            ]
        )
        ordered = x.new_empty(len(ids), x.size(1))
        ordered[order] = out[groups, rank]
        return (ordered.view(*idx.shape, -1) * weights[..., None]).sum(1).to(x.dtype)

    def _dropless(self, flat, idx, weights, backend):
        return self._forward_routed(flat, idx, weights)


def _batch(model, batch, device):
    if isinstance(batch, Mapping):
        args = {
            k: v.to(device)
            for k, v in batch.items()
            if k in ("input_ids", "doc_ids", "attention_mask", "position_ids") and v is not None
        }
    else:
        x = batch[0] if isinstance(batch, (tuple, list)) else batch
        args = {"input_ids": x.to(device)}
    x = args["input_ids"]
    mask = args.pop("attention_mask", None)
    if mask is not None:
        # Right-padding does not alter prefixes but would pollute activation averages and Gram matrices.
        for i, valid in enumerate(mask.bool()):
            if valid.any():
                _batch(model, {key: v[i : i + 1, valid] for key, v in args.items()}, device)
        return
    if hasattr(model, "forward_hidden"):
        docs = args.get("doc_ids")
        h = model.forward_hidden(x, doc_ids=docs)[0]
        for d, module in enumerate(getattr(model, "mtp_modules", ()), 1):
            if d >= x.size(1):
                break
            pos = torch.arange(x.size(1) - d, device=device)[None]
            doc = None if docs is None else docs[:, :-d]
            if doc is not None:
                pos = local_positions(document_starts(doc))
            h = module(h[:, :-1], model.embed_tokens(x[:, d:]), pos, doc)[0]
    elif hasattr(model, "base_model"):
        model.base_model(**args, use_cache=False)
    else:
        model(x)


@torch.no_grad()
def _collect_inputs(model, loader, modules):
    """Retain activations on CPU only, deduplicating shared inputs across projections such as Q/K/V."""
    device = next(model.parameters()).device
    samples = defaultdict(list)
    shared = {}

    def capture(module, args):
        x = args[0]
        key = id(x)
        if key not in shared or shared[key][0]() is not x:
            shared[key] = ref(x), x.detach().reshape(-1, x.size(-1)).cpu()
        samples[module].append(shared[key][1])
        if len(args) > 1 and isinstance(args[1], Tensor) and hasattr(module, "gate_up_proj"):
            samples[module, "routing"].append(args[1].cpu())

    with ExitStack() as stack:
        stack.callback(model.train, model.training)
        model.eval()
        for module in modules:
            stack.enter_context(module.register_forward_pre_hook(capture))
        for batch in [loader] if isinstance(loader, (Tensor, Mapping)) else loader:
            _batch(model, batch, device)
            shared.clear()
    if not samples:
        raise ValueError("Calibration loader produced no usable activations")
    return samples


def _expert_inputs(moe, samples):
    """Dispatch calibration tokens by actual top-k routes; cold experts receive empty tensors."""
    device = next(moe.parameters()).device
    xs = samples.pop(moe, None)
    if not xs:
        up = moe.w_gate_up if isinstance(moe, DeepSeekMoE) else moe.gate_up_proj
        return (torch.empty(0, up.size(-1), dtype=up.dtype),) * len(up)
    if isinstance(moe, DeepSeekMoE):
        indices = [moe.route(x.to(device))[1].cpu() for x in xs]
        size = moe.config.n_routed_experts
    else:
        indices = samples.pop((moe, "routing"))
        size = moe.gate_up_proj.size(0)
    ids = torch.cat(indices)
    order = ids.flatten().argsort() // ids.size(-1)
    counts = torch.bincount(ids.flatten(), minlength=size)
    return torch.cat(xs)[order].split(counts.tolist())


def _awq(weight, samples, config):
    """Include RTN in the grid search and select the exponent minimizing post-quantization projection error."""
    if not len(samples) or config.awq_alpha == 0:
        return weight.new_ones(weight.size(-1), dtype=torch.float32)
    x = samples.to(device=weight.device, dtype=torch.float32)
    sx = x.abs().mean(0).clamp_min_(1e-6)
    scales, errors = [], []
    for alpha in sorted({0.0, 0.25, config.awq_alpha, 0.5, 0.75, 1.0}):
        s = sx.pow(alpha)
        # A common scalar factor does not affect group quantization; center scales to prevent FP16 overflow.
        s = (s / (s.amax() * s.amin()).sqrt()).clamp_(1e-4, 1e4)
        q, steps, zeros = _quantize(weight, config, s)
        w = _dequantize(q, steps, zeros, weight.size(-1), config.group_size, x.dtype)
        # X(W - Q(Ws)/s)^T matches subtracting the two projections; chunk X to bound workspace on long calibration sets.
        residual = w.mul_(s.reciprocal().to(steps.dtype).float()).sub_(weight.float())
        error = sum(F.linear(part, residual).square_().sum() for part in x.split(1024))
        scales.append(s)
        errors.append(error)
    return torch.stack(scales)[torch.stack(errors).argmin()]


_SKIP = ("lm_head", "embed_tokens", "router")


def _targets(model, skip):
    for name, module in model.named_modules():
        if name == "lm_head" and getattr(
            getattr(model, "config", None), "tie_word_embeddings", False
        ):
            continue
        if isinstance(module, (nn.Linear, DeepSeekMoE)) and not any(
            s in name.split(".") or name == s or name.startswith(s + ".") for s in skip
        ):
            yield name, module


@torch.no_grad()
def calibrate_awq_scales(model, calib_loader, config=QuantConfig(), *, skip_modules=_SKIP):
    """Return a per-channel vector for a single Linear layer, or a module-path mapping for a full model."""
    modules = dict(_targets(model, skip_modules))
    samples = _collect_inputs(model, calib_loader, modules.values())
    scales = {}
    for name, module in modules.items():
        if module not in samples:
            continue
        if isinstance(module, nn.Linear):
            scales[name] = _awq(module.weight, torch.cat(samples.pop(module)), config)
            continue
        swiglu = module.config.ffn_type == "swiglu"
        up = "w_gate_up" if swiglu else "w_up"
        first, second = [], []
        for e, x in enumerate(_expert_inputs(module, samples)):
            weight = getattr(module, up)[e]
            x = x.to(weight.device)
            first.append(_awq(weight, x, config))
            h = F.linear(x, weight)
            if swiglu:
                gate, value = h.chunk(2, -1)
                h = F.silu(gate) * value
            else:
                h = h.relu().square()
            second.append(_awq(module.w_down[e], h, config))
        scales[name] = {up: torch.stack(first), "w_down": torch.stack(second)}
    return scales[""] if isinstance(model, nn.Linear) else scales


def _model_bytes(model):
    return sum(p.nbytes for p in model.parameters()) + sum(b.nbytes for b in model.buffers())


@torch.no_grad()
def quantize_model_w4a16(
    model, config=QuantConfig(), calib_loader=None, skip_modules=_SKIP, *, inplace=False
):
    """Total byte counts include unquantized layers and metadata with tied embeddings counted once; use inplace=True under tight VRAM."""
    orig = _model_bytes(model)
    targets = dict(_targets(model, skip_modules))
    if not inplace:
        # Target matrices are read-only and about to be replaced; skip copying a second float weight tensor.
        model = deepcopy(
            model, {id(p): p for m in targets.values() for p in m.parameters(recurse=False)}
        )
        targets = dict(_targets(model, skip_modules))
    scales = (
        {}
        if calib_loader is None
        else calibrate_awq_scales(model, calib_loader, config, skip_modules=skip_modules)
    )
    if isinstance(model, nn.Linear) and calib_loader is not None:
        scales = {"": scales}
    count = 0
    for name in list(targets):
        module = targets.pop(name)
        if isinstance(module, DeepSeekMoE):
            layer = W4A16MoEWrapper(module, config, scales.get(name))
            count += 2
        else:
            layer = W4A16Linear(module, config, scales.get(name))
            count += 1
        if not name:
            model = layer
        else:
            path, _, leaf = name.rpartition(".")
            setattr(model.get_submodule(path), leaf, layer)
    quant = _model_bytes(model)
    return model.eval(), QuantSummary(orig, quant, orig / quant, count)


def _int8(x):
    x = x.float()
    scale = (x.abs().amax(-1, keepdim=True) / 127).clamp_min_(2**-24)
    return (x / scale).round_().clamp_(-127, 127).to(torch.int8), scale.half()


class _Int8Storage:
    """Reuses base layer update and truncation logic while storing one FP16 scale per K/V vector."""

    def __init__(self, layer):
        self.seq_len = layer.seq_len
        if isinstance(layer, RingBufferSWACache):
            self.window_size = layer.window_size
            self.positions = layer.positions.clone()
        names = ("c_kv", "k_r") if isinstance(layer, MLALayerCache) else ("k", "v")
        for name, scale_name in zip(names, ("k_scale", "v_scale"), strict=True):
            x = getattr(layer, name)
            q = x if x.dtype == torch.int8 else torch.empty_like(x, dtype=torch.int8)
            scale = torch.empty(*x.shape[:-1], 1, device=x.device, dtype=torch.float16)
            if self.seq_len:
                used = slice(0, self.seq_len)
                q[..., used, :], scale[..., used, :] = _int8(x[..., used, :])
            setattr(self, name, q)
            setattr(self, scale_name, scale)

    def update(self, k, v):
        qk, sk = _int8(k)
        qv, sv = _int8(v)
        sk, sv = self._write_scales(sk, sv)
        keys, values, *pos = super().update(qk, qv)
        return keys.to(k.dtype) * sk.to(k.dtype), values.to(v.dtype) * sv.to(v.dtype), *pos

    def _write_scales(self, sk, sv):
        return self.append(self.k_scale, sk), self.append(self.v_scale, sv)


class _Int8Full(_Int8Storage, FullGQACache):
    pass


class _Int8MLA(_Int8Storage, MLALayerCache):
    pass


class _Int8Ring(_Int8Storage, RingBufferSWACache):
    def _write_scales(self, sk, sv):
        t, w = sk.size(2), self.window_size
        n = min(w, self.seq_len)
        slots = torch.arange(self.seq_len + max(0, t - w), self.seq_len + t, device=sk.device) % w

        def write(storage, scale):
            if t > 1:
                # Leading queries in the chunk still attend to old keys that are about to be overwritten.
                result = torch.cat((storage[:, :, :n], scale), 2) if n else scale
            storage.index_copy_(2, slots, scale[:, :, -w:])
            return result if t > 1 else storage[:, :, : min(n + 1, w)]

        return write(self.k_scale, sk), write(self.v_scale, sv)


class QuantizedKVCache(KVCache):
    """Supports converting existing caches or direct allocation; GDN recurrent and conv states keep their original dtype."""

    def __init__(self, cache: KVCache):
        layers = []
        for layer in cache.layers:
            if isinstance(layer, GDNLayerCache):
                layers.append(deepcopy(layer))
            elif isinstance(layer, RingBufferSWACache):
                layers.append(_Int8Ring(layer))
            elif isinstance(layer, MLALayerCache):
                layers.append(_Int8MLA(layer))
            else:
                layers.append(_Int8Full(layer))
        super().__init__(layers)
        # Base KVCache detects global layers via FullGQACache subclasses.
        self.capacity, self.doc_history = cache.capacity, cache.doc_history
        if cache.docs is not None:
            self.docs, self.local_pos = cache.docs.clone(), cache.local_pos.clone()

    @classmethod
    def from_config(cls, config, batch_size, max_seq_len, device="cpu", dtype=torch.float16):
        cache = KVCache.from_config(config, batch_size, max_seq_len, device, torch.int8)
        for layer in cache.layers:
            if isinstance(layer, GDNLayerCache):
                layer.conv_state = layer.conv_state.to(dtype)
        return cls(cache)

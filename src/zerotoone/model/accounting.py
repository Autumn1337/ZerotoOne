"""Analytical param/FLOPs/memory accounting without weight allocation (bytes, inference B=1)."""

from collections.abc import Sequence
from dataclasses import dataclass

from .config import ModelConfig


@dataclass(frozen=True)
class ParameterAccounting:
    total_params: int
    active_params: int
    non_embedding_params: int
    active_non_embedding_params: int
    embedding_params: int
    embedding_fraction: float
    attention_params: int
    ffn_params: int
    norm_params: int
    mtp_params: int


@dataclass(frozen=True)
class FlopsAccounting:
    active_matmul_params: int
    matmul_flops_per_token: int
    attention_flops_per_token: float
    training_flops_per_token: float


@dataclass(frozen=True)
class MemoryAccounting:
    w4a16_bytes: int
    bf16_bytes: int
    kv_cache_bytes: int
    kv_breakdown: dict[str, int]
    kv_by_length: dict[int, int]
    training_state_bytes: int
    fsdp2_per_gpu_bytes: int


@dataclass(frozen=True)
class ModelReport:
    config: ModelConfig
    seq_len: int
    params: ParameterAccounting
    flops: FlopsAccounting
    memory: MemoryAccounting


def _layers(c):
    """Physical layers count params once; each core unroll adds FLOPs and its own KV cache."""
    if c.loop_core_layers:
        p, r = c.loop_prelude_layers, c.loop_core_layers
        for i in range(p + r + c.loop_coda_layers):
            core = p <= i < p + r
            yield i, core, c.loop_default_iters if core else 1
    else:
        for i in range(c.n_layers):
            yield i, False, 1


def average_visible_keys(seq_len, window=None):
    """First W rows form a triangle; every subsequent row sees exactly W keys."""
    w = min(seq_len, window or seq_len)
    return (w * (w + 1) // 2 + (seq_len - w) * w) / seq_len


def kv_memory(c, seq_len):
    """BF16 KV/conv history, FP32 recurrent state, and int64 absolute positions for SWA rings."""
    sizes = dict(full=0, swa=0, positions=0, mla=0, gdn=0)
    for i, _, repeat in _layers(c):
        match c.layer_mixer_type(i):
            case "mla":
                sizes["mla"] += repeat * 2 * seq_len * (c.mla_d_c_kv + c.mla_d_rope)
            case "gdn":
                sizes["gdn"] += repeat * (
                    4 * c.n_heads * c.head_dim**2 + 2 * 3 * c.q_dim * (c.gdn_conv_kernel - 1)
                )
            case _:
                w = c.window(i)
                n = min(seq_len, w or seq_len)
                sizes["swa" if w else "full"] += repeat * 4 * n * c.kv_dim
                if w:
                    sizes["positions"] += repeat * 8 * n
    return sizes


def _block(c, i, core):
    d, h, q = c.d_model, c.n_heads, c.q_dim
    norm = d * (4 if core or c.norm_placement == "peri" else 2)
    extra = 0
    gate = {"none": 0, "headwise": h, "elementwise": q}[c.gate_granularity]
    match c.layer_mixer_type(i):
        case "mla":
            latent, n, r, v = c.mla_d_c_kv, c.mla_d_nope, c.mla_d_rope, c.mla_d_v
            if c.gate_granularity == "elementwise":
                gate = h * v
            attn = d * (latent + r + h * (n + r + v) + gate) + latent * h * (n + v)
            norm += latent
        case "gdn":
            attn = d * (5 * q + 2 * h) + 3 * q * c.gdn_conv_kernel
            norm += c.head_dim
        case _:
            attn = d * (2 * q + 2 * c.kv_dim + gate)
            if c.qk_norm:
                norm += 2 * c.head_dim
            if c.use_value_residual and i > (
                c.local_global_ratio if c.attn_type == "hybrid_gdn" else 0
            ):
                extra = c.n_kv_heads
    per_unit = d * (3 if c.ffn_type == "swiglu" else 2)
    inactive = 0
    if c.use_moe and i >= c.n_dense_first_layers:
        ffn = d * c.n_routed_experts + per_unit * (
            c.d_ff_shared + c.n_routed_experts * c.d_ff_expert
        )
        inactive = per_unit * (c.n_routed_experts - c.n_active_experts) * c.d_ff_expert
    else:
        ffn = per_unit * c.d_ff
    return attn, ffn, norm, inactive, extra


def summarize_config(config: ModelConfig, seq_len=4096) -> ModelReport:
    """6x active matmul params (fwd+bwd) plus QK^T and AV; omits elementwise ops and recompute."""
    if seq_len < 1:
        raise ValueError("seq_len must be positive")
    c = config
    d = c.d_model
    head = d * c.vocab_size
    emb = head * (1 if c.tie_word_embeddings else 2)
    attn = ffn = inactive = mtp = 0
    norm = d
    matmul = head  # Input lookup does no GEMM; tied output head still runs one projection.
    pairs = 0.0
    layers = list(_layers(c))
    if c.loop_core_layers:
        norm += d
        attn += 2 * d * d
        matmul += 2 * d * d * c.loop_default_iters
    else:
        layers.extend((c.n_layers + j, False, 1) for j in range(c.mtp_depth))
    for i, core, repeat in layers:
        a, f, n, off, extra = _block(c, i, core)
        if not c.loop_core_layers and i >= c.n_layers:
            mtp += a + f + n + 2 * d * d + 2 * d
            matmul += head + 2 * d * d
        else:
            attn += a + extra
            ffn += f
            norm += n
        inactive += off
        matmul += repeat * (a + f - off)
        mixer = c.layer_mixer_type(i)
        if mixer == "gdn":
            # Each step reads old state, writes a rank-1 update, and reads new state
            # (counted at recurrent-equivalent FLOPs).
            pairs += repeat * 18 * c.n_heads * c.head_dim**2
        else:
            width = (
                2 * c.q_dim
                if mixer == "gqa"
                else c.n_heads * (c.mla_d_nope + c.mla_d_rope + c.mla_d_v)
            )
            pairs += repeat * 6 * width * average_visible_keys(seq_len, c.window(i))
    total = attn + ffn + norm + mtp + emb
    params = ParameterAccounting(
        total,
        total - inactive,
        total - emb,
        total - emb - inactive,
        emb,
        emb / total,
        attn,
        ffn,
        norm,
        mtp,
    )
    flops = FlopsAccounting(matmul, 6 * matmul, pairs, 6 * matmul + pairs)
    kv = kv_memory(c, seq_len)
    by_length = {t: sum(kv_memory(c, t).values()) for t in (4096, 32768, 131072)}
    # W4 estimates 5 bits/param average including group metadata.
    # Training state includes master weights, gradients, and Adam first/second moments.
    memory = MemoryAccounting(
        (5 * total + 7) // 8, 2 * total, sum(kv.values()), kv, by_length, 18 * total, 9 * total
    )
    return ModelReport(c, seq_len, params, flops, memory)


def format_report(report: ModelReport) -> str:
    p, f, m = report.params, report.flops, report.memory
    return (
        f"{p.total_params:13,d} {p.active_params:13,d} {f.training_flops_per_token / 1e9:9.3f}"
        f" {m.w4a16_bytes / 2**30:8.3f} {m.kv_by_length[32768] / 2**30:8.3f} {m.kv_by_length[131072] / 2**30:8.3f}"
        f" {(m.w4a16_bytes + m.kv_by_length[32768]) / 2**30:8.3f} {(m.w4a16_bytes + m.kv_by_length[131072]) / 2**30:8.3f}"
        f" {m.training_state_bytes / 2**30:9.3f} {m.fsdp2_per_gpu_bytes / 2**30:9.3f}"
    )


def packed_attention_pairs(doc_lengths: Sequence[int], window: int | None = None) -> int:
    """No cross-document attention pairs; each sliding window includes the current token."""
    total = 0
    for length in doc_lengths:
        if length < 0 or (window is not None and window < 1):
            raise ValueError("invalid document length or window size")
        m = length if window is None else min(length, window)
        total += m * (m + 1) // 2 + (length - m) * m
    return total


def packed_training_flops(config, cu_seqlens) -> int:
    """Exact fwd+bwd model FLOPs over packed document lengths, excluding recompute and optimizer."""
    cu = list(map(int, cu_seqlens))
    if not cu or cu[0] != 0:
        raise ValueError("cu_seqlens must start at 0")
    lengths = [b - a for a, b in zip(cu[:-1], cu[1:], strict=True)]
    c = config
    total = summarize_config(c, 1).flops.matmul_flops_per_token * cu[-1]
    layers = list(_layers(c))
    if not c.loop_core_layers:
        layers.extend((c.n_layers + j, False, 1) for j in range(c.mtp_depth))
    pairs = {w: packed_attention_pairs(lengths, w) for w in {c.window(i) for i, _, _ in layers}}
    for i, _, repeat in layers:
        mixer = c.layer_mixer_type(i)
        if mixer == "gdn":
            total += repeat * 18 * c.n_heads * c.head_dim**2 * cu[-1]
        else:
            width = (
                2 * c.q_dim
                if mixer == "gqa"
                else c.n_heads * (c.mla_d_nope + c.mla_d_rope + c.mla_d_v)
            )
            total += repeat * 6 * width * pairs[c.window(i)]
    return total

"""Single source of truth for model config; preset names keep decimals matching JSON filenames."""

import json
import math
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Literal, get_args, get_origin


@dataclass(frozen=True)
class ModelConfig:
    """d_model sets residual width and n_heads * head_dim sets attention width, joined by o_proj."""

    d_model: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    d_ff: int
    vocab_size: int = 65_536
    head_dim: int = 128
    max_seq_len: int = 4096
    norm_placement: Literal["pre", "peri"] = "pre"
    norm_eps: float = 1e-6
    post_norm_scale: float = 1.0
    qk_norm: bool = True
    use_value_residual: bool = False
    attn_type: Literal["gqa", "mla", "hybrid_gdn"] = "gqa"
    gate_granularity: Literal["none", "headwise", "elementwise"] = "headwise"
    local_global_ratio: int = 3
    sliding_window: int | None = 1024
    local_rope_theta: float = 10_000.0
    global_rope_theta: float = 1_000_000.0
    local_rotary_fraction: float = 1.0
    global_rotary_fraction: float = 0.25
    partial_rope_mode: Literal["proportional", "truncated"] = "proportional"
    yarn_scale: float = 1.0
    ffn_type: Literal["swiglu", "relu_squared"] = "swiglu"
    use_moe: bool = False
    n_routed_experts: int = 0
    n_active_experts: int = 0
    d_ff_expert: int = 0
    d_ff_shared: int = 0
    n_dense_first_layers: int = 0
    moe_seq_aux_loss_coeff: float = 1e-4
    moe_routed_scaling_factor: float = 1.0
    mla_d_c_kv: int = 512
    mla_d_nope: int = 128
    mla_d_rope: int = 64
    mla_d_v: int = 128
    gdn_conv_kernel: int = 4
    gdn_chunk_size: int = 64
    mtp_depth: int = 0
    mtp_loss_weight: float = 0.3
    loop_prelude_layers: int = 0
    loop_core_layers: int = 0
    loop_coda_layers: int = 0
    loop_default_iters: int = 4
    loop_bptt_window: int = 4
    tie_word_embeddings: bool = True
    z_loss_coeff: float = 0.0
    init_std: float = 0.02
    residual_scale_mode: Literal["gpt2", "completep", "none"] = "gpt2"
    base_d_model: int = 768
    base_n_layers: int = 16
    original_max_position_embeddings: int | None = None

    def __post_init__(self):
        for field in fields(self):
            name, kind = field.name, field.type
            value = getattr(self, name)
            if get_origin(kind) is Literal:
                valid = value in get_args(kind)
            elif kind is bool:
                valid = type(value) is bool
            elif kind is float:
                valid = type(value) in (int, float) and math.isfinite(value) and value >= 0
                if name not in {
                    "z_loss_coeff",
                    "mtp_loss_weight",
                    "moe_seq_aux_loss_coeff",
                    "global_rotary_fraction",
                    "local_rotary_fraction",
                }:
                    valid = valid and value > 0
            elif name in ("sliding_window", "original_max_position_embeddings") and value is None:
                continue
            else:
                valid = type(value) is int and value >= (
                    0 if field.default == 0 or name == "local_global_ratio" else 1
                )
            if not valid:
                raise ValueError(f"invalid value for {name}: {value!r}")
        if self.n_heads % self.n_kv_heads:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        if self.vocab_size % 128:
            raise ValueError("vocab_size must be a multiple of 128")
        if self.mla_d_rope % 2 or self.head_dim % 2:
            raise ValueError("rotary dimensions must be even")
        if min(self.local_rope_theta, self.global_rope_theta) <= 1 or self.yarn_scale < 1:
            raise ValueError("RoPE base must be > 1 and yarn_scale must be >= 1")
        for fraction in (self.local_rotary_fraction, self.global_rotary_fraction):
            if fraction > 1 or fraction * self.head_dim % 2:
                raise ValueError(
                    "rotary fraction must be in [0, 1] and yield an even number of rotary channels"
                )
        if self.n_dense_first_layers > self.n_layers or (
            self.use_moe
            and not (0 < self.n_active_experts <= self.n_routed_experts and self.d_ff_expert > 0)
        ):
            raise ValueError(
                "invalid MoE config: check n_dense_first_layers, d_ff_expert, and 0 < K <= E"
            )
        if (self.loop_prelude_layers or self.loop_coda_layers) and not self.loop_core_layers:
            raise ValueError("recurrent depth requires at least one core layer")

    @property
    def q_dim(self) -> int:
        return self.n_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim

    def is_global_layer(self, layer_idx: int) -> bool:
        return (layer_idx + 1) % (self.local_global_ratio + 1) == 0

    def layer_mixer_type(self, layer_idx: int) -> str:
        if self.attn_type == "hybrid_gdn":
            return "gqa" if self.is_global_layer(layer_idx) else "gdn"
        return self.attn_type

    def window(self, layer_idx: int) -> int | None:
        if self.layer_mixer_type(layer_idx) == "gqa" and not self.is_global_layer(layer_idx):
            return self.sliding_window
        return None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict):
        return cls(**data)

    def to_json(self, path: str | Path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def from_json(cls, path: str | Path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def tiny_debug():
    return ModelConfig(256, 4, 4, 2, 768, head_dim=64, sliding_window=16)


def tiny_moe_debug():
    return replace(
        tiny_debug(),
        use_moe=True,
        n_routed_experts=8,
        n_active_experts=2,
        d_ff_expert=128,
        d_ff_shared=256,
        n_dense_first_layers=1,
    )


def ablation_150m():
    return ModelConfig(768, 16, 6, 2, 2048)


def dense_1_58b():
    return ModelConfig(
        2048,
        32,
        16,
        4,
        5632,
        global_rotary_fraction=0.5,
        partial_rope_mode="truncated",
    )


def dense_2_93b():
    return ModelConfig(
        3072,
        28,
        24,
        4,
        8192,
        global_rotary_fraction=0.5,
        partial_rope_mode="truncated",
    )


def moe_4_99b_a0_91b():
    return ModelConfig(
        1536,
        32,
        12,
        4,
        4096,
        global_rotary_fraction=0.5,
        partial_rope_mode="truncated",
        use_moe=True,
        n_routed_experts=40,
        n_active_experts=4,
        d_ff_expert=768,
        d_ff_shared=1024,
    )


def moe_5_14b_a0_91b():
    return ModelConfig(
        1536,
        32,
        12,
        4,
        4096,
        use_moe=True,
        n_routed_experts=60,
        n_active_experts=4,
        d_ff_expert=512,
        d_ff_shared=2048,
    )


_PRESETS = {
    "tiny_debug": tiny_debug,
    "tiny_moe_debug": tiny_moe_debug,
    "ablation_150m": ablation_150m,
    "dense_1.58b": dense_1_58b,
    "dense_2.93b": dense_2_93b,
    "moe_4.99b_a0.91b": moe_4_99b_a0_91b,
    "moe_5.14b_a0.91b": moe_5_14b_a0_91b,
}


def list_presets() -> list[str]:
    return list(_PRESETS)


def get_preset(name: str) -> ModelConfig:
    for key, factory in _PRESETS.items():
        if name in (key, factory.__name__):
            return factory()
    raise ValueError(f"unknown preset {name!r}; available: {list_presets()}")

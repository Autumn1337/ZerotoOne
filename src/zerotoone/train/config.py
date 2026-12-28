from dataclasses import dataclass


@dataclass(frozen=True)
class TrainConfig:
    optimizer: str = "adamw"
    lr: float = 3e-4
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    weight_decay: float = 0.1
    muon_lr: float | None = None
    momentum: float = 0.95
    nesterov: bool = True
    ns_steps: int = 5
    ortho_method: str = "ns5"
    target_rms: float = 0.2
    ns_dtype: str = "float32"
    muon_router: bool = False
    muon_gate: bool = False
    decay_embeddings: bool = False
    decay_router: bool = True
    decay_gate: bool = True
    schedule: str = "wsd"
    warmup_steps: int = 0
    stable_steps: int = 100
    decay_steps: int = 100
    decay_style: str = "1-sqrt"
    min_lr_ratio: float = 0.0
    mode: str = "global"
    max_norm: float = 1.0
    zclip_alpha: float = 0.97
    zclip_z_thresh: float = 2.5
    zclip_warmup_steps: int = 25
    moe_bias_gamma: float = 1e-3
    moe_bias_freeze_step: int | None = None
    moe_backend: str = "auto"
    attention_backend: str = "auto"
    precision: str = "fp32"
    router_fp32_override: bool = True
    parallelism: str = "single"
    fsdp_reshard_after_forward: bool = False
    checkpointing: str = "none"
    regional_compile: bool = False
    ce_chunk_size: int = 1024
    ce_backend: str = "auto"
    z_loss_coeff: float = 1e-4
    micro_batch_size: int = 1
    grad_accum_steps: int = 1
    seq_len: int = 128
    output_dir: str = "runs"
    save_every: int = 0
    keep_last: int = 2
    keep_stable_anchor: bool = True
    log_every: int = 1
    telemetry_every: int = 100
    seed: int = 42
    peak_tflops: float | None = None
    dataset_seed: int | None = None
    stage: str = "stage1"
    tokenizer_sha256: str | None = None
    dataset_manifest_hash: str | None = None
    recipe_hash: str | None = None
    planner_version: str = "v1"

    def __post_init__(self):
        if self.peak_tflops is not None and self.peak_tflops <= 0:
            raise ValueError("peak_tflops must be positive")
        if self.schedule == "cosine" and self.stable_steps + self.decay_steps <= 0:
            raise ValueError("Cosine decay horizon must be positive")
        if self.moe_bias_freeze_step is not None and self.moe_bias_freeze_step < 0:
            raise ValueError("moe_bias_freeze_step must be non-negative")
        if self.target_rms <= 0 or not 0 <= self.momentum < 1 or self.moe_bias_gamma < 0:
            raise ValueError("Invalid Muon or router parameters")
        for name, options in dict(
            optimizer="adamw hybrid_muon",
            ortho_method="ns5 polar_express",
            ns_dtype="float32 bfloat16",
            schedule="wsd cosine",
            mode="global zclip",
            precision="bf16 fp32",
            parallelism="single ddp fsdp2",
            checkpointing="none sac full",
            moe_backend="auto padded_bmm dropless_pytorch dropless_triton",
            attention_backend="auto sdpa flex varlen",
            ce_backend="auto triton pytorch",
            decay_style="1-sqrt cosine linear",
        ).items():
            if getattr(self, name) not in options.split():
                raise ValueError(name)
        if (
            min(
                self.ns_steps,
                self.micro_batch_size,
                self.grad_accum_steps,
                self.seq_len,
                self.ce_chunk_size,
                self.keep_last,
                self.log_every,
                self.max_norm,
            )
            <= 0
            or min(
                self.warmup_steps,
                self.stable_steps,
                self.decay_steps,
                self.telemetry_every,
                self.save_every,
                self.lr,
                self.weight_decay,
                self.z_loss_coeff,
            )
            < 0
            or not 0 <= self.min_lr_ratio <= 1
        ):
            raise ValueError("Invalid training parameter range")
        if self.ortho_method == "polar_express" and self.ns_steps not in (3, 4, 5):
            raise ValueError("Invalid Polar Express step count")

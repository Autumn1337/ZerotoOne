# Systems and profiling notes

Hardware baselines used for measurements below:

- **2×A800-SXM4-80GB NV8** (`sm_80`, 160 GB HBM2e total, 312 TFLOPS BF16/GPU, `T=4096`, BF16 compute + FP32 master/optimizer state).
- **RTX 4080 Laptop 12 GB** (`sm_89`, 99 KiB shared memory per SM, BF16).

All code paths live in `src/zerotoone/` with matching numerical-parity and distributed tests in `tests/`.

## 1. Wrapper nesting order: `FSDP2 -> Regional Compile -> Op-SAC -> Block`

- **Code**: [`src/zerotoone/train/activation.py`](../src/zerotoone/train/activation.py), [`src/zerotoone/train/parallel.py`](../src/zerotoone/train/parallel.py)
- **Symptom**: On `dense_1.58b` (DDP, 64K global batch), wrapping `torch.compile` inside eager selective activation checkpointing (SAC) dropped training throughput to **10.70% MFU**.
- **Root cause**: Eager SAC outside the compiled block pushed the `FlexAttention` call outside the compiled region. The attention dispatcher then fell back to the tiled PyTorch path instead of the compiled FlexAttention kernel.
- **Fix**: Enforce a strict four-layer nesting order from outside to inside:
  1. `FSDP2` hooks on module `__call__`
  2. Regional `torch.compile` on `block.forward`
  3. Non-reentrant operator-level SAC (`CheckpointPolicy.MUST_SAVE` for attention, `grouped_mm`, and large GEMMs where `x.numel() * out_dim >= 65536`; `PREFER_RECOMPUTE` for elementwise ops)
  4. `TransformerBlock` forward body
- **Result**: `dense_1.58b` jumped from **10.70% to 39.11% MFU (3.65×)** at `35.46 GiB` peak VRAM, and reaches **47.66% MFU (28,595 tok/s, 148.7 TFLOPS/GPU)** at 256K global batch without SAC.

## 2. Avoiding Dynamo `recompile_limit=8` across 32 blocks

- **Code**: [`src/zerotoone/train/activation.py`](../src/zerotoone/train/activation.py)
- **Symptom**: Wrapping each transformer block with `functools.partial(checkpoint, block.forward, ...)` caused TorchDynamo to hit the default `recompile_limit=8`, leaving layers 8 through 31 running in eager mode.
- **Root cause**: Each `partial` closure created a distinct callable bound to a different layer instance, so Dynamo guarded on instance identity and recompiled per layer until hitting the limit.
- **Fix**: Bind a single shared function `_ckpt_forward` onto each block with `types.MethodType` and dispatch to `type(self).forward`:

```python
def _ckpt_forward(self, *args, **kwargs):
	return checkpoint(
		type(self).forward, self, *args, use_reentrant=False, context_fn=ctx_fn, **kwargs
	)

for block in model.layers:
	block.forward = MethodType(_ckpt_forward, block)
```

- **Result**: All 32 layers share **2 compiled graphs** (one for local SWA layers, one for global attention layers) with zero `state_dict` key changes and clean FSDP2 hook preservation.

## 3. Graph-break-free Triton MoE kernels and SM80/SM89 tile dispatch

- **Code**: [`src/zerotoone/kernels/triton_ops/grouped_mm.py`](../src/zerotoone/kernels/triton_ops/grouped_mm.py), [`src/zerotoone/kernels/triton_ops/moe_permute.py`](../src/zerotoone/kernels/triton_ops/moe_permute.py)
- **Kernel design**:
  - Persistent dropless grouped GEMM launches one program per SM and walks expert tile ranges directly using device-side `ends` offsets, avoiding token padding waste (`padded_bmm` baseline ran at only `3,630 tok/s` on 2×A800).
  - Backward `dW = dY^T X` owns disjoint output tiles per program, avoiding atomic adds.
  - Dispatch and Triton combine run with **0 `cudaStreamSynchronize` / D2H transfers** verified in `torch.profiler` (`409 GB/s` / `4.65×` on A800, `272 GB/s` / `7.8×` on RTX 4080, `0.0` numerical diff against reference).
  - Shared-memory-aware tile dispatch prevents `sm_89` shared-memory overflow while keeping `sm_80` Tensor Cores fed:
    - **SM80 (A800, 163 KiB SMEM)**: `BM=64, BN=128, BK=64, stages=3, warps=8` -> `108.7–128.9 TFLOPS` (`40.5×`)
    - **SM89 (RTX 4080, 99 KiB SMEM)**: `BM=64, BN=64, BK=64, stages=2, warps=4` -> `31.1–35.7 TFLOPS` (`41.9×–47.2×`)
- **Compiler integration pitfall**: Calling the Triton kernels through a bare `torch.autograd.Function` caused graph breaks across MoE layers, capping `moe_5.14b_a0.91b` (64K batch, SAC + Compile) at **6,255 tok/s**.
- **Fix**: Register forward and backward kernels via `@torch.library.custom_op` (`zerotoone::grouped_mm`, `zerotoone::grouped_mm_bwd`, and `zerotoone::moe_combine`) with `register_fake` and `register_autograd`.
- **Result**: Throughput jumped from **6,255 to 22,510 tok/s (3.60×)** while peak VRAM dropped by **9.0 GiB**.

## 4. Hybrid Muon × FSDP2 `Shard(0)` on 5.14B MoE

- **Code**: [`src/zerotoone/optim/distributed.py`](../src/zerotoone/optim/distributed.py), [`src/zerotoone/optim/muon.py`](../src/zerotoone/optim/muon.py)
- **Memory-to-communication trade**: Hybrid Muon stores one FP32 momentum buffer instead of AdamW's two moments (`12 B/param` vs `16 B/param` total training state), saving **28.3 GiB** on `moe_5.14b_a0.91b` (`57.80 GiB` vs `86.12 GiB`). On 80 GB A800s, that headroom lets FSDP2 disable ZeRO-3 weight resharding (`reshard_after_backward=False`) across gradient accumulation micro-batches, jumping throughput from **5,600 to 15,440 tok/s (2.76×)** at `50.15 GiB` peak VRAM.
- **Exact distributed orthogonalization**:
  - Stacked 3D MoE expert weights `[E, ...]` under `Shard(0)` partition along whole experts, so ~90% of Muon parameters run batched Newton-Schulz / Polar Express locally with **zero communication**.
  - 2D matrices split across `Shard(0)` cannot be orthogonalized per-shard without corrupting polar factors; `orthogonalize_dtensor_direction` gathers full Nesterov updates when shard boundaries do not align with logical `gate_up` splits, orthogonalizes, and slices back.
- **Batch amortization**: Increasing global batch from `64K` to `256K` tokens reduced Muon step fraction from **17.25% to 5.26%** on `moe_5.14b_a0.91b` (reaching **25,291 tok/s, 24.95% MFU, 50.00 GiB**, a **6.97×** total gain over `padded_bmm`) and from **18.37% to 5.42%** on `dense_1.58b`.

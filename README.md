<p align="center">
  <img src="doc/assets/hero_banner.png" alt="ZerotoOne: From-scratch 2026 LLM stack in PyTorch and Triton" width="100%" />
</p>

<p align="center">
  <strong>English</strong> &nbsp;·&nbsp; <a href="README.zh-CN.md">简体中文</a>
  &nbsp;&nbsp;|&nbsp;&nbsp;
  <a href="#overview">Overview</a> &nbsp;·&nbsp;
  <a href="#experiments">Experiments</a> &nbsp;·&nbsp;
  <a href="#systems-benchmarks">Benchmarks</a> &nbsp;·&nbsp;
  <a href="#model-ladder">Models</a> &nbsp;·&nbsp;
  <a href="#quickstart">Quickstart</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12+-513260?style=flat-square" alt="Python 3.12+" />
  <img src="https://img.shields.io/badge/PyTorch%20%2B%20Triton-FSDP2%20%2F%20HSDP-705184?style=flat-square" alt="PyTorch and Triton" />
  <img src="https://img.shields.io/badge/License-MIT-6b646e?style=flat-square" alt="MIT License" />
</p>

---

## Overview

**ZerotoOne** is an end-to-end 2026-spec language modeling stack written from scratch in PyTorch and Triton. It trains the **Zero** base model series under tight compute and deploys locally inside a **12 GB RTX 4080 laptop GPU** (with Apple M5 edge cross-checks).

No GPT-2 simplifications and no black-box trainer wrappers. Every layer, including Byte-Level BPE tokenization, fine-grained MoE transformers, distributed Hybrid Muon, custom SM80/SM89 Triton kernels, packed-document data pipelines, SFT/DPO/GRPO post-training, and W4A16 local inference, lives in an auditable codebase backed by numerical-parity and distributed tests.

### Current status

All six engineering stages (`tokenizer`, `model`, `optim`, `kernels`, `train`, `data`, `eval`, `posttrain`, `rl`, `infer`) are implemented and verified across CPU/MPS, RTX 4080 (`sm_89`), and multi-GPU A800 (`sm_80`) suites (`299 passed` unit tests, `25 passed` 2-rank and 4-rank distributed tests, `ruff` clean). Completed empirical runs include Tokenizer v1 auditing, 8-run 151M IsoFLOP ablations (Battle 1A), and 8×A800 Dense vs MoE pilot pretraining (Battle 1B). All raw JSON outputs live in [`doc/experiments/`](doc/experiments/).

---

## Architecture

| Stage | Package | Core implementation |
| :--- | :--- | :--- |
| **1. Tokenizer** | `zerotoone.tokenizer` | Pure-Python Byte-Level BPE (`bpe_scratch.py`), Rust `tokenizers` trainer (`bpe_fast.py`), enforced single-digit splitting (`\p{N}`), 14 isolated control tokens, 4-gate release audit, BPB accounting |
| **2. Model** | `zerotoone.model` | FP32-reduced RMSNorm and QK-Norm, Pre/Peri-Norm, Gated-GQA, 3:1 ring-buffer SWA (`W=1024`) + global Partial RoPE, SwiGLU / ReLU², Value Residual, 3D stacked aux-loss-free DeepSeekMoE; isolated `frontier/` subpackage (Gated DeltaNet, DeepSeek MLA with matrix absorption, Sequential MTP, Looped Core) |
| **3. Optim & kernels** | `zerotoone.optim`<br>`zerotoone.kernels` | Distributed Hybrid Muon (NS5 / Polar Express / FSDP2 / HSDP), Fused AdamW, WSD schedule, ZClip, offline FP32 WSM; SM80/SM89 persistent dropless Triton grouped GEMM (+ optional CUTLASS), zero-D2H MoE dispatch/combine, chunked linear CE + Z-loss, `varlen -> FlexAttention -> tiled` attention |
| **4. Training & data** | `zerotoone.train`<br>`zerotoone.data`<br>`zerotoone.eval` | Single / DDP / FSDP2 / HSDP engine, `FSDP2 -> Regional Compile -> Op-SAC -> Block` wrapper order, atomic DCP resume, topology-safe cursor; quality filtering, MinHash dedup, 13-gram decontam, `uint32` shards, sequence packing with strict `doc_ids` masks; domain BPB, cloze, and needle-in-a-haystack eval |
| **5. Post-training & RL** | `zerotoone.posttrain`<br>`zerotoone.rl` | ChatML formatting with assistant-only loss masks, SFT, DPO, sandboxed Python tool execution, math/code verifiers, GRPO (RLVR), Never Give Up (NGU) hard-sample oversampling, test-time scaling (`pass@k`, majority vote, best-of-N) |
| **6. Local inference** | `zerotoone.infer` | KV-Cache generation engine, W4A16 / AWQ weight quantization (`W4A16Linear`, `W4A16MoEWrapper`, `QuantizedKVCache`), and zero-training `RelChol` pruning |

---

## Experiments

All machine-readable outputs are archived under [`doc/experiments/`](doc/experiments/).

### Battle 1B: 8×A800 Dense vs MoE pilot vs HuggingFace baselines

Matched ~24 GPU·h runs on `8×A800` (~1.35B valid tokens each, `0` skipped steps), evaluated on the exact same domain BPB, 6-task zero-shot (`arc_easy`, `arc_challenge`, `sciq`, `hellaswag`, `mmlu_val`, `ceval_zh`), and NIAH harness. Raw data: [`doc/experiments/battle1b_8xa800_leaderboard.json`](doc/experiments/battle1b_8xa800_leaderboard.json).

| Model | Tokens / Budget | 8×A800 tok/s (MFU) | Val BPB ↓ | 6-Task Raw / Norm ↑ | NIAH 4K BPB ↓ | NIAH 16K BPB ↓ (EM) | 4080 W4+128K KV |
| :--- | :--- | :--- | ---: | :---: | ---: | :---: | ---: |
| `dense_1.58b` (step 2540) | 1.32B · 23.96 GPU·h | 122,829 (49.16%) | 0.9332 | 34.99% / 34.63% | 0.2161 | 0.2060 (100%) | 2.97 GiB |
| **`moe_4.99b_a0.91b` (step 2640)** | **1.37B · 23.73 GPU·h** | **128,940 (30.17%)** | **0.9165** | **35.21% / 35.14%** | **0.0692** | **0.1107 (100%)** | **4.95 GiB** |
| `gpt2-xl` (HF baseline) | pretrained | — | 1.3537 | 38.59% / 38.20% | skipped | skipped | — |
| `pythia-1.4b` (HF baseline) | pretrained | — | 0.9451 | 40.60% / 40.31% | skipped | skipped | — |
| `pythia-2.8b` (HF baseline) | pretrained | — | 0.8941 | 41.80% / 42.71% | skipped | skipped | — |
| `qwen2.5-0.5b` (HF baseline) | pretrained | — | 0.7454 | 43.19% / 43.32% | 0.0715 | 0.0727 (100%) | — |
| `qwen2.5-1.5b` (HF baseline) | pretrained | — | 0.6548 | 52.31% / 54.49% | 0.0878 | 0.2023 (100%) | — |

At matched wall-clock cost (`2.97 h` vs `3.00 h`), `moe_4.99b_a0.91b` runs 5.0% faster in tokens per second (`11.14` vs `10.61 B tok/day`), lowers validation BPB across all 5 domains (`-0.0167` overall), achieves `100%` NIAH exact match out to YaRN 16K with lower Needle BPB than `qwen2.5-1.5b` (`0.1107` vs `0.2023`), and still leaves `7.05 GiB` of free VRAM on a 12 GiB RTX 4080 at 128K context.

### Battle 1A: 151M IsoFLOP ablations (8 runs × 2B tokens)

2×2×2 factorial sweep (`data` × `partial_rope` × `seed ∈ {42, 2026}`, `7,600` steps and `1.99B` valid tokens per run, `0` skipped steps, `max_attn_logit <= 24.9`). Values are means across both seeds. Raw data: [`doc/experiments/battle1a_150m_ablations.json`](doc/experiments/battle1a_150m_ablations.json).

| Data recipe | Partial RoPE | Mean tok/s (MFU) | Base Val BPB ↓ | HD Val BPB ↓ | Sym Val BPB ↓ | 6-Task Gold BPB ↓ | YaRN 16K NIAH ↓ (EM) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| `baseline` | `prop25` | 211,500 (34.27%) | 1.0674 | 1.0533 | 1.0604 | 1.7713 | 0.5278 (100%) |
| `baseline` | `trunc50` | 211,557 (34.28%) | 1.0664 | 1.0522 | 1.0593 | 1.7781 | 0.3472 (100%) |
| `high_density` | `prop25` | 218,913 (34.94%) | 1.1654 | 0.9438 | 1.0546 | 1.7587 | 0.3648 (100%) |
| `high_density` | `trunc50` | 218,522 (34.88%) | 1.1637 | 0.9422 | 1.0530 | 1.7532 | 0.4579 (100%) |

### Tokenizer v1 release audit

Trained on `1.60 GB` (`439,322` docs across code, English, math, and Chinese) in `564.3 s` to exact `65,536` vocab (`14` isolated control tokens, `128`-aligned). Passed `8/8` release gates (`14/14` byte-exact roundtrips, `0` unreachable valid UTF-8 tokens, strict single-digit invariance): **`5.41 B/tok`** English, **`4.64 B/tok`** Chinese (`1.55 chars/tok`), **`2.91 B/tok`** Python, **`3.82 B/tok`** overall, golden SHA-256 `f55ef700488a58cb`. Raw data: [`audit_report.json`](doc/experiments/tokenizer_v1/audit_report.json), [`tokenizer_config.json`](doc/experiments/tokenizer_v1/tokenizer_config.json), [`golden_vectors.json`](doc/experiments/tokenizer_v1/golden_vectors.json).

---

## Systems benchmarks

<p align="center">
  <img src="doc/assets/benchmarks_2xa800.png" alt="Verified 2xA800-SXM4 NV8 Throughput Ladders" width="100%" />
</p>

### 2×A800-SXM4-80GB NV8 (`sm_80`, BF16, `T = 4096`, 312 TFLOPS/GPU peak)

Raw measurements and kernel telemetry: [`doc/experiments/systems_benchmarks.json`](doc/experiments/systems_benchmarks.json).

| Preset & configuration | Throughput (tok/s) | TFLOPS / GPU | MFU | Opt % | Peak VRAM |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `dense_1.58b` · DDP AdamW (eager, 64K) | 20,641 | 107.3 | 34.40% | 0.91% | 63.14 GiB |
| `dense_1.58b` · DDP Hybrid Muon (eager, 64K) | 17,950 | 93.3 | 29.92% | 13.58% | 57.77 GiB |
| `dense_1.58b` · DDP Hybrid Muon + Compile (64K) | 24,314 | 126.4 | 40.52% | 18.37% | 45.17 GiB |
| `dense_1.58b` · DDP Hybrid Muon + SAC + Compile (64K) | 23,466 | 122.0 | 39.11% | 17.77% | 35.46 GiB |
| **`dense_1.58b` · DDP Hybrid Muon + Compile (256K)** | **28,595** | **148.7** | **47.66%** | **5.42%** | **45.17 GiB** |
| `moe_5.14b_a0.91b` · FSDP2 `padded_bmm` (eager, 64K) | 3,630 | 11.2 | 3.58% | 3.01% | 58.83 GiB |
| `moe_5.14b_a0.91b` · FSDP2 Triton `reshard=True` (64K) | 5,600 | 17.2 | 5.52% | 4.54% | 50.33 GiB |
| `moe_5.14b_a0.91b` · FSDP2 Triton `reshard=False` (64K) | 15,440 | 47.5 | 15.23% | 12.58% | 50.15 GiB |
| `moe_5.14b_a0.91b` · FSDP2 Triton + Compile (64K) | 20,743 | 63.8 | 20.46% | 17.25% | 50.01 GiB |
| `moe_5.14b_a0.91b` · FSDP2 Triton + SAC + Compile (64K) | 22,510 | 69.3 | 22.21% | 18.45% | 59.84 GiB |
| **`moe_5.14b_a0.91b` · FSDP2 Triton + Compile (256K)** | **25,291** | **77.8** | **24.95%** | **5.26%** | **50.00 GiB** |

> For 8-GPU node scaling (`8×A800`, HSDP/FSDP2 + Triton vs CUTLASS grouped GEMM), run [`scripts/bench_8xa800_max_mfu.py`](scripts/bench_8xa800_max_mfu.py).

### Kernels & profiler takeaways

- **Persistent dropless Triton grouped GEMM** ([`grouped_mm.py`](src/zerotoone/kernels/triton_ops/grouped_mm.py)): `108.7–128.9 TFLOPS` (`40.5×`) on A800 (`64×128×64`, 3 stages, 8 warps); `31.1–35.7 TFLOPS` (`41.9×–47.2×`) on RTX 4080 Laptop (`64×64×64`, 2 stages, 4 warps).
- **Zero-D2H MoE dispatch & Triton combine** ([`moe_permute.py`](src/zerotoone/kernels/triton_ops/moe_permute.py)): `409 GB/s` (`4.65×`) on A800, `272 GB/s` (`7.8×`) on RTX 4080, `0.0` numerical diff, and `0` `cudaStreamSynchronize` calls in `torch.profiler`.
- **RTX 4080 Laptop 12 GB (`sm_89`)**: `ablation_150m` reaches `33,400 tok/s` (`5.92 GiB`) with Hybrid Muon + Compile and `32,574 tok/s` (`4.40 GiB`) with Op-SAC (`108/108` CUDA/Triton tests passed).
- **Four measured bottlenecks fixed in code** ([`systems_benchmarks.json`](doc/experiments/systems_benchmarks.json)):
  1. Enforcing `FSDP2 -> Regional Compile -> Op-SAC -> Block` kept FlexAttention inside the compiled region (`10.70% -> 39.11% MFU`, `3.65×`).
  2. Binding one `MethodType` wrapper calling `type(self).forward` ([`activation.py`](src/zerotoone/train/activation.py)) avoided Dynamo `recompile_limit=8`, collapsing 32 blocks into 2 shared graphs with `0` `state_dict` key changes.
  3. Registering Triton MoE kernels with `@torch.library.custom_op` instead of bare `autograd.Function` raised 5.14B MoE from `6,255` to `22,510 tok/s` (`3.60×`) and saved `9.0 GiB` VRAM.
  4. Hybrid Muon saved `28.32 GiB` of optimizer state on 5.14B MoE (`57.80` vs `86.12 GiB`), enabling `reshard_after_backward=False` (`5,600 -> 15,440 tok/s`, `2.76×`), while stacked 3D experts `[E, ...]` run ~90% of Newton-Schulz locally with zero communication ([`distributed.py`](src/zerotoone/optim/distributed.py)).

---

## Model ladder

All presets share `vocab_size = 65,536`, `head_dim = 128`, QK-Norm, Headwise Gated-GQA, and 3:1 Local SWA (`W = 1024`, RoPE `10K`) to Global (`Partial RoPE`, `1M`). Counts come directly from `zerotoone.model.accounting.summarize_config`:

| Config | Total | Active | `D` | `L` | `H / H_kv` | FFN / MoE | Role |
| :--- | ---: | ---: | ---: | ---: | :---: | :--- | :--- |
| [`tiny_debug.json`](configs/tiny_debug.json) | 19.93M | 19.93M | 256 | 4 | 4 / 2 | SwiGLU | Unit & smoke tests |
| [`ablation_150m.json`](configs/ablation_150m.json) | 151.10M | 151.10M | 768 | 16 | 6 / 2 | SwiGLU | IsoFLOP ablations |
| [`dense_1.58b.json`](configs/dense_1.58b.json) | 1.578B | 1.578B | 2048 | 32 | 16 / 4 | SwiGLU (`5632`) | Dense baseline |
| [`flagship_moe_4.6b_a0.91b.json`](configs/flagship_moe_4.6b_a0.91b.json) | 4.603B | 0.908B | 1536 | 32 | 12 / 4 | 40 routed (top-4, `768`) + 1 shared (`1024`), 3 dense first layers | Flagship hybrid-first MoE |
| [`moe_4.99b_a0.91b.json`](configs/moe_4.99b_a0.91b.json) | 4.985B | 0.909B | 1536 | 32 | 12 / 4 | 40 routed (top-4, `768`) + 1 shared (`1024`) | Coarser MoE variant |
| [`moe_5.14b_a0.91b.json`](configs/moe_5.14b_a0.91b.json) | 5.137B | 0.910B | 1536 | 32 | 12 / 4 | 60 routed (top-4, `512`) + 1 shared (`2048`) | Fine-grained MoE |
| [`dense_2.93b.json`](configs/dense_2.93b.json) | 2.934B | 2.934B | 3072 | 28 | 24 / 4 | SwiGLU (`8192`) | Dense ceiling for 12 GB W4 |

---

## Repository layout

```text
ZerotoOne/
├── configs/                                  # Seven declarative JSON model presets (19.9M -> 5.14B MoE)
├── doc/
│   ├── assets/                               # README figures (hero_banner.png, benchmarks_2xa800.png)
│   └── experiments/                          # Structured experiment outputs (JSON only)
│       ├── battle1a_150m_ablations.json      # 8x 151M IsoFLOP ablation runs (2B tokens each)
│       ├── battle1b_8xa800_leaderboard.json  # 8xA800 Dense vs MoE pilot + 5 HF baselines
│       ├── systems_benchmarks.json           # 2xA800 NV8, SM80/SM89 kernels, RTX 4080, profiler deltas
│       └── tokenizer_v1/                     # Tokenizer v1 config, 4-gate audit report, golden vectors
├── scripts/                                  # CLI entrypoints: tokenizer, shards, train, SFT/DPO/GRPO, eval, benchmarks
├── src/zerotoone/
│   ├── tokenizer/                            # Byte-Level BPE (scratch + Rust), 4-gate audit, BPB
│   ├── model/                                # 2026 transformer core + frontier/ (GDN, MLA, MTP, Looped)
│   ├── optim/                                # Distributed Hybrid Muon, WSD, ZClip, offline WSM
│   ├── kernels/                              # SM80/SM89 Triton grouped GEMM, MoE combine, chunked CE, FlexAttn
│   ├── train/                                # Single/DDP/FSDP2/HSDP engine, Op-SAC, Regional Compile, atomic DCP
│   ├── data/                                 # Filtering, MinHash dedup, 13-gram decontam, uint32 sequence packing
│   ├── eval/                                 # Domain BPB, cloze, and long-context needle eval
│   ├── posttrain/                            # ChatML template, SFT, DPO, Python sandbox, verifiers
│   ├── rl/                                   # GRPO (RLVR), NGU adaptive sampling, rollouts, test-time compute
│   └── infer/                                # Local KV-Cache engine, W4A16/AWQ quantization, RelChol pruning
└── tests/                                    # Unit, numerical parity, CUDA/Triton, and torchrun distributed tests
```

---

## Quickstart

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/).

```bash
# Install dependencies
uv sync --extra tokenizer --extra train --extra dev

# Run unit tests and linter
uv run pytest --ignore=tests/distributed
uv run ruff check src tests scripts

# Run distributed tests (gloo on CPU, nccl on multi-GPU)
uv run torchrun --standalone --nproc_per_node=2 -m pytest tests/distributed

# Train and audit a 65,536-vocab Byte-Level BPE tokenizer
uv run python scripts/train_tokenizer.py --help

# Benchmark Triton kernels vs PyTorch reference (CUDA)
uv run python scripts/benchmark_kernels.py --device cuda

# Benchmark 8xA800 FSDP2/HSDP throughput and Triton vs CUTLASS grouped GEMM
uv run torchrun --standalone --nproc_per_node=8 scripts/bench_8xa800_max_mfu.py --output mfu.json

# Benchmark W4A16 local inference on a consumer GPU
uv run python scripts/bench_local_infer.py --help
```

---

## License

Released under the [MIT License](LICENSE). Built by [Hewen Gao](https://github.com/Autumn1337).

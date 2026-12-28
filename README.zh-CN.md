<p align="center">
  <img src="doc/assets/hero_banner.png" alt="ZerotoOne：基于 PyTorch 与 Triton 从零构建的 2026 现代大模型工程栈" width="100%" />
</p>

<p align="center">
  <a href="README.md">English</a> &nbsp;·&nbsp; <strong>简体中文</strong>
  &nbsp;&nbsp;|&nbsp;&nbsp;
  <a href="#项目概览">项目概览</a> &nbsp;·&nbsp;
  <a href="#实验数据">实验数据</a> &nbsp;·&nbsp;
  <a href="#系统基准">系统基准</a> &nbsp;·&nbsp;
  <a href="#模型尺梯">模型尺梯</a> &nbsp;·&nbsp;
  <a href="#快速开始">快速开始</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12+-513260?style=flat-square" alt="Python 3.12+" />
  <img src="https://img.shields.io/badge/PyTorch%20%2B%20Triton-FSDP2%20%2F%20HSDP-705184?style=flat-square" alt="PyTorch and Triton" />
  <img src="https://img.shields.io/badge/License-MIT-6b646e?style=flat-square" alt="MIT License" />
</p>

---

## 项目概览

**ZerotoOne** 是一套基于 PyTorch 与 Triton 从零构建的 2026 标准大语言模型工程栈，面向受限算力训练 **Zero** 基座模型系列，并以 **12 GB RTX 4080 笔记本显卡**的本地量化部署为硬件红线（辅以 Apple M5 端侧交叉验证）。

项目不做 GPT-2 教学简化，也不依赖黑盒训练框架。字节级 BPE 分词器、现代稠密与细粒度 MoE 架构、分布式 Hybrid Muon 优化器、SM80/SM89 手写 Triton 算子、文档打包数据管线、SFT / DPO / GRPO 后训练与 W4A16 本地推理引擎全部保持简洁、可审计，并配有数值等价与分布式测试。

### 当前进度

全部六大工程阶段（`tokenizer`、`model`、`optim`、`kernels`、`train`、`data`、`eval`、`posttrain`、`rl`、`infer`）已完成实现，并通过 CPU/MPS、单卡 RTX 4080（`sm_89`）与多卡 A800（`sm_80`）验证（单元测试 `299 passed`，2 卡与 4 卡分布式测试 `25 passed`，`ruff` 零警告）。已完成实测包括 Tokenizer v1 出厂审计、Battle 1A（8 组 151M 2B-token 消融）与 Battle 1B（8×A800 Dense vs MoE 试点预训练）。所有原始实验 JSON 归档于 [`doc/experiments/`](doc/experiments/)。

---

## 系统架构

| 阶段 | 核心子包 | 实现内容 |
| :--- | :--- | :--- |
| **1. 分词器** | `zerotoone.tokenizer` | 纯 Python 字节级 BPE（`bpe_scratch.py`）、Rust `tokenizers` 生产封装（`bpe_fast.py`）、强制单数字切分（`\p{N}`）、14 个隔离控制符、4 项出厂审计闸门与 BPB 换算 |
| **2. 核心架构** | `zerotoone.model` | FP32 归约 RMSNorm 与 QK-Norm、Pre/Peri-Norm、Gated-GQA、3:1 环形缓存 SWA（`W=1024`）+ 全局 Partial RoPE、SwiGLU / ReLU²、Value Residual、3D 堆叠无辅助损失 DeepSeekMoE；零耦合 `frontier/` 实验子包（Gated DeltaNet、带矩阵吸收的 DeepSeek MLA、Sequential MTP、Looped Core） |
| **3. 优化器与算子** | `zerotoone.optim`<br>`zerotoone.kernels` | 分布式 Hybrid Muon（NS5 / Polar Express / FSDP2 / HSDP）、Fused AdamW、WSD 调度、ZClip 与离线 FP32 WSM；SM80/SM89 Persistent Dropless Triton Grouped GEMM（支持可选 CUTLASS）、零 D2H 同步 MoE Dispatch/Combine、分块在线 Linear CE + Z-Loss、`varlen -> FlexAttention -> tiled` 注意力后端 |
| **4. 训练与数据** | `zerotoone.train`<br>`zerotoone.data`<br>`zerotoone.eval` | 单卡 / DDP / FSDP2 / HSDP 训练引擎、`FSDP2 -> Regional Compile -> Op-SAC -> Block` 嵌套顺序、原子 DCP 断点续训与拓扑无关游标；语料清洗、MinHash 去重、13-gram 去污染、`uint32` 分片与带严格 `doc_ids` 掩码的 Sequence Packing；分域 BPB、Cloze 与长上下文大海捞针评测 |
| **5. 后训练与 RL** | `zerotoone.posttrain`<br>`zerotoone.rl` | ChatML 模板与 Assistant-only Loss Mask、SFT、DPO、Python 沙箱工具执行、数学/代码可验证奖励器、GRPO（RLVR）、Never Give Up（NGU）难题扩采样、推理时计算扩展（`pass@k`、多数投票、Best-of-N） |
| **6. 本地推理** | `zerotoone.infer` | 本地 KV-Cache 推理引擎、W4A16 / AWQ 权重量化（`W4A16Linear`、`W4A16MoEWrapper`、`QuantizedKVCache`）与零训练 `RelChol` 剪枝 |

---

## 实验数据

全部机器可读实验输出统一保存在 [`doc/experiments/`](doc/experiments/)。

### Battle 1B：8×A800 Dense vs MoE 试点与开源基线对比

在 `8×A800` 上以相同 ~24 GPU·h 预算（各约 1.35B 有效 token，`0` 跳过步）完成 Dense 与 MoE 对决，并与 5 个开源基线在同一套分域 BPB、6 项零样本（`arc_easy`、`arc_challenge`、`sciq`、`hellaswag`、`mmlu_val`、`ceval_zh`）及 NIAH 评测体系下对齐。原始数据：[`doc/experiments/battle1b_8xa800_leaderboard.json`](doc/experiments/battle1b_8xa800_leaderboard.json)。

| 模型 | Token / 算力预算 | 8×A800 吞吐 (MFU) | 验证 BPB ↓ | 六项零样本 Raw / Norm ↑ | NIAH 4K BPB ↓ | NIAH 16K BPB ↓ (EM) | 4080 W4+128K KV |
| :--- | :--- | :--- | ---: | :---: | ---: | :---: | ---: |
| `dense_1.58b` (step 2540) | 1.32B · 23.96 GPU·h | 122,829 (49.16%) | 0.9332 | 34.99% / 34.63% | 0.2161 | 0.2060 (100%) | 2.97 GiB |
| **`moe_4.99b_a0.91b` (step 2640)** | **1.37B · 23.73 GPU·h** | **128,940 (30.17%)** | **0.9165** | **35.21% / 35.14%** | **0.0692** | **0.1107 (100%)** | **4.95 GiB** |
| `gpt2-xl`（HF 基线） | 预训练开源权重 | — | 1.3537 | 38.59% / 38.20% | 超窗跳过 | 超窗跳过 | — |
| `pythia-1.4b`（HF 基线） | 预训练开源权重 | — | 0.9451 | 40.60% / 40.31% | 超窗跳过 | 超窗跳过 | — |
| `pythia-2.8b`（HF 基线） | 预训练开源权重 | — | 0.8941 | 41.80% / 42.71% | 超窗跳过 | 超窗跳过 | — |
| `qwen2.5-0.5b`（HF 基线） | 预训练开源权重 | — | 0.7454 | 43.19% / 43.32% | 0.0715 | 0.0727 (100%) | — |
| `qwen2.5-1.5b`（HF 基线） | 预训练开源权重 | — | 0.6548 | 52.31% / 54.49% | 0.0878 | 0.2023 (100%) | — |

在相同墙钟时间（`2.97 h` vs `3.00 h`）下，`moe_4.99b_a0.91b` 吞吐高出 5.0%（`11.14` vs `10.61 B tok/day`），5 个验证域 BPB 全面领先（总计 `-0.0167`），YaRN 外推至 16K 保持 `100%` 精确匹配且 Needle BPB 优于 `qwen2.5-1.5b`（`0.1107` vs `0.2023`），在 12 GiB RTX 4080 上开启 W4A16 + 128K KV 仍留有 `7.05 GiB` 余量。

### Battle 1A：151M IsoFLOP 科学消融（8 组 × 2B Tokens）

2×2×2 因子设计（`数据配方` × `Partial RoPE` × `seed ∈ {42, 2026}`，每组 `7,600` 步 / `1.99B` 有效 token，`0` 跳过步，`max_attn_logit <= 24.9`），下表为双随机种子均值。原始数据：[`doc/experiments/battle1a_150m_ablations.json`](doc/experiments/battle1a_150m_ablations.json)。

| 数据配方 | Partial RoPE | 平均吞吐 (MFU) | Base Val BPB ↓ | HD Val BPB ↓ | 对称 Val BPB ↓ | 六项 Gold BPB ↓ | YaRN 16K NIAH ↓ (EM) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| `baseline` | `prop25` | 211,500 (34.27%) | 1.0674 | 1.0533 | 1.0604 | 1.7713 | 0.5278 (100%) |
| `baseline` | `trunc50` | 211,557 (34.28%) | 1.0664 | 1.0522 | 1.0593 | 1.7781 | 0.3472 (100%) |
| `high_density` | `prop25` | 218,913 (34.94%) | 1.1654 | 0.9438 | 1.0546 | 1.7587 | 0.3648 (100%) |
| `high_density` | `trunc50` | 218,522 (34.88%) | 1.1637 | 0.9422 | 1.0530 | 1.7532 | 0.4579 (100%) |

### Tokenizer v1 出厂审计

在 `1.60 GB`（`439,322` 条覆盖代码、英文、数学、中文的文档）上耗时 `564.3 s` 训练至精确 `65,536` 词表（`14` 个隔离控制符，`128` 对齐），`8/8` 放行闸门全过（`14/14` 无损往返、`0` 不可达合法 UTF-8 token、严格单数字不变性）：英文 **`5.41 B/tok`**、中文 **`4.64 B/tok`**（`1.55 字/tok`）、Python **`2.91 B/tok`**、综合 **`3.82 B/tok`**，黄金指纹 SHA-256 `f55ef700488a58cb`。原始数据：[`audit_report.json`](doc/experiments/tokenizer_v1/audit_report.json)、[`tokenizer_config.json`](doc/experiments/tokenizer_v1/tokenizer_config.json)、[`golden_vectors.json`](doc/experiments/tokenizer_v1/golden_vectors.json)。

---

## 系统基准

<p align="center">
  <img src="doc/assets/benchmarks_2xa800.png" alt="双 A800-SXM4 NV8 吞吐优化阶梯实测图" width="100%" />
</p>

### 2×A800-SXM4-80GB NV8（`sm_80` · BF16 · `T = 4096` · 单卡峰值 312 TFLOPS）

完整硬件基准与 Profiler 实测数据：[`doc/experiments/systems_benchmarks.json`](doc/experiments/systems_benchmarks.json)。

| 模型预设与配置 | 吞吐 (tok/s) | TFLOPS / GPU | MFU | 优化器占比 | 峰值显存 |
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

> 单机 8 卡扩展基准（`8×A800` HSDP/FSDP2 与 Triton / CUTLASS Grouped GEMM 对比）见 [`scripts/bench_8xa800_max_mfu.py`](scripts/bench_8xa800_max_mfu.py)。

### 算子实测与 Profiler 关键修复

- **手写 Persistent Dropless Triton Grouped GEMM**（[`grouped_mm.py`](src/zerotoone/kernels/triton_ops/grouped_mm.py)）：A800 达 `108.7–128.9 TFLOPS`（`40.5×`，`64×128×64`、3 级流水、8 Warps）；RTX 4080 Laptop 达 `31.1–35.7 TFLOPS`（`41.9×–47.2×`，`64×64×64`、2 级流水、4 Warps）。
- **零 D2H 同步 MoE Dispatch 与 Triton Combine**（[`moe_permute.py`](src/zerotoone/kernels/triton_ops/moe_permute.py)）：A800 达 `409 GB/s`（`4.65×`），RTX 4080 达 `272 GB/s`（`7.8×`），数值误差 `0.0`，`torch.profiler` 实测 `0` 次 `cudaStreamSynchronize`。
- **RTX 4080 Laptop 12 GB（`sm_89`）**：`ablation_150m` 开启 Hybrid Muon + Compile 达 `33,400 tok/s`（`5.92 GiB`），叠加 Op-SAC 达 `32,574 tok/s`（`4.40 GiB`），`108/108` 项 CUDA/Triton 单测全过。
- **四项代码已固化的 Profiler 瓶颈修复**（[`systems_benchmarks.json`](doc/experiments/systems_benchmarks.json)）：
  1. 严格锁定 `FSDP2 -> Regional Compile -> Op-SAC -> Block` 嵌套顺序，避免 FlexAttention 回退慢速路径（`10.70% -> 39.11% MFU`，`3.65×`）。
  2. 通过 `MethodType` 绑定统一包装器调用 `type(self).forward`（[`activation.py`](src/zerotoone/train/activation.py)），规避 Dynamo `recompile_limit=8`，将 32 层收束为 2 张共享编译图且 `0` 项 `state_dict` 键名漂移。
  3. 用 `@torch.library.custom_op` 替代裸 `autograd.Function` 注册 Triton MoE 算子，5.14B MoE 从 `6,255` 提升至 `22,510 tok/s`（`3.60×`），峰值显存降 `9.0 GiB`。
  4. Hybrid Muon 在 5.14B MoE 上省下 `28.32 GiB` 优化器状态（`57.80` vs `86.12 GiB`），解锁 `reshard_after_backward=False`（`5,600 -> 15,440 tok/s`，`2.76×`）；3D 堆叠专家 `[E, ...]` 约 90% 参数零通信本地完成 Newton-Schulz 正交化（[`distributed.py`](src/zerotoone/optim/distributed.py)）。

---

## 模型尺梯

全部预设统一采用 `vocab_size = 65,536`、`head_dim = 128`、QK-Norm、Headwise Gated-GQA 与 3:1 局部 SWA（`W = 1024`，RoPE `10K`）+ 全局 Partial RoPE（`1M`）。参数量由 `zerotoone.model.accounting.summarize_config` 精确计算：

| 配置文件 | 总参数 | 激活参数 | `D` | `L` | `H / H_kv` | FFN / MoE 结构 | 角色 |
| :--- | ---: | ---: | ---: | ---: | :---: | :--- | :--- |
| [`tiny_debug.json`](configs/tiny_debug.json) | 19.93M | 19.93M | 256 | 4 | 4 / 2 | SwiGLU | 单元测试与冒烟验证 |
| [`ablation_150m.json`](configs/ablation_150m.json) | 151.10M | 151.10M | 768 | 16 | 6 / 2 | SwiGLU | IsoFLOP 科学消融 |
| [`dense_1.58b.json`](configs/dense_1.58b.json) | 1.578B | 1.578B | 2048 | 32 | 16 / 4 | SwiGLU (`5632`) | 稠密基线 |
| [`flagship_moe_4.6b_a0.91b.json`](configs/flagship_moe_4.6b_a0.91b.json) | 4.603B | 0.908B | 1536 | 32 | 12 / 4 | 40 路由 (top-4, `768`) + 1 共享 (`1024`)，前 3 层稠密 | 旗舰混合首层 MoE |
| [`moe_4.99b_a0.91b.json`](configs/moe_4.99b_a0.91b.json) | 4.985B | 0.909B | 1536 | 32 | 12 / 4 | 40 路由 (top-4, `768`) + 1 共享 (`1024`) | 较粗粒度 MoE 变体 |
| [`moe_5.14b_a0.91b.json`](configs/moe_5.14b_a0.91b.json) | 5.137B | 0.910B | 1536 | 32 | 12 / 4 | 60 路由 (top-4, `512`) + 1 共享 (`2048`) | 细粒度 MoE |
| [`dense_2.93b.json`](configs/dense_2.93b.json) | 2.934B | 2.934B | 3072 | 28 | 24 / 4 | SwiGLU (`8192`) | 12 GB W4 稠密上限 |

---

## 目录结构

```text
ZerotoOne/
├── configs/                                  # 7 档声明式 JSON 模型预设（19.9M -> 5.14B MoE）
├── doc/
│   ├── assets/                               # README 配图（hero_banner.png、benchmarks_2xa800.png）
│   └── experiments/                          # 结构化实验原始数据（纯 JSON）
│       ├── battle1a_150m_ablations.json      # 8 组 151M IsoFLOP 消融（每组 2B tokens）
│       ├── battle1b_8xa800_leaderboard.json  # 8xA800 Dense vs MoE 试点 + 5 项开源基线评测
│       ├── systems_benchmarks.json           # 2xA800 NV8、SM80/SM89 算子、RTX 4080 与 Profiler 数据
│       └── tokenizer_v1/                     # Tokenizer v1 配置、4 项出厂审计与黄金向量
├── scripts/                                  # 命令行入口：分词、分片、预训练、SFT/DPO/GRPO、评测与基准压测
├── src/zerotoone/
│   ├── tokenizer/                            # 字节级 BPE（纯 Python + Rust）、4 项审计与 BPB
│   ├── model/                                # 2026 核心架构 + frontier/（GDN、MLA、MTP、Looped）
│   ├── optim/                                # 分布式 Hybrid Muon、WSD、ZClip 与离线 WSM
│   ├── kernels/                              # SM80/SM89 Triton Grouped GEMM、MoE Combine、Chunked CE、FlexAttn
│   ├── train/                                # 单卡/DDP/FSDP2/HSDP 引擎、Op-SAC、区域编译与原子 DCP 续训
│   ├── data/                                 # 语料过滤、MinHash 去重、13-gram 去污染与 uint32 文档打包
│   ├── eval/                                 # 分域 BPB、Cloze 与长上下文大海捞针评测
│   ├── posttrain/                            # ChatML 模板、SFT、DPO、Python 沙箱与奖励验证器
│   ├── rl/                                   # GRPO（RLVR）、NGU 难题扩采样、Rollout 与推理时计算扩展
│   └── infer/                                # 本地 KV-Cache 推理、W4A16/AWQ 量化与 RelChol 剪枝
└── tests/                                    # 单元测试、数值等价、CUDA/Triton 与 torchrun 分布式测试
```

---

## 快速开始

环境要求：Python 3.12+ 与 [`uv`](https://docs.astral.sh/uv/)。

```bash
# 安装分词、训练与开发依赖
uv sync --extra tokenizer --extra train --extra dev

# 运行本地单元测试与代码检查
uv run pytest --ignore=tests/distributed
uv run ruff check src tests scripts

# 运行多进程分布式测试（CPU 走 gloo，多卡 GPU 走 nccl）
uv run torchrun --standalone --nproc_per_node=2 -m pytest tests/distributed

# 训练并审计 65,536 词表字节级 BPE 分词器
uv run python scripts/train_tokenizer.py --help

# 对比手写 Triton 算子与 PyTorch 参考实现（CUDA）
uv run python scripts/benchmark_kernels.py --device cuda

# 8xA800 FSDP2/HSDP 吞吐与 Triton / CUTLASS Grouped GEMM 压测
uv run torchrun --standalone --nproc_per_node=8 scripts/bench_8xa800_max_mfu.py --output mfu.json

# 消费级显卡 W4A16 本地推理基准测试
uv run python scripts/bench_local_infer.py --help
```

---

## 开源协议

基于 [MIT License](LICENSE) 开源。作者：[Hewen Gao](https://github.com/Autumn1337)。

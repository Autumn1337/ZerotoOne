<p align="center">
  <img src="doc/assets/hero_banner.png" alt="ZerotoOne：基于 PyTorch 与 Triton 从零构建的 2026 现代大模型工程栈" width="100%" />
</p>

<p align="center">
  <a href="README.md">English</a> &nbsp;·&nbsp; <strong>简体中文</strong>
  &nbsp;&nbsp;|&nbsp;&nbsp;
  <a href="#项目概览">项目概览</a> &nbsp;·&nbsp;
  <a href="#实测基准">实测基准</a> &nbsp;·&nbsp;
  <a href="#模型尺梯">模型尺梯</a> &nbsp;·&nbsp;
  <a href="doc/PROFILING_NOTES.md">系统排障笔记</a> &nbsp;·&nbsp;
  <a href="#快速开始">快速开始</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12+-513260?style=flat-square" alt="Python 3.12+" />
  <img src="https://img.shields.io/badge/PyTorch%20%2B%20Triton-FSDP2%20%2F%20HSDP-705184?style=flat-square" alt="PyTorch and Triton" />
  <img src="https://img.shields.io/badge/License-MIT-6b646e?style=flat-square" alt="MIT License" />
</p>

---

## 项目概览

**ZerotoOne** 是一套基于 PyTorch 与 Triton 从零构建的 2026 标准大语言模型完整工程栈，面向有限算力集群训练 **Zero** 基座模型系列，并以 **12 GB RTX 4080 笔记本显卡**的本地量化部署为最终硬件红线（辅以 Apple M5 端侧交叉验证）。

项目不做 GPT-2 教学简化，也不依赖黑盒训练框架。从字节级 BPE 分词器、现代稠密与细粒度 MoE 架构、分布式 Hybrid Muon 优化器、SM80/SM89 手写 Triton 融合算子、文档打包数据管线，到 SFT / DPO / GRPO 后训练与 W4A16 本地推理引擎，每一条代码路径都保持简洁、可审计，并配有严格的数值等价与分布式测试。

### 当前进度

全部六大工程阶段（`tokenizer`、`model`、`optim`、`kernels`、`train`、`data`、`eval`、`posttrain`、`rl`、`infer`）均已完成实现，并通过了 CPU/MPS、单卡 RTX 4080（`sm_89`）与多卡 A800（`sm_80`）验收（本地单元测试 `299 passed`，`ruff` 零警告）。下一阶段将在 `8×A800` 上启动 **Zero** 正式预训练与科学消融。

---

## 系统架构

| 阶段 | 核心子包 | 实现内容 |
| :--- | :--- | :--- |
| **1. 分词器** | `zerotoone.tokenizer` | 纯 Python 字节级 BPE（`bpe_scratch.py`）、Rust `tokenizers` 生产封装（`bpe_fast.py`）、强制单数字切分（`\p{N}`）、14 个隔离控制符、4 项出厂审计闸门与 BPB 换算 |
| **2. 核心架构** | `zerotoone.model` | FP32 归约 RMSNorm 与 QK-Norm、Pre/Peri-Norm、Gated-GQA、3:1 环形缓存 SWA（`W=1024`）+ 全局 Partial RoPE、SwiGLU / ReLU²、Value Residual、3D 堆叠无辅助损失 DeepSeekMoE；零耦合 `frontier/` 实验子包（Gated DeltaNet、带矩阵吸收的 DeepSeek MLA、Sequential MTP、Looped Core） |
| **3. 优化器与算子** | `zerotoone.optim`<br>`zerotoone.kernels` | 分布式 Hybrid Muon（NS5 / Polar Express / FSDP2 / HSDP）、Fused AdamW、WSD 调度、ZClip 与离线 FP32 WSM；SM80/SM89 Persistent Dropless Triton Grouped GEMM（支持可选 CUTLASS）、零 D2H 同步 MoE Dispatch/Combine、分块在线 Linear CE + Z-Loss、`varlen → FlexAttention → tiled` 注意力后端 |
| **4. 训练与数据** | `zerotoone.train`<br>`zerotoone.data`<br>`zerotoone.eval` | 单卡 / DDP / FSDP2 / HSDP 训练引擎、`FSDP2 → Regional Compile → Op-SAC → Block` 嵌套顺序、原子 DCP 断点续训与拓扑无关游标；语料清洗、MinHash 去重、13-gram 去污染、`uint32` 分片与带严格 `doc_ids` 掩码的 Sequence Packing；分域 BPB、Cloze 与长上下文大海捞针评测 |
| **5. 后训练与 RL** | `zerotoone.posttrain`<br>`zerotoone.rl` | ChatML 模板与 Assistant-only Loss Mask、SFT、DPO、Python 沙箱工具执行、数学/代码可验证奖励器、GRPO（RLVR）、Never Give Up（NGU）难题扩采样、推理时计算扩展（`pass@k`、多数投票、Best-of-N） |
| **6. 本地推理** | `zerotoone.infer` | 本地 KV-Cache 推理引擎、W4A16 / AWQ 权重量化（`W4A16Linear`、`W4A16MoEWrapper`、`QuantizedKVCache`）与零训练 `RelChol` 剪枝 |

---

## 实测基准

<p align="center">
  <img src="doc/assets/benchmarks_2xa800.png" alt="双 A800-SXM4 NV8 吞吐优化阶梯实测图" width="100%" />
</p>

### 2×A800-SXM4-80GB NV8（`sm_80` · BF16 · `T = 4096` · 单卡峰值 312 TFLOPS）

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

### 算子与消费级显卡实测亮点

- **手写 Persistent Dropless Triton Grouped GEMM**（[`grouped_mm.py`](src/zerotoone/kernels/triton_ops/grouped_mm.py)）：A800 达 `108.7–128.9 TFLOPS`（`40.5×`，`64×128×64`、3 级流水、8 Warps）；RTX 4080 Laptop 达 `31.1–35.7 TFLOPS`（`41.9×–47.2×`，`64×64×64`、2 级流水、4 Warps）。
- **零 D2H 同步 MoE Dispatch 与 Triton Combine**（[`moe_permute.py`](src/zerotoone/kernels/triton_ops/moe_permute.py)）：A800 达 `409 GB/s`（`4.65×`），RTX 4080 达 `272 GB/s`（`7.8×`），数值误差 `0.0`，`torch.profiler` 实测 `0` 次 `cudaStreamSynchronize`。
- **RTX 4080 Laptop 12 GB（`sm_89`）**：`ablation_150m` 开启 Hybrid Muon + Compile 达 `33,400 tok/s`（`5.92 GiB`），叠加 Op-SAC 达 `32,574 tok/s`（`4.40 GiB`），`108/108` 项 CUDA/Triton 单测全过。

### 关键系统排障笔记

四项在 Profiler 上真实捕获的退化根因与修复均整理在英文文档 [`doc/PROFILING_NOTES.md`](doc/PROFILING_NOTES.md)：

1. **严格四层嵌套顺序（`FSDP2 → Regional Compile → Op-SAC → Block`）**：先 Compile 再包 eager SAC 会将 FlexAttention 踢回慢速 tiled 实现（MFU 从 `10.70%` 恢复至 `39.11%`，`3.65×`）。
2. **绕过 Dynamo `recompile_limit=8`**（[`activation.py`](src/zerotoone/train/activation.py)）：用 `MethodType` 绑定统一包装器调用 `type(self).forward`，使 32 层共享 2 张编译图（SWA + Global），且零 `state_dict` 键名漂移。
3. **无图断自定义 Triton MoE 算子**（[`grouped_mm.py`](src/zerotoone/kernels/triton_ops/grouped_mm.py)）：从裸 `autograd.Function` 迁移至 `@torch.library.custom_op`，5.14B MoE 吞吐从 `6,255` 跃升至 `22,510 tok/s`（`3.60×`），峰值显存反降 `9.0 GiB`。
4. **Hybrid Muon × FSDP2 `Shard(0)`**（[`distributed.py`](src/zerotoone/optim/distributed.py)）：在 5.14B MoE 上省下 `28.3 GiB` 优化器状态，解锁梯度累积期 `reshard_after_backward=False`（提速 `2.76×`）；3D 堆叠专家 `[E, ...]` 按整专家切分，约 90% 的 Muon 参数零通信本地完成正交化。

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
├── configs/                 # 7 档声明式 JSON 模型预设（19.9M -> 5.14B MoE）
├── doc/
│   ├── PROFILING_NOTES.md   # 双 A800 与 RTX 4080 系统排障深度笔记（英文）
│   └── assets/              # README 配套矢量渲染图
├── scripts/                 # 命令行入口：分词、分片、预训练、SFT/DPO/GRPO、评测与基准压测
├── src/zerotoone/
│   ├── tokenizer/           # 字节级 BPE（纯 Python + Rust）、4 项审计与 BPB
│   ├── model/               # 2026 核心架构 + frontier/（GDN、MLA、MTP、Looped）
│   ├── optim/               # 分布式 Hybrid Muon、WSD、ZClip 与离线 WSM
│   ├── kernels/             # SM80/SM89 Triton Grouped GEMM、MoE Combine、Chunked CE、FlexAttn
│   ├── train/               # 单卡/DDP/FSDP2/HSDP 引擎、Op-SAC、区域编译与原子 DCP 续训
│   ├── data/                # 语料过滤、MinHash 去重、13-gram 去污染与 uint32 文档打包
│   ├── eval/                # 分域 BPB、Cloze 与长上下文大海捞针评测
│   ├── posttrain/           # ChatML 模板、SFT、DPO、Python 沙箱与奖励验证器
│   ├── rl/                  # GRPO（RLVR）、NGU 难题扩采样、Rollout 与推理时计算扩展
│   └── infer/               # 本地 KV-Cache 推理、W4A16/AWQ 量化与 RelChol 剪枝
└── tests/                   # 单元测试、数值等价、CUDA/Triton 与 torchrun 分布式测试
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

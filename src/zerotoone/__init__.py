"""ZerotoOne: Build a modern (2026-standard) lightweight LLM stack from scratch.

Following Stanford CS336-style "zero black-box" engineering discipline, this codebase
incrementally builds a complete 0.5B–1.5B LLM stack targeted at consumer local deployment
across six modules:

- Module 1 (`zerotoone.tokenizer`): Modern Byte-Level BPE tokenizer (from-scratch pure Python
  reference + production Rust wrapper + 4 pre-flight audits)
- Module 2 (`zerotoone.model`): Modern architecture blocks (RMSNorm / QK-Norm / RoPE / SwiGLU /
  GQA·MLA / MoE / MTP)
- Module 3 (`zerotoone.optim`, `zerotoone.kernels`, `zerotoone.train`): AdamW / Muon, WSD,
  fused Triton kernels, and DDP/FSDP2
- Module 4 (`zerotoone.data`, `zerotoone.train`): Data cleaning/dedup, Sequence Packing +
  Document Mask, and main pretraining
- Module 5 (`zerotoone.posttrain`): ChatML SFT, DPO, GRPO (RLVR), and tool use
- Module 6 (`zerotoone.infer`): KV-Cache inference engine, MTP speculative decoding, weight
  quantization, and edge evaluation

The package entry point avoids importing heavy dependencies (no eager PyTorch or Rust
extensions), ensuring millisecond-level imports and runnable educational modules in any pure
Python 3.12+ environment.

Reading guide:
- Architecture blueprint and cross-module contracts: `doc/ARCHITECTURE.md`
- Roadmap and milestone tracker: `doc/ROADMAP.md`
"""

__version__ = "0.1.0"

__all__ = ["__version__"]

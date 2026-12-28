#!/usr/bin/env python3
"""
ZerotoOne Module 1 · End-to-End Modern Byte-Level BPE Tokenizer Demo

Runs offline with zero external dependencies (Python 3.12 standard library only):
    PYTHONPATH=src python3 scripts/run_module1_demo.py

This script walks through the complete 5-step Module 1 pipeline:
1. Show 128-multiple Tensor Core vocab alignment and embedding parameter/memory budgets;
2. Demonstrate how the modern pre-tokenization regex enforces single-digit splitting,
   code-indentation preservation, and clean CJK/Latin separation;
3. Train a 512-token (= 128 x 4) modern tokenizer from scratch using pure-Python
   incremental `ByteLevelBPEScratch` on the built-in multi-domain mini corpus
   (English, Chinese, Python/C++, LaTeX math, JSON, arithmetic);
4. Run all 4 production release audits from `audit.py` (multi-domain fertility, 100% lossless
   round-trip, glitch/unreachable & low-frequency scan, golden-vector drift fingerprint +
   JSON save/reload parity);
5. Demonstrate numerically why cross-vocabulary comparison must use BPB (Bits-Per-Byte)
   rather than per-token cross-entropy loss.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

from zerotoone.tokenizer import (
    HAS_HF_TOKENIZERS,
    HAS_HF_TRAINERS,
    HAS_REGEX_LIB,
    HF_TOKENIZERS_VERSION,
    SPECIAL_TOKENS,
    ByteLevelBPEScratch,
    TokenizerConfig,
    audit_fertility,
    audit_glitch_and_frequency,
    audit_roundtrip,
    audit_single_digit_invariance,
    bpb_from_mean_token_loss,
    compute_golden_fingerprint,
    format_audit_report,
    pad_vocab_size_to_multiple,
    pre_tokenize_text,
    verify_golden_fingerprint,
)

# ===========================================================================
# Built-in multi-domain mini educational corpus (EN, ZH, Python, C++, LaTeX, JSON, arithmetic)
# ===========================================================================
DEMO_DOMAIN_CORPUS: dict[str, list[str]] = {
    "english": [
        (
            "Modern large language models rely on byte-level BPE tokenization because raw UTF-8 "
            "bytes completely eliminate unknown tokens and guarantee lossless round-trip decoding. "
            "Don't underestimate pre-tokenization regexes: they're the silent foundation of model quality."
        ),
        (
            "Scaling laws with vocabulary size show that larger compute budgets deserve larger "
            "vocabularies, shortening effective sequence lengths and speeding up autoregressive decoding."
        ),
        (
            "Never compare per-token cross-entropy across different vocabularies; always normalize "
            "evaluation loss into tokenizer-invariant bits-per-byte on identical UTF-8 byte streams."
        ),
    ],
    "chinese": [
        (
            "从零开始构建现代大语言模型时，分词器是最容易被低估却最不可逆的地基。"
            "如果词表太小或者中文语料配比失衡，每个汉字都会退化成三个原始字节，导致上下文窗口腰斩。"
        ),
        (
            "现代词表缩放定律表明，面向零点五到一点五亿级以上的中英双语与代码轻量化底座，"
            "选择四万八千到六万四千左右的词表并对齐到一百二十八的整数倍，能兼顾压缩率与显存效率。"
        ),
        (
            "在正式预训练之前，必须完成多领域压缩率审计、百分百字节无损往返验证、不可达与零频词元扫描，"
            "以及跨运行时黄金向量指纹核对，彻底杜绝异常词向量与正则漂移。"
        ),
    ],
    "python_code": [
        (
            "def compute_attention_scores(query, key, scale: float) -> list[float]:\n"
            "    scores = []\n"
            "    for q_val, k_val in zip(query, key):\n"
            "        scores.append((q_val * k_val) * scale)\n"
            "    return scores\n"
        ),
        (
            "class MiniDataLoader:\n"
            "    def __init__(self, shards: list[str], batch_size: int = 32):\n"
            "        self.shards = shards\n"
            "        self.batch_size = batch_size\n"
            "        self.cursor = 0\n"
        ),
    ],
    "cpp_code": [
        (
            "template <typename T>\n"
            "inline T rms_norm_scale(const T* x, int dim, T eps) {\n"
            "    T sum_sq = static_cast<T>(0);\n"
            "    for (int i = 0; i < dim; ++i) {\n"
            "        sum_sq += x[i] * x[i];\n"
            "    }\n"
            "    return sum_sq / static_cast<T>(dim) + eps;\n"
            "}\n"
        ),
    ],
    "latex_math": [
        r"$$\mathrm{BPB} = \frac{\mathcal{L}_{\mathrm{nats}}}{\ln(2) \cdot B_{\mathrm{UTF8}}}, \quad N_v^{\mathrm{opt}} \propto N_{nv}^{0.83}$$",
        r"$$\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V$$",
    ],
    "json_structured": [
        '{"model": "zerotoone-base", "vocab_size": 65536, "pad_multiple": 128, "single_digit": true, "languages": ["zh", "en", "code"]}\n',
        '{"tool": "python_exec", "arguments": {"code": "print(12345 + 67890)"}, "status": "success"}\n',
    ],
    "arithmetic": [
        "12345 + 67890 = 80235\n912345 - 12345 = 900000\n2026 * 128 = 259328\n3.1415926535\n",
    ],
}


def build_training_corpus() -> list[str]:
    """Assemble the demo training corpus with moderate per-domain repetition (plus literal special tokens to verify isolation)."""
    docs: list[str] = []
    # Repeat domains moderately to produce clear, observable high-frequency EN/ZH/code BPE merges
    repeat_weights = {
        "english": 8,
        "chinese": 10,
        "python_code": 8,
        "cpp_code": 6,
        "latex_math": 6,
        "json_structured": 6,
        "arithmetic": 12,  # Intentionally repeat multi-digit numbers heavily to verify single-digit regex is never broken by BPE
    }
    for domain, samples in DEMO_DOMAIN_CORPUS.items():
        weight = repeat_weights.get(domain, 4)
        for _ in range(weight):
            docs.extend(samples)

    # Intentionally inject literal special tokens to verify the trainer isolates them from BPE merges
    docs.append("<|bos|>测试特殊 Token 隔离防线<|eos|><|im_start|>user\n你好<|im_end|>" * 5)
    return docs


def print_section(title: str) -> None:
    print(f"\n{'─' * 78}")
    print(f"▶ {title}")
    print(f"{'─' * 78}")


def run_demo(vocab_size: int = 512, save_path: Path | None = None) -> None:
    print("=" * 78)
    print("ZerotoOne · Module 1 Modern Byte-Level BPE Tokenizer End-to-End Demo")
    print("=" * 78)
    print(f"Python version       : {sys.version.split()[0]}")
    print(
        f"Pre-tokenizer regex  : {'regex (full Unicode \\p{L}/\\p{N})' if HAS_REGEX_LIB else 'stdlib re (zero-dependency fallback)'}"
    )
    if HAS_HF_TOKENIZERS and HAS_HF_TRAINERS:
        rust_status = f"tokenizers {HF_TOKENIZERS_VERSION} installed (multithreaded Rust training & batch encoding)"
    elif HAS_HF_TOKENIZERS:
        rust_status = (
            f"tokenizers {HF_TOKENIZERS_VERSION} installed (1.x CompiledTokenizer inference runtime)"
        )
    else:
        rust_status = "not installed (Track 1 zero-dependency mode active)"
    print(f"Track 2 Rust backend : {rust_status}")

    # -----------------------------------------------------------------------
    # 1. Hardware-aligned vocab size and embedding parameter budget
    # -----------------------------------------------------------------------
    print_section("1. Tensor Core 128-Multiple Alignment & Embedding Parameter Estimate")
    for raw_v in (50_257, 49_152, 65_000, 65_536):
        aligned_v = pad_vocab_size_to_multiple(raw_v, multiple=128)
        delta = aligned_v - raw_v
        print(
            f"  Raw V={raw_v:>6d} -> Aligned V={aligned_v:>6d} (+{delta:>2d} reserved padding slots)"
        )

    prod_cfg = TokenizerConfig(vocab_size=65_536)
    d_model = 1536  # Typical hidden size for a 0.5B-1B modern lightweight base model
    tied_params = prod_cfg.estimate_embedding_params(d_model, tied=True) / 1e6
    untied_params = prod_cfg.estimate_embedding_params(d_model, tied=False) / 1e6
    print(
        f"  Default production config V={prod_cfg.aligned_vocab_size} @ d_model={d_model}: "
        f"tied={tied_params:.1f}M params | untied={untied_params:.1f}M params"
    )
    print(
        f"  Lifecycle special tokens ({len(SPECIAL_TOKENS)} total): {', '.join(SPECIAL_TOKENS[:6])} ..."
    )

    # -----------------------------------------------------------------------
    # 2. Pre-tokenization regex preview: single-digit split, code indent, EN/ZH mix
    # -----------------------------------------------------------------------
    print_section("2. Modern Pre-Tokenization Regex Demo (Single-Digit Split & Code Indentation)")
    preview_samples = [
        ("Single-digit baseline 12345", "12345"),
        ("Prefixed 912345 (suffix-aligned)", "912345"),
        ("Leading space ' 12345'", " 12345"),
        ("Python 4-space indent + snake_case", "    def calc_sum(x=123):\n        return x + 1\n"),
        ("Mixed EN/ZH contractions + Emoji", "I'm building 现代大语言模型 🚀 in 2026!"),
    ]
    for label, text in preview_samples:
        chunks = pre_tokenize_text(text)
        print(f"  [{label}]")
        print(f"    Text  : {text!r}")
        print(f"    Chunks: {chunks}")

    # -----------------------------------------------------------------------
    # 3. Train Track 1 pure-Python incremental Byte-Level BPE from scratch
    # -----------------------------------------------------------------------
    print_section(
        f"3. Track 1 Pure-Python Incremental Byte-Level BPE Training (Target V={vocab_size})"
    )
    train_docs = build_training_corpus()
    t0 = time.perf_counter()
    tokenizer = ByteLevelBPEScratch.train(
        train_docs,
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        pad_to_multiple=128,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"  Training complete in {elapsed_ms:.1f} ms | Summary: {tokenizer}")
    print(
        f"  Vocab breakdown: 256 base bytes + {tokenizer.num_merges} BPE merges + "
        f"{len(tokenizer.special_tokens)} special tokens = {tokenizer.vocab_size} "
        f"(128-aligned: {tokenizer.vocab_size % 128 == 0})"
    )

    # Show the first 8 and last 8 learned merges to illustrate how BPE grows tokens from bytes
    first_merges = [
        f"#{256 + i}:{tokenizer.id_to_token_str(256 + i)!r}"
        for i in range(min(8, tokenizer.num_merges))
    ]
    tail_start = max(0, tokenizer.num_merges - 8)
    last_merges = [
        f"#{256 + i}:{tokenizer.id_to_token_str(256 + i)!r}"
        for i in range(tail_start, tokenizer.num_merges)
    ]
    print(f"  First 8 learned merges: {', '.join(first_merges)}")
    print(f"  Last 8 learned merges : {', '.join(last_merges)}")

    # Verify single-digit token ID suffix alignment directly
    ids_12345 = tokenizer.encode("12345", allowed_special="none")
    ids_912345 = tokenizer.encode("912345", allowed_special="none")
    print(f"\n  Single-digit check: encode('12345')  = {ids_12345}")
    print(
        f"                      encode('912345') = {ids_912345}  (suffix exact match: {ids_912345[1:] == ids_12345})"
    )

    # -----------------------------------------------------------------------
    # 4. Run 4 production release audits + lossless save/load parity check
    # -----------------------------------------------------------------------
    print_section("4. Run 4 Production Release Audits & JSON Save/Reload Drift Check")
    fertility_report = audit_fertility(tokenizer, DEMO_DOMAIN_CORPUS)
    single_digit_report = audit_single_digit_invariance(tokenizer)
    roundtrip_report = audit_roundtrip(tokenizer)
    flat_eval_corpus = [doc for samples in DEMO_DOMAIN_CORPUS.values() for doc in samples]
    glitch_report = audit_glitch_and_frequency(tokenizer, flat_eval_corpus, low_freq_threshold=3)
    golden_before = compute_golden_fingerprint(tokenizer)

    # Save lossless JSON -> reload -> compare golden fingerprint
    if save_path is not None:
        tokenizer.save(save_path)
        reloaded = ByteLevelBPEScratch.load(save_path)
        saved_note = str(save_path)
    else:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_file = Path(tmp_dir) / "toy_bpe_scratch.json"
            tokenizer.save(tmp_file)
            reloaded = ByteLevelBPEScratch.load(tmp_file)
            saved_note = f"(temporary check {tmp_file.name}, auto-cleaned)"

    fingerprint_ok, golden_after = verify_golden_fingerprint(reloaded, golden_before.sha256_hash)
    print(
        format_audit_report(
            fertility=fertility_report,
            single_digit=single_digit_report,
            roundtrip=roundtrip_report,
            glitch=glitch_report,
            golden=golden_after,
        )
    )
    print(
        f"  JSON save/reload round-trip {saved_note}: "
        f"{'PASS fingerprint matched' if fingerprint_ok else 'FAIL drift detected!'}"
    )

    # -----------------------------------------------------------------------
    # 5. Numerical intuition: BPB vs. per-token loss across vocabularies
    # -----------------------------------------------------------------------
    print_section("5. Why Cross-Vocab Comparisons Must Use BPB Instead of Per-Token Loss")
    # Suppose two models are evaluated on the exact same 10,000-byte bilingual validation set:
    eval_bytes = 10_000
    # Model A (small 32K vocab): 2.0 B/tok -> 5,000 tokens, mean token loss = 2.10 nats
    bpb_a = bpb_from_mean_token_loss(
        mean_token_nll_nats=2.10, num_tokens=5_000, total_utf8_bytes=eval_bytes
    )
    # Model B (large 64K vocab): 3.5 B/tok -> 2,857 tokens, mean token loss = 3.00 nats
    bpb_b = bpb_from_mean_token_loss(
        mean_token_nll_nats=3.00, num_tokens=2_857, total_utf8_bytes=eval_bytes
    )
    print(
        f"  Model A (small vocab, 2.0 B/tok): Per-Token Loss = 2.10 nats (looks lower!)  -> True BPB = {bpb_a:.4f} bits/byte"
    )
    print(
        f"  Model B (large vocab, 3.5 B/tok): Per-Token Loss = 3.00 nats (looks higher!) -> True BPB = {bpb_b:.4f} bits/byte (actually better!)"
    )
    print(
        "  Takeaway: larger vocabularies pack more bytes per token, mechanically inflating per-token loss; only BPB is fair."
    )

    # -----------------------------------------------------------------------
    # 6. Track 2 production migration guide
    # -----------------------------------------------------------------------
    print_section("6. Next Step: Train a 64K Production Vocab with Track 2 on Linux / 2x A800")
    print('  Install optional fast backend: uv pip install "tokenizers>=0.20.0" "regex>=2024.5.15"')
    print("  Example training call:")
    print("    from zerotoone.tokenizer import FastBPETokenizer, make_preset_config")
    print(
        '    tok = FastBPETokenizer.train_from_files(["clean_mix.txt"], config=make_preset_config("base_64k"))'
    )
    print('    tok.save("artifacts/tokenizer_64k.json")')
    print()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ZerotoOne Module 1 modern tokenizer educational demo script"
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=512,
        help="Target vocab size for the demo training run (default: 512 = 128 x 4)",
    )
    parser.add_argument(
        "--save-path",
        type=Path,
        default=None,
        help="Optional path to save the trained demo tokenizer JSON (defaults to a temp dir)",
    )
    args = parser.parse_args()
    run_demo(vocab_size=args.vocab_size, save_path=args.save_path)


if __name__ == "__main__":
    main()

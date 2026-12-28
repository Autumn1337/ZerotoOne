"""
ZerotoOne Module 1 · Modern Tokenizer Subpackage (Byte-Level BPE)

Recommended reading order to master modern LLM tokenization end to end:
1. `config.py`      -- Vocab sizing & 128-multiple hardware alignment, single-digit regex,
                       and full-lifecycle special tokens;
2. `bpe_scratch.py` -- Track 1: zero-dependency pure-Python Byte-Level BPE from scratch
                       (naive reference oracle + incremental inverted-index/heap trainer);
3. `bpe_fast.py`    -- Track 2: production Rust `tokenizers` wrapper (supports both 0.x
                       training and 1.x `CompiledTokenizer` runtime);
4. `audit.py`       -- 4 industrial pre-flight audits (domain-stratified fertility, 100%
                       lossless round-trip, glitch/frequency scan, BPB & anti-drift hash).

Companion demo, production training CLI, and test suite:
- Zero-dependency educational demo: `PYTHONPATH=src python3 scripts/run_module1_demo.py`
- Production vocab training: `uv run --extra tokenizer python scripts/train_tokenizer.py --help`
- Unit test suite: `uv run --extra tokenizer --extra dev pytest -v -W error`
"""

from zerotoone.tokenizer.audit import (
    DEFAULT_GOLDEN_VECTORS,
    DEFAULT_ROUNDTRIP_CASES,
    DomainFertilityStats,
    FertilityAuditReport,
    GlitchAndFrequencyReport,
    GoldenVectorReport,
    RoundTripAuditReport,
    RoundTripFailure,
    SingleDigitAuditReport,
    TokenizerProtocol,
    audit_fertility,
    audit_glitch_and_frequency,
    audit_roundtrip,
    audit_single_digit_invariance,
    bpb_from_mean_token_loss,
    compute_bpb,
    compute_golden_fingerprint,
    format_audit_report,
    verify_golden_fingerprint,
)
from zerotoone.tokenizer.bpe_fast import (
    HAS_HF_TOKENIZERS,
    HAS_HF_TRAINERS,
    HF_TOKENIZERS_VERSION,
    INSTALL_GUIDANCE,
    IS_TOKENIZERS_V1,
    FastBPETokenizer,
    build_hf_tokenizer_pipeline,
)
from zerotoone.tokenizer.bpe_scratch import ByteLevelBPEScratch, train_bpe_naive
from zerotoone.tokenizer.config import (
    HAS_REGEX_LIB,
    MODERN_SINGLE_DIGIT_PATTERN,
    MODERN_SINGLE_DIGIT_PATTERN_STDLIB,
    SPECIAL_TOKENS,
    TokenizerConfig,
    align_special_tokens_for_vocab,
    compile_pretokenizer_regex,
    make_preset_config,
    make_reserved_special_tokens,
    pad_vocab_size_to_multiple,
    pre_tokenize_text,
)

__all__ = [
    # config
    "HAS_REGEX_LIB",
    "MODERN_SINGLE_DIGIT_PATTERN",
    "MODERN_SINGLE_DIGIT_PATTERN_STDLIB",
    "SPECIAL_TOKENS",
    "TokenizerConfig",
    "align_special_tokens_for_vocab",
    "compile_pretokenizer_regex",
    "make_preset_config",
    "make_reserved_special_tokens",
    "pad_vocab_size_to_multiple",
    "pre_tokenize_text",
    # track 1 (scratch)
    "ByteLevelBPEScratch",
    "train_bpe_naive",
    # track 2 (fast)
    "HAS_HF_TOKENIZERS",
    "HAS_HF_TRAINERS",
    "HF_TOKENIZERS_VERSION",
    "INSTALL_GUIDANCE",
    "IS_TOKENIZERS_V1",
    "FastBPETokenizer",
    "build_hf_tokenizer_pipeline",
    # audit
    "DEFAULT_GOLDEN_VECTORS",
    "DEFAULT_ROUNDTRIP_CASES",
    "DomainFertilityStats",
    "FertilityAuditReport",
    "GlitchAndFrequencyReport",
    "GoldenVectorReport",
    "RoundTripAuditReport",
    "RoundTripFailure",
    "SingleDigitAuditReport",
    "TokenizerProtocol",
    "audit_fertility",
    "audit_glitch_and_frequency",
    "audit_roundtrip",
    "audit_single_digit_invariance",
    "bpb_from_mean_token_loss",
    "compute_bpb",
    "compute_golden_fingerprint",
    "format_audit_report",
    "verify_golden_fingerprint",
]

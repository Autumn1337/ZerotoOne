"""
ZerotoOne Module 1 · Modern Tokenizer Configuration & Specification (2026 Industry Standard)

This module centralizes the three foundational, largely irreversible design decisions for the
base model tokenizer:
1. **Vocabulary Sizing & Tensor Core Alignment**:
   - Following the vocabulary scaling law of Tao et al. (NeurIPS 2024), optimal vocab parameters
     scale sublinearly with non-vocab parameters (N_v^opt ∝ N_nv^0.83). For a 0.5B–1.5B
     bilingual (EN/ZH) + code lightweight model, 49,152 (48K) or 65,536 (64K) avoids severe
     Chinese fragmentation seen at 32K without letting Embedding/LM-Head consume 40%+ of the
     parameter budget and under-train tail tokens as at 152K/256K.
   - Vocab size MUST be padded up to a **multiple of 128** (and divisible by TP degree) so GPU
     Tensor Cores avoid slow tail kernels on the `lm_head` GEMM `[B*T, D] @ [D, V]`.
2. **Pre-Tokenization Regex & Single-Digit Splitting**:
   - Before BPE merges, split text into non-overlapping pre-tokenization chunks so punctuation,
     whitespace, and word stems do not merge across unintended boundaries.
   - Enforce **single-digit splitting** (every digit `0-9` is its own chunk; never merge `12345`
     into `123` + `45`, and never attach a leading space to a digit) to eliminate left-to-right
     3-digit misalignment in multi-digit arithmetic (Singh & Strouse, 2024).
   - Provide two equivalent regex specs: a production pattern using full Unicode property classes
     (`\\p{L}`/`\\p{N}`) for `regex` and Rust `tokenizers`, and a zero-dependency pure Python
     stdlib `re` fallback.
3. **Full-Lifecycle Special Tokens**:
   - Reserve all special tokens needed for Sequence Packing, ChatML, reasoning chains
     (`<|think|>`), tool use (`<|tool_call|>`), and FIM code completion from step 0 of
     pretraining, avoiding post-training embedding surgery.

Reading guide: This is the first source file in Module 1. Start with the constants and helpers
here before reading `bpe_scratch.py` (from-scratch pure-Python BPE).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# Try importing the third-party `regex` library (full Unicode classes \p{L} / \p{N}).
# When unavailable (e.g., pure stdlib educational setup), fall back smoothly to Python 3.12
# stdlib `re` so Track 1 runs with zero external dependencies.
# ---------------------------------------------------------------------------
try:
    import regex as _unicode_regex  # type: ignore[import-not-found]

    HAS_REGEX_LIB: bool = True
except ImportError:  # pragma: no cover - depends on whether `regex` is installed locally
    _unicode_regex = None
    HAS_REGEX_LIB = False


# ===========================================================================
# 1. Full-Lifecycle Special Tokens
# ===========================================================================
# Why reserve all special tokens from Day 1?
# - Special tokens require fixed, dedicated IDs and must never be split or merged by BPE.
# - Reserving only <|bos|>/<|eos|> during pretraining and adding chat/reasoning/tool tokens
#   later changes vocab size V, forces Embedding/lm_head resizing and 128-multiple re-alignment,
#   and leaves new rows randomly initialized with poor convergence on low-volume post-training data.
SPECIAL_TOKENS: tuple[str, ...] = (
    # --- Pretraining & basic sequence control ---
    "<|bos|>",            # Beginning of Sequence
    "<|eos|>",            # End of Sequence (Sequence Packing boundary & generation stop anchor)
    "<|pad|>",            # Padding for batched inference / static tensors (unused in packed runs)
    # --- SFT / post-training ChatML dialogue structure ---
    "<|im_start|>",       # Start of a dialogue turn (e.g. <|im_start|>user\n...)
    "<|im_end|>",         # End of a dialogue turn (also Assistant-only loss mask boundary)
    # --- Reasoning chain (GRPO / RLVR) ---
    "<|think|>",          # Start of internal scratchpad / reasoning block
    "</think>",           # End of reasoning block (followed by user-facing final answer)
    # --- Tool use / Agent ---
    "<|tool_call|>",      # Start of an external tool invocation (e.g., Python / retriever)
    "</tool_call>",       # End of tool invocation request
    "<|tool_response|>",  # Start of tool execution output (typically loss-masked in training)
    "</tool_response>",   # End of tool execution output
    # --- Code Fill-In-the-Middle (FIM) ---
    "<|fim_prefix|>",     # Code prefix before the cursor
    "<|fim_middle|>",     # Middle code span to be completed
    "<|fim_suffix|>",     # Code suffix after the cursor
)


# ===========================================================================
# 2. Modern Pre-Tokenization Regex
# ===========================================================================
# Design goals (aligned with Qwen2.5/3 & DeepSeek-V3, tuned for small reasoning-focused models):
# 1. English contractions split cleanly: 's, 't, 're, 've, 'm, 'll, 'd (case-insensitive).
# 2. Letter chunks (Latin, CJK, etc.): up to 1 leading non-letter/non-digit/non-newline char
#    (typically space or underscore) followed by 1+ letters, grouping " the", " def", "_name",
#    and CJK word chunks naturally.
# 3. [Critical] Forced single-digit splitting: \p{N} (matches exactly 1 digit, never \p{N}{1,3},
#    and never attaches a leading space):
#    - Counter-example (3-digit split): "12345" -> ["123", "45"], "912345" -> ["912", "345"],
#      causing place-value misalignment on the shared suffix 12345 and hurting arithmetic!
#    - Single-digit split: "12345" -> ["1","2","3","4","5"], "912345" -> ["9","1","2","3","4","5"],
#      preserving place-value alignment and isolating leading spaces (" 123" -> [" ", "1", ...]).
# 4. Punctuation/symbol chunks: optional leading space + consecutive punctuation/symbols/Emoji +
#    optional trailing newlines.
# 5. Newline chunks: group consecutive newlines (preserving raw \r\n bytes losslessly).
# 6. Code indentation protection: \s+(?!\S) groups multi-space indentation (e.g., Python 4-space
#    indent) while leaving the final space for the following word ("    def" -> ["   ", " def"]).
# 7. Fallback whitespace: \s+ captures remaining whitespace (e.g., space before a digit or EOL).
#
# Note: All groups are non-capturing (?:...) / (?i:...) so matches never return tuples.
MODERN_SINGLE_DIGIT_PATTERN: str = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?\p{L}+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

# Pure Python stdlib `re` fallback regex (zero external dependencies)
# ---------------------------------------------------------------------------
# Why can't MODERN_SINGLE_DIGIT_PATTERN be passed directly to stdlib `re`?
# Python stdlib `re` does not support Unicode classes `\p{L}` (letters) or `\p{N}` (numbers).
#
# How do we construct a near-equivalent stdlib `re` pattern mathematically guaranteed to cover
# 100% of all 1,114,112 Unicode code points without dropping any character? By De Morgan's Law:
#   In Python 3 Unicode mode, `\w` and `\W` partition all characters, where:
#     `\w` = Unicode letters (including CJK) ∪ Unicode decimal digits (`\d`) ∪ {'_'}
#   This yields four pairwise-disjoint atomic sets whose union is the entire Unicode space:
#     1. Unicode letters       = `[^\W\d_]`
#     2. Single decimal digit  = `\d`
#     3. Whitespace            = `\s`
#     4. Remaining non-ws      = `(?:[^\s\w]|_)` (punctuation, '_', Emoji, combining marks)
#   And a single leading char that is neither letter, digit, nor newline is `(?:(?![\r\n])[\W_])`.
#
# Only minor difference vs the `regex` version:
#   Rare non-decimal Unicode numbers (e.g., superscript `²`, fraction `½`, Roman numeral `Ⅲ`,
#   Unicode categories No/Nl) match `\p{N}` individually under `regex`, whereas stdlib `re`
#   routes them to `(?:[^\s\w]|_)` (still 100% lossless, just possibly grouped with punctuation).
#   For all ASCII digits `0-9`, English, CJK, indentation, `snake_case`, punctuation, Emoji, and
#   NFD sequences, both patterns produce identical splits.
#   [Production rule] For large-scale pretraining and serving, always pin the `regex` / Rust
#   `tokenizers` engine and verify zero regex drift with `audit.py` golden-vector hashes.
MODERN_SINGLE_DIGIT_PATTERN_STDLIB: str = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|(?:(?![\r\n])[\W_])?[^\W\d_]+"
    r"|\d"
    r"| ?(?:[^\s\w]|_)+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


# ===========================================================================
# 3. Hardware Alignment & Special Token Slot Utilities
# ===========================================================================
def pad_vocab_size_to_multiple(vocab_size: int, multiple: int = 128) -> int:
    """Pad `vocab_size` upward to the nearest multiple of `multiple` (default: 128).

    GPU systems rationale:
    - In the Transformer `lm_head` GEMM (`[B*T, D] @ [D, V]`), when `V` is not a multiple of
      64/128 (classic counter-example: GPT-2's V=50,257), cuBLAS/Triton tiling cannot fill
      NVIDIA Tensor Core MMA widths and hits slow tail kernels, slowing `lm_head` GEMM by
      10%–30% (as demonstrated by Andrej Karpathy's 50257 -> 50304 speedup in nanoGPT).
    - Under multi-GPU Tensor Parallelism (TP=2/4/8), `V` must be divisible by `TP`; aligning
      to 128 satisfies 2/4/8/16/32/64/128 simultaneously.

    Args:
        vocab_size: Raw target vocabulary size (non-negative integer).
        multiple: Alignment stride (positive integer; 64 or 128 recommended for modern GPUs).

    Returns:
        Smallest multiple of `multiple` >= `vocab_size` (returns 0 when `vocab_size == 0`).
    """
    if vocab_size < 0:
        raise ValueError(f"vocab_size must be a non-negative integer, got: {vocab_size}")
    if multiple <= 0:
        raise ValueError(f"multiple must be a positive integer, got: {multiple}")
    if vocab_size == 0:
        return 0
    return ((vocab_size + multiple - 1) // multiple) * multiple


def make_reserved_special_tokens(
    count: int,
    *,
    start_index: int = 0,
    prefix: str = "<|reserved_special_",
    suffix: str = "|>",
) -> tuple[str, ...]:
    """Generate placeholder reserved special tokens (e.g., `<|reserved_special_0|>`).

    Uses:
    1. Pre-allocate spare control slots (as in Llama 3) for future modalities or protocols;
    2. Pad trailing vocab slots after training so final `vocab_size` is an exact multiple of 128.
    """
    if count < 0:
        raise ValueError(f"count must be a non-negative integer, got: {count}")
    return tuple(f"{prefix}{start_index + i}{suffix}" for i in range(count))


def align_special_tokens_for_vocab(
    base_and_merge_count: int,
    special_tokens: Sequence[str] = SPECIAL_TOKENS,
    *,
    multiple: int = 128,
) -> tuple[str, ...]:
    """Pad reserved special tokens so `base_and_merge_count + len(specials)` aligns to `multiple`.

    Example: 256 raw bytes + 65,260 merges = 65,516 regular tokens, plus 14 core special tokens
    gives 65,530 total; to align to a multiple of 128 (65,536), this helper appends 6 slots:
    `<|reserved_special_0|>` .. `<|reserved_special_5|>`.
    """
    if base_and_merge_count < 0:
        raise ValueError(f"base_and_merge_count must be non-negative: {base_and_merge_count}")
    # Deduplicate while preserving order, and reject accidental duplicate definitions
    unique_specials = list(dict.fromkeys(special_tokens))
    if len(unique_specials) != len(special_tokens):
        raise ValueError("special_tokens contains duplicate entries; please check configuration.")

    raw_total = base_and_merge_count + len(unique_specials)
    aligned_total = pad_vocab_size_to_multiple(raw_total, multiple=multiple)
    pad_needed = aligned_total - raw_total
    if pad_needed == 0:
        return tuple(unique_specials)

    # Increment index until finding non-colliding reserved token names
    existing = set(unique_specials)
    extras: list[str] = []
    idx = 0
    while len(extras) < pad_needed:
        candidate = f"<|reserved_special_{idx}|>"
        idx += 1
        if candidate not in existing:
            existing.add(candidate)
            extras.append(candidate)

    return tuple(unique_specials + extras)


# ===========================================================================
# 4. Pre-Tokenizer Regex Compilation & Entry Point
# ===========================================================================
def compile_pretokenizer_regex(
    pattern: str | None = None,
    *,
    prefer_regex_lib: bool = True,
) -> tuple[Any, str]:
    """Compile the pre-tokenization regex and return `(compiled_pattern, backend_name)`.

    Resolution strategy:
    - When `pattern` is `None`:
      - Uses full `MODERN_SINGLE_DIGIT_PATTERN` (`\\p{L}` / `\\p{N}`) if `prefer_regex_lib=True`
        and the third-party `regex` package is installed.
      - Otherwise falls back to `MODERN_SINGLE_DIGIT_PATTERN_STDLIB` on the `stdlib_re` backend.
    - When a custom `pattern` is passed:
      - Compiles with `regex` when available and `prefer_regex_lib=True`, else with stdlib `re`.
    """
    if prefer_regex_lib and HAS_REGEX_LIB and _unicode_regex is not None:
        active_pattern = MODERN_SINGLE_DIGIT_PATTERN if pattern is None else pattern
        return _unicode_regex.compile(active_pattern), "regex"

    active_pattern = MODERN_SINGLE_DIGIT_PATTERN_STDLIB if pattern is None else pattern
    try:
        return re.compile(active_pattern), "stdlib_re"
    except re.error as exc:
        raise ValueError(
            "Third-party `regex` library is not installed, and the custom pattern uses syntax "
            "unsupported by Python stdlib `re` (e.g., `\\p{L}`/`\\p{N}`). Install it via "
            "`uv pip install regex`, or pass `pattern=None` to use the built-in stdlib fallback."
        ) from exc


def pre_tokenize_text(
    text: str,
    compiled_pattern: Any | None = None,
    *,
    prefer_regex_lib: bool = True,
) -> list[str]:
    """Split plain text into non-overlapping pre-tokenization chunks.

    Invariant:
        `"".join(pre_tokenize_text(text)) == text` holds for every valid Unicode string.
        Uses `finditer` with `m.group(0)` instead of `findall` to avoid tuple returns from groups.
    """
    if not text:
        return []
    if compiled_pattern is None:
        compiled_pattern, _ = compile_pretokenizer_regex(prefer_regex_lib=prefer_regex_lib)
    return [m.group(0) for m in compiled_pattern.finditer(text)]


# ===========================================================================
# 5. Modern Tokenizer Configuration Dataclass
# ===========================================================================
@dataclass(frozen=True)
class TokenizerConfig:
    """Unified configuration for ZerotoOne Byte-Level BPE tokenizers (Track 1 & Track 2).

    Defaults target a 0.5B–1.5B lightweight bilingual (EN/ZH) + code + math base model:
    - `vocab_size = 65_536` (64K, multiple of 128; `49_152` or `32_768` for more compact models)
    - Single-digit splitting (`MODERN_SINGLE_DIGIT_PATTERN`)
    - 14 full-lifecycle core special tokens (`SPECIAL_TOKENS`)
    - Hardware alignment stride `pad_to_multiple = 128`
    """

    vocab_size: int = 65_536
    min_frequency: int = 2
    pad_to_multiple: int = 128
    special_tokens: tuple[str, ...] = field(default_factory=lambda: SPECIAL_TOKENS)
    extra_reserved_special_tokens: int = 0
    pattern: str = MODERN_SINGLE_DIGIT_PATTERN
    stdlib_pattern: str = MODERN_SINGLE_DIGIT_PATTERN_STDLIB
    # Base byte vocab is fixed at 256 (all UTF-8 single bytes 0x00..0xFF), eliminating <unk>
    byte_vocab_size: int = 256

    def __post_init__(self) -> None:
        if self.byte_vocab_size != 256:
            raise ValueError("Byte-Level BPE requires byte_vocab_size to be exactly 256.")
        if self.min_frequency < 1:
            raise ValueError(f"min_frequency must be >= 1, got: {self.min_frequency}")
        if self.pad_to_multiple < 1:
            raise ValueError(f"pad_to_multiple must be >= 1, got: {self.pad_to_multiple}")
        if self.extra_reserved_special_tokens < 0:
            raise ValueError("extra_reserved_special_tokens must be non-negative.")
        if len(set(self.special_tokens)) != len(self.special_tokens):
            raise ValueError("special_tokens contains duplicate entries.")

        min_required = self.byte_vocab_size + len(self.all_special_tokens)
        if self.aligned_vocab_size < min_required:
            raise ValueError(
                f"Aligned vocab_size ({self.aligned_vocab_size}) is smaller than the minimum "
                f"required capacity (256 bytes + {len(self.all_special_tokens)} special tokens "
                f"= {min_required})."
            )

    @property
    def aligned_vocab_size(self) -> int:
        """Target vocabulary size padded upward to `pad_to_multiple` (default: 128)."""
        return pad_vocab_size_to_multiple(self.vocab_size, multiple=self.pad_to_multiple)

    @property
    def all_special_tokens(self) -> tuple[str, ...]:
        """Ordered tuple of core special tokens plus any extra reserved slots."""
        if self.extra_reserved_special_tokens == 0:
            return self.special_tokens
        extras = make_reserved_special_tokens(self.extra_reserved_special_tokens)
        return self.special_tokens + extras

    @property
    def target_num_merges(self) -> int:
        """Maximum number of BPE merges needed to reach `aligned_vocab_size`.

        Identity:
            aligned_vocab_size = 256 (raw UTF-8 bytes) + target_num_merges + len(all_special_tokens)
        """
        return self.aligned_vocab_size - self.byte_vocab_size - len(self.all_special_tokens)

    def estimate_embedding_params(self, d_model: int, *, tied: bool = True) -> int:
        """Estimate Embedding (+ LM-Head) parameter count for a given `d_model`.

        - Weight-tied (`tied=True`, standard for <1B–3B models): `V * d_model`
        - Untied (`tied=False`, standard for >=3B models): `2 * V * d_model`
        """
        factor = 1 if tied else 2
        return factor * self.aligned_vocab_size * d_model

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dict for saving alongside tokenizer artifacts."""
        return {
            "vocab_size": self.vocab_size,
            "aligned_vocab_size": self.aligned_vocab_size,
            "min_frequency": self.min_frequency,
            "pad_to_multiple": self.pad_to_multiple,
            "special_tokens": list(self.special_tokens),
            "extra_reserved_special_tokens": self.extra_reserved_special_tokens,
            "pattern": self.pattern,
            "stdlib_pattern": self.stdlib_pattern,
            "byte_vocab_size": self.byte_vocab_size,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TokenizerConfig:
        """Reconstruct a `TokenizerConfig` from a JSON dictionary."""
        return cls(
            vocab_size=int(data["vocab_size"]),
            min_frequency=int(data.get("min_frequency", 2)),
            pad_to_multiple=int(data.get("pad_to_multiple", 128)),
            special_tokens=tuple(data.get("special_tokens", SPECIAL_TOKENS)),
            extra_reserved_special_tokens=int(data.get("extra_reserved_special_tokens", 0)),
            pattern=str(data.get("pattern", MODERN_SINGLE_DIGIT_PATTERN)),
            stdlib_pattern=str(data.get("stdlib_pattern", MODERN_SINGLE_DIGIT_PATTERN_STDLIB)),
            byte_vocab_size=int(data.get("byte_vocab_size", 256)),
        )


def make_preset_config(preset: str = "base_64k") -> TokenizerConfig:
    """Return a named preset configuration for experiments and demos.

    Available presets:
    - `"toy_512"`   : Tiny vocab for demos/unit tests (512 = 128 * 4, millisecond training)
    - `"small_32k"` : 32,768 vocab (English-leaning / very small model baseline)
    - `"mid_48k"`   : 49,152 vocab (compact 0.5B EN/ZH/code configuration)
    - `"base_64k"`  : 65,536 vocab (recommended default: 0.5B–1.5B EN/ZH + code + math sweet spot)
    """
    presets: dict[str, Callable[[], TokenizerConfig]] = {
        "toy_512": lambda: TokenizerConfig(vocab_size=512, min_frequency=2, pad_to_multiple=128),
        "small_32k": lambda: TokenizerConfig(vocab_size=32_768, min_frequency=2, pad_to_multiple=128),
        "mid_48k": lambda: TokenizerConfig(vocab_size=49_152, min_frequency=2, pad_to_multiple=128),
        "base_64k": lambda: TokenizerConfig(vocab_size=65_536, min_frequency=2, pad_to_multiple=128),
    }
    if preset not in presets:
        raise ValueError(f"Unknown preset '{preset}'; valid choices: {sorted(presets.keys())}")
    return presets[preset]()

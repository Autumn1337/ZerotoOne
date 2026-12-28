r"""
ZerotoOne Module 1 · Track 2: Production Rust `tokenizers` Wrapper (0.x Training & 1.x Runtime)

Why a dual-track design (Track 1 pure Python + Track 2 Rust production backend)?
- **Track 1 (`bpe_scratch.py`)** provides zero-black-box transparency into raw bytes, inverted
  indices, lazy heaps, and min-rank merging, running fast with zero dependencies on MB-scale
  demos and unit tests.
- **Track 2 (`bpe_fast.py`)** scales to production RTX 4080 / 2×A800 workloads: training 48K/64K
  vocabularies on tens of GBs of cleaned multilingual/code/math corpora and sharding 20B–40B
  tokens in Module 4 at 100×–500× pure-Python throughput via multi-threaded Rust.

[Cross-version compatibility across HuggingFace `tokenizers` 0.x and 1.x]
HuggingFace `tokenizers` underwent an architectural rewrite in `1.0.x`:
- **`tokenizers 0.20.x–0.22.x` (`HAS_HF_TRAINERS=True`)**: ships the multi-threaded Rust
  `BpeTrainer` for GB-scale training; its standard `tokenizer.json` output is 100% forward-
  compatible with `tokenizers 1.0`, `transformers`, `vLLM`, and `SGLang`.
- **`tokenizers 1.x` (`IS_TOKENIZERS_V1=True`)**: introduces immutable multi-threaded
  `CompiledTokenizer` and `models.BPE(..., byte_level=True)`, while temporarily removing the
  built-in `trainers` submodule.
- Rather than silently conflating a missing submodule with an uninstalled package, this module
  explicitly exposes `HAS_HF_TOKENIZERS`, `HAS_HF_TRAINERS`, and `IS_TOKENIZERS_V1`:
  1. On `0.x`: full support for Rust training, multi-threaded `encode_batch`, `from_scratch`,
     and save/load;
  2. On `1.x`: loads standard `tokenizer.json` (and `from_scratch` conversions) and compiles
     automatically to `CompiledTokenizer`; calling training methods raises a clear `RuntimeError`
     with the pinned install command (`uv sync --extra tokenizer`).

[Four production pipeline safeguards]
1. `tokenizer.normalizer = None`: explicitly disables implicit Unicode normalization (NFC/NFKC/
   lowercase) to preserve code indentation, `\r\n`, and NFC/NFD bytes 100% losslessly.
2. `pre_tokenizers.Split(Regex(pattern), behavior="isolated")` +
   `pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)` (on `0.x`):
   - `add_prefix_space=False` prevents prepending spurious leading spaces;
   - `use_regex=False` prevents the legacy GPT-2 regex from overriding our single-digit regex.
3. `initial_alphabet=pre_tokenizers.ByteLevel.alphabet()`: includes all 256 base bytes,
   eliminating `<unk>`.
4. Full-lifecycle `SPECIAL_TOKENS` registered with `special=True` and padded to a multiple of
   128 using `<|reserved_special_k|>` slots.
"""

from __future__ import annotations

import importlib
import importlib.util
import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from zerotoone.tokenizer.config import (
    SPECIAL_TOKENS,
    TokenizerConfig,
    align_special_tokens_for_vocab,
    compile_pretokenizer_regex,
    make_reserved_special_tokens,
    pre_tokenize_text,
)

if TYPE_CHECKING:
    from zerotoone.tokenizer.bpe_scratch import ByteLevelBPEScratch

# ---------------------------------------------------------------------------
# Probe `tokenizers` availability and version capabilities without swallowing errors
# ---------------------------------------------------------------------------
HAS_HF_TOKENIZERS: bool = False
HAS_HF_TRAINERS: bool = False
IS_TOKENIZERS_V1: bool = False
HF_TOKENIZERS_VERSION: str | None = None

AddedToken: Any = None
CompiledTokenizer: Any = None
HFRegex: Any = None
HFTokenizer: Any = None
hf_decoders: Any = None
hf_models: Any = None
hf_pre_tokenizers: Any = None
hf_trainers: Any = None

if importlib.util.find_spec("tokenizers") is not None:
    _hf_pkg = importlib.import_module("tokenizers")
    HAS_HF_TOKENIZERS = True
    HF_TOKENIZERS_VERSION = str(getattr(_hf_pkg, "__version__", "unknown"))

    # Core runtime symbols exist in both 0.x and 1.x; surface real errors if missing
    AddedToken = _hf_pkg.AddedToken
    HFRegex = _hf_pkg.Regex
    HFTokenizer = _hf_pkg.Tokenizer
    hf_decoders = _hf_pkg.decoders
    hf_models = _hf_pkg.models
    hf_pre_tokenizers = _hf_pkg.pre_tokenizers

    CompiledTokenizer = getattr(_hf_pkg, "CompiledTokenizer", None)
    IS_TOKENIZERS_V1 = CompiledTokenizer is not None

    # `tokenizers 1.0.x` removed the built-in `trainers` submodule; only flag False here
    _maybe_trainers = getattr(_hf_pkg, "trainers", None)
    if _maybe_trainers is not None and hasattr(_maybe_trainers, "BpeTrainer"):
        hf_trainers = _maybe_trainers
        HAS_HF_TRAINERS = True
    else:
        HAS_HF_TRAINERS = False


INSTALL_GUIDANCE: str = (
    "Production tokenizer library `tokenizers` (optional Track 2 dependency) is not installed.\n"
    "Track 1 (`ByteLevelBPEScratch`, pure Python) runs completely without this dependency.\n"
    "To train production 48K–64K vocabularies on Linux / RTX 4080 / A800, run:\n"
    '  uv pip install "tokenizers>=0.20.0,<1.0.0" "regex>=2024.9.11"\n'
    "Or sync the pinned project extra from the repository root:\n"
    "  uv sync --extra tokenizer"
)


def _require_hf_tokenizers() -> None:
    """Verify `tokenizers` runtime is installed, raising ImportError with install guidance."""
    if not HAS_HF_TOKENIZERS:
        raise ImportError(INSTALL_GUIDANCE)


def _require_hf_trainers() -> None:
    """Verify current `tokenizers` version provides Rust `BpeTrainer` (`0.x` only)."""
    _require_hf_tokenizers()
    if not HAS_HF_TRAINERS:
        raise RuntimeError(
            f"Installed tokenizers version is {HF_TOKENIZERS_VERSION} (1.x rewrite), "
            "which temporarily removed the built-in Rust `trainers` submodule and provides "
            "`CompiledTokenizer` encode/decode only.\n"
            "To train new vocabularies with Rust `BpeTrainer`, pin the 0.x training release:\n"
            '  uv sync --extra tokenizer   # pins "tokenizers>=0.20.0,<1.0.0"\n'
            "Note: standard `tokenizer.json` files trained on 0.x load cleanly in tokenizers "
            "1.x / transformers / vLLM.\n"
            "To load an existing tokenizer or convert a Track 1 tokenizer in this 1.x environment, "
            "use `FastBPETokenizer.load()` or `FastBPETokenizer.from_scratch()`."
        )


def _build_bytelevel_unicode_maps() -> tuple[dict[int, str], dict[str, int]]:
    """Reproduce GPT-2 / HuggingFace ByteLevel bijective maps between 256 bytes and printable chars.

    Control bytes (`0x00`, `0x0A`, `0x20`) and bytes > `0x7F` cannot be stored directly as plain
    text keys in JSON vocab tables. ByteLevel maps 0..255 bijectively to 256 visible non-whitespace
    Unicode characters (e.g., space `0x20` -> `Ġ`) and inverts the map losslessly on decode.
    """
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    byte_to_char = {b: chr(c) for b, c in zip(bs, cs, strict=True)}
    char_to_byte = {chr(c): b for b, c in zip(bs, cs, strict=True)}
    return byte_to_char, char_to_byte


_BYTE_TO_CHAR, _CHAR_TO_BYTE = _build_bytelevel_unicode_maps()


def _bytes_to_bytelevel_str(raw: bytes) -> str:
    """Convert raw bytes to their HuggingFace ByteLevel string representation."""
    return "".join(_BYTE_TO_CHAR[b] for b in raw)


def _bytelevel_str_to_bytes(piece: str) -> bytes:
    """Invert a HuggingFace ByteLevel string losslessly back to raw bytes."""
    return bytes(_CHAR_TO_BYTE[ch] for ch in piece)


def build_hf_tokenizer_pipeline(config: TokenizerConfig) -> tuple[Any, Any]:
    """Assemble the standardized HuggingFace Rust `(Tokenizer, BpeTrainer)` pipeline from config.

    Matches Track 1's specification exactly:
    1. Normalizer: `normalizer = None` (no implicit NFC/NFD or whitespace alteration)
    2. Model: `models.BPE()` with full 256-byte ByteLevel initial alphabet (zero `<unk>`)
    3. Pre-tokenizer: `Split(Regex(config.pattern), "isolated")` -> `ByteLevel(False, False)`
    4. Decoder: `decoders.ByteLevel()`
    5. Trainer: `BpeTrainer` aligned to `config.aligned_vocab_size` (128-multiple), reserving all
       `config.all_special_tokens` outside BPE merges.
    """
    _require_hf_trainers()

    tokenizer = HFTokenizer(hf_models.BPE())
    # Explicitly disable normalization so indentation and NFC/NFD bytes remain 100% lossless
    tokenizer.normalizer = None
    tokenizer.pre_tokenizer = hf_pre_tokenizers.Sequence(
        [
            hf_pre_tokenizers.Split(
                pattern=HFRegex(config.pattern),
                behavior="isolated",
                invert=False,
            ),
            hf_pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tokenizer.decoder = hf_decoders.ByteLevel()

    # Mark all special tokens as special=True so pre-tokenization and BPE never split/merge them
    special_added = [
        AddedToken(
            tok,
            single_word=False,
            lstrip=False,
            rstrip=False,
            normalized=False,
            special=True,
        )
        for tok in config.all_special_tokens
    ]
    trainer = hf_trainers.BpeTrainer(
        vocab_size=config.aligned_vocab_size,
        min_frequency=config.min_frequency,
        initial_alphabet=hf_pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=special_added,
        show_progress=True,
    )
    return tokenizer, trainer


class FastBPETokenizer:
    """Production Rust `tokenizers` wrapper supporting both `0.x` training and `1.x` runtime.

    Benefits of the unified interface:
    1. All 4 industrial audits in `audit.py` run identically on Track 1 and Track 2;
    2. Multi-threaded `encode_batch` powers GB-scale `uint32` shard tokenization in Module 4;
    3. `from_scratch` exports Track 1 vocabularies losslessly to standard `tokenizer.json`.
    """

    def __init__(
        self,
        hf_tokenizer: Any,
        *,
        config: TokenizerConfig | None = None,
        special_tokens: Sequence[str] | None = None,
    ) -> None:
        _require_hf_tokenizers()
        self._tokenizer = hf_tokenizer
        # Compile to multi-threaded CompiledTokenizer on 1.x; use Tokenizer directly on 0.x
        self._compiled: Any = hf_tokenizer.compile() if IS_TOKENIZERS_V1 else None
        self._runtime: Any = self._compiled if self._compiled is not None else self._tokenizer

        self.config = config or TokenizerConfig(
            vocab_size=max(int(self._runtime.get_vocab_size()), 256 + len(SPECIAL_TOKENS)),
            pad_to_multiple=1,
        )

        # Collect exact ID mappings for all registered special tokens
        candidate_specials = (
            list(dict.fromkeys(special_tokens))
            if special_tokens is not None
            else list(self.config.all_special_tokens)
        )
        # Include any extra special AddedTokens already present (e.g., 128-alignment reserved slots)
        added_map = (
            self._compiled.added_tokens
            if IS_TOKENIZERS_V1 and hasattr(self._compiled, "added_tokens")
            else self._runtime.get_added_tokens_decoder()
        )
        for _tid, added_tok in sorted(added_map.items()):
            if added_tok.special and added_tok.content not in candidate_specials:
                candidate_specials.append(added_tok.content)

        self.special_tokens: dict[str, int] = {}
        self.id_to_special: dict[int, str] = {}
        for tok in candidate_specials:
            tid = self._runtime.token_to_id(tok)
            if tid is not None:
                self.special_tokens[tok] = int(tid)
                self.id_to_special[int(tid)] = tok

        # Lazily compiled regex for pre_tokenize on 1.x (Split no longer exposes pre_tokenize_str)
        self._fallback_pretok_re: Any | None = None

    @property
    def vocab_size(self) -> int:
        return int(self._runtime.get_vocab_size())

    @property
    def bos_id(self) -> int | None:
        return self.special_tokens.get("<|bos|>")

    @property
    def eos_id(self) -> int | None:
        return self.special_tokens.get("<|eos|>")

    @property
    def pad_id(self) -> int | None:
        return self.special_tokens.get("<|pad|>")

    @property
    def raw_tokenizer(self) -> Any:
        """Expose the underlying `tokenizers.Tokenizer` for HuggingFace / vLLM / SGLang interop."""
        return self._tokenizer

    @property
    def compiled_tokenizer(self) -> Any | None:
        """Return immutable multi-threaded `CompiledTokenizer` on `1.x`, or `None` on `0.x`."""
        return self._compiled

    @classmethod
    def _ensure_vocab_multiple(cls, hf_tokenizer: Any, multiple: int) -> None:
        """Pad `<|reserved_special_k|>` slots up to a multiple of `multiple` if merges stop early."""
        if multiple <= 1:
            return
        current = int(hf_tokenizer.get_vocab_size())
        rem = current % multiple
        if rem == 0:
            return
        pad_needed = multiple - rem
        existing = set(hf_tokenizer.get_vocab())
        extras: list[Any] = []
        idx = 0
        while len(extras) < pad_needed:
            candidate = make_reserved_special_tokens(1, start_index=idx)[0]
            idx += 1
            if candidate not in existing:
                existing.add(candidate)
                extras.append(
                    AddedToken(
                        candidate,
                        single_word=False,
                        lstrip=False,
                        rstrip=False,
                        normalized=False,
                        special=True,
                    )
                )
        hf_tokenizer.add_special_tokens(extras)

    @classmethod
    def train_from_iterator(
        cls,
        texts: Iterable[str],
        *,
        config: TokenizerConfig | None = None,
        length: int | None = None,
        show_progress: bool = True,
    ) -> FastBPETokenizer:
        """Train a production Byte-Level BPE tokenizer from a Python text iterator (`0.x` only)."""
        _require_hf_trainers()
        cfg = config or TokenizerConfig()
        hf_tok, trainer = build_hf_tokenizer_pipeline(cfg)
        trainer.show_progress = show_progress
        hf_tok.train_from_iterator(texts, trainer=trainer, length=length)
        cls._ensure_vocab_multiple(hf_tok, cfg.pad_to_multiple)
        return cls(hf_tok, config=cfg)

    @classmethod
    def train_from_files(
        cls,
        files: Sequence[str | Path],
        *,
        config: TokenizerConfig | None = None,
        show_progress: bool = True,
    ) -> FastBPETokenizer:
        """Train a production tokenizer directly in parallel from GB-scale plain-text files."""
        _require_hf_trainers()
        cfg = config or TokenizerConfig()
        file_paths = [str(Path(f)) for f in files]
        if not file_paths:
            raise ValueError("files list must not be empty.")
        hf_tok, trainer = build_hf_tokenizer_pipeline(cfg)
        trainer.show_progress = show_progress
        hf_tok.train(files=file_paths, trainer=trainer)
        cls._ensure_vocab_multiple(hf_tok, cfg.pad_to_multiple)
        return cls(hf_tok, config=cfg)

    @classmethod
    def from_scratch(cls, scratch: ByteLevelBPEScratch) -> FastBPETokenizer:
        """Convert a Track 1 `ByteLevelBPEScratch` tokenizer losslessly to `FastBPETokenizer`.

        Bridges the zero-black-box educational track and production ecosystems (HuggingFace /
        vLLM / SGLang). Works on both `tokenizers 0.x` and `1.x`, preserving exact vocab IDs,
        merge ranks, and special-token IDs for direct `.save("tokenizer.json")`.
        """
        _require_hf_tokenizers()

        # 1. Rebuild ByteLevel string -> ID vocab for regular tokens 0 .. 256+M-1
        base_vocab_count = 256 + len(scratch.merges)
        vocab: dict[str, int] = {}
        for tid in range(base_vocab_count):
            bl_str = _bytes_to_bytelevel_str(scratch.vocab_bytes[tid])
            if bl_str in vocab:
                raise ValueError(
                    f"Track 1 vocabulary contains duplicate byte sequence (IDs {vocab[bl_str]} "
                    f"and {tid}); cannot map losslessly to HuggingFace BPE vocab."
                )
            vocab[bl_str] = tid

        # 2. Rebuild merge rules in exact training priority order [(left_str, right_str), ...]
        hf_merges: list[tuple[str, str]] = [
            (
                _bytes_to_bytelevel_str(scratch.vocab_bytes[left_id]),
                _bytes_to_bytelevel_str(scratch.vocab_bytes[right_id]),
            )
            for left_id, right_id in scratch.merges
        ]

        # 3. Assemble equivalent normalizer-free pipeline for tokenizers 0.x or 1.x
        pattern = scratch._custom_pattern or scratch.config.pattern
        if IS_TOKENIZERS_V1:
            hf_tok = HFTokenizer(hf_models.BPE(vocab=vocab, merges=hf_merges, byte_level=True))
            hf_tok.normalizer = None
            hf_tok.pre_tokenizer = hf_pre_tokenizers.Split(
                pattern=HFRegex(pattern),
                behavior="isolated",
                invert=False,
            )
        else:
            hf_tok = HFTokenizer(hf_models.BPE(vocab=vocab, merges=hf_merges))
            hf_tok.normalizer = None
            hf_tok.pre_tokenizer = hf_pre_tokenizers.Sequence(
                [
                    hf_pre_tokenizers.Split(
                        pattern=HFRegex(pattern),
                        behavior="isolated",
                        invert=False,
                    ),
                    hf_pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
                ]
            )
        hf_tok.decoder = hf_decoders.ByteLevel()

        # 4. Register AddedTokens in ascending ID order to preserve exact Track 1 special IDs
        ordered_specials = sorted(scratch.special_tokens.items(), key=lambda kv: kv[1])
        if ordered_specials:
            hf_tok.add_special_tokens(
                [
                    AddedToken(
                        tok,
                        single_word=False,
                        lstrip=False,
                        rstrip=False,
                        normalized=False,
                        special=True,
                    )
                    for tok, _tid in ordered_specials
                ]
            )

        fast = cls(
            hf_tok,
            config=scratch.config,
            special_tokens=[tok for tok, _tid in ordered_specials],
        )

        # Invariant check: verify every special token kept its exact Track 1 ID
        for tok, expected_id in ordered_specials:
            actual_id = fast.special_tokens.get(tok)
            if actual_id != expected_id:
                raise RuntimeError(
                    f"Special token {tok!r} ID drifted after from_scratch conversion: "
                    f"expected {expected_id}, got {actual_id}."
                )
        return fast

    def pre_tokenize(self, text: str) -> list[str]:
        """Return raw pre-tokenization chunks (decoding ByteLevel chars) for regex parity checks."""
        if not text:
            return []
        pre_tok = getattr(self._tokenizer, "pre_tokenizer", None)
        if pre_tok is not None and hasattr(pre_tok, "pre_tokenize_str"):
            chunks = pre_tok.pre_tokenize_str(text)
            return [
                _bytelevel_str_to_bytes(piece).decode("utf-8", errors="replace")
                for piece, _offsets in chunks
            ]
        # In tokenizers 1.x, Split is declarative without pre_tokenize_str; use equivalent regex
        if self._fallback_pretok_re is None:
            self._fallback_pretok_re, _ = compile_pretokenizer_regex(self.config.pattern)
        return pre_tokenize_text(text, self._fallback_pretok_re)

    def _resolve_allowed_special(
        self,
        allowed_special: Literal["all", "none"] | set[str],
        allow_special: bool | None,
    ) -> Literal["all", "none"] | set[str]:
        effective: Literal["all", "none"] | set[str] = allowed_special
        if allow_special is not None:
            effective = "all" if allow_special else "none"
        if isinstance(effective, set):
            unknown = effective - set(self.special_tokens)
            if unknown:
                raise ValueError(
                    f"allowed_special contains unregistered special tokens: {sorted(unknown)}"
                )
        return effective

    def _encode_ordinary_single_v0(self, text: str) -> list[int]:
        """Bypass AddedToken matching on `0.x` to encode special-token literals as plain text."""
        ids: list[int] = []
        for piece, _offsets in self._tokenizer.pre_tokenizer.pre_tokenize_str(text):
            for tok in self._tokenizer.model.tokenize(piece):
                ids.append(int(tok.id))
        return ids

    def encode(
        self,
        text: str,
        *,
        allowed_special: Literal["all", "none"] | set[str] = "all",
        allow_special: bool | None = None,
    ) -> list[int]:
        """Encode text into a list of token IDs.

        Security controls:
        - `allowed_special="all"` (`allow_special=True`): recognize all registered special tokens.
        - `allowed_special="none"` (or `allow_special=False`): encode special-token-like text as
          ordinary bytes, blocking special-token smuggling prompt injection.
        - `set[str]`: allowlist recognizing only the specified special tokens.
        """
        if not text:
            return []
        effective = self._resolve_allowed_special(allowed_special, allow_special)

        if effective == "all":
            if IS_TOKENIZERS_V1:
                return list(
                    self._compiled.encode(
                        text,
                        add_special_tokens=False,
                        encode_special_tokens=False,
                    ).ids
                )
            return list(self._tokenizer.encode(text, add_special_tokens=False).ids)

        if effective == "none":
            if IS_TOKENIZERS_V1:
                return list(
                    self._compiled.encode(
                        text,
                        add_special_tokens=False,
                        encode_special_tokens=True,
                    ).ids
                )
            return self._encode_ordinary_single_v0(text)

        if not effective:
            return self.encode(text, allowed_special="none")

        ordered = sorted(effective, key=len, reverse=True)
        split_re = re.compile("(" + "|".join(re.escape(tok) for tok in ordered) + ")")
        ids: list[int] = []
        for seg in split_re.split(text):
            if not seg:
                continue
            if seg in effective:
                ids.append(self.special_tokens[seg])
            else:
                ids.extend(self.encode(seg, allowed_special="none"))
        return ids

    def encode_batch(
        self,
        texts: Sequence[str],
        *,
        allowed_special: Literal["all", "none"] | set[str] = "all",
        allow_special: bool | None = None,
    ) -> list[list[int]]:
        """Multi-threaded Rust batch encoding (core entry point for Module 4 `uint32` sharding).

        Dispatching thousands of documents at once into Rust's Rayon thread pool amortizes
        Python<->Rust FFI overhead and saturates all CPU cores.
        """
        text_list = list(texts)
        if not text_list:
            return []
        effective = self._resolve_allowed_special(allowed_special, allow_special)

        if effective == "all":
            if IS_TOKENIZERS_V1:
                encodings = self._compiled.encode_batch(
                    text_list,
                    add_special_tokens=False,
                    encode_special_tokens=False,
                )
            else:
                encodings = self._tokenizer.encode_batch(text_list, add_special_tokens=False)
            return [list(enc.ids) for enc in encodings]

        if effective == "none":
            if IS_TOKENIZERS_V1:
                encodings = self._compiled.encode_batch(
                    text_list,
                    add_special_tokens=False,
                    encode_special_tokens=True,
                )
                return [list(enc.ids) for enc in encodings]
            # On tokenizers>=0.20, prefer multi-threaded Rust batching via encode_special_tokens
            if hasattr(self._tokenizer, "encode_special_tokens"):
                prev = bool(self._tokenizer.encode_special_tokens)
                try:
                    self._tokenizer.encode_special_tokens = True
                    encodings = self._tokenizer.encode_batch(text_list, add_special_tokens=False)
                    return [list(enc.ids) for enc in encodings]
                finally:
                    self._tokenizer.encode_special_tokens = prev
            return [self._encode_ordinary_single_v0(t) if t else [] for t in text_list]

        # Allowlist mode
        return [self.encode(t, allowed_special=effective) for t in text_list]

    def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = False) -> str:
        """Decode a token ID sequence losslessly back to a Unicode string."""
        return str(self._runtime.decode(list(ids), skip_special_tokens=skip_special_tokens))

    def decode_token_bytes(self, token_id: int) -> bytes:
        """Return raw bytes for a single token ID (inverting ByteLevel characters)."""
        if token_id in self.id_to_special:
            return self.id_to_special[token_id].encode("utf-8")
        tok_str = self._runtime.id_to_token(int(token_id))
        if tok_str is None:
            raise KeyError(f"Invalid token_id: {token_id}")
        return _bytelevel_str_to_bytes(tok_str)

    def id_to_token_str(self, token_id: int) -> str:
        """Return a human-readable string for a single token (hex fallback for partial UTF-8)."""
        if token_id in self.id_to_special:
            return self.id_to_special[token_id]
        raw = self.decode_token_bytes(token_id)
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            return f"<bytes:{raw.hex()}>"

    def save(self, path: str | Path) -> Path:
        """Save as standard HuggingFace `tokenizer.json` (0.x / 1.x / transformers / vLLM)."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        self._tokenizer.save(str(out_path))
        return out_path

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        special_tokens: Sequence[str] = SPECIAL_TOKENS,
        config: TokenizerConfig | None = None,
    ) -> FastBPETokenizer:
        """Load a fast tokenizer from standard `tokenizer.json` (auto-compiles on `1.x`)."""
        _require_hf_tokenizers()
        hf_tok = HFTokenizer.from_file(str(Path(path)))
        return cls(hf_tok, config=config, special_tokens=special_tokens)

    def __repr__(self) -> str:
        mode = "compiled-v1" if IS_TOKENIZERS_V1 else "rust-v0"
        return (
            f"FastBPETokenizer(vocab_size={self.vocab_size}, "
            f"special_tokens={len(self.special_tokens)}, "
            f"backend={mode!r}, version={HF_TOKENIZERS_VERSION!r})"
        )


__all__ = [
    "HAS_HF_TOKENIZERS",
    "HAS_HF_TRAINERS",
    "HF_TOKENIZERS_VERSION",
    "INSTALL_GUIDANCE",
    "IS_TOKENIZERS_V1",
    "FastBPETokenizer",
    "align_special_tokens_for_vocab",
    "build_hf_tokenizer_pipeline",
]

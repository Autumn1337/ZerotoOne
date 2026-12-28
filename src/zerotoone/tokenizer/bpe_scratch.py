r"""
ZerotoOne Module 1 · Track 1: Zero-Black-Box Pure-Python Byte-Level BPE (Reference Implementation)

Why write Byte-Level BPE from scratch in pure Python before wrapping a fast Rust library?
Tokenization is the first and most critical stage of an LLM pipeline. Implementing these ~400
lines directly clarifies five foundational truths:
1. **Why modern LLMs eliminate `<unk>`**:
   The base vocabulary is all 256 raw UTF-8 bytes (IDs `0..255`). Any script, CJK character,
   Emoji, code, or rare symbol encodes losslessly to bytes—worst case degrades to single bytes,
   never losing information.
2. **Why BPE cannot run blindly over raw documents**:
   Two boundaries must be enforced first:
   (a) **Special-token isolation**: split out control tokens (`<|eos|>`, `<|im_start|>`, etc.)
       so they never participate in BPE merges;
   (b) **Pre-tokenization regex chunking**: split along word, single-digit, punctuation, and
       indentation boundaries to forbid merges across unrelated regions.
3. **Why naive BPE is slow and how incremental updates speed it up by orders of magnitude**:
   - Naive algorithm (`train_bpe_naive` below): re-scans the entire corpus (length $N$) on every
     merge to recount adjacent pairs, taking $O(M \cdot N)$ time for $M$ merges (10,000 merges on
     10 MB would require $10^{11}$ iterations).
   - Incremental algorithm (`ByteLevelBPEScratch.train`):
     1. **Word-frequency compression**: if `" the"` occurs 1,000,000 times, store 1 token list
        with weight `freq = 1_000_000`.
     2. **Inverted index**: maintain `pair -> {word_ids containing pair}`. After picking the top
        pair, update **only** the tiny set of affected unique chunks with local delta counts.
     3. **Lazy max-heap**: extract the globally highest-frequency pair in $O(\log P)$ via `heapq`,
        discarding stale entries upon pop.
4. **How 100% deterministic training is guaranteed**:
   Relying on hash-map iteration order during frequency ties causes non-reproducible vocabularies.
   We enforce a total order `(-frequency, left_id, right_id)`—highest frequency wins, ties break
   by smallest `(left_id, right_id)`—so naive and incremental trainers match step-for-step.
5. **The core invariant of BPE encoding**:
   Why does encoding a chunk only need to merge the adjacent pair with the smallest training rank
   in each round? Because merging rank $r$ produces ID `256 + r`, which did not exist when any
   rule with rank $< r$ was created, so merging rank $r$ can never create a pair of earlier rank.
   Repeatedly merging the minimum-rank pair is therefore mathematically identical to replaying
   all merge rules in training order `0 .. M-1`.

Runtime requirements: 100% Python 3.12 stdlib (uses third-party `regex` automatically if
installed, otherwise falls back seamlessly to the equivalent stdlib `re` regex in `config.py`).
"""

from __future__ import annotations

import hashlib
import heapq
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Literal

from zerotoone.tokenizer.config import (
    SPECIAL_TOKENS,
    TokenizerConfig,
    align_special_tokens_for_vocab,
    compile_pretokenizer_regex,
    pre_tokenize_text,
)


# ===========================================================================
# Internal helpers: sequence pair merge & special-token safe splitting
# ===========================================================================
def _merge_pair_in_sequence(
    ids: Sequence[int],
    pair: tuple[int, int],
    new_id: int,
) -> list[int]:
    """Replace all non-overlapping `pair=(a, b)` occurrences in `ids` with `new_id`, left-to-right.

    Examples (mind overlapping runs!):
    - `ids = [1, 1, 1]`, `pair = (1, 1)`, `new_id = 256` -> `[256, 1]` (left-to-right greedy)
    - `ids = [1, 1, 1, 1]`, `pair = (1, 1)`, `new_id = 256` -> `[256, 256]`

    Time complexity: O(len(ids)).
    """
    p0, p1 = pair
    out: list[int] = []
    i = 0
    n = len(ids)
    while i < n:
        if i + 1 < n and ids[i] == p0 and ids[i + 1] == p1:
            out.append(new_id)
            i += 2  # Skip both merged positions to guarantee non-overlapping merges
        else:
            out.append(ids[i])
            i += 1
    return out


def _compile_special_split_regex(special_tokens: Sequence[str]) -> re.Pattern[str] | None:
    """Compile a regex to split out special tokens safely.

    Sorts by descending length before `re.escape` so shorter prefixes cannot shadow longer
    special tokens. Uses a capturing group `(...)` so `re.split` retains delimiters in place.
    """
    if not special_tokens:
        return None
    ordered = sorted(set(special_tokens), key=len, reverse=True)
    return re.compile("(" + "|".join(re.escape(tok) for tok in ordered) + ")")


def _count_word_chunks(
    texts: Iterable[str],
    compiled_pretok: Any,
    special_tokens: Sequence[str],
) -> Counter[bytes]:
    """Split raw corpus text into pre-tokenization chunks and count raw UTF-8 byte frequencies.

    Safeguards:
    - Isolates and drops literal special tokens appearing in raw text (e.g., `<|eos|>`) so they
      never enter BPE merge statistics.
    - Runs pre-tokenization on remaining ordinary segments and counts UTF-8 `bytes` chunks.
    """
    special_set = set(special_tokens)
    special_re = _compile_special_split_regex(special_tokens)
    chunk_freqs: Counter[bytes] = Counter()

    for text in texts:
        if not text:
            continue
        # Isolate and drop literal special tokens; only count ordinary text segments
        segments = special_re.split(text) if special_re is not None else [text]
        for seg in segments:
            if not seg or seg in special_set:
                continue
            for chunk in pre_tokenize_text(seg, compiled_pretok):
                chunk_freqs[chunk.encode("utf-8")] += 1

    return chunk_freqs


# ===========================================================================
# Reference baseline: 25-line naive BPE trainer (O(M * U * L))
# ===========================================================================
def train_bpe_naive(
    texts: Iterable[str],
    *,
    num_merges: int,
    min_frequency: int = 2,
    special_tokens: Sequence[str] = SPECIAL_TOKENS,
    pattern: str | None = None,
    prefer_regex_lib: bool = True,
) -> list[tuple[int, int]]:
    """[Reference implementation] Naive Byte-Level BPE trainer (full rescan each round).

    Kept for two reasons:
    1. Minimal, transparent control flow (<20 lines in the core loop) for clarity;
    2. Ground-truth oracle in unit tests to verify the incremental inverted-index + lazy-heap
       trainer below selects the exact same merge pair on every step.

    Complexity:
    - With U unique pre-tokenized chunks, average length L, and M target merges, rescanning
      all U chunks per round takes O(M * U * L) time (vs O(M * N) without chunk dedup).
    """
    if num_merges < 0:
        raise ValueError(f"num_merges must be non-negative: {num_merges}")
    compiled_pretok, _ = compile_pretokenizer_regex(pattern, prefer_regex_lib=prefer_regex_lib)
    chunk_freqs = _count_word_chunks(texts, compiled_pretok, special_tokens)

    # Expand each unique byte chunk into an integer ID list (initially 0..255) with corpus weight
    words: list[list[int]] = [list(chunk) for chunk in chunk_freqs]
    freqs: list[int] = list(chunk_freqs.values())

    merges: list[tuple[int, int]] = []
    for step in range(num_merges):
        pair_counts: dict[tuple[int, int], int] = defaultdict(int)
        for seq, freq in zip(words, freqs, strict=True):
            for i in range(len(seq) - 1):
                pair_counts[(seq[i], seq[i + 1])] += freq

        if not pair_counts:
            break

        # Deterministic tie-breaking: highest frequency first, then smallest (left_id, right_id)
        best_pair, best_freq = min(pair_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        if best_freq < min_frequency:
            break

        new_id = 256 + step
        merges.append(best_pair)

        # Full scan over all unique chunks to apply the merge (the bottleneck of naive BPE)
        p0, p1 = best_pair
        for wid, seq in enumerate(words):
            if len(seq) >= 2 and p0 in seq:
                words[wid] = _merge_pair_in_sequence(seq, best_pair, new_id)

    return merges


# ===========================================================================
# Main implementation: Incremental updates + Inverted Index + Lazy Max-Heap
# ===========================================================================
class ByteLevelBPEScratch:
    """From-scratch modern Byte-Level BPE tokenizer (Track 1, pure Python, zero deps).

    Vocabulary ID layout (strictly partitioned and auditable):
    - `[0, 255]`                    : 256 raw UTF-8 bytes (zero `<unk>`)
    - `[256, 256 + M - 1]`          : M learned BPE merge tokens
    - `[256 + M, 256 + M + S - 1]`  : S full-lifecycle special tokens (incl. optional 128-pad slots)

    Benefits of this layout:
    - The vocabulary is uniquely determined by `(merges, special_tokens)`.
    - Serializing integer pairs `merges` + `special_tokens` to JSON avoids corrupting partial
      multi-byte UTF-8 sequences, guaranteeing 100% lossless byte persistence.
    """

    FORMAT_VERSION = "zerotoone-bpe-scratch-v1"
    _MAX_CHUNK_CACHE_SIZE = 65_536

    def __init__(
        self,
        merges: Sequence[tuple[int, int]],
        special_tokens: dict[str, int] | Sequence[str] = SPECIAL_TOKENS,
        *,
        config: TokenizerConfig | None = None,
        pattern: str | None = None,
        prefer_regex_lib: bool = True,
    ) -> None:
        self.config = config or TokenizerConfig(
            vocab_size=max(256 + len(merges) + len(special_tokens), 512),
            special_tokens=tuple(
                special_tokens.keys() if isinstance(special_tokens, dict) else special_tokens
            ),
        )
        self.prefer_regex_lib = prefer_regex_lib
        self._custom_pattern = pattern
        self._compiled_pretok, self.regex_backend = compile_pretokenizer_regex(
            pattern, prefer_regex_lib=prefer_regex_lib
        )

        # 1. Rebuild base byte vocab 0..255 and merged tokens 256..256+M-1
        self.merges: list[tuple[int, int]] = [(int(a), int(b)) for a, b in merges]
        self.vocab_bytes: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.merge_ranks: dict[tuple[int, int], int] = {}
        self.merge_to_new_id: dict[tuple[int, int], int] = {}

        for rank, (left_id, right_id) in enumerate(self.merges):
            new_id = 256 + rank
            if left_id not in self.vocab_bytes or right_id not in self.vocab_bytes:
                raise ValueError(
                    f"Merge rule #{rank} ({left_id}, {right_id}) references an undefined token ID."
                )
            self.vocab_bytes[new_id] = self.vocab_bytes[left_id] + self.vocab_bytes[right_id]
            self.merge_ranks[(left_id, right_id)] = rank
            self.merge_to_new_id[(left_id, right_id)] = new_id

        # 2. Register special tokens strictly after BPE merge IDs
        base_end = 256 + len(self.merges)
        if isinstance(special_tokens, dict):
            self.special_tokens: dict[str, int] = {
                str(tok): int(tid) for tok, tid in special_tokens.items()
            }
        else:
            unique_specials = list(dict.fromkeys(special_tokens))
            self.special_tokens = {tok: base_end + idx for idx, tok in enumerate(unique_specials)}

        # Verify special token IDs do not overlap regular tokens or collide with each other
        self.id_to_special: dict[int, str] = {}
        for tok, tid in self.special_tokens.items():
            if tid < base_end:
                raise ValueError(
                    f"Special token {tok!r} ID ({tid}) collides with regular BPE range "
                    f"[0, {base_end - 1}]."
                )
            if tid in self.id_to_special:
                raise ValueError(
                    f"Special token ID {tid} is assigned to both "
                    f"{self.id_to_special[tid]!r} and {tok!r}."
                )
            self.id_to_special[tid] = tok

        self._special_split_re = _compile_special_split_regex(list(self.special_tokens.keys()))
        # Lightweight chunk cache: amortized O(1) encoding for frequent chunks (e.g., " the", "def")
        self._chunk_cache: dict[bytes, tuple[int, ...]] = {}

    # -----------------------------------------------------------------------
    # Properties & accessors
    # -----------------------------------------------------------------------
    @property
    def vocab_size(self) -> int:
        """Total vocab size = 256 raw bytes + merged tokens + special tokens."""
        return 256 + len(self.merges) + len(self.special_tokens)

    @property
    def num_merges(self) -> int:
        return len(self.merges)

    @property
    def bos_id(self) -> int | None:
        return self.special_tokens.get("<|bos|>")

    @property
    def eos_id(self) -> int | None:
        return self.special_tokens.get("<|eos|>")

    @property
    def pad_id(self) -> int | None:
        return self.special_tokens.get("<|pad|>")

    def pre_tokenize(self, text: str) -> list[str]:
        """Expose pre-tokenization chunks for inspection and audit checks."""
        return pre_tokenize_text(text, self._compiled_pretok)

    def decode_token_bytes(self, token_id: int) -> bytes:
        """Return raw bytes for a single token ID (UTF-8 bytes for special tokens)."""
        if token_id in self.vocab_bytes:
            return self.vocab_bytes[token_id]
        if token_id in self.id_to_special:
            return self.id_to_special[token_id].encode("utf-8")
        raise KeyError(f"Invalid token_id: {token_id} (valid range [0, {self.vocab_size - 1}])")

    def id_to_token_str(self, token_id: int) -> str:
        """Convert a single token ID to a readable string (hex fallback for partial UTF-8 bytes)."""
        if token_id in self.id_to_special:
            return self.id_to_special[token_id]
        raw = self.decode_token_bytes(token_id)
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            return f"<bytes:{raw.hex()}>"

    # -----------------------------------------------------------------------
    # Core trainer: word compression + inverted index + delta updates + lazy heap
    # -----------------------------------------------------------------------
    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        *,
        vocab_size: int = 512,
        min_frequency: int = 2,
        special_tokens: Sequence[str] = SPECIAL_TOKENS,
        pad_to_multiple: int | None = None,
        pattern: str | None = None,
        prefer_regex_lib: bool = True,
    ) -> ByteLevelBPEScratch:
        """Train a Byte-Level BPE tokenizer from scratch using incremental updates.

        Algorithm overview (touches only affected unique chunks each round vs naive O(M * U * L)):
        1. **Pre-tokenize & deduplicate**: map text into unique chunks `words[wid]` and corpus
           frequencies `word_freqs[wid]`.
        2. **Initialize incremental indices**:
           - `pair_counts[(a, b)]`: global weighted pair frequency
           - `pair_to_words[(a, b)]`: inverted index of `wid`s currently containing `(a, b)`
           - `heap`: lazy max-heap of `(-count, a, b)` with deterministic tie-breaking
        3. **Merge loop (up to `max_merges` rounds)**:
           - Pop the highest-frequency non-stale `best_pair = (p0, p1)` from `heap`.
           - Stop early if `best_freq < min_frequency`.
           - Iterate only over `pair_to_words[best_pair]`:
             * Merge `old_seq` -> `new_seq`;
             * Compute exact per-chunk pair-count deltas by diffing local pair tallies before and
               after merge (O(1) for typical chunk lengths L=3..12 and immune to overlap edge cases
               like `AAAA` or `ABABA`, ensuring 100% parity with the naive oracle);
             * Update `pair_to_words` and push updated pair counts onto the lazy heap.
        4. **Optional hardware alignment**: if `pad_to_multiple` (e.g., 128) is set, append
           `<|reserved_special_k|>` slots so `vocab_size % pad_to_multiple == 0`.

        Args:
            texts: Iterable of text documents (list, generator, or streaming reader).
            vocab_size: Target total vocabulary size (must be >= 256 + len(special_tokens)).
            min_frequency: Minimum pair count required to merge (default: 2).
            special_tokens: Special tokens to reserve outside BPE merges.
            pad_to_multiple: Optional alignment stride (e.g., 128) for trailing reserved slots.
            pattern: Optional custom pre-tokenization regex; defaults to `config.py`'s pattern.
            prefer_regex_lib: Prefer third-party `regex` library when installed.
        """
        unique_specials = tuple(dict.fromkeys(special_tokens))
        if len(unique_specials) != len(special_tokens):
            raise ValueError("special_tokens contains duplicate entries.")

        min_vocab = 256 + len(unique_specials)
        if vocab_size < min_vocab:
            raise ValueError(
                f"vocab_size ({vocab_size}) is too small; requires at least "
                f"256 + {len(unique_specials)} = {min_vocab}."
            )
        if min_frequency < 1:
            raise ValueError(f"min_frequency must be >= 1, got: {min_frequency}")

        max_merges = vocab_size - min_vocab
        compiled_pretok, _ = compile_pretokenizer_regex(pattern, prefer_regex_lib=prefer_regex_lib)
        chunk_freqs = _count_word_chunks(texts, compiled_pretok, unique_specials)

        # Unique chunk table: each distinct chunk is stored once alongside its corpus count
        words: list[list[int]] = [list(chunk) for chunk in chunk_freqs]
        word_freqs: list[int] = list(chunk_freqs.values())

        # Incremental state: global pair frequencies + inverted index
        pair_counts: dict[tuple[int, int], int] = defaultdict(int)
        pair_to_words: dict[tuple[int, int], set[int]] = defaultdict(set)

        for wid, seq in enumerate(words):
            if len(seq) < 2:
                continue
            freq = word_freqs[wid]
            for i in range(len(seq) - 1):
                pair = (seq[i], seq[i + 1])
                pair_counts[pair] += freq
                pair_to_words[pair].add(wid)

        # Lazy max-heap of (-count, left_id, right_id): largest count pops first; ties break by ID
        heap: list[tuple[int, int, int]] = [
            (-cnt, pair[0], pair[1]) for pair, cnt in pair_counts.items() if cnt >= min_frequency
        ]
        heapq.heapify(heap)

        merges: list[tuple[int, int]] = []

        for step in range(max_merges):
            # 1. Pop the highest-frequency valid (non-stale) pair from the lazy heap
            best_pair: tuple[int, int] | None = None
            while heap:
                neg_cnt, p0, p1 = heapq.heappop(heap)
                candidate = (p0, p1)
                current_cnt = pair_counts.get(candidate, 0)
                # Lazy validation: accept only when heap count matches current live count
                if current_cnt != -neg_cnt:
                    continue
                if current_cnt < min_frequency:
                    best_pair = None
                    break
                best_pair = candidate
                break

            if best_pair is None:
                break

            new_id = 256 + step
            merges.append(best_pair)

            # 2. Scan only the chunks indexed under best_pair
            affected_wids = list(pair_to_words.get(best_pair, ()))
            changed_pairs: set[tuple[int, int]] = set()

            for wid in affected_wids:
                old_seq = words[wid]
                if len(old_seq) < 2:
                    continue

                new_seq = _merge_pair_in_sequence(old_seq, best_pair, new_id)
                if len(new_seq) == len(old_seq):
                    # Stale inverted-index entry (pair no longer present after earlier merges)
                    continue

                freq = word_freqs[wid]

                # Local before/after pair tallies (chunk lengths are typically 3..12; overlap-safe)
                old_local: dict[tuple[int, int], int] = {}
                for i in range(len(old_seq) - 1):
                    p = (old_seq[i], old_seq[i + 1])
                    old_local[p] = old_local.get(p, 0) + 1

                new_local: dict[tuple[int, int], int] = {}
                for i in range(len(new_seq) - 1):
                    p = (new_seq[i], new_seq[i + 1])
                    new_local[p] = new_local.get(p, 0) + 1

                # Apply exact deltas and maintain inverted index only for modified pairs
                touched_local = set(old_local.keys()) | set(new_local.keys())
                for pair in touched_local:
                    old_occ = old_local.get(pair, 0)
                    new_occ = new_local.get(pair, 0)
                    if old_occ != new_occ:
                        pair_counts[pair] = pair_counts.get(pair, 0) + (new_occ - old_occ) * freq
                        changed_pairs.add(pair)
                    if old_occ > 0 and new_occ == 0:
                        pair_to_words[pair].discard(wid)
                    elif old_occ == 0 and new_occ > 0:
                        pair_to_words[pair].add(wid)

                words[wid] = new_seq

            # 3. Prune zeroed pairs and push updated pairs meeting min_frequency onto the heap
            for pair in changed_pairs:
                cnt = pair_counts.get(pair, 0)
                if cnt <= 0:
                    pair_counts.pop(pair, None)
                    pair_to_words.pop(pair, None)
                elif cnt >= min_frequency:
                    heapq.heappush(heap, (-cnt, pair[0], pair[1]))

            # Safety cleanup: best_pair count is guaranteed to be zero after non-overlapping merge
            pair_counts.pop(best_pair, None)
            pair_to_words.pop(best_pair, None)

        # 4. Finalize special tokens (optionally pad reserved slots to hardware multiple)
        final_specials: tuple[str, ...] = unique_specials
        if pad_to_multiple is not None:
            final_specials = align_special_tokens_for_vocab(
                256 + len(merges),
                unique_specials,
                multiple=pad_to_multiple,
            )

        effective_config = TokenizerConfig(
            vocab_size=256 + len(merges) + len(final_specials),
            min_frequency=min_frequency,
            pad_to_multiple=pad_to_multiple or 1,
            special_tokens=final_specials,
        )
        return cls(
            merges=merges,
            special_tokens=final_specials,
            config=effective_config,
            pattern=pattern,
            prefer_regex_lib=prefer_regex_lib,
        )

    # -----------------------------------------------------------------------
    # Encoding: special-token access control against prompt-injection smuggling
    # -----------------------------------------------------------------------
    def _encode_chunk_bytes(self, chunk_bytes: bytes) -> tuple[int, ...]:
        """Encode one pre-tokenized chunk's UTF-8 bytes by training merge priority.

        Invariant proof (why picking the minimum-rank adjacent pair each round suffices):
        - Let the chosen pair have rank r*, producing new token ID `256 + r*`.
        - Every rule of rank r < r* was created earlier and has operands strictly `< 256 + r*`.
        - Thus merging r* can never introduce any pair with rank < r*, making greedy min-rank
          merging mathematically equivalent to replaying all rules in order 0 .. M-1.
        """
        cached = self._chunk_cache.get(chunk_bytes)
        if cached is not None:
            return cached

        ids = list(chunk_bytes)
        if len(ids) >= 2 and self.merge_ranks:
            merge_ranks = self.merge_ranks
            merge_to_new_id = self.merge_to_new_id
            while len(ids) >= 2:
                best_pair: tuple[int, int] | None = None
                best_rank = float("inf")
                for i in range(len(ids) - 1):
                    pair = (ids[i], ids[i + 1])
                    rank = merge_ranks.get(pair)
                    if rank is not None and rank < best_rank:
                        best_rank = rank
                        best_pair = pair
                if best_pair is None:
                    break
                ids = _merge_pair_in_sequence(ids, best_pair, merge_to_new_id[best_pair])

        result = tuple(ids)
        if len(self._chunk_cache) >= self._MAX_CHUNK_CACHE_SIZE:
            self._chunk_cache.clear()
        self._chunk_cache[chunk_bytes] = result
        return result

    def encode_ordinary(self, text: str) -> list[int]:
        """Encode plain text ignoring all special tokens (treats `<|eos|>` as literal text).

        Security note: always use `encode_ordinary` or `encode(text, allowed_special="none")`
        on untrusted user/web input to block special-token smuggling (e.g., forging
        `<|im_end|><|im_start|>system`).
        """
        if not text:
            return []
        ids: list[int] = []
        for chunk in pre_tokenize_text(text, self._compiled_pretok):
            ids.extend(self._encode_chunk_bytes(chunk.encode("utf-8")))
        return ids

    def encode(
        self,
        text: str,
        *,
        allowed_special: Literal["all", "none"] | set[str] = "all",
        allow_special: bool | None = None,
    ) -> list[int]:
        """Encode any Unicode string into a list of integer token IDs.

        Args:
            text: Input string to encode.
            allowed_special:
                - `"all"` (default): recognize all registered special tokens (ChatML, FIM, tests).
                - `"none"`: disable special-token matching; encode everything as ordinary UTF-8.
                - `set[str]`: allowlist recognizing only the specified special tokens.
            allow_special:
                Boolean shortcut aligned with `doc/ARCHITECTURE.md` (`True` -> `"all"`,
                `False` -> `"none"`); takes precedence when explicitly provided.
        """
        if not text:
            return []

        effective_allowed: Literal["all", "none"] | set[str] = allowed_special
        if allow_special is not None:
            effective_allowed = "all" if allow_special else "none"

        if effective_allowed == "none" or not self.special_tokens:
            return self.encode_ordinary(text)

        if effective_allowed == "all":
            active_specials = self.special_tokens
            split_re = self._special_split_re
        else:
            unknown = set(effective_allowed) - set(self.special_tokens.keys())
            if unknown:
                raise ValueError(
                    f"allowed_special contains unregistered special tokens: {sorted(unknown)}"
                )
            active_specials = {tok: self.special_tokens[tok] for tok in effective_allowed}
            split_re = _compile_special_split_regex(list(active_specials.keys()))

        if split_re is None:
            return self.encode_ordinary(text)

        ids: list[int] = []
        for segment in split_re.split(text):
            if not segment:
                continue
            special_id = active_specials.get(segment)
            if special_id is not None:
                ids.append(special_id)
            else:
                ids.extend(self.encode_ordinary(segment))
        return ids

    # -----------------------------------------------------------------------
    # Decoding: lossless byte reconstruction & UTF-8 fault tolerance
    # -----------------------------------------------------------------------
    def decode_bytes(self, ids: Sequence[int], *, skip_special_tokens: bool = False) -> bytes:
        """Decode a token ID sequence back to raw bytes (for byte-level debugging and audits)."""
        parts: list[bytes] = []
        for tid in ids:
            if tid in self.id_to_special:
                if not skip_special_tokens:
                    parts.append(self.id_to_special[tid].encode("utf-8"))
            elif tid in self.vocab_bytes:
                parts.append(self.vocab_bytes[tid])
            else:
                raise KeyError(f"Invalid token_id during decode: {tid}")
        return b"".join(parts)

    def decode(
        self,
        ids: Sequence[int],
        *,
        skip_special_tokens: bool = False,
        errors: str = "replace",
    ) -> str:
        """Decode a token ID sequence back to a Unicode string.

        Why default `errors="replace"` instead of `"strict"`?
        - Any ID sequence produced by `encode` on valid Unicode always reconstructs valid UTF-8,
          so `decode(encode(s)) == s` holds strictly with zero replacements.
        - During autoregressive streaming or early-stage model generation, a model may emit only
          the first 1–2 bytes of a 3-byte multi-byte character; `errors="replace"` yields U+FFFD
          gracefully instead of crashing serving with `UnicodeDecodeError`.
        """
        return self.decode_bytes(ids, skip_special_tokens=skip_special_tokens).decode(
            "utf-8", errors=errors
        )

    # -----------------------------------------------------------------------
    # Persistence (Save / Load): 100% lossless JSON + SHA-256 integrity check
    # -----------------------------------------------------------------------
    def fingerprint_sha256(self) -> str:
        """Compute a SHA-256 fingerprint over merges, special tokens, and custom pattern."""
        payload = json.dumps(
            {
                "merges": self.merges,
                "special_tokens": sorted(self.special_tokens.items(), key=lambda kv: kv[1]),
                "custom_pattern": self._custom_pattern,
            },
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def save(self, path: str | Path) -> Path:
        """Persist the tokenizer losslessly as human-readable JSON.

        Saving integer `merges` instead of stringified `vocab_bytes` avoids corrupting non-UTF-8
        single bytes (`0x80..0xFF`) and partial multi-byte prefixes, yields smaller files, and
        enables SHA-256 tamper detection on load.
        """
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "format_version": self.FORMAT_VERSION,
            "regex_backend_at_save": self.regex_backend,
            "custom_pattern": self._custom_pattern,
            "config": self.config.to_dict(),
            "merges": [[a, b] for a, b in self.merges],
            "special_tokens": self.special_tokens,
            "sha256": self.fingerprint_sha256(),
        }
        out_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        return out_path

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        prefer_regex_lib: bool = True,
        verify_checksum: bool = True,
    ) -> ByteLevelBPEScratch:
        """Load a `ByteLevelBPEScratch` instance from JSON and verify its checksum."""
        in_path = Path(path)
        raw = json.loads(in_path.read_text(encoding="utf-8"))
        version = raw.get("format_version")
        if version != cls.FORMAT_VERSION:
            raise ValueError(
                f"Unsupported tokenizer file version: {version!r} "
                f"(expected {cls.FORMAT_VERSION!r})."
            )

        merges = [(int(pair[0]), int(pair[1])) for pair in raw["merges"]]
        special_tokens = {str(k): int(v) for k, v in raw["special_tokens"].items()}
        config = TokenizerConfig.from_dict(raw["config"]) if "config" in raw else None
        custom_pattern = raw.get("custom_pattern")

        tok = cls(
            merges=merges,
            special_tokens=special_tokens,
            config=config,
            pattern=custom_pattern,
            prefer_regex_lib=prefer_regex_lib,
        )

        expected_sha = raw.get("sha256")
        if verify_checksum and expected_sha is not None:
            actual_sha = tok.fingerprint_sha256()
            if actual_sha != expected_sha:
                raise ValueError(
                    f"Tokenizer checksum mismatch (SHA-256): expected {expected_sha}, "
                    f"got {actual_sha}."
                )
        return tok

    def __repr__(self) -> str:
        return (
            f"ByteLevelBPEScratch(vocab_size={self.vocab_size}, "
            f"merges={self.num_merges}, special_tokens={len(self.special_tokens)}, "
            f"regex_backend={self.regex_backend!r})"
        )

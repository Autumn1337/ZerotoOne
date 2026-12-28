"""Build per-document supervision before bin packing so packing order never alters valid targets."""

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from itertools import chain

import numpy as np

from .tokenizer_utils import count_valid_utf8_bytes


def apply_fim(doc_tokens, *, fim_rate, prefix_id, middle_id, suffix_id, rng, mode="psm"):
    """Apply FIM to document body; SPM places prefix after middle token so the tail is contiguous prefix + middle."""
    parts = _fim_parts(
        doc_tokens,
        fim_rate=fim_rate,
        prefix_id=prefix_id,
        middle_id=middle_id,
        suffix_id=suffix_id,
        rng=rng,
        mode=mode,
    )
    return list(chain.from_iterable(parts))


def _fim_parts(tokens, *, fim_rate, prefix_id, middle_id, suffix_id, rng, mode="psm"):
    """Rearrange views when reading shards to avoid copying entire repositories per training sample."""
    if not 0 <= fim_rate <= 1 or mode not in ("psm", "spm"):
        raise ValueError("Invalid FIM parameters")
    if len(tokens) < 8 or rng.random() >= fim_rate:
        return (tokens,)
    if hasattr(rng, "integers"):
        a, b = sorted(rng.choice(len(tokens) - 1, 2, replace=False) + 1)
    else:
        a, b = sorted(rng.sample(range(1, len(tokens)), 2))
    if mode == "spm":
        return (prefix_id, suffix_id), tokens[b:], (middle_id,), tokens[:b]
    return (prefix_id,), tokens[:a], (suffix_id,), tokens[b:], (middle_id,), tokens[a:b]


@dataclass(frozen=True)
class PackedSequence:
    input_ids: np.ndarray
    target_ids: np.ndarray
    doc_ids: np.ndarray
    utf8_byte_count: int
    num_docs: int
    truncated_docs: int


@dataclass(frozen=True)
class _Span:
    tokens: np.ndarray
    next_token: int = -100
    truncated: bool = False


class BestFitDocumentPacker:
    def __init__(
        self,
        seq_len: int,
        eos_id: int,
        pad_id: int,
        nbytes_table: np.ndarray | None = None,
        best_fit_window: int = 64,
    ):
        if seq_len <= 0 or best_fit_window <= 0:
            raise ValueError("Sequence length and packing window must be positive")
        self.seq_len = seq_len
        self.eos_id = eos_id
        self.pad_id = pad_id
        self.nbytes_table = nbytes_table
        self.best_fit_window = best_fit_window

    def _render(self, spans: list[_Span]) -> PackedSequence:
        inputs = np.full(self.seq_len, self.pad_id, dtype=np.int64)
        targets = np.full(self.seq_len, -100, dtype=np.int64)
        docs = np.full(self.seq_len, -1, dtype=np.int32)
        start = 0
        for i, span in enumerate(spans):
            # Only the final span may cross sample boundaries. Right-align continuations when
            # reserved slots go unused to avoid prediction targets on padding boundaries while
            # keeping supervision on the first token of the next chunk.
            if span.next_token != -100:
                start = self.seq_len - len(span.tokens)
            end = start + len(span.tokens)
            inputs[start:end] = span.tokens
            docs[start:end] = i
            # t_last -> eos is valid; eos -> next doc is always masked. Only chunk boundaries look one token ahead.
            targets[start : end - 1] = span.tokens[1:]
            targets[end - 1] = span.next_token
            start = end
        size = (
            0 if self.nbytes_table is None else count_valid_utf8_bytes(targets, self.nbytes_table)
        )
        return PackedSequence(
            inputs, targets, docs, size, len(spans), sum(s.truncated for s in spans)
        )

    def _spans(self, documents):
        for doc in documents:
            tokens = np.asarray(doc, dtype=np.int64)
            if not tokens.size:
                continue
            if tokens[-1] != self.eos_id:
                tokens = np.append(tokens, self.eos_id)
            for start in range(0, len(tokens), self.seq_len):
                end = start + self.seq_len
                after = int(tokens[end]) if end < len(tokens) else -100
                yield _Span(tokens[start:end], after, len(tokens) > self.seq_len)

    def pack(self, documents: Iterable[Sequence[int]]) -> Iterator[PackedSequence]:
        """Keep a bounded pool of open bins; pick the tightest fit and flush the oldest bin when the window is full."""
        bins: list[list[_Span]] = []
        rooms: list[int] = []
        for span in self._spans(documents):
            size = len(span.tokens)
            if size == self.seq_len:
                yield self._render([span])
                continue
            best = min(
                (i for i, r in enumerate(rooms) if r >= size), key=rooms.__getitem__, default=None
            )
            if best is None:
                if len(bins) == self.best_fit_window:
                    rooms.pop(0)
                    yield self._render(bins.pop(0))
                best = len(bins)
                bins.append([])
                rooms.append(self.seq_len)
            bins[best].append(span)
            rooms[best] -= size
            if not rooms[best]:
                rooms.pop(best)
                yield self._render(bins.pop(best))
        for spans in bins:
            yield self._render(spans)

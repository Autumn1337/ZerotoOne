"""Global sample index determines domain, in-domain ordinal, and document slices; DP only partitions indices."""

from __future__ import annotations

import math
import random
from bisect import bisect_right
from fractions import Fraction
from functools import lru_cache
from itertools import accumulate
from operator import itemgetter
from typing import TYPE_CHECKING

import numpy as np

from .packing import BestFitDocumentPacker, PackedSequence, _fim_parts, _Span
from .shards import DatasetManifest, ShardReader

if TYPE_CHECKING:
    import torch

    from ..train.cursor import TopologySafeCursor


def _slice_parts(parts, start, take):
    """Copy only the current window, plus one extra token as cross-chunk target."""
    skip, need = start, take + 1
    pieces = []
    for part in parts:
        if skip >= len(part):
            skip -= len(part)
            continue
        piece = part[skip : skip + need]
        pieces.append(piece)
        need -= len(piece)
        skip = 0
        if not need:
            break
    if not pieces:
        return
    tokens = np.asarray(pieces[0]) if len(pieces) == 1 else np.concatenate(pieces)
    after = -100 if need else int(tokens[-1])
    yield _Span(tokens[:take], after, bool(start or not need))


def _window_order(lengths, phase, seq_len):
    """Window total length is fixed so random access only recomputes the local window; prefer fitting whole documents into remaining space."""
    pending = sorted(lengths)
    order = []
    while pending:
        room = seq_len - phase
        i = bisect_right(pending, room, key=itemgetter(0))
        # When none fit, split the longest document and leave shorter ones for subsequent gaps.
        length, idx = pending.pop(i - 1)
        order.append((length, idx))
        phase = (phase + length) % seq_len
    return order


class _DomainStream:
    """Derive virtual addresses from doc index, reserving 1 EOS slot and 3 optional FIM slots per document.

    This avoids scanning document bodies for random seeking and avoids storing variable-length
    packing state in checkpoints. Unused slots from docs already ending in EOS or below the
    FIM length threshold are isolated as padding by the packer.
    """

    def __init__(self, shards, seed, fim_cfg):
        self.shards = list(shards)
        rng = random.Random(seed)
        rng.shuffle(self.shards)
        self.fim = dict(fim_cfg or {})
        rate = Fraction(str(self.fim.pop("fim_rate", 0)))
        if not 0 <= rate <= 1:
            raise ValueError("FIM rate out of range")
        self.p, self.q = rate.as_integer_ratio()
        self.phase = rng.randrange(self.q)
        self.doc_starts = list(accumulate((s.num_docs for s in self.shards), initial=0))
        self.starts = [0]
        for i, s in enumerate(self.shards):
            n = self.doc_starts[i]
            size = s.num_tokens + self._extra(n + s.num_docs) - self._extra(n)
            self.starts.append(self.starts[-1] + size)
        # Keep caches per loader so a global lru_cache does not retain destroyed datasets.
        self.reader = lru_cache(maxsize=16)(ShardReader)
        self.order = lru_cache(maxsize=32)(_window_order)

    def _extra(self, n):
        # Adjacent differences of cumulative quota determine whether document n uses FIM.
        return n + 3 * ((n * self.p + self.phase) // self.q)

    def spans(self, ordinal, packer, seed):
        size = self.starts[-1]
        seq_len, window = packer.seq_len, packer.best_fit_window
        cycle, pos = divmod(ordinal * seq_len, size)
        remaining = seq_len
        while remaining:
            shard = bisect_right(self.starts, pos) - 1
            meta = self.shards[shard]
            reader = self.reader(meta.path)
            if (reader.num_docs, reader.num_tokens, reader.vocab_size) != (
                meta.num_docs,
                meta.num_tokens,
                meta.vocab_size,
            ):
                raise ValueError("Shard header does not match manifest")
            base = self.doc_starts[shard]
            origin = self.starts[shard] - self._extra(base)

            def address(i, r=reader, first=base, offset=origin):
                return offset + int(r.offsets[i]) + self._extra(first + i)

            # Reordering occurs only within fixed windows, so window boundaries remain directly binary-searchable.
            windows = range(0, reader.num_docs, window)
            first = windows[bisect_right(windows, pos, key=address) - 1]
            last = min(first + window, reader.num_docs)
            lengths = tuple((address(i + 1) - address(i), i) for i in range(first, last))
            left = address(first)
            phase = (cycle * size + left) % seq_len
            for length, i in self.order(lengths, phase, seq_len):
                left += length
                if left <= pos:
                    continue
                start = pos + length - left
                take = min(remaining, left - pos)
                doc = reader.get_doc(i)
                if doc[-1] == packer.eos_id:
                    doc = doc[:-1]
                parts = (doc,)
                idx = base + i
                if self._extra(idx + 1) - self._extra(idx) == 4 and len(doc) >= 8:
                    rng = random.Random(f"{seed}/{cycle}/{idx}")
                    parts = _fim_parts(doc, fim_rate=1, rng=rng, **self.fim)
                yield from _slice_parts((*parts, (packer.eos_id,)), start, take)
                pos += take
                remaining -= take
                if not remaining:
                    break
            if pos == size:
                cycle += 1
                pos = 0


class PackedShardDataLoader:
    """Cursor is read-only; Trainer commits global consumption uniformly after step completion or skip."""

    def __init__(
        self,
        manifest: DatasetManifest,
        domain_weights: dict[str, float],
        seq_len: int,
        dataset_seed: int,
        eos_id: int,
        pad_id: int,
        nbytes_table: np.ndarray | None = None,
        fim_cfg: dict | None = None,
        device: str | torch.device = "cpu",
        *,
        best_fit_window: int = 64,
    ):
        if not domain_weights or any(
            w < 0 or not math.isfinite(w) for w in domain_weights.values()
        ):
            raise ValueError("Domain weights must be non-negative and finite")
        self.dataset_seed = dataset_seed
        self.manifest_hash = manifest.manifest_hash
        self.device = device
        self.packer = BestFitDocumentPacker(seq_len, eos_id, pad_id, nbytes_table, best_fit_window)
        weights = {d: Fraction(str(w)) for d, w in sorted(domain_weights.items()) if w}
        remaining = sum(weights.values())
        if not remaining:
            raise ValueError("At least one positive-weight domain is required")
        self.streams = []
        active = [s for s in manifest.shards if s.domain in weights]
        if (
            len({s.vocab_size for s in active}) > 1
            or len({s.tokenizer_sha256 for s in active if s.tokenizer_sha256}) > 1
        ):
            raise ValueError("Mixed incompatible vocabularies across shards")
        for domain, weight in weights.items():
            shards = [s for s in active if s.domain == domain]
            if not shards:
                raise ValueError(f"Domain {domain} has no shards")
            stream = _DomainStream(
                shards, f"{dataset_seed}/{domain}", fim_cfg if domain == "code" else None
            )
            p, q = (weight / remaining).as_integer_ratio()
            self.streams.append((stream, p, q))
            remaining -= weight

    def sample(self, sample_idx: int, epoch: int = 0) -> PackedSequence:
        """Assign remaining ordinals per domain; the first n samples take floor((p*n + phase) / q) items without floating-point drift."""
        if sample_idx < 0:
            raise ValueError("Sample index cannot be negative")
        n = sample_idx
        seed = f"{self.dataset_seed}/{epoch}"
        rng = random.Random(seed)
        for stream, p, q in self.streams:
            used, residue = divmod(n * p + rng.randrange(q), q)
            if residue + p >= q:
                # Rotate in-domain stream along sample boundaries so epochs do not always start at the first shard.
                count = max(1, stream.starts[-1] // self.packer.seq_len)
                ordinal = used + rng.randrange(count)
                spans = stream.spans(ordinal, self.packer, seed)
                return self.packer._render(list(spans))
            n -= used
        raise AssertionError("Final domain must receive all remaining samples")

    def batches_for_step(
        self,
        cursor: TopologySafeCursor,
        global_batch_samples: int,
        dp_rank: int = 0,
        dp_size: int = 1,
        micro_batch_size: int | None = None,
    ):
        # Avoid importing training runtime during ETL and random shard access.
        import torch

        from ..model.rope import build_packed_layout

        if cursor.dataset_seed != self.dataset_seed or cursor.seq_len != self.packer.seq_len:
            raise ValueError("Cursor seed or sequence length mismatch")
        if cursor.manifest_hash is not None and cursor.manifest_hash != self.manifest_hash:
            raise ValueError("Cursor and shard manifest mismatch")
        indices = cursor.slice_for_step(global_batch_samples, dp_rank, dp_size)
        batch_size = len(indices) if micro_batch_size is None else micro_batch_size
        if batch_size < 1 or not indices:
            raise ValueError("Each rank requires at least one sample")
        for start in range(0, len(indices), batch_size):
            ids = indices[start : start + batch_size]
            samples = [self.sample(i, cursor.epoch) for i in ids]

            def stack(name, rows=samples):
                return torch.from_numpy(np.stack([getattr(s, name) for s in rows])).to(self.device)

            inputs, targets, docs = stack("input_ids"), stack("target_ids"), stack("doc_ids")
            yield dict(
                input_ids=inputs,
                target_ids=targets,
                doc_ids=docs,
                packed_layout=build_packed_layout(docs, targets),
                sample_ids=torch.tensor(list(ids), device=self.device, dtype=torch.long),
                utf8_byte_count=sum(s.utf8_byte_count for s in samples),
            )

"""Normalize cross-entropy by the raw UTF-8 byte count of predicted targets."""

import math
from collections.abc import Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from itertools import batched
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from zerotoone.model import build_packed_layout


def token_nbytes_table(tokenizer) -> np.ndarray:
    """A single token may be a partial UTF-8 code point; decoding to str before counting would introduce replacement characters."""
    return np.array(
        [
            0 if i in tokenizer.id_to_special else len(tokenizer.decode_token_bytes(i))
            for i in range(tokenizer.vocab_size)
        ],
        dtype=np.int32,
    )


def safe_encode_text(tokenizer, text: str) -> list[int]:
    return tokenizer.encode(text, allowed_special="none")


@dataclass(frozen=True)
class DomainBPBResult:
    """ce_nats is the mean cross-entropy per valid target token."""

    domain: str
    bpb: float
    ce_nats: float
    ppl: float
    valid_tokens: int
    total_utf8_bytes: int
    num_docs: int


@dataclass(frozen=True)
class BPBReport:
    domains: dict[str, DomainBPBResult]
    overall: DomainBPBResult


@contextmanager
def _evaluating(model, device, bf16=False):
    device = next(model.parameters()).device if device is None else torch.device(device)
    training = model.training
    model.eval()
    eager = (
        torch.compiler.set_stance("force_eager")
        if hasattr(torch, "compiler") and hasattr(torch.compiler, "set_stance")
        else nullcontext()
    )
    try:
        with (
            eager,
            torch.inference_mode(),
            torch.autocast(device.type, torch.bfloat16, enabled=bf16),
        ):
            yield device
    finally:
        model.train(training)


def _rows(documents, table, seq_len, counts):
    """Pack short documents whole; slide long documents by half a window, using overlaps strictly as context."""
    row = np.empty((3, seq_len), dtype=np.int64)
    used = 0
    for doc, ids in enumerate(documents):
        ids = np.asarray(ids, dtype=np.int64)
        counts[3] += 1
        if len(ids) < 2:
            continue
        if ids.min() < 0 or ids.max() >= len(table):
            raise ValueError("Shard token ID exceeds byte table range")
        # Position i predicts i+1; the first token of each doc has no left context, and the final position has no cross-doc target.
        start = scored = 0
        while scored < len(ids) - 1:
            end = min(len(ids), start + seq_len)
            size = end - start
            if used + size > seq_len:
                yield row[:, :used]
                row = np.empty_like(row)
                used = 0
            x, y, docs = row[:, used : used + size]
            x[:] = ids[start:end]
            docs.fill(doc)
            y.fill(-100)
            stop = min(end, len(ids) - 1)
            targets = ids[scored + 1 : stop + 1]
            sizes = table[targets]
            y[scored - start : stop - start] = np.where(sizes, targets, -100)
            counts[2] += int(sizes.sum())
            used += size
            scored = stop
            start += max(1, seq_len // 2)
    if used:
        yield row[:, :used]


def _result(domain, counts):
    ce, tokens, nbytes, docs = counts
    if not nbytes or not tokens:
        raise ValueError(f"Domain {domain} has no predictable non-special tokens")
    mean = ce / tokens
    return DomainBPBResult(
        domain,
        ce / (nbytes * math.log(2)),
        mean,
        math.exp(mean),
        int(tokens),
        int(nbytes),
        int(docs),
    )


def _evaluate(
    model,
    table,
    sources,
    read_docs,
    seq_len,
    batch_size,
    device,
    bf16,
    *,
    distributed: bool | None = None,
):
    if seq_len < 1 or batch_size < 1:
        raise ValueError("seq_len and batch_size must be positive")
    if distributed is None:
        distributed = dist.is_initialized()
    rank, world = (dist.get_rank(), dist.get_world_size()) if distributed else (0, 1)
    domains = {}
    total = np.zeros(4)
    with _evaluating(model, device, bf16) as device:
        for domain in sorted(sources):
            counts = [0.0, 0, 0, 0]
            documents = read_docs(sources[domain], rank, world)
            for rows in batched(_rows(documents, table, seq_len, counts), batch_size):
                width = max(row.shape[1] for row in rows)
                batch = np.zeros((3, len(rows), width), dtype=np.int64)
                batch[1].fill(-100)
                batch[2].fill(-1)
                for i, row in enumerate(rows):
                    batch[:, i, : row.shape[1]] = row
                x, y, docs = torch.from_numpy(batch).to(device)
                layout = build_packed_layout(docs, y, compute_cu_seqlens=False)
                h, _, _ = model.forward_hidden(x, packed_layout=layout)
                loss = model.compute_loss(h, y, reduction="sum", z_loss_coeff=0.0)
                counts[0] += loss.ce_loss.item()
                counts[1] += loss.valid_tokens
            if distributed:
                backend_device = device if dist.get_backend() == "nccl" else "cpu"
                sums = torch.tensor(counts, device=backend_device, dtype=torch.float64)
                dist.all_reduce(sums)
                counts = sums.tolist()
            domains[domain] = _result(domain, counts)
            total += counts
    return BPBReport(domains, _result("overall", total.tolist()))


def evaluate_bpb_texts(
    model,
    tokenizer,
    domain_texts: dict[str, Sequence[str]],
    *,
    seq_len: int = 1024,
    batch_size: int = 4,
    device=None,
    autocast_bf16: bool = False,
    distributed: bool | None = None,
) -> BPBReport:
    """Partition across the process group and reduce by default; set distributed=False to evaluate all docs locally."""

    def read_docs(texts, rank, world):
        for i in range(rank, len(texts), world):
            yield safe_encode_text(tokenizer, texts[i])

    return _evaluate(
        model,
        token_nbytes_table(tokenizer),
        domain_texts,
        read_docs,
        seq_len,
        batch_size,
        device,
        autocast_bf16,
        distributed=distributed,
    )


def _shard_docs(paths, rank, world, vocab_size, max_tokens_per_domain):
    from zerotoone.data.shards import ShardReader

    remaining = max_tokens_per_domain
    for path in paths:
        shard = ShardReader(path)
        if shard.vocab_size != vocab_size:
            raise ValueError("Shard vocab size does not match byte table")
        for i in range(rank, shard.num_docs, world):
            limit = None if remaining is None else remaining - int(shard.offsets[i])
            if limit is not None and limit <= 0:
                break
            yield shard.get_doc(i)[:limit]
        rank = (rank - shard.num_docs) % world
        if remaining is not None:
            remaining -= shard.num_tokens
            if remaining <= 0:
                break


def evaluate_bpb_shards(
    model,
    nbytes_table: np.ndarray,
    domain_shard_paths: dict[str, Sequence[Path]],
    *,
    seq_len: int = 1024,
    batch_size: int = 4,
    max_tokens_per_domain: int | None = None,
    device=None,
    autocast_bf16: bool = False,
    distributed: bool | None = None,
) -> BPBReport:
    """Cap total token budget per domain first; partition across the process group by default, or evaluate locally when distributed=False."""
    if max_tokens_per_domain is not None and max_tokens_per_domain < 1:
        raise ValueError("max_tokens_per_domain must be positive")

    def read_docs(paths, rank, world):
        return _shard_docs(paths, rank, world, len(nbytes_table), max_tokens_per_domain)

    return _evaluate(
        model,
        nbytes_table,
        domain_shard_paths,
        read_docs,
        seq_len,
        batch_size,
        device,
        autocast_bf16,
        distributed=distributed,
    )

"""Measure body text in UTF-8 bytes; only the data pipeline may inject control tokens."""

import hashlib
from collections.abc import Sequence
from pathlib import Path

import numpy as np


def safe_encode_batch(tokenizer, texts: Sequence[str]) -> list[list[int]]:
    """Keep the batch fast path for clean docs; encode literal special-token strings as ordinary bytes."""
    specials = tokenizer.id_to_special.values()
    custom = tuple(s for s in specials if "<|" not in s)
    groups = {"all": [], "none": []}
    for i, text in enumerate(texts):
        candidates = specials if "<|" in text else custom
        mode = "none" if candidates and any(s in text for s in candidates) else "all"
        groups[mode].append(i)

    result = [[] for _ in texts]
    for mode, indices in groups.items():
        if not indices:
            continue
        batch = [texts[i] for i in indices]
        if hasattr(tokenizer, "encode_batch"):
            ids = tokenizer.encode_batch(batch, allowed_special=mode)
        else:
            ids = [tokenizer.encode(t, allowed_special=mode) for t in batch]
        for i, row in zip(indices, ids, strict=True):
            result[i] = row
    return result


def build_token_nbytes_table(tokenizer) -> np.ndarray:
    """BPE can split a single code point across multiple tokens; decoding per token would introduce replacement characters."""
    return np.fromiter(
        (
            0 if i in tokenizer.id_to_special else len(tokenizer.decode_token_bytes(i))
            for i in range(tokenizer.vocab_size)
        ),
        dtype=np.int32,
        count=tokenizer.vocab_size,
    )


def count_valid_utf8_bytes(target_ids: np.ndarray, nbytes_table: np.ndarray) -> int:
    return int(nbytes_table[target_ids[target_ids >= 0]].sum(dtype=np.int64))


def tokenizer_sha256(path: str | Path) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

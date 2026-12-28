"""Index only first-seen documents. Reduce signatures in blocks to bound permutation matrix peak memory."""

import re
from collections.abc import Iterator
from dataclasses import dataclass
from hashlib import blake2b
from itertools import batched
from zlib import crc32

import numpy as np

from .config import DedupConfig
from .filters import is_cjk

try:
    from xxhash import xxh3_64_intdigest as _hash64
except ImportError:

    def _hash64(data: bytes) -> int:
        return int.from_bytes(blake2b(data, digest_size=8).digest(), "little")


WORD_RE = re.compile(r"\w+")


def normalize(text: str) -> str:
    return " ".join(text.lower().split())


def ngrams(text: str, width: int, cjk: bool) -> Iterator[str]:
    """Word n-grams ignoring punctuation for English; contiguous character n-grams ignoring whitespace for CJK."""
    if cjk:
        chars = "".join(text.split())
        for i in range(len(chars) - width + 1):
            yield chars[i : i + width]
    else:
        words = WORD_RE.findall(text)
        for i in range(len(words) - width + 1):
            yield " ".join(words[i : i + width])


@dataclass
class DedupStats:
    unique_docs: int = 0
    duplicate_docs: int = 0
    unique_bytes: int = 0
    duplicate_bytes: int = 0

    def record(self, text: str, duplicate: bool):
        size = len(text.encode("utf-8"))
        if duplicate:
            self.duplicate_docs += 1
            self.duplicate_bytes += size
        else:
            self.unique_docs += 1
            self.unique_bytes += size


class ExactDocumentDeduper:
    def __init__(self, cfg: DedupConfig | None = None):
        self.cfg = cfg or DedupConfig()
        self.stats = DedupStats()
        self._seen: set[int] = set()

    def is_duplicate(self, text: str, *, normalized: str | None = None) -> bool:
        duplicate = False
        if self.cfg.exact:
            key = _hash64((normalize(text) if normalized is None else normalized).encode())
            duplicate = key in self._seen
            self._seen.add(key)
        self.stats.record(text, duplicate)
        return duplicate


# Largest 32-bit prime. Since a, b < _PRIME and x is CRC32, a*x + b never overflows uint64.
_PRIME = 4_294_967_291


class MinHashLSHDeduper:
    """Each column is an invertible affine permutation over a prime field; a hit requires all rows in a band to match."""

    def __init__(self, cfg: DedupConfig | None = None):
        c = self.cfg = cfg or DedupConfig()
        if min(c.bands, c.rows, c.shingle_size) < 1 or c.bands * c.rows != c.num_perm:
            raise ValueError(
                "bands, rows, and shingle_size must be positive integers with bands * rows == num_perm"
            )
        rng = np.random.default_rng(c.seed)
        self._a = rng.integers(1, _PRIME, size=c.num_perm, dtype=np.uint64)
        self._b = rng.integers(0, _PRIME, size=c.num_perm, dtype=np.uint64)
        self._bands: list[set[int]] = [set() for _ in range(c.bands)]
        self.stats = DedupStats()

    def signature(self, text: str) -> np.ndarray:
        return self.signature_normalized(normalize(text))

    def signature_normalized(self, text: str) -> np.ndarray:
        shingles = ngrams(text, self.cfg.shingle_size, not text.isascii() and is_cjk(text))
        # Fix the underlying hash so optional xxhash availability does not alter MinHash signatures.
        hashes = map(crc32, map(str.encode, shingles))
        minima = np.full(self.cfg.num_perm, _PRIME, dtype=np.uint64)
        for block in batched(hashes, 2048):
            values = np.asarray(block, dtype=np.uint64)[:, None] * self._a
            values += self._b
            values %= _PRIME
            np.minimum(minima, values.min(axis=0), out=minima)
        if minima[0] == _PRIME:
            # Short documents shorter than one shingle still get distinct signatures instead of colliding into one empty bucket.
            minima = ((crc32(text.encode()) % _PRIME) * self._a + self._b) % _PRIME
        return minima.astype("<u4")

    def is_duplicate(self, text: str, *, signature: np.ndarray | None = None) -> bool:
        duplicate = False
        if self.cfg.minhash:
            if signature is None:
                signature = self.signature(text)
            rows = signature.reshape(self.cfg.bands, self.cfg.rows)
            keys = []
            for seen, band in zip(self._bands, rows, strict=True):
                key = _hash64(band.tobytes())
                if key in seen:
                    duplicate = True
                    break
                keys.append(key)
            else:
                for seen, key in zip(self._bands, keys, strict=True):
                    seen.add(key)
        self.stats.record(text, duplicate)
        return duplicate

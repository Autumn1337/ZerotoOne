"""Z1SHARD1 offsets are measured in tokens; header, payload, and index are explicitly little-endian."""

import hashlib
import json
import os
import struct
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from numbers import Integral
from pathlib import Path
from uuid import uuid4

import numpy as np

MAGIC = b"Z1SHARD1"
VERSION = 1
HEADER = struct.Struct("<8sIIIIQQQ16s")
_OFFSET = struct.Struct("<Q")
_DTYPES = {1: np.dtype("<u2"), 2: np.dtype("<u4")}


def _sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _json(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


@dataclass(frozen=True)
class ShardMeta:
    path: str
    domain: str
    dtype_code: int
    vocab_size: int
    num_tokens: int
    num_docs: int
    total_utf8_bytes: int
    tokenizer_sha256: str
    sha256: str
    idx_sha256: str
    version: int = VERSION


class ShardWriter:
    """Roll shards on whole-document boundaries; oversized single documents occupy their own shard and enter the manifest only after metadata publication."""

    def __init__(
        self,
        output_dir: str | Path,
        *,
        domain: str,
        vocab_size: int,
        max_tokens_per_shard: int = 100_000_000,
        tokenizer_sha256: str = "",
        file_prefix: str | None = None,
    ):
        if not 0 < vocab_size < 2**32 or max_tokens_per_shard <= 0:
            raise ValueError("Invalid vocab size or max tokens per shard")
        prefix = domain if file_prefix is None else file_prefix
        if not domain or Path(domain).name != domain:
            raise ValueError("Domain must be a single path component")
        if not prefix or Path(prefix).name != prefix:
            raise ValueError("File prefix must be a single path component")
        self.root = Path(output_dir).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.domain = domain
        self.file_prefix = prefix
        self.vocab_size = vocab_size
        self.max_tokens_per_shard = max_tokens_per_shard
        self.tokenizer_sha256 = tokenizer_sha256
        self.dtype_code = 1 if vocab_size <= 65536 else 2
        self.shards: list[ShardMeta] = []
        self._files = None
        self._closed = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self.close()
        else:
            self._closed = True
            if self._files:
                self._files.close()
                self._files = None

    def _start(self):
        path = self.root / f"{self.file_prefix}-{len(self.shards):06d}.bin"
        self._paths = (path, path.with_suffix(".idx"), path.with_suffix(".meta.json"))
        self._temps = [p.with_name(p.name + ".tmp") for p in self._paths]
        with ExitStack() as stack:
            streams = []
            for dst, tmp in zip(self._paths, self._temps, strict=True):
                f = tmp.open("xb")
                stack.callback(tmp.unlink, missing_ok=True)
                streams.append(stack.enter_context(f))
                if dst.exists():
                    raise FileExistsError(dst)
            self._bin, self._idx, self._meta = streams
            self._bin.write(bytes(HEADER.size))
            self._idx.write(_OFFSET.pack(0))
            self.num_tokens = self.num_docs = self.total_utf8_bytes = 0
            self._files = stack.pop_all()

    def add_doc(self, token_ids, utf8_bytes: int = 0):
        if self._closed:
            raise ValueError("Writer is already closed")
        tokens = np.asarray(token_ids)
        if tokens.ndim != 1 or not tokens.size or tokens.dtype.kind not in "iu":
            raise ValueError("Expected a non-empty 1D integer token sequence")
        # Validate range before narrowing dtype; otherwise -1 or 65536 could wrap into valid IDs.
        if int(tokens.min()) < 0 or int(tokens.max()) >= self.vocab_size:
            raise ValueError("token_id out of vocabulary range")
        if not isinstance(utf8_bytes, Integral) or utf8_bytes < 0:
            raise ValueError("utf8_bytes must be a non-negative integer")
        if self._files and self.num_tokens + tokens.size > self.max_tokens_per_shard:
            self._finish()
        if not self._files:
            self._start()
        self._bin.write(np.ascontiguousarray(tokens, dtype=_DTYPES[self.dtype_code]))
        self.num_tokens += tokens.size
        self.num_docs += 1
        self.total_utf8_bytes += int(utf8_bytes)
        self._idx.write(_OFFSET.pack(self.num_tokens))

    def _finish(self):
        files, self._files = self._files, None
        with files:
            counts = self.num_tokens, self.num_docs, self.total_utf8_bytes
            self._bin.seek(0)
            self._bin.write(
                HEADER.pack(MAGIC, VERSION, self.dtype_code, self.vocab_size, 0, *counts, b"")
            )
            self._bin.close()
            self._idx.close()
            path = self._paths[0]
            meta = ShardMeta(
                str(path),
                self.domain,
                self.dtype_code,
                self.vocab_size,
                *counts,
                self.tokenizer_sha256,
                _sha256(self._temps[0]),
                _sha256(self._temps[1]),
            )
            self._meta.write(_json(asdict(replace(meta, path=path.name))).encode())
            self._meta.close()
            # Roll back any renamed files on failure so subsequent writes never encounter partial shards.
            with ExitStack() as rollback:
                for tmp, dst in zip(self._temps, self._paths, strict=True):
                    os.replace(tmp, dst)
                    rollback.callback(dst.unlink, missing_ok=True)
                rollback.pop_all()
            self.shards.append(meta)

    def close(self) -> list[ShardMeta]:
        self._closed = True
        if self._files:
            self._finish()
        return self.shards


class ShardReader:
    """Validate structure on open; optionally enable verify to check full payload and index SHA-256 on ingest."""

    def __init__(self, path: str | Path, *, verify: bool = False):
        path = Path(path)
        idx = path.with_suffix(".idx")
        with path.open("rb") as f:
            raw = f.read(HEADER.size)
        if len(raw) != HEADER.size:
            raise ValueError("Truncated shard header")
        magic, version, code, vocab, flags, nt, nd, nb, pad = HEADER.unpack(raw)
        if magic != MAGIC or version != VERSION or flags or pad != bytes(16):
            raise ValueError("Invalid Z1SHARD1 shard header")
        if code not in _DTYPES or not vocab or (code == 1 and vocab > 65536):
            raise ValueError("Shard dtype is incompatible with vocab size")
        self.dtype = _DTYPES[code]
        self.vocab_size = vocab
        self.num_tokens, self.num_docs, self.total_utf8_bytes = nt, nd, nb
        if not nd or nt < nd or path.stat().st_size != HEADER.size + nt * self.dtype.itemsize:
            raise ValueError("Invalid shard payload size")
        if idx.stat().st_size != (nd + 1) * _OFFSET.size:
            raise ValueError("Invalid shard index size")
        self.offsets = np.memmap(idx, dtype="<u8", mode="r")
        if self.offsets[0] != 0 or self.offsets[-1] != nt:
            raise ValueError("Document offset bounds mismatch")
        # Unsigned subtraction wraps around; compare adjacent offsets directly in chunks to bound temporary boolean array size.
        for start in range(0, nd, 1 << 20):
            offsets = self.offsets[start : start + (1 << 20) + 1]
            if np.any(offsets[1:] <= offsets[:-1]):
                raise ValueError("Document offsets must be strictly increasing")
        if verify:
            meta = ShardMeta(**json.loads(path.with_suffix(".meta.json").read_bytes()))
            if (version, code, vocab, nt, nd, nb) != (
                meta.version,
                meta.dtype_code,
                meta.vocab_size,
                meta.num_tokens,
                meta.num_docs,
                meta.total_utf8_bytes,
            ):
                raise ValueError("Shard metadata does not match file header")
            if meta.sha256 != _sha256(path) or meta.idx_sha256 != _sha256(idx):
                raise ValueError("Shard SHA-256 checksum verification failed")
        self.tokens = np.memmap(path, dtype=self.dtype, mode="r", offset=HEADER.size)

    def get_doc(self, doc_idx: int) -> np.ndarray:
        if not 0 <= doc_idx < self.num_docs:
            raise IndexError(doc_idx)
        return self.tokens[self.offsets[doc_idx] : self.offsets[doc_idx + 1]]


@dataclass
class DatasetManifest:
    shards: list[ShardMeta]

    @property
    def manifest_hash(self) -> str:
        # Mount paths do not affect data identity, while shard ordering changes training samples and must be hashed.
        records = [asdict(s) for s in self.shards]
        for record in records:
            del record["path"]
        return hashlib.sha256(_json(records).encode()).hexdigest()

    def save(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        shards = [
            asdict(replace(s, path=os.path.relpath(s.path, path.parent))) for s in self.shards
        ]
        tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
        try:
            tmp.write_bytes(_json(dict(manifest_hash=self.manifest_hash, shards=shards)).encode())
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: str | Path):
        path = Path(path)
        data = json.loads(path.read_bytes())
        for record in data["shards"]:
            record["path"] = str((path.parent / record["path"]).resolve())
        manifest = cls([ShardMeta(**s) for s in data["shards"]])
        if manifest.manifest_hash != data["manifest_hash"]:
            raise ValueError("Shard manifest hash mismatch")
        return manifest

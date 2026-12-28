"""Preserve raw document text and hold at most one remote Parquet shard on disk at a time."""

import gzip
import json
import os
import random
import re
import shutil
import tempfile
import time
from collections.abc import Iterator
from contextlib import closing
from http.client import IncompleteRead
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlsplit
from urllib.request import Request, urlopen

from .config import DataSourceSpec

type TextRecord = tuple[str, dict]


def _text(value) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(filter(None, map(_text, value)))
    if isinstance(value, dict):
        # Support both messages and ShareGPT conversations schemas.
        return _text(value.get("content", value.get("value", value.get("text"))))
    return ""


def _rows(path: Path) -> Iterator[dict]:
    if path.suffix == ".parquet":
        try:
            from pyarrow.parquet import ParquetFile
        except ImportError as exc:
            raise ImportError(
                "Reading Parquet requires pyarrow; alternatively provide JSONL or TXT"
            ) from exc
        with ParquetFile(path) as parquet:
            # Repo-level records can contain tens of thousands of files; cap rows materialized per Python batch.
            batch_size = 8 if "files" in parquet.schema_arrow.names else 256
            for group in range(parquet.num_row_groups):
                for batch in parquet.iter_batches(batch_size=batch_size, row_groups=[group]):
                    yield from batch.to_pylist()
        return
    if not path.name.endswith((".jsonl", ".jsonl.gz")):
        raise ValueError(f"Unsupported corpus format: {path}")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def iter_local_texts(
    path: Path, *, text_field: str | tuple[str, ...] = "text", exclude_values=None
) -> Iterator[TextRecord]:
    """One document per line for TXT and one per record for structured files; concatenate multiple fields in order and pop text from metadata."""
    path = Path(path)
    if path.suffix == ".txt":
        if exclude_values:
            raise ValueError("Plain text files lack metadata required for filtering")
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    yield line.removesuffix("\n"), {}
        return
    fields = (text_field,) if isinstance(text_field, str) else text_field
    excluded = exclude_values or {}
    with closing(_rows(path)) as rows:
        for row in rows:
            # Abort if a filter-required column is missing so license filtering cannot be silently bypassed.
            if "files" in fields and excluded:
                # Stack v3 stores repos per row with per-file licenses; filter files individually rather than accepting or dropping whole repos.
                row["files"] = [
                    file
                    for file in row["files"]
                    if all(file[key] not in values for key, values in excluded.items())
                ]
            elif any(row[key] in values for key, values in excluded.items()):
                continue
            text = "\n".join(filter(None, (_text(row.pop(key)) for key in fields)))
            if text:
                yield text, row


_PARQUET_API_RE = re.compile(
    r"^/api/datasets/([^/]+/[^/]+)/parquet/([^/]+)/([^/]+)/(\d+)\.parquet$"
)


def _parquet_download_candidates(endpoint: str, raw_url: str, total_files: int) -> tuple[str, ...]:
    """Rewrite Hub `/api/datasets/.../parquet/.../i.parquet` URLs to direct mirror `refs%2Fconvert%2Fparquet` URLs."""
    parsed = urlsplit(raw_url)
    if parsed.scheme not in ("", "http", "https"):
        raise ValueError(f"Unsupported shard URL: {raw_url}")
    if parsed.hostname == "huggingface.co":
        raw_url = parsed._replace(scheme="", netloc="").geturl()
        parsed = urlsplit(raw_url)
    match = _PARQUET_API_RE.match(parsed.path)
    if not match:
        return (urljoin(endpoint + "/", raw_url),)
    repo, subset, split, idx_str = match.groups()
    idx = int(idx_str)
    base = f"{endpoint}/datasets/{repo}/resolve/refs%2Fconvert%2Fparquet/{subset}"
    direct = f"{base}/{split}/{idx:04d}.parquet"
    partial = f"{base}/partial-{split}/{idx:04d}.parquet"
    if total_files >= 10_000:
        part = f"{base}/{split}-part{idx // 10_000}/{idx % 10_000:04d}.parquet"
        return (part, direct, partial)
    return (direct, partial)


def _get(url, read):
    """Retry only complete requests before yielding to consumers; never replay already yielded documents."""
    for attempt in range(6):
        try:
            req = Request(url, headers={"User-Agent": "huggingface_hub/0.29"})
            with urlopen(req, timeout=120) as response:
                return read(response)
        except (
            URLError,
            TimeoutError,
            ConnectionError,
            IncompleteRead,
            json.JSONDecodeError,
        ) as exc:
            delay = 2**attempt
            if isinstance(exc, HTTPError):
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                exc.close()
                if exc.code < 500 and exc.code not in (408, 429):
                    raise
                if retry_after and retry_after.isdigit():
                    delay = max(delay, min(int(retry_after), 60))
                elif exc.code == 429:
                    delay = max(delay, 5 * (attempt + 1))
            if attempt == 5:
                raise
            time.sleep(delay)


def _temp_dir(size: int) -> Path | None:
    shm = Path("/dev/shm")
    if size and shm.is_dir() and shutil.disk_usage(shm).free >= size + (64 << 20):
        directory = shm / "zerotoone_etl"
        try:
            directory.mkdir(mode=0o700, exist_ok=True)
        except OSError:
            return None
        if os.access(directory, os.W_OK):
            return directory
    return None


def _download(response) -> Path:
    size = int(response.headers.get("Content-Length", 0))
    path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=_temp_dir(size), suffix=".parquet", delete=False
        ) as file:
            path = Path(file.name)
            shutil.copyfileobj(response, file, length=1 << 20)
            if size and file.tell() != size:
                raise ConnectionError("Incomplete Parquet shard download")
    except BaseException:
        if path is not None:
            path.unlink(missing_ok=True)
        raise
    return path


class HFMirrorParquetStreamer:
    """Shuffle the full file list with a fixed seed; skip files first, then skip consumed docs, counting budgets on newly yielded data only."""

    def __init__(
        self,
        spec: DataSourceSpec,
        *,
        endpoint: str | None = None,
        max_files: int | None = None,
        max_bytes: int | None = None,
        max_docs: int | None = None,
        seed: int = 0,
        skip_files: int = 0,
        skip_docs: int = 0,
    ):
        if not spec.repo_id:
            raise ValueError("Remote data source is missing repo_id")
        self.spec = spec
        self.endpoint = (endpoint or os.getenv("HF_ENDPOINT", "https://hf-mirror.com")).rstrip("/")
        self.max_bytes = spec.max_bytes if max_bytes is None else max_bytes
        self.max_docs = spec.max_docs if max_docs is None else max_docs
        self.max_files = max_files
        self.seed = seed
        self.skip_files = skip_files
        self.skip_docs = skip_docs
        limits = (self.max_bytes, self.max_docs, max_files, skip_files, skip_docs)
        if any(n is not None and n < 0 for n in limits):
            raise ValueError("Budgets and skip counts cannot be negative")

    def list_files(self) -> list[str]:
        spec = self.spec
        cache_root = os.getenv("ZEROTOONE_INDEX_CACHE")
        cache_path = (
            Path(cache_root) / f"{spec.repo_id.replace('/', '__')}.parquet.json"
            if cache_root
            else None
        )
        if cache_path and cache_path.is_file():
            index = json.loads(cache_path.read_text(encoding="utf-8"))
        else:
            index = _get(f"{self.endpoint}/api/datasets/{spec.repo_id}/parquet", json.load)
            if cache_path:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = cache_path.with_suffix(".tmp")
                tmp.write_text(json.dumps(index), encoding="utf-8")
                os.replace(tmp, cache_path)
        subset = spec.subset or ("default" if len(index) != 1 else next(iter(index)))
        files = index.get(subset, {}).get(spec.split, [])
        if not files:
            raise ValueError(f"No Parquet shards available for {spec.repo_id}/{subset}/{spec.split}")
        self._total_split_files = len(files)
        self._fallback_urls: dict[str, tuple[str, ...]] = {}
        urls = []
        for raw_url in sorted(files):
            candidates = _parquet_download_candidates(self.endpoint, raw_url, len(files))
            urls.append(candidates[0])
            if len(candidates) > 1:
                self._fallback_urls[candidates[0]] = candidates[1:]
        random.Random(self.seed).shuffle(urls)
        return urls[self.skip_files :][: self.max_files]

    def _download_with_fallback(self, url: str) -> Path:
        candidates = (url, *self._fallback_urls.get(url, ()))
        for idx, candidate in enumerate(candidates):
            try:
                return _get(candidate, _download)
            except HTTPError as exc:
                if exc.code == 404 and idx + 1 < len(candidates):
                    continue
                raise
        raise RuntimeError(f"No downloadable shard URL available: {url}")

    def __iter__(self) -> Iterator[TextRecord]:
        if 0 in (self.max_docs, self.max_bytes, self.max_files):
            return
        skip = self.skip_docs
        docs = used = 0
        for url in self.list_files():
            path = self._download_with_fallback(url)
            try:
                rows = iter_local_texts(
                    path, text_field=self.spec.text_field, exclude_values=self.spec.exclude_values
                )
                with closing(rows):
                    for text, meta in rows:
                        if skip:
                            skip -= 1
                            continue
                        used += len(text.encode("utf-8"))
                        if self.max_bytes is not None and used > self.max_bytes:
                            return
                        docs += 1
                        yield text, meta
                        if docs == self.max_docs or used == self.max_bytes:
                            return
            finally:
                path.unlink(missing_ok=True)

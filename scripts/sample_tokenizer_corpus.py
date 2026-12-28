"""Stream-sample tokenizer corpus per domain. Offline domain names come from JSONL domain field, top-level dir, or filename."""

import argparse
import json
import os
import sys
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from zerotoone.data import (
    DocumentFilter,
    ExactDocumentDeduper,
    HFMirrorParquetStreamer,
    StageRecipe,
    iter_local_texts,
    sources,
    tokenizer_corpus_recipe,
)

if __package__:
    from .train_tokenizer import parse_byte_size
else:
    from train_tokenizer import parse_byte_size


def write_json(path, data):
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        tmp.write_text(
            json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def add_source_options(parser):
    parser.add_argument("--endpoint", default=os.getenv("HF_ENDPOINT", "https://hf-mirror.com"))
    parser.add_argument(
        "--scratch-dir",
        type=Path,
        help="Temporary download directory (defaults to /dev/shm/zerotoone_etl when available)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, required=True)


def local_records(root):
    if not root.exists():
        raise FileNotFoundError(root)
    paths = [root] if root.is_file() else sorted(root.rglob("*"))
    for path in paths:
        if not path.is_file() or not path.name.endswith(
            (".jsonl", ".jsonl.gz", ".txt", ".parquet")
        ):
            continue
        rel = path.relative_to(root) if root.is_dir() else Path(path.name)
        domain = rel.parts[0].split(".")[0] if len(rel.parts) == 1 else rel.parts[0]
        for text, meta in iter_local_texts(path):
            yield meta.get("domain", domain), meta.get("source", str(rel)), text


@contextmanager
def download_directory(path):
    if path is None:
        yield
        return
    path.mkdir(parents=True, exist_ok=True)
    # Streamer prefers shared memory internally so setting TMPDIR alone does not override it; redirect only during this CLI download.
    previous = sources._temp_dir
    try:
        sources._temp_dir = lambda size: path
        yield
    finally:
        sources._temp_dir = previous


def source_records(spec, args):
    if spec.local_paths:
        used = docs = 0
        for path in spec.local_paths:
            with closing(
                iter_local_texts(
                    Path(path), text_field=spec.text_field, exclude_values=spec.exclude_values
                )
            ) as rows:
                for text, _ in rows:
                    used += len(text.encode())
                    if docs == spec.max_docs or (
                        spec.max_bytes is not None and used > spec.max_bytes
                    ):
                        return
                    docs += 1
                    yield spec.domain, spec.name, text
        return
    stream = HFMirrorParquetStreamer(spec, endpoint=args.endpoint, seed=args.seed)
    with download_directory(args.scratch_dir), closing(iter(stream)) as rows:
        for text, _ in rows:
            yield spec.domain, spec.name, text


def candidates(args, recipe, domains, errors):
    if args.local_input:
        yield from local_records(args.local_input)
        return
    for domain, stats in domains.items():
        limit = 0
        for spec in recipe.sources:
            if spec.domain != domain or stats["utf8_bytes"] >= stats["target_bytes"]:
                continue
            # Default recipe splits net bytes evenly; failed sources roll their remaining quota over to the next source.
            if args.recipe_json:
                limit = stats["target_bytes"]
            else:
                limit = min(limit + spec.max_bytes, stats["target_bytes"])
                spec = replace(spec, max_bytes=None)
            try:
                print(
                    f"[START] {domain}/{spec.name} ({spec.repo_id}) target_cum={limit:,}B",
                    flush=True,
                )
                with closing(source_records(spec, args)) as rows:
                    for record in rows:
                        if stats["utf8_bytes"] + len(record[2].encode()) > limit:
                            break
                        yield record
                        if stats["utf8_bytes"] >= limit:
                            break
            except Exception as exc:
                if spec.local_paths:
                    raise
                errors[spec.name] = str(exc)
                print(
                    f"WARNING {domain}/{spec.name} ({spec.repo_id}) fetch failed; trying next source: {exc}",
                    file=sys.stderr,
                )


def _sample_single_domain(domain, target_bytes, specs, args, cfg, dedup_cfg, out_path):
    """Stream-sample a single domain independently (used when --workers > 1 for cross-domain concurrent download, filtering, and dedup)."""
    cleaner = DocumentFilter(cfg)
    exact = ExactDocumentDeduper(dedup_cfg)
    stats = dict(
        target_bytes=target_bytes,
        num_docs=0,
        utf8_bytes=0,
        sources=defaultdict(lambda: dict(num_docs=0, utf8_bytes=0)),
    )
    errors = {}
    limit = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for spec in specs:
            if stats["utf8_bytes"] >= target_bytes:
                break
            if args.recipe_json:
                limit = target_bytes
            else:
                limit = min(limit + spec.max_bytes, target_bytes)
                spec = replace(spec, max_bytes=None)
            try:
                print(
                    f"[START] {domain}/{spec.name} ({spec.repo_id}) target_cum={limit:,}B",
                    flush=True,
                )
                with closing(source_records(spec, args)) as rows:
                    for _dom, source, text in rows:
                        if stats["utf8_bytes"] >= limit:
                            break
                        size = len(text.encode())
                        if stats["utf8_bytes"] + size > limit:
                            if limit - stats["utf8_bytes"] < 65_536:
                                break
                            continue
                        if not cleaner.accept(text, domain) or exact.is_duplicate(text):
                            continue
                        fh.write(
                            json.dumps(
                                dict(text=text, source=source, domain=domain), ensure_ascii=False
                            )
                            + "\n"
                        )
                        for counts in (stats, stats["sources"][source]):
                            counts["num_docs"] += 1
                            counts["utf8_bytes"] += size
                        if target_bytes - stats["utf8_bytes"] < max(1, cfg.min_chars):
                            break
            except Exception as exc:
                if spec.local_paths:
                    raise
                errors[spec.name] = str(exc)
                print(
                    f"WARNING {domain}/{spec.name} ({spec.repo_id}) fetch failed; trying next source: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
    print(
        f"[DONE] {domain}: {stats['num_docs']:,} docs, "
        f"{stats['utf8_bytes']:,} / {target_bytes:,} bytes",
        flush=True,
    )
    return domain, stats, errors, cleaner.stats, exact.stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_source_options(parser)
    parser.add_argument("--target-bytes", type=parse_byte_size, default="1.6GB")
    parser.add_argument("--local-input", type=Path)
    parser.add_argument("--recipe-json", type=Path)
    parser.add_argument("--min-doc-chars", type=int)
    parser.add_argument("--no-dedup", action="store_true")
    parser.add_argument(
        "--workers", type=int, default=1, help="Number of concurrent remote sampling threads across domains"
    )
    args = parser.parse_args()
    start = perf_counter()
    recipe = (
        StageRecipe.from_json(args.recipe_json)
        if args.recipe_json
        else tokenizer_corpus_recipe(args.target_bytes)
    )
    cfg = recipe.filter_cfg
    if args.min_doc_chars is not None:
        cfg = replace(cfg, min_chars=args.min_doc_chars)
    dedup_cfg = replace(recipe.dedup_cfg, exact=not args.no_dedup)
    cleaner = DocumentFilter(cfg)
    exact = ExactDocumentDeduper(dedup_cfg)
    domains = {}
    for domain, weight in recipe.domain_weights.items():
        if not domain or Path(domain).name != domain:
            raise ValueError(f"Invalid domain name {domain!r}")
        if weight:
            domains[domain] = dict(
                target_bytes=round(args.target_bytes * weight),
                num_docs=0,
                utf8_bytes=0,
                sources=defaultdict(lambda: dict(num_docs=0, utf8_bytes=0)),
            )

    root = args.output_dir
    root.mkdir(parents=True, exist_ok=True)
    errors = {}
    filter_summary = None
    dedup_summary = None
    with tempfile.TemporaryDirectory(dir=root) as temp:
        if not args.local_input and args.workers > 1:
            merged_filter = dict(
                accepted_docs=0,
                accepted_bytes=0,
                rejected_docs=Counter(),
                rejected_bytes=Counter(),
            )
            merged_dedup = dict(unique_docs=0, duplicate_docs=0)
            with ThreadPoolExecutor(max_workers=min(args.workers, len(domains))) as pool:
                futures = [
                    pool.submit(
                        _sample_single_domain,
                        domain,
                        stats["target_bytes"],
                        [s for s in recipe.sources if s.domain == domain],
                        args,
                        cfg,
                        dedup_cfg,
                        Path(temp) / f"{domain}.jsonl",
                    )
                    for domain, stats in domains.items()
                ]
                for fut in futures:
                    domain, d_stats, d_err, f_st, dd_st = fut.result()
                    domains[domain] = d_stats
                    errors.update(d_err)
                    merged_filter["accepted_docs"] += f_st.accepted_docs
                    merged_filter["accepted_bytes"] += f_st.accepted_bytes
                    merged_filter["rejected_docs"].update(f_st.rejected_docs)
                    merged_filter["rejected_bytes"].update(f_st.rejected_bytes)
                    merged_dedup["unique_docs"] += dd_st.unique_docs
                    merged_dedup["duplicate_docs"] += dd_st.duplicate_docs
            merged_filter["rejected_docs"] = dict(merged_filter["rejected_docs"])
            merged_filter["rejected_bytes"] = dict(merged_filter["rejected_bytes"])
            filter_summary = merged_filter
            dedup_summary = merged_dedup
        else:
            with ExitStack() as stack:
                files = {
                    d: stack.enter_context((Path(temp) / f"{d}.jsonl").open("w", encoding="utf-8"))
                    for d in domains
                }

                pending = set(domains)
                rows = stack.enter_context(closing(candidates(args, recipe, domains, errors)))
                for domain, source, text in rows:
                    if domain not in pending:
                        continue
                    stats = domains[domain]
                    size = len(text.encode())
                    if stats["utf8_bytes"] + size > stats["target_bytes"]:
                        continue
                    if not cleaner.accept(text, domain) or exact.is_duplicate(text):
                        continue
                    files[domain].write(
                        json.dumps(
                            dict(text=text, source=source, domain=domain), ensure_ascii=False
                        )
                        + "\n"
                    )
                    for counts in (stats, stats["sources"][source]):
                        counts["num_docs"] += 1
                        counts["utf8_bytes"] += size
                    if stats["target_bytes"] - stats["utf8_bytes"] < max(1, cfg.min_chars):
                        pending.remove(domain)
                        if not pending:
                            break
            filter_summary = vars(cleaner.stats)
            dedup_summary = vars(exact.stats)
        empty = [d for d, s in domains.items() if not s["utf8_bytes"]]
        if empty:
            parser.error(f"以下域采样为 0 字节: {', '.join(empty)}")
        for d, stats in domains.items():
            (Path(temp) / f"{d}.jsonl").replace(root / f"{d}.jsonl")
            print(
                f"{d}: {stats['num_docs']} docs, {stats['utf8_bytes']:,} / {stats['target_bytes']:,} bytes"
            )
    write_json(
        root / "corpus_manifest.json",
        dict(
            target_bytes=args.target_bytes,
            seed=args.seed,
            domains=domains,
            total_utf8_bytes=sum(s["utf8_bytes"] for s in domains.values()),
            filter=filter_summary,
            dedup=dedup_summary,
            source_errors=errors,
            elapsed_seconds=perf_counter() - start,
        ),
    )


if __name__ == "__main__":
    main()

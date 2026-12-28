"""Stream-build Z1SHARD1 files. Train/val split hashes normalized text; token budget counts only complete documents."""

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import signal
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from contextlib import ExitStack, closing, contextmanager, nullcontext
from copy import copy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Condition, Event, Lock, current_thread, main_thread
from time import perf_counter

from zerotoone.data import (
    BenchmarkDecontaminator,
    DatasetManifest,
    DecontamReport,
    DocumentFilter,
    ExactDocumentDeduper,
    MinHashLSHDeduper,
    ShardWriter,
    StageRecipe,
    ablation_baseline_recipe,
    ablation_high_density_recipe,
    safe_encode_batch,
    stage1_base_recipe,
    stage2_reasoning_recipe,
    stage3_longctx_recipe,
    tokenizer_sha256,
)
from zerotoone.data.dedup import normalize
from zerotoone.tokenizer import ByteLevelBPEScratch, FastBPETokenizer

if __package__:
    from .sample_tokenizer_corpus import (
        add_source_options,
        local_records,
        source_records,
        write_json,
    )
else:
    from sample_tokenizer_corpus import (
        add_source_options,
        local_records,
        source_records,
        write_json,
    )


def load_tokenizer(path):
    data = json.loads(path.read_bytes())
    if "format_version" in data and "merges" in data:
        return ByteLevelBPEScratch.load(path)
    return FastBPETokenizer.load(path)


def benchmark_texts(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if isinstance(row, str):
                yield row
                continue
            text = next(
                (row[k] for k in ("text", "prompt", "question", "ctx", "problem") if k in row), None
            )
            if not text:
                raise ValueError(f"Missing benchmark text field in {path}")
            yield text
            choices = row.get("choices", row.get("endings", []))
            if isinstance(choices, dict):
                choices = choices["text"]
            for choice in choices:
                yield text + " " + choice


def documents(args, recipe):
    if args.local_dir:
        yield from local_records(args.local_dir)
    else:
        for spec in recipe.sources:
            yield from source_records(spec, args)


def batches(rows, size, cleaner, exact, near, decontam, *, lock=None, stop=None):
    lock = lock or nullcontext()
    batch = []
    nbytes = 0
    for domain, source, text in rows:
        if stop is not None and stop.is_set():
            return
        if not cleaner.accept(text, domain):
            continue
        normalized = normalize(text)
        with lock:
            if exact.is_duplicate(text, normalized=normalized):
                continue
        if near:
            # NumPy releases the GIL during signature computation; only bucket lookup/update requires locking.
            signature = near.signature_normalized(normalized)
            with lock:
                if near.is_duplicate(text, signature=signature):
                    continue
        if decontam and decontam.check_normalized(normalized):
            continue
        size_bytes = len(text.encode())
        key = hashlib.blake2b(normalized.encode(), digest_size=8).digest()
        batch.append((domain, source, text, size_bytes, int.from_bytes(key, "big")))
        nbytes += size_bytes
        # Avoid materializing Python token lists for thousands of ultra-long documents at once in long-context stages.
        if len(batch) >= size or nbytes >= 16 << 20:
            yield batch
            batch = []
            nbytes = 0
    if batch:
        yield batch


def summarize(shards):
    return dict(
        num_docs=sum(s.num_docs for s in shards),
        num_tokens=sum(s.num_tokens for s in shards),
        utf8_bytes=sum(s.total_utf8_bytes for s in shards),
        num_shards=len(shards),
    )


class DomainBudget:
    """Per-domain multi-source quota coordinator: seamlessly redistributes unspent quota to active sibling sources when one exhausts early."""

    def __init__(self, source_names: list[str], target_tokens: int | None, *, coordinate: bool):
        self.target = target_tokens
        self.coordinate = coordinate and target_tokens is not None and len(source_names) > 1
        self.cond = Condition()
        self.total_tokens = 0
        self.done = False
        self.source_tokens = {name: 0 for name in source_names}
        self.active = set(source_names)
        self.paused: dict[str, int] = {}
        self.exhausted: set[str] = set()
        n = len(source_names)
        self.source_caps: dict[str, int | None] = {
            name: (
                target_tokens // n + int(i < target_tokens % n)
                if target_tokens is not None
                else None
            )
            for i, name in enumerate(source_names)
        }

    def try_claim(self, source: str, n_tokens: int) -> bool:
        with self.cond:
            if self.done:
                return False
            if self.target is not None and self.total_tokens + n_tokens > self.target:
                return False
            cap = self.source_caps[source]
            if cap is not None and self.source_tokens[source] + n_tokens > cap:
                return False
            self.source_tokens[source] += n_tokens
            self.total_tokens += n_tokens
            if self.target is not None and self.total_tokens >= self.target:
                self.done = True
                self.cond.notify_all()
            return True

    def _rebalance_locked(self):
        if self.done or self.active:
            return
        if not self.coordinate or not self.paused or self.target is None:
            self.done = True
            self.cond.notify_all()
            return
        shortfall = self.target - self.total_tokens
        if shortfall <= 0:
            self.done = True
            self.cond.notify_all()
            return
        waiting = sorted(self.paused)
        k = len(waiting)
        base_share = shortfall // k
        # If an equal split cannot fit any pending document, assign the remainder whole to a source that can fit it to avoid tail starvation.
        if all(base_share < self.paused[name] for name in waiting):
            rem = shortfall
            for name in waiting:
                need = self.paused[name]
                if rem >= need:
                    self.source_caps[name] = self.source_tokens[name] + rem
                    self.paused.pop(name)
                    self.active.add(name)
                    rem = 0
                    break
        else:
            for i, name in enumerate(waiting):
                extra = base_share + int(i < shortfall % k)
                if extra >= self.paused[name]:
                    self.source_caps[name] = self.source_tokens[name] + extra
                    self.paused.pop(name)
                    self.active.add(name)
        if not self.active:
            self.done = True
        self.cond.notify_all()

    def hit_cap_should_continue(self, source: str, pending_tokens: int) -> bool:
        """When a source hits its current cap while siblings remain active, pause and wait for shortfall redistribution before continuing or stopping."""
        with self.cond:
            if self.done or not self.coordinate:
                return False
            if self.target is not None and self.total_tokens + pending_tokens > self.target:
                self.done = True
                self.cond.notify_all()
                return False
            self.active.discard(source)
            self.paused[source] = pending_tokens
            self._rebalance_locked()
            while not self.done and source in self.paused:
                self.cond.wait()
            if self.done:
                return False
            cap = self.source_caps[source]
            return cap is None or self.source_tokens[source] + pending_tokens <= cap

    def claim(self, source: str, n_tokens: int) -> bool:
        if self.try_claim(source, n_tokens):
            return True
        return self.hit_cap_should_continue(source, n_tokens) and self.try_claim(source, n_tokens)

    def abort(self):
        with self.cond:
            self.done = True
            self.cond.notify_all()

    def mark_exhausted(self, source: str):
        with self.cond:
            self.active.discard(source)
            self.paused.pop(source, None)
            self.exhausted.add(source)
            if not self.coordinate and self.target is not None and self.active:
                cap = self.source_caps[source]
                unspent = max(0, (cap or 0) - self.source_tokens[source])
                if unspent > 0:
                    rem = sorted(self.active)
                    k = len(rem)
                    for i, name in enumerate(rem):
                        if self.source_caps[name] is not None:
                            self.source_caps[name] += unspent // k + int(i < unspent % k)
            self._rebalance_locked()


def _build_single_source_remote(
    domain,
    spec,
    args,
    recipe,
    tok,
    digest,
    root,
    decontam,
    dedup_lock,
    exact,
    near,
    budget,
    use_source_prefix,
    stop,
):
    """Stream-build shards for a single source sharing domain dedupers and dynamic quota, with thread-local tokenizer and shard writers."""
    cleaner = DocumentFilter(recipe.filter_cfg)
    threshold = int(args.val_ratio * 2**64)
    writers = {}
    stats = Counter()
    error = None
    prefix = f"{domain}_{spec.name}" if use_source_prefix else domain
    print(
        f"[START] {domain}/{spec.name} ({spec.repo_id}) init_cap={budget.source_caps[spec.name]}",
        flush=True,
    )

    def read_source():
        nonlocal error
        try:
            yield from source_records(spec, args)
        except Exception as exc:
            if spec.local_paths:
                raise
            error = str(exc)
            print(
                f"WARNING {domain}/{spec.name} ({spec.repo_id}) fetch failed; sibling sources in domain will backfill: {exc}",
                file=sys.stderr,
                flush=True,
            )

    try:
        local_tok = tok or load_tokenizer(args.tokenizer)
        with ExitStack() as stack:
            rows = stack.enter_context(closing(read_source()))
            for batch in batches(
                rows, args.batch_size, cleaner, exact, near, decontam, lock=dedup_lock, stop=stop
            ):
                if stop.is_set():
                    break
                encoded = safe_encode_batch(local_tok, [row[2] for row in batch])
                for (dom, _source, _text, nbytes, key), ids in zip(batch, encoded, strict=True):
                    n_tok = len(ids)
                    if not budget.claim(spec.name, n_tok):
                        break
                    split = "val" if key < threshold else "train"
                    if split not in writers:
                        writers[split] = stack.enter_context(
                            ShardWriter(
                                root / split,
                                domain=dom,
                                file_prefix=prefix,
                                vocab_size=local_tok.vocab_size,
                                max_tokens_per_shard=args.max_tokens_per_shard,
                                tokenizer_sha256=digest,
                            )
                        )
                    writers[split].add_doc(ids, nbytes)
                    stats.update(num_docs=1, num_tokens=n_tok, utf8_bytes=nbytes)
                else:
                    continue
                break
    except BaseException:
        budget.abort()
        raise
    finally:
        budget.mark_exhausted(spec.name)

    print(
        f"[DONE] {domain}/{spec.name}: {stats['num_tokens']:,} tokens "
        f"(train={len(writers['train'].shards) if 'train' in writers else 0} shards, "
        f"val={len(writers['val'].shards) if 'val' in writers else 0} shards)",
        flush=True,
    )
    return (
        domain,
        spec.name,
        {split: w.shards for split, w in writers.items()},
        stats,
        cleaner.stats,
        error,
    )


@contextmanager
def _defer_interrupt():
    """Interrupting while spawn transfers init arguments can leave child processes unmanaged by the pool."""
    if (
        current_thread() is not main_thread()
        or signal.getsignal(signal.SIGINT) != signal.default_int_handler
    ):
        yield
        return
    interrupted = False

    def remember_interrupt(signum, frame):
        nonlocal interrupted
        interrupted = True

    previous = signal.signal(signal.SIGINT, remember_interrupt)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)
    if interrupted:
        raise KeyboardInterrupt


def _parallel_results(pool, worker, jobs, stop, budget=None):
    try:
        with _defer_interrupt():
            futures = [pool.submit(worker, *job) for job in jobs]
        for future in as_completed(futures):
            future.result()
        return [f.result() for f in futures]
    except BaseException:
        stop.set()
        if budget:
            budget.abort()
        raise


def _build_domain(domain, target, args, recipe, cfg, digest, root, guard, stop, tok=None):
    specs = [spec for spec in recipe.sources if spec.domain == domain]
    concurrent = args.workers > 1 and len(specs) > 1
    budget = DomainBudget([s.name for s in specs], target, coordinate=concurrent)
    exact = ExactDocumentDeduper(cfg)
    near = MinHashLSHDeduper(cfg) if cfg.minhash else None
    lock = Lock()
    # Shallow-copy only the read-only index; reused pool workers must not double-count previous domain reports.
    decontam = copy(guard)
    if decontam:
        decontam.report = DecontamReport()
    jobs = [
        (
            domain,
            spec,
            args,
            recipe,
            tok,
            digest,
            root,
            decontam,
            lock,
            exact,
            near,
            budget,
            len(specs) > 1,
            stop,
        )
        for spec in specs
    ]
    if concurrent:
        with ThreadPoolExecutor(max_workers=len(specs)) as pool:
            results = _parallel_results(pool, _build_single_source_remote, jobs, stop, budget)
    else:
        results = [_build_single_source_remote(*job) for job in jobs]
    print(f"[DOMAIN] {domain}: {budget.total_tokens:,} / {target} tokens", flush=True)
    return results, exact.stats, near.stats if near else None, decontam.report if decontam else None


def _init_worker(guard, stop, domains):
    # fork shares the read-only index; spawn unpickles once per process. Parent coordinates interrupts.
    global _worker_guard, _worker_stop
    _worker_guard, _worker_stop = guard, stop
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    os.environ.setdefault("RAYON_NUM_THREADS", str(max(1, (cpus or 1) // domains)))


def _run_domain(*job):
    return _build_domain(*job, _worker_guard, _worker_stop)


def _build_domains(targets, args, recipe, cfg, digest, root, guard, tok):
    jobs = [(d, target, args, recipe, cfg, digest, root) for d, target in targets.items()]
    if args.workers == 1 or len(jobs) == 1:
        return [
            _build_domain(*job, guard, Event(), tok if args.workers == 1 else None) for job in jobs
        ]

    ctx = mp.get_context()
    stop = ctx.Event()
    with ProcessPoolExecutor(
        max_workers=len(jobs),
        mp_context=ctx,
        initializer=_init_worker,
        initargs=(guard, stop, len(jobs)),
    ) as pool:
        return _parallel_results(pool, _run_domain, jobs, stop)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_source_options(parser)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--recipe", default="stage1")
    parser.add_argument("--local-dir", type=Path)
    parser.add_argument("--max-tokens-per-shard", type=int, default=100_000_000)
    parser.add_argument("--max-tokens-total", type=int)
    parser.add_argument("--val-ratio", type=float, default=0.005)
    parser.add_argument("--decontam-dir", type=Path)
    parser.add_argument("--enable-minhash", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="1 for serial; >1 uses one process per domain and one thread per source within each domain",
    )
    args = parser.parse_args()
    if (
        not 0 <= args.val_ratio <= 1
        or args.batch_size < 1
        or args.workers < 1
        or (args.max_tokens_total is not None and args.max_tokens_total < 1)
    ):
        parser.error(
            "Split ratio must be in [0, 1]; batch size, workers, and token budget must be positive"
        )
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output, prefix=".build-") as staging:
        root = Path(staging)
        _build(args, parser, root)
        # Manifests and shard metadata use relative paths; publish atomically only after all domains succeed.
        with ExitStack() as rollback, _defer_interrupt():
            for split in ("train", "val"):
                (output / split).mkdir(exist_ok=True)
                for path in (root / split).iterdir():
                    if path.name == "manifest.json":
                        continue
                    dst = output / split / path.name
                    if dst.exists():
                        raise FileExistsError(dst)
                    path.rename(dst)
                    rollback.callback(dst.unlink, missing_ok=True)
            for name in ("train/manifest.json", "val/manifest.json", "build_report.json"):
                dst = output / name
                if dst.is_dir():
                    raise IsADirectoryError(dst)
                if dst.exists():
                    backup = root / (name + ".old")
                    dst.rename(backup)
                    rollback.callback(backup.replace, dst)
                (root / name).rename(dst)
                rollback.callback(dst.unlink, missing_ok=True)
            rollback.pop_all()


def _build(args, parser, root):
    start = perf_counter()
    presets = {
        "stage1": stage1_base_recipe,
        "stage2": stage2_reasoning_recipe,
        "stage3": stage3_longctx_recipe,
        "ablation_baseline": ablation_baseline_recipe,
        "ablation_high_density": ablation_high_density_recipe,
    }
    recipe = (
        presets[args.recipe]() if args.recipe in presets else StageRecipe.from_json(args.recipe)
    )
    tok = load_tokenizer(args.tokenizer)
    digest = tokenizer_sha256(args.tokenizer)
    cfg = replace(recipe.dedup_cfg, seed=args.seed, exact=True, minhash=args.enable_minhash)
    decontam = None
    if args.decontam_dir or recipe.decontam_cfg.canaries:
        decontam = BenchmarkDecontaminator(recipe.decontam_cfg)
    if args.decontam_dir:
        paths = sorted(args.decontam_dir.rglob("*.jsonl"))
        if not paths:
            parser.error("No JSONL benchmark files found in --decontam-dir")
        for path in paths:
            decontam.register(str(path.relative_to(args.decontam_dir)), benchmark_texts(path))

    shards_by_split: dict[str, dict[str, list]] = {"train": {}, "val": {}}
    sources = defaultdict(Counter)
    source_errors = {}
    total = 0
    filter_summary = None
    exact_summary = None
    near_summary = None

    if not args.local_dir:
        # Remote balanced sampling by domain quota; --workers saturates network bandwidth and multi-core CPUs.
        domain_targets = {}
        active_domains = [d for d, w in recipe.domain_weights.items() if w > 0]
        if args.max_tokens_total is not None:
            assigned = 0
            for idx, d in enumerate(active_domains):
                if idx + 1 == len(active_domains):
                    domain_targets[d] = args.max_tokens_total - assigned
                else:
                    q = round(args.max_tokens_total * recipe.domain_weights[d])
                    domain_targets[d] = q
                    assigned += q
        else:
            for d in active_domains:
                domain_targets[d] = None
        merged_filter = dict(
            accepted_docs=0,
            accepted_bytes=0,
            rejected_docs=Counter(),
            rejected_bytes=Counter(),
        )
        merged_exact = dict(unique_docs=0, duplicate_docs=0)
        merged_near = dict(unique_docs=0, duplicate_docs=0) if args.enable_minhash else None
        results = []
        for rows, exact_stats, near_stats, report in _build_domains(
            domain_targets, args, recipe, cfg, digest, root, decontam, tok
        ):
            results.extend(rows)
            if report:
                decontam.report.merge(report)
            for key in merged_exact:
                merged_exact[key] += getattr(exact_stats, key)
                if near_stats:
                    merged_near[key] += getattr(near_stats, key)

        for d in active_domains:
            shards_by_split["train"][d] = []
            shards_by_split["val"][d] = []
        for dom, src_name, split_shards, src_st, f_st, err in results:
            for split_name, sh_list in split_shards.items():
                shards_by_split[split_name][dom].extend(sh_list)
            if src_st:
                sources[src_name].update(src_st)
            if err:
                source_errors[src_name] = err
            total += src_st["num_tokens"]
            merged_filter["accepted_docs"] += f_st.accepted_docs
            merged_filter["accepted_bytes"] += f_st.accepted_bytes
            merged_filter["rejected_docs"].update(f_st.rejected_docs)
            merged_filter["rejected_bytes"].update(f_st.rejected_bytes)
        merged_filter["rejected_docs"] = dict(merged_filter["rejected_docs"])
        merged_filter["rejected_bytes"] = dict(merged_filter["rejected_bytes"])
        filter_summary = merged_filter
        exact_summary = merged_exact
        near_summary = merged_near
    else:
        cleaner = DocumentFilter(recipe.filter_cfg)
        exact = ExactDocumentDeduper(cfg)
        near = MinHashLSHDeduper(cfg) if cfg.minhash else None
        writers = {"train": {}, "val": {}}
        limit = args.max_tokens_total
        threshold = int(args.val_ratio * 2**64)
        with ExitStack() as stack:
            rows = stack.enter_context(closing(documents(args, recipe)))
            for batch in batches(rows, args.batch_size, cleaner, exact, near, decontam):
                encoded = safe_encode_batch(tok, [row[2] for row in batch])
                for (domain, source, _text, nbytes, key), ids in zip(batch, encoded, strict=True):
                    if limit is not None and total + len(ids) > limit:
                        break
                    split = "val" if key < threshold else "train"
                    group = writers[split]
                    if domain not in group:
                        group[domain] = stack.enter_context(
                            ShardWriter(
                                root / split,
                                domain=domain,
                                vocab_size=tok.vocab_size,
                                max_tokens_per_shard=args.max_tokens_per_shard,
                                tokenizer_sha256=digest,
                            )
                        )
                    group[domain].add_doc(ids, nbytes)
                    sources[source].update(num_docs=1, num_tokens=len(ids), utf8_bytes=nbytes)
                    total += len(ids)
                    if total == limit:
                        break
                else:
                    continue
                break
        for name, group in writers.items():
            shards_by_split[name] = {d: w.shards for d, w in group.items()}
        filter_summary = vars(cleaner.stats)
        exact_summary = vars(exact.stats)
        near_summary = vars(near.stats) if near else None

    if not total:
        parser.error("No complete documents written; check corpus, filter rules, and token budget")
    splits = {}
    for name, domain_shards in shards_by_split.items():
        manifest = DatasetManifest([s for sh in domain_shards.values() for s in sh])
        manifest.save(root / name / "manifest.json")
        splits[name] = dict(
            **summarize(manifest.shards),
            manifest_hash=manifest.manifest_hash,
            domains={d: summarize(sh) for d, sh in domain_shards.items()},
        )
        print(name, summarize(manifest.shards))
    write_json(
        root / "build_report.json",
        dict(
            recipe=recipe.name,
            recipe_hash=recipe.recipe_hash(),
            seed=args.seed,
            val_ratio=args.val_ratio,
            tokenizer_sha256=digest,
            vocab_size=tok.vocab_size,
            filter=filter_summary,
            exact=exact_summary,
            minhash=near_summary,
            decontam=vars(decontam.report) if decontam else None,
            sources=sources,
            source_errors=source_errors,
            splits=splits,
            total_tokens=total,
            elapsed_seconds=perf_counter() - start,
        ),
    )


if __name__ == "__main__":
    main()

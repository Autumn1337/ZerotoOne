"""Merge shard manifests in input order while leaving original shard files intact."""

import argparse
from collections import defaultdict
from pathlib import Path

from zerotoone.data import DatasetManifest


def merge(inputs, *, verify_same_tokenizer=False, allow_duplicates=False):
    if len(inputs) < 2:
        raise ValueError("--inputs 至少需要两份清单")
    shards = []
    seen = {}
    for path in inputs:
        manifest = DatasetManifest.load(path)
        if not manifest.shards:
            raise ValueError(f"空分片清单 {path}")
        for shard in manifest.shards:
            if verify_same_tokenizer and not shard.tokenizer_sha256:
                raise ValueError(f"Missing tokenizer_sha256 in {shard.path}")
            if shards and shard.vocab_size != shards[0].vocab_size:
                raise ValueError(f"Mismatched vocab_size between {shards[0].path} and {shard.path}")
            if shards and shard.tokenizer_sha256 != shards[0].tokenizer_sha256:
                raise ValueError(
                    f"Mismatched tokenizer_sha256 between {shards[0].path} and {shard.path}"
                )
            if not shard.sha256:
                raise ValueError(f"Missing shard sha256 in {shard.path}")
            if not allow_duplicates and shard.sha256 in seen:
                raise ValueError(
                    f"Duplicate shard sha256 between {seen[shard.sha256]} and {shard.path}; "
                    "pass --allow-duplicates to keep both"
                )
            seen[shard.sha256] = shard.path
            shards.append(shard)
    return DatasetManifest(shards)


def summary(manifest):
    domains = defaultdict(list)
    for shard in manifest.shards:
        domains[shard.domain].append(shard)
    print(f"{'domain':<24} {'tokens':>18} {'docs':>14} {'shards':>8}")
    for name, shards in [*sorted(domains.items()), ("total", manifest.shards)]:
        tokens = sum(s.num_tokens for s in shards)
        docs = sum(s.num_docs for s in shards)
        print(f"{name:<24} {tokens:18,d} {docs:14,d} {len(shards):8,d}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--verify-same-tokenizer",
        action="store_true",
        help="Always verify digest consistency; when set, also require every shard to carry a digest",
    )
    parser.add_argument("--allow-duplicates", action="store_true", help="Keep duplicate shards")
    args = parser.parse_args()
    if args.output.resolve() in {path.resolve() for path in args.inputs}:
        parser.error("--output cannot overwrite an input manifest")
    try:
        manifest = merge(
            args.inputs,
            verify_same_tokenizer=args.verify_same_tokenizer,
            allow_duplicates=args.allow_duplicates,
        )
        manifest.save(args.output)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    summary(manifest)


if __name__ == "__main__":
    main()

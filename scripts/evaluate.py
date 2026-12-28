"""Evaluate per-domain BPB, cloze tasks, and long-context retrieval from single-file weights or distributed checkpoints."""

import argparse
import json
import os
import warnings
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import torch
import torch.distributed as dist

from zerotoone.data import DatasetManifest, tokenizer_sha256
from zerotoone.eval import MINI_LADDER_TASKS, EvalSuiteConfig, load_cloze_jsonl, run_eval_suite
from zerotoone.model import ModelConfig, ZerotoOneForCausalLM, get_preset
from zerotoone.train.parallel import local_device

if __package__:
    from .build_shards import load_tokenizer
    from .sample_tokenizer_corpus import local_records
else:
    from build_shards import load_tokenizer
    from sample_tokenizer_corpus import local_records


def add_model_options(parser):
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--model-config", type=Path)
    source.add_argument("--preset")
    parser.add_argument("--model-override", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--device", default="auto")


def model_config(args, saved=None):
    if args.model_config:
        config = ModelConfig.from_json(args.model_config)
    elif args.preset or not saved:
        config = get_preset(args.preset or "tiny_debug")
    else:
        config = ModelConfig.from_dict(saved)
    updates = {}
    for item in args.model_override:
        key, _, value = item.partition("=")
        if not value or key not in config.to_dict():
            raise ValueError(f"Invalid --model-override {item!r}")
        try:
            updates[key] = json.loads(
                value.lower() if value.lower() in ("true", "false") else value
            )
        except json.JSONDecodeError:
            updates[key] = value
    return replace(config, **updates)


def checked_manifest(path, tokenizer, digest):
    manifest = DatasetManifest.load(path)
    if not manifest.shards:
        raise ValueError(f"Empty shard manifest {path}")
    for s in manifest.shards:
        if s.vocab_size != tokenizer.vocab_size or (
            s.tokenizer_sha256 and s.tokenizer_sha256 != digest
        ):
            raise ValueError(f"Shard does not match tokenizer: {s.path}")
    return manifest


def validation_paths(path, tokenizer, digest):
    domains = defaultdict(list)
    for s in checked_manifest(path, tokenizer, digest).shards:
        domains[s.domain].append(Path(s.path))
    return dict(domains)


def load_weights(model, path):
    if path.is_file() or (path / "weights.pt").is_file():
        state = torch.load(
            path if path.is_file() else path / "weights.pt", map_location="cpu", weights_only=True
        )
        model.load_state_dict(state.get("model", state.get("state_dict", state)))
        return
    import torch.distributed.checkpoint as dcp

    directory = path / "dcp" if (path / "dcp").is_dir() else path
    reader = dcp.FileSystemReader(directory)
    keys = reader.read_metadata().state_dict_metadata
    # CheckpointManager saves TrainLM, which adds an extra model. prefix under the outer model key.
    prefix = "model." if "model.model.embed_tokens.weight" in keys else ""
    state = {"model": {prefix + k: v for k, v in model.state_dict().items()}}
    no_dist = not dist.is_initialized()
    with warnings.catch_warnings():
        if no_dist:
            warnings.filterwarnings(
                "ignore",
                message=r"torch\.distributed is disabled, unavailable or uninitialized.*",
                category=UserWarning,
            )
        dcp.load(state, storage_reader=reader, no_dist=no_dist)
    model.load_state_dict({k.removeprefix(prefix): v for k, v in state["model"].items()})


def validation_texts(path):
    if path.suffix == ".json" and path.is_file():
        raw = json.loads(path.read_bytes())
        if isinstance(raw, list):
            raw = {"val": raw}
        return {d: [texts] if isinstance(texts, str) else texts for d, texts in raw.items()}
    domains = defaultdict(list)
    for domain, _, text in local_records(path):
        domains[domain].append(text)
    return dict(domains)


def summary(result):
    print(f"step={result.checkpoint_step}   parameters={result.num_params:,}")
    if result.bpb:
        print(f"{'domain':<24} {'BPB':>10} {'PPL':>12} {'tokens':>12}")
        for row in [*result.bpb.domains.values(), result.bpb.overall]:
            print(f"{row.domain:<24} {row.bpb:10.4f} {row.ppl:12.2f} {row.valid_tokens:12,d}")
    if result.cloze:
        print(f"{'cloze':<24} {'raw':>10} {'normalized':>12} {'gold BPB':>12}")
        for row in result.cloze.values():
            print(
                f"{row.task:<24} {row.acc_raw:10.2%} {row.acc_norm:12.2%} {row.mean_gold_bpb:12.4f}"
            )
    if result.long_context:
        print(f"{'NIAH length':<24} {'BPB':>10} {'exact':>12}")
        for length, metrics in result.long_context.by_length.items():
            print(f"{length:<24} {metrics['needle_bpb']:10.4f} {metrics['exact_match']:12.2%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_options(parser)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", "--scratch-tokenizer", type=Path, required=True)
    val = parser.add_mutually_exclusive_group()
    val.add_argument("--val-manifest", type=Path)
    val.add_argument("--val-texts", type=Path)
    parser.add_argument("--run-cloze", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cloze-dir", type=Path)
    parser.add_argument("--cloze-batch-size", type=int, default=32)
    parser.add_argument("--no-mini-ladder", action="store_true")
    parser.add_argument("--niah-lengths", nargs="+", type=int, default=())
    parser.add_argument("--niah-depths", nargs="+", type=float, default=(0.1, 0.5, 0.9))
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-tokens-per-domain", type=int)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("eval_report.json"))
    args = parser.parse_args()
    if args.cloze_batch_size < 1:
        parser.error("--cloze-batch-size must be positive")
    device = local_device(args.device)
    init_dist = int(os.environ.get("WORLD_SIZE", "1")) > 1 and not dist.is_initialized()
    if init_dist:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        result = _evaluate(args, device, parser)
        if not dist.is_initialized() or dist.get_rank() == 0:
            summary(result)
    finally:
        if init_dist:
            dist.destroy_process_group()


def _evaluate(args, device, parser):
    path = args.checkpoint
    root = path.parent if path.name in ("weights.pt", "dcp") else path
    meta = root / "manifest.json"
    saved = json.loads(meta.read_bytes()) if meta.is_file() else {}
    tok = load_tokenizer(args.tokenizer)
    digest = tokenizer_sha256(args.tokenizer)
    if saved.get("tokenizer_sha256") and saved["tokenizer_sha256"] != digest:
        raise ValueError("Tokenizer digest does not match checkpoint")
    config = model_config(args, saved.get("model"))
    if config.vocab_size < tok.vocab_size:
        raise ValueError("Model vocab_size is smaller than tokenizer vocab_size")
    model = ZerotoOneForCausalLM(config)
    load_weights(model, path)
    model.to(device).eval()
    tasks = {}
    if args.run_cloze:
        if not args.no_mini_ladder:
            tasks = {k: list(v) for k, v in MINI_LADDER_TASKS.items()}
        if args.cloze_dir:
            paths = sorted(args.cloze_dir.rglob("*.jsonl"))
            if not paths:
                parser.error("No JSONL cloze datasets found in --cloze-dir")
            for file in paths:
                for name, examples in load_cloze_jsonl(file).items():
                    tasks.setdefault(name, []).extend(examples)
    suite = EvalSuiteConfig(
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        cloze_batch_size=args.cloze_batch_size,
        max_tokens_per_domain=args.max_tokens_per_domain,
        autocast_bf16=args.bf16,
        context_lengths=tuple(args.niah_lengths),
        depth_ratios=tuple(args.niah_depths),
    )
    return run_eval_suite(
        model,
        tok,
        suite,
        domain_shard_paths=validation_paths(args.val_manifest, tok, digest)
        if args.val_manifest
        else None,
        domain_texts=validation_texts(args.val_texts) if args.val_texts else None,
        cloze_tasks=tasks,
        checkpoint_step=saved.get("step"),
        output_path=args.output,
        device=device,
    )


if __name__ == "__main__":
    main()

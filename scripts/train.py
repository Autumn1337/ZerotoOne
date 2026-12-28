"""Train from sharded domain manifests, raw uint16 token files, or deterministic synthetic samples."""

import argparse
import json
import random
from dataclasses import fields
from pathlib import Path
from typing import get_args

import numpy as np
import torch
import torch.distributed as dist

from zerotoone.data import PackedShardDataLoader, build_token_nbytes_table, tokenizer_sha256
from zerotoone.eval import evaluate_bpb_shards
from zerotoone.model import ZerotoOneForCausalLM
from zerotoone.train import TrainConfig, Trainer
from zerotoone.train.checkpoint import CheckpointManager
from zerotoone.train.metrics import write_jsonl
from zerotoone.train.parallel import local_device

if __package__:
    from .build_shards import load_tokenizer
    from .evaluate import add_model_options, checked_manifest, model_config, validation_paths
else:
    from build_shards import load_tokenizer
    from evaluate import add_model_options, checked_manifest, model_config, validation_paths


def batches(t, shard=None):
    c = t.config
    n = c.micro_batch_size * c.grad_accum_steps
    rank = dist.get_rank() if t.dp_size > 1 else 0
    if isinstance(shard, PackedShardDataLoader):
        yield from shard.batches_for_step(
            t.cursor, n * t.dp_size, rank, t.dp_size, c.micro_batch_size
        )
        return
    ids = t.cursor.slice_for_step(n * t.dp_size, rank, t.dp_size)

    def sample(i):
        if shard is None:
            gen = torch.Generator().manual_seed(t.cursor.dataset_seed + i)
            return torch.randint(t.model.config.vocab_size, (c.seq_len + 1,), generator=gen)
        start = i * c.seq_len
        if start + c.seq_len >= len(shard):
            raise EOFError("Token shard is too short for a full training step")
        return torch.from_numpy(shard[start : start + c.seq_len + 1].astype(np.int64))

    if shard is not None and (t.cursor.global_sample_offset + n * t.dp_size) * c.seq_len >= len(
        shard
    ):
        raise EOFError("Training window exceeds token shard length")
    for i in range(0, n, c.micro_batch_size):
        indices = ids[i : i + c.micro_batch_size]
        block = torch.stack([sample(j) for j in indices]).to(t.device)
        yield dict(
            input_ids=block[:, :-1], target_ids=block[:, 1:], sample_ids=torch.tensor(list(indices))
        )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_options(parser)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--resume", nargs="?", const="latest")
    parser.add_argument("--fork", type=Path)
    parser.add_argument("--fork-optimizer", action=argparse.BooleanOptionalAction, default=True)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--bin", type=Path)
    inputs.add_argument("--manifest", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--domain-weights")
    parser.add_argument("--fim-rate", type=float, default=0.0)
    parser.add_argument("--fim-mode", choices=("psm", "spm"), default="psm")
    parser.add_argument("--val-manifest", type=Path)
    parser.add_argument("--eval-every", type=int, default=0)
    parser.add_argument("--eval-max-tokens", type=int)
    for f in fields(TrainConfig):
        name = "--" + f.name.replace("_", "-")
        if f.type is bool:
            parser.add_argument(name, action=argparse.BooleanOptionalAction, default=f.default)
        elif f.name == "betas":
            parser.add_argument(name, nargs=2, type=float, default=f.default)
        else:
            kind = get_args(f.type)[0] if f.default is None else f.type
            parser.add_argument(name, type=kind, default=f.default)
    args = parser.parse_args()
    if args.resume and args.fork:
        raise ValueError("--resume and --fork are mutually exclusive")
    if (args.manifest or args.val_manifest) and not args.tokenizer:
        parser.error("--tokenizer is required when reading shards")
    if args.eval_every < 0 or (args.eval_every and not args.val_manifest):
        parser.error("--eval-every must be non-negative and requires --val-manifest when enabled")
    if not args.manifest and (args.domain_weights or args.fim_rate):
        parser.error("--domain-weights and --fim-rate require --manifest")
    if not 0 <= args.fim_rate <= 1:
        parser.error("--fim-rate must be within [0, 1]")
    return args


def packed_loader(args, t, manifest, tok, table):
    raw = args.domain_weights
    if raw:
        weights = json.loads(raw if raw.lstrip().startswith("{") else Path(raw).read_bytes())
    else:
        weights = {s.domain: 1 for s in manifest.shards}
    fim = None
    if args.fim_rate:
        fim = dict(
            fim_rate=args.fim_rate,
            mode=args.fim_mode,
            prefix_id=tok.special_tokens["<|fim_prefix|>"],
            middle_id=tok.special_tokens["<|fim_middle|>"],
            suffix_id=tok.special_tokens["<|fim_suffix|>"],
        )
    return PackedShardDataLoader(
        manifest,
        weights,
        t.config.seq_len,
        t.cursor.dataset_seed,
        tok.eos_id,
        tok.pad_id,
        table,
        fim,
        t.device,
    )


def _fsdp_eval_model(t):
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict

    # Full CPU state_dict is returned only on rank 0; broadcast per tensor to avoid duplicating full FP32 weights on GPU.
    state = get_model_state_dict(
        t.model, options=StateDictOptions(full_state_dict=True, cpu_offload=True)
    )
    if t.device.type == "cuda":
        torch.cuda.empty_cache()
    with torch.device("meta"):
        eval_model = ZerotoOneForCausalLM(t.model.config)
    rank = dist.get_rank()
    param_dtype = torch.bfloat16 if t.config.precision == "bf16" else torch.float32
    # keep_vars preserves tied-weight identity so embeddings and output head are allocated and broadcast once.
    tensors = {}
    for name, spec in eval_model.state_dict(keep_vars=True).items():
        if spec not in tensors:
            is_param = isinstance(spec, torch.nn.Parameter)
            dtype = param_dtype if is_param and spec.is_floating_point() else spec.dtype
            if rank == 0:
                value = state[name].to(dtype=dtype).to(t.device)
            else:
                value = torch.empty_like(spec, device=t.device, dtype=dtype)
            dist.broadcast(value, src=0)
            tensors[spec] = torch.nn.Parameter(value) if is_param else value
        state[name] = tensors[spec]
    eval_model.load_state_dict(state, assign=True)
    del state
    return eval_model


def validate(t, table, paths, limit):
    distributed = t.config.parallelism != "single" and dist.is_initialized()
    is_fsdp = distributed and t.config.parallelism == "fsdp2"
    # Document counts can differ across ranks, so eval forward must not trigger per-layer FSDP collectives.
    eval_model = _fsdp_eval_model(t) if is_fsdp else t.model
    try:
        report = evaluate_bpb_shards(
            eval_model,
            table,
            paths,
            seq_len=t.config.seq_len,
            batch_size=t.config.micro_batch_size,
            max_tokens_per_domain=limit,
            device=t.device,
            autocast_bf16=t.config.precision == "bf16",
            distributed=distributed,
        )
    finally:
        del eval_model
        if is_fsdp and t.device.type == "cuda":
            torch.cuda.empty_cache()
    return report.overall.bpb, {d: r.bpb for d, r in report.domains.items()}


def previous_best(path, step):
    best = float("inf")
    if step and path.exists():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row["step"] <= step and "val_bpb" in row:
                    best = min(best, row["val_bpb"])
    return best


def main():
    args = parse_args()
    config = model_config(args)
    tok = table = manifest = val = None
    if args.tokenizer:
        digest = tokenizer_sha256(args.tokenizer)
        if args.tokenizer_sha256 is None:
            args.tokenizer_sha256 = digest
        tok = load_tokenizer(args.tokenizer)
        if tok.vocab_size > config.vocab_size:
            raise ValueError("Model vocab_size is smaller than tokenizer vocab_size")
        table = build_token_nbytes_table(tok)
        if args.manifest:
            manifest = checked_manifest(args.manifest, tok, digest)
            if args.dataset_manifest_hash is None:
                args.dataset_manifest_hash = manifest.manifest_hash
        if args.val_manifest:
            val = validation_paths(args.val_manifest, tok, digest)
    c = TrainConfig(**{f.name: getattr(args, f.name) for f in fields(TrainConfig)})
    random.seed(c.seed)
    np.random.seed(c.seed)
    torch.manual_seed(c.seed)
    device = local_device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    model = ZerotoOneForCausalLM(config).to(device)
    t = Trainer(model, c)
    ck = CheckpointManager(c.output_dir, c.keep_last, c.keep_stable_anchor)
    if args.resume:
        ck.load(t, None if args.resume == "latest" else args.resume)
    elif args.fork:
        ck.fork(t, args.fork, load_optimizer=args.fork_optimizer)
    shard = np.memmap(args.bin, dtype="<u2", mode="r") if args.bin else None
    if manifest:
        shard = packed_loader(args, t, manifest, tok, table)
    log = Path(c.output_dir) / "metrics.jsonl"
    best_bpb = previous_best(log, t.step) if args.eval_every else float("inf")
    while t.step < args.steps:
        metrics = t.train_step(batches(t, shard))
        best = False
        if not metrics["skipped"] and args.eval_every and t.step % args.eval_every == 0:
            val_bpb, val_by_domain = validate(t, table, val, args.eval_max_tokens)
            metrics["val_bpb"] = val_bpb
            metrics["val_bpb_by_domain"] = val_by_domain
            if val_bpb < best_bpb:
                best_bpb = val_bpb
                best = True
        if (t.step % c.log_every == 0 or metrics["skipped"] or "val_bpb" in metrics) and (
            not dist.is_initialized() or not dist.get_rank()
        ):
            print(json.dumps(metrics), flush=True)
            write_jsonl(log, metrics)
        if metrics["skipped"]:
            continue
        anchor = (
            c.keep_stable_anchor
            and c.schedule == "wsd"
            and t.step == c.warmup_steps + c.stable_steps
        )
        if best or (
            c.save_every and (t.step % c.save_every == 0 or anchor or t.step == args.steps)
        ):
            ck.save(t, best=best, stable_anchor=anchor)


if __name__ == "__main__":
    try:
        main()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()

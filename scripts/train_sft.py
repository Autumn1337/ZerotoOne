"""Fork from a pretraining checkpoint and train ChatML dialogues on assistant targets."""

import argparse
import json
import os
import random
from dataclasses import asdict, fields, replace
from hashlib import file_digest, sha256
from pathlib import Path
from typing import get_args

import numpy as np
import torch
import torch.distributed as dist

from zerotoone.data import tokenizer_sha256
from zerotoone.model import ZerotoOneForCausalLM
from zerotoone.posttrain.sft import SFTConfig, SFTDataset, run_training
from zerotoone.train import TrainConfig
from zerotoone.train.checkpoint import CheckpointManager
from zerotoone.train.parallel import local_device

if __package__:
    from .build_shards import load_tokenizer
    from .evaluate import add_model_options, model_config
else:
    from build_shards import load_tokenizer
    from evaluate import add_model_options, model_config


def common_parser(description):
    parser = argparse.ArgumentParser(description=description)
    add_model_options(parser)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--fork", type=Path)
    source.add_argument("--resume", nargs="?", const="latest")
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--val-jsonl", type=Path)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=0)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seq-len", "--max-seq-len", type=int)
    parser.add_argument("--ce-chunk-size", "--chunk-size", type=int, default=1024)
    options = [
        "seed",
        "optimizer",
        "lr",
        "muon_lr",
        "weight_decay",
        "precision",
        "checkpointing",
        "regional_compile",
        "parallelism",
        "fsdp_reshard_after_forward",
        "micro_batch_size",
        "grad_accum_steps",
        "mode",
        "max_norm",
        "warmup_steps",
        "stable_steps",
        "decay_steps",
        "save_every",
        "keep_last",
        "log_every",
    ]
    for field in fields(TrainConfig):
        if field.name in options:
            name = "--" + field.name.replace("_", "-")
            if field.type is bool:
                parser.add_argument(
                    name, action=argparse.BooleanOptionalAction, default=field.default
                )
            else:
                kind = get_args(field.type)[0] if field.default is None else field.type
                parser.add_argument(name, type=kind, default=field.default)
    multi = int(os.environ.get("WORLD_SIZE", "1")) > 1
    parser.set_defaults(
        lr=2e-5,
        weight_decay=0.0,
        decay_steps=0,
        parallelism="fsdp2" if multi else "single",
        precision="bf16" if torch.cuda.is_available() else "fp32",
    )
    return parser


def training_args(args, recipe, dataset_type):
    if args.steps < 1 or args.eval_every < 0 or (args.eval_every and not args.val_jsonl):
        raise ValueError("Invalid training step or validation dataset configuration")
    if int(os.environ.get("WORLD_SIZE", "1")) > 1 and args.parallelism == "single":
        raise ValueError("Multi-process training requires fsdp2 or ddp")
    ck = CheckpointManager(args.output_dir, args.keep_last)
    resume = None
    if args.resume:
        resume = ck.latest() if args.resume == "latest" else Path(args.resume)
    elif (ck.root / "latest.json").exists():
        raise FileExistsError(
            "Output directory already contains a checkpoint; use --resume or choose another directory"
        )
    source = resume or args.fork
    saved = json.loads((source / "manifest.json").read_bytes()) if source else {}
    cfg = model_config(args, saved.get("model"))
    if isinstance(recipe, SFTConfig) and recipe.pack and cfg.use_moe:
        # Sequence-level load-balancing loss couples independent dialogues packed into one row;
        # router bias is still updated by Trainer.
        cfg = replace(cfg, moe_seq_aux_loss_coeff=0.0)
    width = cfg.max_seq_len if args.seq_len is None else args.seq_len
    if width > cfg.max_seq_len:
        raise ValueError("Sequence length exceeds model context window")
    recipe = replace(recipe, max_seq_len=width, seed=args.seed)
    tokenizer = load_tokenizer(args.tokenizer)
    if tokenizer.vocab_size > cfg.vocab_size:
        raise ValueError("Model vocab_size is smaller than tokenizer vocab_size")
    with args.train_jsonl.open("rb") as stream:
        data_hash = file_digest(stream, "sha256")
    c = TrainConfig(
        **{
            f.name: getattr(args, f.name)
            for f in fields(TrainConfig)
            if hasattr(args, f.name) and f.name != "seq_len"
        },
        seq_len=width,
        stage=getattr(recipe, "method", "sft"),
        z_loss_coeff=0.0,
        tokenizer_sha256=tokenizer_sha256(args.tokenizer),
        dataset_manifest_hash=data_hash.hexdigest(),
        recipe_hash=sha256(json.dumps(asdict(recipe), sort_keys=True).encode()).hexdigest(),
    )
    device = local_device(args.device)
    random.seed(c.seed)
    np.random.seed(c.seed)
    torch.manual_seed(c.seed)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    train = dataset_type(args.train_jsonl, tokenizer, recipe)
    val = (
        dataset_type(args.val_jsonl, tokenizer, replace(recipe, shuffle=False))
        if args.val_jsonl
        else None
    )

    # When resuming DPO, keep the reference policy anchored to the original fork point rather than recalibrating from the updated policy.
    parent = args.fork
    if resume and c.stage == "dpo" and any(d is not None and d.refs is None for d in (train, val)):
        parent = saved.get("parent_checkpoint_path")
    model = ZerotoOneForCausalLM(cfg).to(device)
    return dict(
        model=model,
        config=c,
        train=train,
        val=val,
        steps=args.steps,
        eval_every=args.eval_every,
        fork=parent,
        resume=resume,
    )


def main():
    parser = common_parser(__doc__)
    parser.add_argument("--pack", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--truncate", action="store_true")
    parser.add_argument("--attention-backend", default="auto")
    parser.add_argument("--moe-backend", default="auto")
    parser.add_argument("--ce-backend", default="auto")
    args = parser.parse_args()
    recipe = SFTConfig(pack=args.pack, truncate=args.truncate)
    run_training(**training_args(args, recipe, SFTDataset))


if __name__ == "__main__":
    try:
        main()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()

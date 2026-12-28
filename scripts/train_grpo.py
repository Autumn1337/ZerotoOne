"""Fork or resume GRPO from an existing policy. Online mode reads verifiable problems; offline mode reads OpenFrontier rollouts."""

import argparse
import json
import random
import sys
from dataclasses import asdict
from hashlib import file_digest, sha256
from pathlib import Path

import torch

from zerotoone.rl import GRPOConfig, GRPOTrainer, NGUConfig, load_offline_rollouts
from zerotoone.train import TrainConfig, Trainer
from zerotoone.train.checkpoint import CheckpointManager
from zerotoone.train.parallel import local_device

if __package__:
    from . import eval_reasoning as reasoning
else:
    import eval_reasoning as reasoning


def _hash(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _source_hash(path):
    if path.is_file():
        return _hash(path)
    for name in ("manifest.json", "weights.pt", ".metadata", "dcp/.metadata"):
        if (path / name).is_file():
            return _hash(path / name)
    raise FileNotFoundError(f"Checkpoint missing weights or metadata: {path}")


def _arguments():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    reasoning.add_model_options(parser)
    reasoning.add_sampling_options(parser)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--checkpoint", type=Path, help="Resume a GRPO checkpoint or initialize from existing weights"
    )
    group.add_argument(
        "--fork", type=Path, help="Fork an independent stage from a committed checkpoint with a reset optimizer"
    )
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--mode", choices=("online", "offline"), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--task", choices=reasoning.TASKS, help="Online verifiable task type (inferred from fields by default)"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--steps", type=int, default=1, help="Cumulative prompt batches, including NGU fully-filtered batches"
    )
    parser.add_argument("--save-every", type=int, default=0, help="Save only the final batch by default")
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=1, help="Complete prompt groups per batch")
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--use-ngu", action="store_true")
    parser.add_argument("--expand-step", type=int, default=4)
    parser.add_argument("--max-group-size", type=int, default=20)
    parser.add_argument("--expand-prob", type=float, default=1.0)
    parser.add_argument("--variant", choices=("grpo", "dr_grpo"), default="dr_grpo")
    parser.add_argument("--clip-low", type=float, default=0.2)
    parser.add_argument("--clip-high", type=float, default=0.28)
    parser.add_argument("--kl-coeff", type=float, default=0.01)
    parser.add_argument("--entropy-coeff", type=float, default=0.0)
    parser.add_argument("--moe-aux-weight", type=float, default=1.0)
    parser.add_argument("--loss-agg", choices=("token", "sequence"), default="token")
    parser.add_argument("--ppo-epochs", type=int, default=1)
    parser.add_argument("--mini-batch-size", type=int, default=4)
    args = parser.parse_args()
    if args.mode == "offline" and (args.use_ngu or args.enable_tir):
        parser.error("NGU and tool calls are only supported in online mode")
    if min(args.steps, args.batch_size, args.group_size) <= 0 or args.save_every < 0:
        parser.error("steps, batch-size, and group-size must be positive; save-every must be non-negative")
    return args


def main():
    args = _arguments()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    source = args.checkpoint or args.fork
    model, tokenizer, digest, saved = reasoning.checkpoint_info(args, source)
    model.to(local_device(args.device))
    grpo = GRPOConfig(**{name: getattr(args, name) for name in GRPOConfig.__annotations__})
    sampling = reasoning.sampling_config(args, tokenizer)
    ngu = (
        NGUConfig(args.group_size, args.expand_step, args.max_group_size, args.expand_prob)
        if args.use_ngu
        else None
    )

    online = args.mode == "online"
    if online:
        items = [
            reasoning.prepare_example(row, args.task, args.enable_tir)
            for row in reasoning.read_jsonl(args.data)
        ]
    else:
        items = load_offline_rollouts(args.data)
    if not items:
        raise ValueError("Training dataset is empty")
    runner, executor = reasoning.python_callbacks(
        args, humaneval=online and any(item["task"] == "humaneval" for item in items)
    )

    def verify(example, text):
        return float(reasoning.grade(example, text, runner)[1])

    recipe = dict(
        grpo=asdict(grpo),
        sampling=asdict(sampling),
        ngu=asdict(ngu) if ngu else None,
        mode=args.mode,
        task=args.task,
        groups=args.batch_size,
        group_size=args.group_size,
        tool_turns=args.max_tool_turns if args.enable_tir else 0,
        bf16=args.bf16,
        lr=args.lr,
        max_norm=args.max_grad_norm,
    )
    config = TrainConfig(
        stage="grpo",
        seed=args.seed,
        lr=args.lr,
        max_norm=args.max_grad_norm,
        weight_decay=0.0,
        decay_steps=0,
        precision="bf16" if args.bf16 else "fp32",
        micro_batch_size=grpo.mini_batch_size,
        seq_len=model.config.max_seq_len,
        output_dir=str(args.output_dir),
        save_every=args.save_every,
        tokenizer_sha256=digest,
        dataset_manifest_hash=_hash(args.data),
        recipe_hash=sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest(),
    )
    # Reuse repository optimizer, cursor, and atomic commit format without pruning prior stage checkpoints.
    state = Trainer(model, config)
    manager = CheckpointManager(args.output_dir, keep_last=sys.maxsize)
    resume = args.checkpoint and saved.get("stage") == "grpo"
    if resume:
        manager.load(state, source.parent if source.name in ("weights.pt", "dcp") else source)
    elif args.fork:
        manager.fork(state, source, load_optimizer=False)
    else:
        reasoning.load_weights(model, source)
        state.parent_checkpoint_path = str(source.resolve())
        state.parent_checkpoint_hash = _source_hash(source)

    trainer = GRPOTrainer(
        model,
        tokenizer,
        state.optimizer,
        grpo,
        sampling=sampling,
        group_size=args.group_size,
        ngu_config=ngu,
        verifier_fn=verify,
        tool_executor_fn=executor,
        max_tool_turns=args.max_tool_turns,
        autocast_bf16=args.bf16,
        max_grad_norm=args.max_grad_norm,
    )
    if resume and trainer.ref_model is not None:
        parent = Path(state.parent_checkpoint_path)
        if _source_hash(parent) != state.parent_checkpoint_hash:
            raise ValueError("Parent checkpoint for frozen reference policy has changed")
        reasoning.load_weights(trainer.ref_model, parent)

    # Shuffle per epoch without repeating groups in the last batch; resumption needs only consumed group count and seed.
    epoch = None
    while state.step < args.steps:
        current, start = divmod(state.cursor.global_sample_offset, len(items))
        if current != epoch:
            order = list(range(len(items)))
            random.Random(args.seed + current).shuffle(order)
            epoch = current
        batch = [items[i] for i in order[start : start + args.batch_size]]
        if online:
            metrics = trainer.online_step(batch)
        else:
            metrics = trainer.offline_step(row for group in batch for row in group)
        state.cursor.global_sample_offset += len(batch)
        state.step += 1
        state.valid_tokens += metrics["valid_tokens"]
        for _ in range(metrics["optimizer_steps"]):
            state.scheduler.step()
        metrics.update(step=state.step, cumulative_valid_tokens=state.valid_tokens)
        print(json.dumps(metrics, ensure_ascii=False, allow_nan=False), flush=True)
        if state.step == args.steps or (args.save_every and state.step % args.save_every == 0):
            manager.save(state)


if __name__ == "__main__":
    main()

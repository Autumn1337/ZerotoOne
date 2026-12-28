"""Document-packed conversations with global-cursor indexing; reuses pretraining optimizer and checkpoint contracts."""

import json
import random
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from itertools import batched
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist

from ..data.tokenizer_utils import build_token_nbytes_table, count_valid_utf8_bytes
from ..model import build_packed_layout
from ..train import TrainConfig, Trainer
from ..train.checkpoint import CheckpointManager
from ..train.metrics import bits_per_byte, write_jsonl
from .chat_template import IGNORE_INDEX, _packed_rows, _pad_rows, encode_sft_example


@dataclass(frozen=True)
class SFTConfig:
    max_seq_len: int | None = 4096
    pack: bool = True
    truncate: bool = False
    shuffle: bool = True
    seed: int = 42

    def __post_init__(self):
        if self.max_seq_len is not None and self.max_seq_len < 1:
            raise ValueError("max_seq_len must be positive")


def read_jsonl(path, seed=None) -> Iterator[dict]:
    """Shuffle only byte offsets without holding all raw reasoning text in memory."""
    with Path(path).open("rb") as stream:
        if seed is None:
            lines = enumerate(stream, 1)
        else:
            offsets = []
            for number, line in enumerate(stream, 1):
                if line.strip():
                    offsets.append((number, stream.tell() - len(line)))
            random.Random(seed).shuffle(offsets)

            def shuffled():
                for number, offset in offsets:
                    stream.seek(offset)
                    yield number, stream.readline()

            lines = shuffled()
        for number, line in lines:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("Each line must be a JSON object")
            except ValueError as exc:
                raise ValueError(f"Invalid JSONL at {path} line {number}") from exc
            yield row


class SFTDataset:
    """Drops overlong conversations by default; explicit truncation avoids synthetic EOS and filters rows with no targets."""

    def __init__(self, path, tokenizer, config: SFTConfig = SFTConfig()):
        self.config = config
        self.pad_id = tokenizer.pad_id
        self.nbytes = build_token_nbytes_table(tokenizer)
        self.filtered = self.truncated = 0
        width = config.max_seq_len

        def examples():
            for row in read_jsonl(path, config.seed if config.shuffle else None):
                x, y = encode_sft_example(row, tokenizer)
                if width and len(x) > width:
                    if not config.truncate:
                        self.filtered += 1
                        continue
                    x, y = x[:width], y[:width]
                    y[-1] = IGNORE_INDEX
                    self.truncated += 1
                if all(v == IGNORE_INDEX for v in y):
                    self.filtered += 1
                    continue
                yield x, y

        self.rows = list(_packed_rows(examples(), width, config.pack and width is not None))
        if not self.rows:
            raise ValueError(f"{path} has no valid assistant targets; check format and context length")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]

    def batch(self, indices, device="cpu"):
        rows = [self.rows[i] for i in indices]
        width = self.config.max_seq_len if self.config.pack else None
        x, y, docs = _pad_rows(rows, width, self.pad_id)
        nbytes = count_valid_utf8_bytes(y.numpy(), self.nbytes)
        x, y, docs = (t.to(device) for t in (x, y, docs))
        return dict(
            input_ids=x,
            target_ids=y,
            doc_ids=docs,
            packed_layout=build_packed_layout(docs, y),
            utf8_byte_count=nbytes,
            sample_ids=torch.tensor(indices),
        )


@lru_cache(maxsize=2)
def _order(size, seed, epoch):
    if not epoch or seed is None:
        return range(size)
    order = list(range(size))
    random.Random(seed + epoch).shuffle(order)
    return order


def training_batches(trainer, dataset):
    """Cursor counts packed rows or preference pairs, keeping data order invariant across parallelism changes."""
    c: TrainConfig = trainer.config
    rank = dist.get_rank() if trainer.dp_size > 1 else 0
    count = c.micro_batch_size * c.grad_accum_steps * trainer.dp_size
    positions = trainer.cursor.slice_for_step(count, rank, trainer.dp_size)
    seed = dataset.config.seed if dataset.config.shuffle else None
    indices = []
    for pos in positions:
        epoch, i = divmod(pos, len(dataset))
        indices.append(_order(len(dataset), seed, epoch)[i])
    for ids in batched(indices, c.micro_batch_size):
        yield dataset.batch(ids, trainer.device)


def evaluation_batches(trainer, dataset):
    """Keep FSDP forward counts equal across ranks; idle ranks run a dummy sample excluded from metrics."""
    world = trainer.dp_size
    rank = dist.get_rank() if world > 1 else 0
    size = trainer.config.micro_batch_size
    for start in range(0, len(dataset), size * world):
        ids = list(range(start + rank, min(start + size * world, len(dataset)), world))
        yield ids, dataset.batch(ids or [0], trainer.device)


@contextmanager
def evaluating(model):
    training = model.training
    try:
        model.eval()
        with torch.no_grad():
            yield
    finally:
        model.train(training)


def validate_sft(trainer: Trainer, dataset: SFTDataset) -> dict:
    """CE includes assistant control tokens; matching eval.bpb, BPB counts only text bytes in numerator and denominator."""
    model = trainer.train_model
    sizes = torch.as_tensor(dataset.nbytes, device=trainer.device)
    totals = torch.zeros(4, device=trainer.device, dtype=torch.float64)
    with evaluating(model):
        for ids, batch in evaluation_batches(trainer, dataset):
            x, y = batch["input_ids"], batch["target_ids"]
            layout = batch["packed_layout"]
            ordinary = y.masked_fill(sizes[y.clamp_min(0)] == 0, IGNORE_INDEX)
            # Route both losses through the root module so FSDP handles unsharding and resharding of the sharded lm_head.
            all_ce = model(x, y, packed_layout=layout).ce_sum
            text_ce = model(x, ordinary, packed_layout=layout).ce_sum
            if ids:
                totals[0] += all_ce
                totals[1] += layout.valid_tokens
                totals[2] += text_ce
                totals[3] += batch["utf8_byte_count"]
    if trainer.dp_size > 1:
        dist.all_reduce(totals)
    ce, tokens, text_ce, nbytes = totals.tolist()
    return dict(
        val_ce=ce / tokens,
        val_bpb=bits_per_byte(text_ce, nbytes) if nbytes else None,
        val_tokens=int(tokens),
        val_bytes=int(nbytes),
    )


def run_training(
    model,
    config: TrainConfig,
    train,
    *,
    steps,
    val=None,
    eval_every=0,
    fork=None,
    resume=None,
    make_trainer=Trainer,
    validate=validate_sft,
    prepare=None,
):
    """Defaults to SFT. Forks weights first, prepares frozen reference scores next, then resumes optimizer and cursor."""
    c = config
    ck = CheckpointManager(c.output_dir, c.keep_last, c.keep_stable_anchor)
    unsharded = None
    if fork and c.parallelism == "fsdp2" and (Path(fork) / "weights.pt").is_file():
        # Single-GPU parent checkpoints store plain tensors and must be loaded before wrapping as DTensors.
        unsharded = SimpleNamespace(model=model, config=c)
        ck.fork(unsharded, fork, load_optimizer=False)
    trainer = make_trainer(model, c)
    if unsharded:
        trainer.valid_tokens = unsharded.valid_tokens
        trainer.parent_checkpoint_path = unsharded.parent_checkpoint_path
        trainer.parent_checkpoint_hash = unsharded.parent_checkpoint_hash
    elif fork:
        ck.fork(trainer, fork, load_optimizer=False)
    if prepare:
        for dataset in (train, val):
            if dataset is not None:
                prepare(trainer, dataset)
    if resume:
        ck.load(trainer, resume)
    log = Path(c.output_dir) / "metrics.jsonl"
    while trainer.step < steps:
        metrics = trainer.train_step(training_batches(trainer, train))
        if metrics["skipped"]:
            raise RuntimeError(f"Training step skipped: {metrics['reason']}")
        step = trainer.step
        final = step == steps
        evaluate = val is not None and (final or (eval_every and step % eval_every == 0))
        if evaluate:
            metrics.update(validate(trainer, val))
        if (final or evaluate or step % c.log_every == 0) and (
            trainer.dp_size == 1 or not dist.get_rank()
        ):
            metrics.update(train_rows=len(train), filtered=train.filtered)
            if isinstance(train, SFTDataset):
                metrics["truncated"] = train.truncated
            print(json.dumps(metrics, ensure_ascii=False), flush=True)
            write_jsonl(log, metrics)
        if final or (c.save_every and step % c.save_every == 0):
            ck.save(trainer)
    return trainer

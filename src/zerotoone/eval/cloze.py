"""Continuation likelihood and multiple-choice ladder; gold BPB and margin track progress before accuracy jumps."""

import json
import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import batched
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F

from zerotoone.model import KVCache

from .bpb import _evaluating, safe_encode_text


@dataclass(frozen=True)
class ClozeExample:
    task: str
    prompt: str
    choices: tuple[str, ...]
    gold_idx: int
    id: str = ""

    def __post_init__(self):
        if (
            len(self.choices) < 2
            or not all(self.choices)
            or not 0 <= self.gold_idx < len(self.choices)
        ):
            raise ValueError(
                "At least two non-empty choices are required and gold_idx must be in range"
            )


@dataclass(frozen=True)
class ClozeTaskResult:
    task: str
    num_examples: int
    acc_raw: float
    acc_norm: float
    mean_gold_bpb: float
    mean_margin_bits: float


def _prefix(tokenizer, prompt):
    ids = safe_encode_text(tokenizer, prompt)
    if ids:
        return ids
    if tokenizer.bos_id is None:
        raise ValueError("Empty prompt requires a BOS token")
    return [tokenizer.bos_id]


def _continuation_ids(tokenizer, prompt, prefix, continuation):
    ids = safe_encode_text(tokenizer, prompt + continuation)
    if ids[: len(prefix)] != prefix:
        ids = prefix + safe_encode_text(tokenizer, continuation)
    return ids


def score_continuation_nll(
    model, tokenizer, prompt: str, continuation: str, *, device=None, autocast_bf16: bool = False
) -> tuple[float, int, int]:
    """Compute conditional NLL in nats; if tokenization merges across the boundary, keep the prompt fixed and encode the continuation separately."""
    if not continuation:
        return 0.0, 0, 0
    prefix = _prefix(tokenizer, prompt)
    ids = _continuation_ids(tokenizer, prompt, prefix, continuation)
    offset = len(prefix) - 1
    with _evaluating(model, device, autocast_bf16) as device:
        tokens = torch.tensor([ids], device=device)
        h, _, _ = model.forward_hidden(tokens[:, :-1])
        loss = model.compute_loss(
            h[:, offset:], tokens[:, offset + 1 :], reduction="sum", z_loss_coeff=0.0
        )
    return loss.ce_loss.item(), loss.valid_tokens, len(continuation.encode("utf-8"))


def _batch_nll(model, batch, pad_id, device):
    width = len(batch[-1][0])  # sorted by ascending length
    tokens = np.full((len(batch), width), pad_id, dtype=np.int64)
    targets = np.full((len(batch), width - 1), -100, dtype=np.int64)
    for row, (ids, start, _, _) in enumerate(batch):
        tokens[row, : len(ids)] = ids
        targets[row, start - 1 : len(ids) - 1] = ids[start:]

    # Build compact indices on CPU to avoid CUDA nonzero sync; position j predicts j+1.
    rows, cols = (torch.from_numpy(a).to(device) for a in np.nonzero(targets != -100))
    tokens = torch.from_numpy(tokens).to(device)
    hidden, _, _ = model.forward_hidden(tokens[:, :-1])
    h = hidden[rows, cols]
    labels = tokens[rows, cols + 1]
    nll = torch.zeros(len(batch), device=device, dtype=torch.float32)
    # Project at hidden-state precision like compute_loss; chunk long choices to bound vocab workspace.
    with torch.autocast(device.type, enabled=False):
        for start in range(0, len(h), 1024):
            chunk = slice(start, start + 1024)
            loss = F.cross_entropy(model.lm_head(h[chunk]).float(), labels[chunk], reduction="none")
            nll.scatter_add_(0, rows[chunk], loss)
    return nll.tolist()


def _choice_bits(model, tokenizer, examples, batch_size, device, batch_nll):
    pad_id = getattr(tokenizer, "pad_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_id", None) or 0
    pairs = []
    bits = []
    for i, example in enumerate(examples):
        prefix = _prefix(tokenizer, example.prompt)
        bits.append([0.0] * len(example.choices))
        for j, choice in enumerate(example.choices):
            ids = _continuation_ids(tokenizer, example.prompt, prefix, choice)
            pairs.append((ids, len(prefix), i, j))
    pairs.sort(key=lambda pair: len(pair[0]))
    for batch in batched(pairs, batch_size):
        losses = batch_nll(model, batch, pad_id, device)
        for (_, _, i, j), nll in zip(batch, losses, strict=True):
            bits[i][j] = nll / math.log(2)
    return bits


def evaluate_cloze_tasks(
    model,
    tokenizer,
    tasks: dict[str, Sequence[ClozeExample]],
    *,
    batch_size: int = 1,
    device=None,
    autocast_bf16: bool = False,
) -> dict[str, ClozeTaskResult]:
    """margin is the log-likelihood ratio (in bits) of the gold choice over the strongest distractor; positive means correct."""
    return _evaluate_cloze(model, tokenizer, tasks, batch_size, device, autocast_bf16, _batch_nll)


def _evaluate_cloze(model, tokenizer, tasks, batch_size, device, autocast_bf16, batch_nll):
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if not tasks:
        return {}
    rank, world = (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
    results = {}
    with _evaluating(model, device, autocast_bf16) as device:
        for task, examples in tasks.items():
            if not examples:
                raise ValueError(f"Task {task} has no examples")
            local = examples[rank::world]
            scores = _choice_bits(model, tokenizer, local, batch_size, device, batch_nll)
            raw = norm = 0
            gold_bpb = margin = 0.0
            for example, bits in zip(local, scores, strict=True):
                bpb = [
                    b / len(c.encode("utf-8")) for b, c in zip(bits, example.choices, strict=True)
                ]
                gold = example.gold_idx
                raw += bits.index(min(bits)) == gold
                norm += bpb.index(min(bpb)) == gold
                gold_bpb += bpb[gold]
                margin += min(bits[:gold] + bits[gold + 1 :]) - bits[gold]
            n = len(local)
            if world > 1:
                sums = torch.tensor(
                    [n, raw, norm, gold_bpb, margin],
                    dtype=torch.float64,
                    device=device if dist.get_backend() == "nccl" else "cpu",
                )
                dist.all_reduce(sums)
                n, raw, norm, gold_bpb, margin = sums.tolist()
            results[task] = ClozeTaskResult(
                task, int(n), raw / n, norm / n, gold_bpb / n, margin / n
            )
    return results


# Hand-crafted smoke tasks preserving natural leading spaces before answers, with rotated gold positions per group.
MINI_LADDER_TASKS = {
    name: tuple(ClozeExample(name, *row) for row in rows)
    for name, rows in {
        "en_commonsense": [
            ("Mira left an ice cube in hot soup. It", (" melted", " grew", " rang"), 0),
            ("To dry my boots I put them near the", (" pond", " heater", " sink"), 1),
            ("A pin pricked the balloon and it", (" sang", " slept", " popped"), 2),
            ("After a muddy hike, Kai wiped his feet on the", (" mat", " lamp", " clock"), 0),
        ],
        "zh_knowledge": [
            ("小舟顺着长江一路向东，最终驶入", ("黄海", "东海", "渤海"), 1),
            ("阿禾看见月亮遮住了太阳，这是", ("月食", "极光", "日食"), 2),
            ("古筝演奏者用手指拨动琴", ("弦", "键", "盖"), 0),
            ("把指南针平放，标着 N 的那端指向磁", ("南方", "北方", "东方"), 1),
        ],
        "math_basic": [
            ("17 - 9 =", (" 6", " 7", " 8"), 2),
            ("4 × 8 =", (" 32", " 36", " 28"), 0),
            ("五个盒子各装三颗珠子，共有", ("八颗", "十五颗", "十颗"), 1),
            ("2, 5, 8, 11,", (" 12", " 13", " 14"), 2),
        ],
        "code_python": [
            (">>> len('月a')\n", ("2", "3", "4"), 0),
            (">>> 17 % 5\n", ("3", "2", "4"), 1),
            (">>> 'river'[1:3]\n", ("'ri'", "'ve'", "'iv'"), 2),
            (">>> sum(range(4))\n", ("6", "4", "9"), 0),
        ],
    }.items()
}


def load_cloze_jsonl(path) -> dict[str, list[ClozeExample]]:
    """Load unified JSONL format as well as common MMLU, C-Eval, HellaSwag, and ARC exports."""
    tasks = defaultdict(list)
    path = Path(path)
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            task = row.get("task", path.stem)
            choices = row.get("choices", row.get("endings"))
            if choices is None:
                choices = [row[key] for key in "ABCD"]
            labels = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
            if isinstance(choices, dict):
                labels = choices["label"]
                choices = choices["text"]
            answer = next(row[k] for k in ("gold_idx", "answerKey", "answer", "label") if k in row)
            gold = labels.index(answer) if answer in labels else int(answer)
            prompt = next(row[k] for k in ("prompt", "ctx", "question") if k in row)
            if "prompt" not in row:
                if "ctx" not in row:
                    prompt += "\n"
                else:
                    choices = [" " + c for c in choices]
            tasks[task].append(
                ClozeExample(task, prompt, tuple(choices), gold, str(row.get("id", "")))
            )
    return dict(tasks)


def greedy_generate(
    model,
    tokenizer,
    prompt: str,
    *,
    max_new_tokens: int = 64,
    stop_on_eos: bool = True,
    device=None,
) -> str:
    """Return only newly generated text; both chunked prefill and token-by-token decode project only the last position."""
    if max_new_tokens <= 0:
        return ""
    prefix = _prefix(tokenizer, prompt)
    generated = []
    with _evaluating(model, device) as device:
        cache = KVCache.from_config(
            model.config, 1, len(prefix) + max_new_tokens, device, next(model.parameters()).dtype
        )
        for chunk in torch.tensor([prefix], device=device).split(512, dim=1):
            logits, _, _ = model(chunk, kv_cache=cache, logits_to_keep=1)
        for i in range(max_new_tokens):
            token = logits[:, -1, : tokenizer.vocab_size].argmax(-1, keepdim=True)
            tid = token.item()
            if stop_on_eos and tid == tokenizer.eos_id:
                break
            generated.append(tid)
            if i + 1 < max_new_tokens:
                logits, _, _ = model(token, kv_cache=cache, logits_to_keep=1)
    return tokenizer.decode(generated)

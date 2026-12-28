"""Evaluate Hugging Face causal LMs on ZerotoOne external cloze tasks, validation shards, and NIAH."""

import argparse
import json
import os
import re
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

import torch
import torch.distributed as dist
from torch.nn import functional as F

from zerotoone.data import tokenizer_sha256
from zerotoone.eval import BPBReport, load_cloze_jsonl
from zerotoone.eval.bpb import _result, _shard_docs
from zerotoone.eval.cloze import _continuation_ids, _evaluate_cloze, _prefix
from zerotoone.eval.long_context import _niah_grid
from zerotoone.train.parallel import local_device

if __package__:
    from .evaluate import load_tokenizer, validation_paths
else:
    from evaluate import load_tokenizer, validation_paths


class HFTokenizer:
    """Adapter for the evaluation tokenizer interface; individual ByteLevel BPE tokens may not decode as standalone UTF-8."""

    def __init__(self, tokenizer):
        self.raw = tokenizer
        self.bos_id = tokenizer.bos_token_id
        if self.bos_id is None:
            self.bos_id = tokenizer.eos_token_id
        self.eos_id = tokenizer.eos_token_id
        self.pad_id = tokenizer.pad_token_id
        # GPT-2, Pythia, and Qwen ByteLevel alphabets map non-printable bytes sequentially starting at U+0100.
        extra = iter(range(256, 512))
        chars = [
            chr(b) if chr(b).isprintable() and b != 32 else chr(next(extra)) for b in range(256)
        ]
        vocab = tokenizer.get_vocab()
        # UTF-8 ByteLevel tokenizers like Pythia omit the 13 bytes impossible in valid UTF-8, so do not require all 256.
        self.byte_ids = {b: vocab[c] for b, c in enumerate(chars) if c in vocab}
        self.byte_map = {c: i for i, c in enumerate(chars)}

    def encode(self, text, *, allowed_special="none"):
        return self.raw.encode(text, add_special_tokens=False)

    def decode_token_bytes(self, token):
        if self.byte_ids:
            piece = self.raw.convert_ids_to_tokens(token)
            if all(c in self.byte_map for c in piece):
                return bytes(self.byte_map[c] for c in piece)
        return self.raw.decode([token]).encode()

    def encode_bytes(self, data):
        # Shard budgets and first-token boundaries can split a code point; fall back to single-byte tokens only for incomplete fragments.
        parts = re.split("([\udc80-\udcff])", data.decode("utf-8", "surrogateescape"))
        ids = []
        for i, part in enumerate(parts):
            if i % 2:
                byte = ord(part) - 0xDC00
                if byte not in self.byte_ids:
                    raise ValueError(
                        f"Shard boundary split a UTF-8 character and target tokenizer lacks byte 0x{byte:02x}"
                    )
                ids.append(self.byte_ids[byte])
            elif part:
                ids.extend(self.encode(part))
        return ids


def _forward(model, x, *, cache=False, past=None):
    # For these three architectures, project the final hidden states through the output head directly to avoid materializing [batch, seq, vocab].
    kwargs = dict(input_ids=x, use_cache=cache)
    if past is not None:
        kwargs["past_key_values"] = past
    if getattr(model.config, "model_type", None) in {"gpt2", "gpt_neox", "qwen2"}:
        output = model.base_model(**kwargs)
        states, head = output.last_hidden_state, model.get_output_embeddings()
    else:
        output = model(**kwargs)
        states, head = output.logits, None
    return states, head, getattr(output, "past_key_values", None)


def _batch_nll(model, batch, pad_id, device, *, window):
    """Right padding does not affect causal forward; each input position predicts its right neighbor, so the final target need not be fed."""
    width = min(window, max(len(ids) - 1 for ids, *_ in batch))
    x = torch.full((len(batch), width), pad_id, dtype=torch.long)
    rows, cols, labels = [], [], []
    for row, (ids, start, *_) in enumerate(batch):
        count = len(ids) - start
        if not count:
            raise ValueError("Candidate continuation is empty after tokenization")
        inputs = ids[-width - 1 : -1]
        x[row, : len(inputs)] = torch.tensor(inputs)
        rows.extend([row] * count)
        cols.extend(range(len(inputs) - count, len(inputs)))
        labels.extend(ids[start:])
    rows, cols, labels = (torch.tensor(a, device=device) for a in (rows, cols, labels))
    states, head, _ = _forward(model, x.to(device))
    losses = torch.zeros(len(batch), dtype=torch.float64, device=device)
    for i in range(0, len(rows), 512):
        sl = slice(i, i + 512)
        scores = states[rows[sl], cols[sl]]
        if head is not None:
            scores = head(scores)
        ce = F.cross_entropy(scores.float(), labels[sl], reduction="none")
        losses.scatter_add_(0, rows[sl], ce.double())
    return losses.tolist()


def _window_nll(model, ids, scored, window, device, *, stride=None):
    """Slide by half a window by default; the overlap serves only as context."""
    stride = stride or max(1, window // 2)
    start = max(0, scored - window)
    loss = 0.0
    while scored < len(ids):
        end = min(len(ids), start + window + 1)
        batch = [(ids[start:end], scored - start)]
        loss += _batch_nll(model, batch, 0, device, window=window)[0]
        scored = end
        start += stride
    return loss


def evaluate_cloze(model, tokenizer, tasks, window, batch_size=32):
    def score_batch(model, batch, pad_id, device):
        # Only slide when the continuation itself exceeds the window; normal options simply left-truncate the prompt.
        short = [pair for pair in batch if len(pair[0]) - pair[1] <= window]
        losses = iter(_batch_nll(model, short, pad_id, device, window=window) if short else [])
        return [
            next(losses)
            if len(ids) - start <= window
            else _window_nll(model, ids, start, window, device)
            for ids, start, *_ in batch
        ]

    return _evaluate_cloze(model, tokenizer, tasks, batch_size, None, False, score_batch)


@torch.inference_mode()
def evaluate_bpb(model, tokenizer, source, paths, window, max_tokens_per_domain=None):
    """Share shard budget and target byte spans with native eval; each document's first source token provides context only."""
    device = next(model.parameters()).device
    rank, world = (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
    pieces = [
        b"" if i in source.id_to_special else source.decode_token_bytes(i)
        for i in range(source.vocab_size)
    ]
    domains = {}
    total = [0.0, 0, 0, 0]
    for domain in sorted(paths):
        counts = [0.0, 0, 0, 0]
        docs = _shard_docs(paths[domain], rank, world, source.vocab_size, max_tokens_per_domain)
        for doc in docs:
            counts[3] += 1
            target = b"".join(pieces[i] for i in doc[1:])
            if not target:
                continue
            prefix = tokenizer.encode_bytes(pieces[doc[0]]) or _prefix(tokenizer, "")
            ids = prefix + tokenizer.encode_bytes(target)
            if len(ids) == len(prefix):
                raise ValueError("Target tokenizer encoded non-empty validation text to zero tokens")
            counts[2] += len(target)
            counts[1] += len(ids) - len(prefix)
            counts[0] += _window_nll(model, ids, len(prefix), window, device)
        if world > 1:
            sums = torch.tensor(counts, dtype=torch.float64, device=device)
            dist.all_reduce(sums)
            counts = sums.tolist()
        domains[domain] = _result(domain, counts)
        total = [a + b for a, b in zip(total, counts, strict=True)]
    return BPBReport(domains, _result("overall", total))


@torch.inference_mode()
def evaluate_niah(model, tokenizer, lengths, depths, window):
    device = next(model.parameters()).device

    def score(prompt, expected):
        prefix = _prefix(tokenizer, prompt)
        ids = _continuation_ids(tokenizer, prompt, prefix, expected)
        # At full window, slide by 1 token to match greedy token-by-token generation.
        nll = _window_nll(model, ids, len(prefix), window, device, stride=1)
        return nll, len(ids) - len(prefix), len(expected.encode())

    def generate(prompt):
        ids = _prefix(tokenizer, prompt)
        generated = []
        past = None
        for _ in range(16):
            x = torch.tensor([ids[-1:] if past is not None else ids[-window:]], device=device)
            states, head, past = _forward(
                model, x, cache=past is not None or len(ids) < window, past=past
            )
            if len(ids) >= window:
                past = None
            last = states[0, -1]
            logits = head(last) if head is not None else last
            token = logits[: len(tokenizer.raw)].argmax().item()
            if token == tokenizer.eos_id:
                break
            generated.append(token)
            ids.append(token)
        return tokenizer.raw.decode(generated)

    valid = [n for n in lengths if n <= window]
    result = (
        asdict(_niah_grid(tokenizer, valid, depths, 1, score, generate))
        if valid
        else dict(grid={}, by_length={})
    )
    result["skipped_lengths"] = [n for n in lengths if n > window]
    return result


def load_tasks(directory):
    tasks = {}
    for path in sorted(directory.rglob("*.jsonl")):
        for task, examples in load_cloze_jsonl(path).items():
            tasks.setdefault(task, []).extend(examples)
    if not tasks:
        raise ValueError(f"No JSONL task files found in {directory}")
    return tasks


def evaluate_one(model_id, args, device, tasks, source, paths):
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as error:
        raise SystemExit(
            "Install transformers with AutoModelForCausalLM to load HF weights"
        ) from error

    options = dict(trust_remote_code=args.trust_remote_code)
    tokenizer = HFTokenizer(AutoTokenizer.from_pretrained(model_id, **options))
    if args.bf16:
        options["torch_dtype"] = torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(model_id, **options).to(device).eval()
    native = getattr(model.config, "max_position_embeddings", None)
    if not native:
        native = getattr(model.config, "n_positions", None)
    if not native and not args.max_seq_len:
        raise ValueError("Model does not declare a context window; specify --max-seq-len")
    window = min(n for n in (args.max_seq_len, native) if n)
    cloze = evaluate_cloze(model, tokenizer, tasks, window, args.cloze_batch_size)
    bpb = (
        evaluate_bpb(model, tokenizer, source, paths, window, args.max_tokens_per_domain)
        if paths
        else None
    )
    if dist.is_initialized() and dist.get_rank() != 0:
        return None
    long_context = (
        evaluate_niah(model, tokenizer, args.niah_lengths, args.niah_depths, window)
        if args.niah_lengths
        else None
    )
    return dict(
        model_id=model_id,
        total_params=sum(p.numel() for p in model.parameters()),
        max_position_embeddings=native,
        max_seq_len=window,
        max_tokens_per_domain=args.max_tokens_per_domain,
        cloze={task: asdict(row) for task, row in cloze.items()},
        bpb=asdict(bpb) if bpb else None,
        long_context=long_context,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--model")
    group.add_argument(
        "--models", nargs="+", help="Write each model's results into a subdirectory named after the model"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cloze-dir", type=Path)
    parser.add_argument("--cloze-batch-size", type=int, default=32)
    parser.add_argument("--val-manifest", type=Path)
    parser.add_argument("--zerotoone-tokenizer", type=Path)
    parser.add_argument(
        "--max-tokens-per-domain", type=int, help="Cap per-domain evaluation budget by source shard token count"
    )
    parser.add_argument("--niah-lengths", nargs="+", type=int, default=())
    parser.add_argument("--niah-depths", nargs="+", type=float, default=(0.1, 0.5, 0.9))
    parser.add_argument("--max-seq-len", type=int, help="Clamp the model's native context window")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()
    if bool(args.val_manifest) != bool(args.zerotoone_tokenizer):
        parser.error("--val-manifest and --zerotoone-tokenizer must be provided together")
    if not (args.cloze_dir or args.val_manifest or args.niah_lengths):
        parser.error("Specify at least one of --cloze-dir, --val-manifest, or --niah-lengths")
    for value in (
        args.cloze_batch_size,
        args.max_seq_len,
        args.max_tokens_per_domain,
        *args.niah_lengths,
    ):
        if value is not None and value < 1:
            parser.error("Batch size, lengths, and token budget must be positive")
    models = args.models or [args.model]
    names = [Path(m).name for m in models]
    if args.models and (len(set(names)) != len(models) or any(n in ("", "..") for n in names)):
        parser.error("--models must have distinct, valid final path names")
    tasks = load_tasks(args.cloze_dir) if args.cloze_dir else {}
    paths = source = None
    if args.val_manifest:
        source = load_tokenizer(args.zerotoone_tokenizer)
        paths = validation_paths(
            args.val_manifest, source, tokenizer_sha256(args.zerotoone_tokenizer)
        )

    device = local_device()
    init_dist = int(os.environ.get("WORLD_SIZE", "1")) > 1 and not dist.is_initialized()
    if init_dist:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        for model_id, name in zip(models, names, strict=True):
            report = evaluate_one(model_id, args, device, tasks, source, paths)
            if report is not None:
                root = args.output_dir / name if args.models else args.output_dir
                root.mkdir(parents=True, exist_ok=True)
                path = root / "eval_external_and_val.json"
                tmp = root / f".{uuid4().hex}.tmp"
                try:
                    tmp.write_text(
                        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                        encoding="utf-8",
                    )
                    tmp.replace(path)
                finally:
                    tmp.unlink(missing_ok=True)
                print(model_id, path)
            if dist.is_initialized():
                dist.barrier()
    finally:
        if init_dist:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()

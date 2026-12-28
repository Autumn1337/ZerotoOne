"""Local single-request benchmark. Uses fixed-seed random weights to sanity-check the pipeline when no checkpoint is provided."""

import argparse
import gc
import inspect
import json
import math
from dataclasses import replace
from pathlib import Path
from statistics import median

import torch
from torch.nn import functional as F

from zerotoone.data import tokenizer_sha256
from zerotoone.eval import safe_encode_text
from zerotoone.infer import (
    GenerationConfig,
    LocalInferenceEngine,
    QuantConfig,
    prune_model_rel_chol,
    quantize_model_w4a16,
)
from zerotoone.infer.engine import _Timer
from zerotoone.model import ZerotoOneForCausalLM
from zerotoone.model.initialization import apply_model_init

if __package__:
    from .eval_hf_baselines import HFTokenizer
    from .evaluate import (
        add_model_options,
        load_tokenizer,
        load_weights,
        model_config,
        validation_texts,
    )
else:
    from eval_hf_baselines import HFTokenizer
    from evaluate import (
        add_model_options,
        load_tokenizer,
        load_weights,
        model_config,
        validation_texts,
    )


_CALIB = (
    "小林有 5 盒铅笔，每盒 12 支，用去 17 支。先算 5×12=60，再算 60−17=43，剩 43 支。",
    "Check squares below 20 with Python. [i*i for i in range(5)] gives [0, 1, 4, 9, 16].",
)
_VAL = (
    "小船顺流航行了两小时，每小时行驶八公里，所以一共走了十六公里。",
    "The call sum(range(7)) adds the integers from zero to six and returns 21.",
)


def _texts(path, default):
    if path is None:
        return default
    texts = [t for group in validation_texts(path).values() for t in group if t.strip()]
    if not texts:
        raise ValueError(f"No valid text found in {path}")
    return texts


def _batches(tok, texts, chunk):
    return [
        part
        for text in texts
        if (ids := safe_encode_text(tok, text))
        for part in torch.tensor([ids]).split(chunk, 1)
    ]


def _model(config, checkpoint, device):
    # Skip materializing a full FP32 model; mmap single-file checkpoints directly into target storage.
    with torch.device("meta"):
        model = ZerotoOneForCausalLM(config)
    model.bfloat16().to_empty(device=device)
    if checkpoint is None:
        torch.manual_seed(42)
        apply_model_init(model, config)
    else:
        path = checkpoint / "weights.pt" if checkpoint.is_dir() else checkpoint
        if path.is_file():
            state = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
            model.load_state_dict(state.get("model", state.get("state_dict", state)))
        else:
            load_weights(model, checkpoint)
    return model.eval()


def _hf_kv_bytes(past):
    # Support both Transformers Cache objects and legacy per-layer (key, value) tuples.
    pairs = (
        ((layer.keys, layer.values) for layer in past.layers) if hasattr(past, "layers") else past
    )
    return sum(t.nbytes for pair in pairs for t in pair if isinstance(t, torch.Tensor))


class _HF:
    def __init__(self, name, device):
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as error:
            raise SystemExit("--hf-model requires transformers") from error
        self.tokenizer = HFTokenizer(AutoTokenizer.from_pretrained(name))
        self.model = (
            AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16).to(device).eval()
        )
        self.keep_last = "logits_to_keep" in inspect.signature(self.model.forward).parameters
        self.device = device

    def step(self, ids, past, *, last=False):
        options = {"logits_to_keep": 1} if last and self.keep_last else {}
        out = self.model(input_ids=ids, use_cache=True, past_key_values=past, **options)
        return out.logits, out.past_key_values

    @torch.inference_mode()
    def generate(self, prompt, config):
        prefix = self.tokenizer.encode(prompt)
        if not prefix:
            prefix = [self.tokenizer.bos_id]
        with _Timer(self.device) as timer:
            return self._decode(prefix, config, timer)

    def _decode(self, prefix, config, timer):
        past = None
        for chunk in torch.tensor([prefix], device=self.device).split(config.prefill_chunk_size, 1):
            logits, past = self.step(chunk, past, last=True)
            timer.sample()
        generated = 0
        vocab = len(self.tokenizer.raw)
        for i in range(config.max_new_tokens):
            token = logits[0, -1, :vocab].argmax().item()
            if not i:
                timer.first_token()
            if token == self.tokenizer.eos_id:
                break
            generated += 1
            if generated < config.max_new_tokens:
                logits, past = self.step(torch.tensor([[token]], device=self.device), past)
                timer.sample()
        return timer.finish(len(prefix), generated, _hf_kv_bytes(past))


@torch.inference_mode()
def _bpb(engine, source, texts, chunk, window):
    """Use each document's first token as context so every tokenizer scores the exact same byte span; each validation block exercises its KV cache."""
    nats = nbytes = 0
    hf = isinstance(engine, _HF)
    for text in texts:
        ids = safe_encode_text(source, text)
        if len(ids) < 2:
            continue
        prefix = source.decode_token_bytes(ids[0])
        target = text.encode()[len(prefix) :]
        nbytes += len(target)
        scored = 1
        if hf:
            tok = engine.tokenizer
            context = tok.encode_bytes(prefix) or [tok.bos_id]
            ids = context + tok.encode_bytes(target)
            scored = len(context)
        start = max(0, scored - window)
        while scored < len(ids):
            end = min(len(ids), start + window + 1)
            seq = torch.tensor([ids[start:end]], device=engine.device)
            cache = None if hf else engine.new_cache(seq.size(1) - 1)
            for offset in range(0, seq.size(1) - 1, chunk):
                x = seq[:, offset : min(offset + chunk, seq.size(1) - 1)]
                if hf:
                    logits, cache = engine.step(x, cache)
                else:
                    logits = engine.model(x, kv_cache=cache)[0]
                skip = max(0, scored - start - offset - 1)
                if skip < x.size(1):
                    y = seq[0, offset + 1 + skip : offset + 1 + x.size(1)]
                    nats += F.cross_entropy(logits[0, skip:].float(), y, reduction="sum").item()
            scored = end
            start += max(1, window // 2)
    if not nbytes:
        raise ValueError("Validation texts must have content after the first token")
    return nats / (nbytes * math.log(2))


def _measure(name, engine, args, source, texts, window, baseline):
    config = GenerationConfig(
        max_new_tokens=args.max_new_tokens, prefill_chunk_size=args.prefill_chunk_size
    )

    def run(cfg):
        result = engine.generate(args.prompt, cfg)
        return result if isinstance(engine, _HF) else result[1]

    for _ in range(args.warmup):
        run(replace(config, max_new_tokens=min(4, config.max_new_tokens)))
    rows = [run(config) for _ in range(args.repeats)]
    bpb = _bpb(engine, source, texts, config.prefill_chunk_size, window)
    delta = bpb - baseline if baseline is not None else 0.0
    print(
        f"{name:<23} {rows[0].prompt_tokens:>6} {rows[0].generated_tokens:>6}"
        f" {median(r.ttft_ms for r in rows):>10.2f} {median(r.decode_tps for r in rows):>11.2f}"
        f" {max(r.peak_memory_mib for r in rows):>10.2f} {rows[0].kv_cache_mib:>10.3f}"
        f" {bpb:>9.5f} {delta:>+9.5f}",
        flush=True,
    )
    return bpb


def _release(device):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_options(parser)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument(
        "--tokenizer", type=Path, default=Path("artifacts/tokenizer_v1/tokenizer.json")
    )
    parser.add_argument(
        "--prompt",
        default="Write a Python snippet to sum 1 through 100 and explain the calculation.",
    )
    parser.add_argument(
        "--calib-texts", type=Path, help="Reasoning and tool traces; supports txt, JSON, and JSONL"
    )
    parser.add_argument("--val-texts", type=Path)
    parser.add_argument("--prefill-chunk-size", type=int, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument(
        "--prune-ratio",
        type=float,
        help="Enable standalone BF16 reconstruction-pruning baseline, range [0, 0.97]",
    )
    parser.add_argument("--hf-model", help="Optional HF local directory or repo ID")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if (
        min(args.max_new_tokens, args.prefill_chunk_size, args.group_size, args.repeats) < 1
        or args.warmup < 0
    ):
        parser.error("Lengths, group size, and repeats must be positive; warmup must be non-negative")
    if args.prune_ratio is not None and not 0 <= args.prune_ratio <= 0.97:
        parser.error("--prune-ratio must be within [0, 0.97]")
    if args.device == "auto":
        args.device = (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
    device = torch.device(args.device)
    tok = load_tokenizer(args.tokenizer)
    saved = {}
    if args.checkpoint:
        path = args.checkpoint
        meta = (path.parent if path.name in ("weights.pt", "dcp") else path) / "manifest.json"
        if meta.is_file():
            saved = json.loads(meta.read_bytes())
            if saved.get("tokenizer_sha256") and saved["tokenizer_sha256"] != tokenizer_sha256(
                args.tokenizer
            ):
                parser.error("Tokenizer digest does not match checkpoint")
    config = model_config(args, saved.get("model"))
    if config.vocab_size < tok.vocab_size:
        parser.error("Model vocab_size is smaller than tokenizer vocab_size")
    texts = _texts(args.val_texts, _VAL)
    calibration = _texts(args.calib_texts, _CALIB)
    if set(calibration) & set(texts):
        parser.error("Calibration and validation sets share overlapping texts")
    chunk = args.prefill_chunk_size
    train = _batches(tok, calibration, chunk)
    window = config.max_seq_len
    print(
        f"Device {device} | Weights {args.checkpoint or 'random init seed=42'} | Warmup {args.warmup} | {args.repeats} repeats (median latency & throughput)"
    )
    print(
        "Peak memory metric: CUDA allocated high-water mark / MPS active allocation samples / CPU process RSS high-water mark."
    )
    print(
        f"{'variant':<23} {'input':>6} {'output':>6} {'TTFT(ms)':>10} {'decode(t/s)':>11} {'peak(MiB)':>10} {'KV(MiB)':>10} {'BPB':>9} {'ΔBPB':>9}"
    )
    model = _model(config, args.checkpoint, device)

    def measure(name, runner, baseline=None):
        return _measure(name, runner, args, tok, texts, window, baseline)

    base = measure("bf16", LocalInferenceEngine(model, tok))
    model, summary = quantize_model_w4a16(
        model, QuantConfig(group_size=args.group_size), train, inplace=True
    )
    _release(device)
    measure("w4a16", LocalInferenceEngine(model, tok), base)
    measure("w4a16_int8kv", LocalInferenceEngine(model, tok, kv_quant_bits=8), base)
    del model
    _release(device)
    if args.prune_ratio is not None:
        model, report = prune_model_rel_chol(
            _model(config, args.checkpoint, device),
            train,
            _batches(tok, texts, chunk),
            args.prune_ratio,
            inplace=True,
        )
        measure("rel_chol_pruned", LocalInferenceEngine(model, tok), base)
        del model
        _release(device)
    if args.hf_model:
        measure("HF " + args.hf_model, _HF(args.hf_model, device), base)
    print(
        f"Weights & buffers {summary.orig_bytes / 2**20:.2f} → {summary.quant_bytes / 2**20:.2f} MiB, overall {summary.compression_ratio:.2f}×"
    )
    if args.prune_ratio is not None:
        print(
            f"Neuron pruning {report.prune_ratio:.1%}, params {report.orig_params:,} → {report.pruned_params:,}, val mean rel_chol {report.avg_rel_chol:.6f}"
        )


if __name__ == "__main__":
    main()

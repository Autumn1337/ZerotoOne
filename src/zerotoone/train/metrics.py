import json
import math
from pathlib import Path

import torch

from ..model.accounting import packed_training_flops


def bits_per_byte(ce_sum, utf8_bytes):
    if utf8_bytes <= 0:
        raise ValueError("Byte count must be positive")
    return ce_sum / (math.log(2) * utf8_bytes)


def batch_flops(config, batch):
    layout = batch.get("packed_layout", batch.get("layout"))
    docs = batch.get("doc_ids") if layout is None else layout.doc_ids
    x = batch["input_ids"]
    if docs is None:
        return packed_training_flops(config, range(0, x.numel() + 1, x.size(1)))
    # -1 marks padding doc IDs; boundary tokens with ignored targets still participate in context attention.
    docs = docs.detach().cpu()
    from ..model.rope import document_starts

    start = document_starts(docs)
    offsets = start.flatten().nonzero().flatten()
    lengths = torch.diff(offsets, append=offsets.new_tensor([docs.numel()]))
    lengths = lengths[docs.flatten()[offsets] >= 0]
    return packed_training_flops(config, [0, *lengths.cumsum(0).tolist()])


def throughput(tokens, valid, flops, seconds, opt_seconds, world_size, peak_tflops, device):
    return dict(
        tokens_per_s=tokens / seconds,
        valid_tokens_per_s=valid / seconds,
        model_tflops=flops / seconds / world_size / 1e12,
        mfu_model=flops / (seconds * world_size * peak_tflops * 1e12) if peak_tflops else None,
        optimizer_time_fraction=opt_seconds / seconds,
        peak_vram_gib=torch.cuda.max_memory_allocated(device) / 2**30
        if device.type == "cuda"
        else None,
    )


def moe_health(counts, biases):
    return dict(
        max_to_mean_load=float((counts.amax(1) / counts.mean(1).clamp_min(1e-30)).max()),
        dead_experts=int((counts == 0).sum()),
        bias_range=float((biases.amax(1) - biases.amin(1)).max()),
    )


def write_jsonl(path, metrics):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(metrics, allow_nan=False) + "\n")

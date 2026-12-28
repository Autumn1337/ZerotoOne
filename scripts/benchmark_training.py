"""Report measured steady-state throughput after warmup. Peak TFLOPS is user-supplied per device and precision."""

import argparse
import itertools
import json
from time import perf_counter

import torch
import torch.distributed as dist

from train import batches
from zerotoone.model import ZerotoOneForCausalLM, get_preset
from zerotoone.train import TrainConfig, Trainer
from zerotoone.train.accounting import optimizer_budget
from zerotoone.train.parallel import local_device


def measure(a, name, batch, reshard, checkpoint, compile_blocks):
    device = local_device(a.device)
    torch.manual_seed(42)
    config = TrainConfig(
        optimizer=a.optimizer,
        micro_batch_size=batch,
        seq_len=a.seq_len,
        parallelism=a.parallelism,
        precision=a.precision,
        fsdp_reshard_after_forward=reshard,
        regional_compile=compile_blocks,
        checkpointing=checkpoint,
        telemetry_every=0,
        peak_tflops=a.peak_tflops,
    )
    t = Trainer(ZerotoOneForCausalLM(get_preset(name)).to(device), config)
    for _ in range(a.warmup):
        t.train_step(batches(t))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t._sync()
    start = perf_counter()
    records = [t.train_step(batches(t)) for _ in range(a.steps)]
    t._sync()
    elapsed = perf_counter() - start
    if any(r["skipped"] for r in records):
        raise RuntimeError("Skipped steps cannot be included in steady-state throughput")
    if t.dp_size > 1:
        time = torch.tensor(elapsed, device=device)
        dist.all_reduce(time, op=dist.ReduceOp.MAX)
        elapsed = float(time)
    if t.dp_size == 1 or dist.get_rank() == 0:
        tflops = sum(r["model_tflops"] * r["seconds"] for r in records) / elapsed
        print(
            json.dumps(
                dict(
                    budget=optimizer_budget(t.model, t.optimizer, config, t.dp_size),
                    preset=name,
                    batch=batch,
                    steps=a.steps,
                    reshard=reshard,
                    checkpointing=checkpoint,
                    compile=compile_blocks,
                    tokens_per_s=t.dp_size * batch * a.seq_len * a.steps / elapsed,
                    model_tflops=tflops,
                    mfu_model=tflops / a.peak_tflops if a.peak_tflops else None,
                    peak_vram_gib=records[-1]["peak_vram_gib"],
                    optimizer_time_fraction=sum(
                        r["optimizer_time_fraction"] * r["seconds"] for r in records
                    )
                    / elapsed,
                )
            ),
            flush=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--presets", nargs="+", default=["tiny_debug", "tiny_moe_debug"])
    p.add_argument("--batches", nargs="+", type=int, default=[1, 2])
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--parallelism", default="single")
    p.add_argument("--checkpointing", nargs="+", default=["none", "sac"])
    p.add_argument("--compile", action="store_true", help="Also benchmark regional compilation")
    p.add_argument("--precision", default="bf16" if torch.cuda.is_available() else "fp32")
    p.add_argument("--device", default="auto")
    p.add_argument("--optimizer", default="hybrid_muon")
    p.add_argument("--peak-tflops", type=float)
    a = p.parse_args()
    for case in itertools.product(
        a.presets,
        a.batches,
        [False, True] if a.parallelism == "fsdp2" else [False],
        a.checkpointing,
        [False, True] if a.compile else [False],
    ):
        measure(a, *case)


if __name__ == "__main__":
    try:
        main()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()

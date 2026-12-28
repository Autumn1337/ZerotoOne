"""torchrun --standalone --nproc-per-node=8 scripts/bench_8xa800_max_mfu.py --output mfu.json"""

import argparse
import json
import os
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
import torch.distributed as dist

from zerotoone.kernels import grouped_gemm
from zerotoone.kernels.dispatch import capabilities
from zerotoone.model import ZerotoOneForCausalLM, get_preset
from zerotoone.train import TrainConfig, Trainer
from zerotoone.train.parallel import local_device

GPUS, T, TOKENS, PEAK = 8, 4096, 524_288, 312
TRAINING = dict(
    optimizer="hybrid_muon",
    ns_dtype="bfloat16",
    precision="bf16",
    parallelism="fsdp2",
    regional_compile=True,
    moe_backend="dropless_triton",
)
DENSE, MOE = "dense_2.93b", "moe_4.99b_a0.91b"
CASES = (
    (DENSE, 2, "none"),
    (DENSE, 4, "none"),
    (DENSE, 4, "selective"),
    (DENSE, 8, "selective"),
    (DENSE, 8, "full"),
    (MOE, 2, "selective"),
    (MOE, 4, "selective"),
    (MOE, 4, "full"),
    (MOE, 8, "full"),
)


def _gemm_case(tokens, k, device):
    e, n = 40, 1536
    ids = torch.rand(tokens // 4, e, device=device).topk(4).indices
    counts = torch.bincount(ids.flatten(), minlength=e)
    ends = counts.cumsum(0, dtype=torch.int32)

    def sample(*shape):
        # Power-of-two fixed-point inputs keep FP32 accumulation exact so BF16 rounding can be checked bitwise.
        return torch.randint(-4, 5, shape, device=device).bfloat16() / 64

    x = sample(tokens, k).requires_grad_()
    w = sample(e, n, k).requires_grad_()
    dy = sample(tokens, n)

    # Independent per-expert reference without materializing E full token matrices on GPU.
    sizes = counts.tolist()
    with torch.no_grad():
        xs, gs = x.split(sizes), dy.split(sizes)
        triples = [
            (a.float() @ b.float().T, g.float() @ b.float(), g.float().T @ a.float())
            for a, b, g in zip(xs, w, gs, strict=True)
        ]
        ys, dxs, dws = zip(*triples, strict=True)
        oracle = [v.bfloat16() for v in (torch.cat(ys), torch.cat(dxs), torch.stack(dws))]
        del triples, ys, dxs, dws

    def run(backend):
        y = grouped_gemm(x, w, ends, backend=backend)
        return y.detach(), *torch.autograd.grad(y, (x, w), dy)

    for backend in ("triton", "cutlass"):
        row = dict(backend=backend, tokens=tokens, e=e, k=k, n=n)
        try:
            actual = run(backend)
        except (RuntimeError, TypeError) as exc:
            if backend != "cutlass" or isinstance(exc, torch.OutOfMemoryError):
                raise
            reason = str(exc).splitlines()[0]
            print(f"{tokens:6} {k:4} {n:4} {backend:8} SKIP  {reason}", flush=True)
            yield dict(row, status="skipped", reason=reason)
            continue
        errors = {
            key: float((a.float() - b.float()).abs().max())
            for key, a, b in zip(("y", "dx", "dw"), actual, oracle, strict=True)
        }
        if any(errors.values()):
            raise RuntimeError(f"{row} numerical verification failed, max_abs_err={errors}")
        for _ in range(3):
            run(backend)
        start, finish = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(20):
            run(backend)
        finish.record()
        finish.synchronize()
        ms = start.elapsed_time(finish) / 20
        tflops = 6 * tokens * k * n / (ms * 1e9)
        print(f"{tokens:6} {k:4} {n:4} {backend:8} {ms:7.3f} {tflops:8.2f}  {errors}", flush=True)
        yield dict(row, status="ok", ms=ms, tflops=tflops, max_abs_err=errors)


def _micro(device):
    caps = capabilities(device)
    if not caps.has_triton or caps.compute_capability < (8, 0):
        raise RuntimeError("Requires SM80+ GPU and Triton")
    print("tokens    K    N backend       ms  TFLOPS  max_abs_err (FWD+DX+DW, GPU 0)")
    results = []
    for tokens in (32768, 65536):
        for k in (1536, 768):
            results.extend(_gemm_case(tokens, k, device))
    return dict(
        gpu=torch.cuda.get_device_name(device),
        torch=torch.__version__,
        triton=caps.triton_version,
        grouped_gemm=results,
    )


def _config(mbs, ac):
    return TrainConfig(
        **TRAINING,
        checkpointing="sac" if ac == "selective" else ac,
        seq_len=T,
        micro_batch_size=mbs,
        grad_accum_steps=TOKENS // (GPUS * T * mbs),
        peak_tflops=PEAK,
        telemetry_every=0,
    )


def _train(case, args, device):
    preset, mbs, ac = case
    config = _config(mbs, ac)
    model = ZerotoOneForCausalLM(get_preset(preset)).to(device)
    trainer = Trainer(model, config)
    # Fixed synthetic samples per rank and step so micro-batch splitting keeps the global token sequence identical.
    rng = torch.Generator(device=device).manual_seed(1000 + dist.get_rank())

    def step():
        ids = torch.randint(
            model.config.vocab_size, (TOKENS // (GPUS * T), T + 1), generator=rng, device=device
        )
        record = trainer.train_step((b[:, :-1], b[:, 1:]) for b in ids.split(mbs))
        if record["skipped"] or record["valid_tokens"] != TOKENS:
            raise RuntimeError(f"Invalid training step {record}")
        return record

    for _ in range(args.warmup):
        step()
    torch.cuda.synchronize()
    dist.barrier()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    records = [step() for _ in range(args.steps)]
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    opt = sum(r["optimizer_time_fraction"] * r["seconds"] for r in records)
    totals = torch.tensor(
        [elapsed, opt, torch.cuda.max_memory_allocated() / 2**30],
        device=device,
        dtype=torch.float64,
    )
    dist.all_reduce(totals, op=dist.ReduceOp.MAX)
    elapsed, opt, peak = totals.tolist()
    rate = TOKENS * args.steps / elapsed
    tflops = sum(r["model_tflops"] * r["seconds"] for r in records) / elapsed
    return dict(
        status="ok",
        grad_accum_steps=config.grad_accum_steps,
        tokens_per_s=rate,
        billion_tokens_per_day=rate * 86400 / 1e9,
        tflops_per_gpu=tflops,
        mfu_pct=100 * tflops / PEAK,
        opt_pct=100 * opt / elapsed,
        peak_vram_gib=peak,
    )


def _worker(case, args, rank, folder):
    # Separate NCCL process group per row since a single-GPU OOM can leave other ranks blocked in collectives.
    if case is None and rank:
        return
    try:
        device = local_device("cuda")
        torch.manual_seed(42)
        if case is None:
            result = _micro(device)
        else:
            dist.init_process_group(
                "nccl",
                init_method=(folder / "store").as_uri(),
                rank=rank,
                world_size=GPUS,
                device_id=device,
            )
            result = _train(case, args, device)
            dist.destroy_process_group()
        if rank == 0:
            (folder / "result").write_text(json.dumps(result, allow_nan=False))
    except RuntimeError as exc:
        if case is None or (
            not isinstance(exc, torch.OutOfMemoryError)
            and "cuda out of memory" not in str(exc).lower()
        ):
            raise
        (folder / "oom").touch()
        os._exit(1)


def _isolated(case, args, folder):
    rank = dist.get_rank()
    if rank == 0:
        folder.mkdir()
    dist.barrier()
    proc = get_context("spawn").Process(target=_worker, args=(case, args, rank, folder))
    proc.start()
    try:
        while True:
            proc.join(timeout=0.25)
            # Gloo parent process avoids CUDA so errors do not require synchronizing on a broken NCCL group.
            state = torch.tensor([proc.is_alive(), proc.exitcode not in (None, 0)], dtype=torch.int)
            dist.all_reduce(state, op=dist.ReduceOp.MAX)
            if state[1]:
                if (folder / "oom").exists():
                    return {"status": "oom"}
                raise RuntimeError(f"Benchmark worker failed for {case}")
            if not state[0]:
                return json.loads((folder / "result").read_text())
    finally:
        if proc.is_alive():
            proc.kill()
        proc.join()


def _table(rows):
    print(
        "\npreset               mbs AC             tok/s  B tok/day  TFLOPS/GPU   MFU%   opt%  peak GiB"
    )
    for r in rows:
        prefix = f"{r['preset']:20} {r['mbs']:3} {r['ac']:10}"
        if r["status"] == "oom":
            print(prefix, "OOM")
        else:
            print(
                f"{prefix} {r['tokens_per_s']:9,.0f} {r['billion_tokens_per_day']:10.3f}"
                f" {r['tflops_per_gpu']:11.2f} {r['mfu_pct']:6.2f} {r['opt_pct']:6.2f}"
                f" {r['peak_vram_gib']:9.2f}"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("mfu.json"))
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args()
    if args.steps < 1 or args.warmup < 0:
        parser.error("steps must be positive and warmup must be non-negative")
    if int(os.getenv("LOCAL_WORLD_SIZE", 0)) != GPUS or int(os.getenv("WORLD_SIZE", 0)) != GPUS:
        parser.error(__doc__)
    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    dist.init_process_group("gloo")
    primary = dist.get_rank() == 0
    with TemporaryDirectory() as temp:
        paths = [temp]
        dist.broadcast_object_list(paths)
        root = Path(paths[0])
        rows = []
        report = dict(
            gpus=GPUS,
            seq_len=T,
            global_batch_tokens=TOKENS,
            peak_tflops_per_gpu=PEAK,
            **TRAINING,
            warmup=args.warmup,
            steps=args.steps,
            training=rows,
        )
        for index, case in enumerate((None, *CASES)):
            if primary and case:
                print(f"[{index}/{len(CASES)}] {case}", flush=True)
            result = _isolated(case, args, root / str(index))
            if case:
                preset, mbs, ac = case
                rows.append(dict(preset=preset, mbs=mbs, ac=ac, **result))
            else:
                report.update(result)
            if primary:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
                if case:
                    print(result["status"], flush=True)
            dist.barrier()
        if primary:
            _table(rows)


if __name__ == "__main__":
    try:
        main()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()

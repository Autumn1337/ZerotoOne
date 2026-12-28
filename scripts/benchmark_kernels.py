"""Combined forward + backward timing. GB/s uses minimum I/O bytes for inputs, outputs, and gradients."""

import argparse
from time import perf_counter

import torch

from zerotoone.kernels import (
    fused_chunked_linear_cross_entropy,
    fused_rmsnorm,
    grouped_gemm,
    moe_unpermute_combine,
    prepare_moe_dispatch,
    rmsnorm_reference,
)
from zerotoone.kernels.dispatch import capabilities
from zerotoone.train.parallel import local_device


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="auto")
    p.add_argument("--tokens", type=int, default=256)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--vocab", type=int, default=4096)
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=None)
    a = p.parse_args()
    device = local_device(a.device)
    cuda = device.type == "cuda"
    dtype = torch.bfloat16 if cuda else torch.float32
    torch.manual_seed(42)

    def tensor(*shape):
        return (torch.randn(*shape, device=device, dtype=dtype) * 0.1).requires_grad_()

    def sync():
        if cuda:
            torch.cuda.synchronize()
        if device.type == "mps":
            torch.mps.synchronize()

    print("op backend ms GB/s TFLOPS max_abs_forward max_abs_backward")

    def bench(name, op, args, work=0):
        choices = ["pytorch"]
        if cuda and capabilities(device).has_triton:
            choices.append("triton")
        if name == "RMSNorm" and (cuda if a.compile is None else a.compile):
            choices.append("inductor")
        reference = None
        for backend in choices:
            fn = torch.compile(rmsnorm_reference) if backend == "inductor" else op

            def run(fn=fn, backend=backend):
                out = fn(*args, backend=backend)
                return (out.detach(), *torch.autograd.grad(out, args, torch.ones_like(out)))

            values = run()
            if reference is None:
                reference = values
            errors = [
                float((x.float() - y.float()).abs().max())
                for x, y in zip(values, reference, strict=True)
            ]
            for _ in range(3):
                run()
            sync()
            start = perf_counter()
            for _ in range(a.repeats):
                run()
            sync()
            sec = (perf_counter() - start) / a.repeats
            size = 2 * sum(x.numel() * x.element_size() for x in (*args, values[0]))
            print(
                f"{name} {backend} {sec * 1000:.4f} {size / sec / 1e9:.3f} {work / sec / 1e12:.4f} {errors[0]:.4g} {max(errors[1:]):.4g}",
                flush=True,
            )

    n, d, v = a.tokens, a.width, a.vocab
    x = tensor(n, d)
    labels = torch.randint(v, (n,), device=device)

    def ce(h, w, backend):
        r = fused_chunked_linear_cross_entropy(
            h, w, labels, backend=backend, z_loss_coeff=0.0001, chunk_size=128
        )
        return r.ce_sum + r.z_sum

    bench("CE+Z", ce, (x, tensor(v, d)), 6 * n * d * v)
    bench("RMSNorm", fused_rmsnorm, (x, tensor(d)))
    e, k = 60, 4
    for kind in ("balanced", "random", "skew", "empty", "collapsed"):
        ids = torch.arange(n * k, device=device).view(n, k) % e
        if kind == "random":
            ids = torch.randint(e, ids.shape, device=device)
        if kind == "skew":
            ids[: 3 * n // 4, 0] = 0
        if kind == "empty":
            ids %= 8
        if kind == "collapsed":
            ids.zero_()
        plan = prepare_moe_dispatch(ids, e)

        def gemm(x, w, backend, ends=plan.expert_offsets):
            return grouped_gemm(x, w, ends, backend=backend)

        def combine(y, s, backend, inv=plan.inv_perm):
            return moe_unpermute_combine(y, inv, s, backend=backend)

        bench("GEMM/" + kind, gemm, (tensor(n * k, d), tensor(e, d, d)), 6 * n * k * d * d)
        bench("combine/" + kind, combine, (tensor(n * k, d), tensor(n, k)))


if __name__ == "__main__":
    main()

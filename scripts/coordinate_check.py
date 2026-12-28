"""Compare per-layer residual activations and relative parameter updates at fixed depth and head_dim."""

import argparse
import json

import torch

from zerotoone.model import ModelConfig, ZerotoOneForCausalLM
from zerotoone.train import TrainConfig, Trainer
from zerotoone.train.parallel import local_device


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--device", default="auto")
    p.add_argument("--optimizer", default="hybrid_muon")
    p.add_argument("--steps", type=int, default=1)
    a = p.parse_args()
    device = local_device(a.device)
    for d in (256, 512, 1024):
        torch.manual_seed(42)
        c = ModelConfig(d, a.depth, d // 128, 2, 3 * d, vocab_size=1024, head_dim=128)
        m = ZerotoOneForCausalLM(c).to(device)
        t = Trainer(m, TrainConfig(optimizer=a.optimizer, telemetry_every=1, seq_len=32))
        activations = []

        def record(module, inputs, out, values=activations):
            values.append(float(out[0].detach().float().square().mean().sqrt()))

        for layer in m.layers:
            layer.register_forward_hook(record)
        for _ in range(a.steps):
            activations.clear()
            x = torch.randint(1024, (1, 33), generator=torch.Generator().manual_seed(t.step)).to(
                device
            )
            stats = t.train_step([(x[:, :-1], x[:, 1:])])
            print(
                json.dumps(
                    dict(
                        width=d,
                        step=t.step,
                        activation_rms=activations,
                        update_rms=stats["update_rms"],
                        relative_update=stats["update_ratio"],
                    )
                )
            )


if __name__ == "__main__":
    main()

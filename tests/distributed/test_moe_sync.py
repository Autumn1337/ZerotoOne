import torch
import torch.distributed as dist

from zerotoone.model import ZerotoOneForCausalLM
from zerotoone.train import TrainConfig, Trainer, TrainLM


def test_step_commit(small_config, device, parallel):
    torch.manual_seed(91)
    m = ZerotoOneForCausalLM(small_config).to(device)
    x = torch.full((2, 8), 1 + dist.get_rank(), device=device)
    with torch.no_grad():
        counts = TrainLM(m)(x, x).expert_counts_gpu
    dist.all_reduce(counts)
    t = Trainer(m, TrainConfig(parallelism=parallel))
    t.train_step([(x, x)])
    delta = 1e-3 * (counts.mean(1, keepdim=True) - counts).sign()
    torch.testing.assert_close(
        torch.stack([e.expert_bias for e in t.experts]),
        delta - delta.mean(1, keepdim=True),
    )

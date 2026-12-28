from copy import deepcopy
from dataclasses import replace

import pytest
import torch
import torch.distributed as dist

from zerotoone.model import ZerotoOneForCausalLM
from zerotoone.train import TrainConfig, Trainer


@pytest.mark.parametrize("moe", [True, False])
@pytest.mark.parametrize("remaining", [127, 0])
def test_unequal_tokens(small_config, device, parallel, compare, remaining, moe):
    torch.manual_seed(8)
    model = ZerotoOneForCausalLM(replace(small_config, use_moe=moe)).to(device)
    cfg = TrainConfig(optimizer="hybrid_muon", seq_len=64, attention_backend="sdpa")
    ref = Trainer(deepcopy(model), cfg)
    t = Trainer(model, replace(cfg, parallelism=parallel, grad_accum_steps=2))
    x = torch.randint(128, (128, 64), device=device)
    y = x.roll(-1, 1)
    y.flatten()[4096 + remaining :] = -100
    r = dist.get_rank()
    expected = ref.train_step([(x, y)])
    actual = t.train_step([(x[i : i + 32], y[i : i + 32]) for i in (64 * r, 64 * r + 32)])
    assert actual["valid_tokens"] == 4096 + remaining
    assert actual["loss"] == pytest.approx(expected["loss"], abs=2e-6)
    compare(ref, t)

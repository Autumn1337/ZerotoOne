import random

import numpy as np
import pytest
import torch

from zerotoone.model import ZerotoOneForCausalLM
from zerotoone.train import TrainConfig, Trainer
from zerotoone.train.checkpoint import CheckpointManager
from zerotoone.train.cursor import TopologySafeCursor, batch_fingerprint


def test_resume(tmp_path, small_config):
    torch.manual_seed(42)
    cfg = TrainConfig(
        optimizer="hybrid_muon",
        mode="zclip",
        telemetry_every=0,
        seq_len=8,
        warmup_steps=10,
        stable_steps=30,
        decay_steps=60,
    )

    def make():
        return Trainer(ZerotoOneForCausalLM(small_config), cfg)

    def run(t):
        losses = []
        for _ in range(50):
            x = torch.randint(128, (2, 8))
            losses.append(t.train_step([(x, x.roll(1, 1))])["loss"])
        return losses, random.random(), np.random.rand()

    t = make()
    ck = CheckpointManager(tmp_path)
    run(t)
    path = ck.save(t)
    (tmp_path / ".step_00000051.dead.tmp").mkdir()
    (tmp_path / "step_00000052").mkdir()
    assert ck.latest() == path
    expected = run(t)
    u = make()
    ck.load(u)
    assert run(u) == expected
    for left, right in [
        (t.model.state_dict(), u.model.state_dict()),
        (t.optimizer.state_dict(), u.optimizer.state_dict()),
    ]:
        assert left.keys() == right.keys()
        for key, value in left.items():
            if isinstance(value, dict):
                assert value["param_groups"] == right[key]["param_groups"]
                torch.testing.assert_close(value["state"], right[key]["state"], rtol=0, atol=0)
            else:
                torch.testing.assert_close(value, right[key], rtol=0, atol=0)
    assert u.step == t.step == 100 and u.valid_tokens == t.valid_tokens
    assert u.cursor == t.cursor and u.batch_fingerprint == t.batch_fingerprint
    assert u.zclip.state_dict() == t.zclip.state_dict()


def test_keep(tmp_path, small_config):
    m = CheckpointManager(tmp_path, 1)
    t = Trainer(ZerotoOneForCausalLM(small_config))
    for i in range(4):
        t.step = i
        m.save(t, stable_anchor=i == 0, best=i == 1)
    assert [int(p.name[5:]) for p in m._commits()] == [0, 1, 3]


def test_cursor():
    c = TopologySafeCursor(3, 128)
    seen = []
    for world in [2, 8, 1, 3]:
        for rank in range(world):
            seen.extend(c.slice_for_step(13, rank, world))
        c.global_sample_offset += 13
    assert seen == list(range(52))
    x = torch.arange(8)
    assert batch_fingerprint(x, x, x) != batch_fingerprint(x, x, x // 2)
    assert batch_fingerprint(x, x) != batch_fingerprint(x, x + 1)
    with pytest.raises(ValueError):
        c.load_state_dict(TopologySafeCursor(3, 64).state_dict())

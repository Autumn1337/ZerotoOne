import torch
import torch.distributed as dist

from zerotoone.model import ZerotoOneForCausalLM
from zerotoone.train import TrainConfig, Trainer
from zerotoone.train.checkpoint import CheckpointManager


def test_resume(device, parallel, tmp_path, compare, small_config):
    path = [str(tmp_path)]
    dist.broadcast_object_list(path, src=0)
    manager = CheckpointManager(path[0])

    def make(mode):
        return Trainer(
            ZerotoOneForCausalLM(small_config).to(device),
            TrainConfig(parallelism=mode, optimizer="hybrid_muon", mode="zclip"),
        )

    torch.manual_seed(41)
    t = make(parallel)
    x = torch.randint(
        128, (4, 8), device=device, generator=torch.Generator(device=device).manual_seed(41)
    )
    local = x.chunk(2)[dist.get_rank()]
    t.train_step([(local, local)])
    manager.save(t)
    same = make(parallel)
    manager.load(same)
    compare(t, same)
    single = make("single")
    # Each rank independently restores the full model from both shards using a size-1 process group.
    groups = [dist.new_group([rank]) for rank in range(2)]
    group = groups[dist.get_rank()]
    manager.load(single, process_group=group)
    compare(t, single)
    t.train_step([(local, local)])
    same.train_step([(local, local)])
    single.train_step([(x, x)])
    compare(t, same)
    compare(t, single)

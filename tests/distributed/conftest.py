import os

import pytest
import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

from zerotoone.train.parallel import local_device


@pytest.fixture(scope="session", autouse=True)
def device():
    if int(os.getenv("WORLD_SIZE", "1")) != 2:
        pytest.skip("Requires 2-process torchrun")
    dev = local_device()
    pg_kwargs = {"device_id": dev} if dev.type == "cuda" else {}
    dist.init_process_group("nccl" if dev.type == "cuda" else "gloo", **pg_kwargs)
    yield dev
    dist.destroy_process_group()


@pytest.fixture(params=["ddp", "fsdp2"])
def parallel(request, device):
    if request.param == "fsdp2" and device.type == "cpu":
        # Older FSDP2 checks CUDA streams only on first forward; probe the current build directly.
        try:
            from torch.distributed.device_mesh import init_device_mesh
            from torch.distributed.fsdp import fully_shard

            probe = torch.nn.Linear(4, 4)
            fully_shard(probe, mesh=init_device_mesh("cpu", (2,)))
            probe(torch.zeros(2, 4)).sum().backward()
        except ImportError:
            pytest.skip("Older FSDP2 requires CUDA")
        except RuntimeError as exc:
            if "CUDA" not in str(exc) and "accelerator" not in str(exc):
                raise
            pytest.skip(str(exc))
    return request.param


@pytest.fixture
def compare():
    def full(tensor):
        return tensor.full_tensor() if isinstance(tensor, DTensor) else tensor

    def check(a, b):
        assert a.step == b.step and a.valid_tokens == b.valid_tokens and a.cursor == b.cursor
        for x, y in zip(a.model.state_dict().values(), b.model.state_dict().values(), strict=True):
            torch.testing.assert_close(full(x), full(y), atol=1e-6, rtol=1e-5)
        for opt1, opt2 in zip(a.optimizer.optimizers, b.optimizer.optimizers, strict=True):
            for g, h in zip(opt1.param_groups, opt2.param_groups, strict=True):
                for x, y in zip(g["params"], h["params"], strict=True):
                    assert opt1.state[x].keys() == opt2.state[y].keys()
                    for key, value in opt1.state[x].items():
                        torch.testing.assert_close(
                            full(value), full(opt2.state[y][key]), atol=1e-6, rtol=1e-5
                        )

    return check

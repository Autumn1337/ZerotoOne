"""torchrun --standalone --nproc_per_node=2 -m pytest tests/distributed/test_module4_distributed.py"""

import json
import sys
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

from zerotoone.data import DatasetManifest, PackedShardDataLoader, ShardWriter
from zerotoone.data.shards import ShardReader
from zerotoone.eval import evaluate_bpb_texts
from zerotoone.model import ZerotoOneForCausalLM
from zerotoone.tokenizer import ByteLevelBPEScratch
from zerotoone.train import TrainConfig, Trainer
from zerotoone.train.checkpoint import CheckpointManager
from zerotoone.train.cursor import TopologySafeCursor


@pytest.fixture
def shared_root(tmp_path, device):
    paths = [str(tmp_path)]
    dist.broadcast_object_list(paths, src=0)
    return Path(paths[0]).resolve()


@pytest.fixture
def dataset(shared_root, device):
    root = shared_root
    if dist.get_rank() == 0:
        shards = []
        rng = np.random.default_rng(53)
        for domain in ("en", "code"):
            with ShardWriter(
                root, domain=domain, vocab_size=128, max_tokens_per_shard=192
            ) as writer:
                for size in (13, 7, 55, 27, 139, 67, 20, 9, 37, 95):
                    writer.add_doc(rng.integers(5, 128, size), size)
            shards.extend(writer.shards)
        DatasetManifest(shards).save(root / "manifest.json")
    dist.barrier()
    manifest = DatasetManifest.load(root / "manifest.json")

    def loader(length):
        return PackedShardDataLoader(
            manifest,
            {"en": 0.4, "code": 0.6},
            length,
            17,
            1,
            0,
            np.array([0] * 5 + [1] * 123),
            dict(fim_rate=0.5, prefix_id=2, middle_id=3, suffix_id=4),
            device,
        )

    return root, loader


def test_rank_slices(dataset):
    _, loader = dataset
    data = loader(32)
    cursor = TopologySafeCursor(17, 32, global_sample_offset=13, manifest_hash=data.manifest_hash)
    for _ in range(3):
        (reference,) = data.batches_for_step(cursor, 8)
        batches = list(data.batches_for_step(cursor, 8, dist.get_rank(), 2, 2))
        for key in ("sample_ids", "input_ids", "target_ids", "doc_ids"):
            local = torch.cat([b[key] for b in batches])
            parts = [torch.empty_like(local) for _ in range(2)]
            dist.all_gather(parts, local)
            if key == "sample_ids":
                assert set(parts[0].tolist()).isdisjoint(parts[1].tolist())
            assert torch.equal(torch.cat(parts), reference[key])
        cursor.global_sample_offset += 8


def full(tensor):
    return tensor.full_tensor() if isinstance(tensor, DTensor) else tensor


def test_dcp_fork(dataset, device, parallel, small_config):
    root, loader = dataset
    base = loader(32)
    extended = loader(64)
    config = TrainConfig(
        parallelism=parallel,
        seq_len=32,
        dataset_seed=17,
        dataset_manifest_hash=base.manifest_hash,
        stable_steps=2,
        lr=0.0003,
    )
    model = replace(small_config, max_seq_len=32, global_rotary_fraction=0.5)
    torch.manual_seed(31)
    parent = Trainer(ZerotoOneForCausalLM(model).to(device), config)
    for _ in range(2):
        metrics = parent.train_step(base.batches_for_step(parent.cursor, 2, dist.get_rank(), 2))
        assert not metrics["skipped"]
    assert parent.step == 2 and parent.cursor.global_sample_offset == 4
    anchor = CheckpointManager(root / "parent").save(parent, stable_anchor=True)
    assert (anchor / "dcp" / ".metadata").is_file()
    digest = sha256((anchor / "manifest.json").read_bytes()).hexdigest()
    new_config = replace(config, stage="stage2", seq_len=64, lr=0.002, warmup_steps=2)
    new_model = replace(model, max_seq_len=64, original_max_position_embeddings=32, yarn_scale=2.0)
    for load_optimizer in (True, False):
        child = Trainer(ZerotoOneForCausalLM(new_model).to(device), new_config)
        manager = CheckpointManager(root / f"stage2_{load_optimizer}")
        manager.fork(child, anchor, load_optimizer=load_optimizer)
        assert child.step == child.scheduler.steps == child.cursor.global_sample_offset == 0
        assert child.valid_tokens == parent.valid_tokens
        assert child.cursor.seq_len == 64 and child.cursor.stage == "stage2"
        assert child.parent_checkpoint_hash == digest
        original = parent.model.state_dict()
        restored = child.model.state_dict()
        assert original.keys() == restored.keys()
        for name, value in original.items():
            assert torch.equal(full(value), full(restored[name])), name
        before = parent.optimizer.optimizers[0]
        after = child.optimizer.optimizers[0]
        if load_optimizer:
            assert len(after.state) == len(before.state) > 0
            for g, h in zip(before.param_groups, after.param_groups, strict=True):
                for x, y in zip(g["params"], h["params"], strict=True):
                    for key, value in before.state.get(x, {}).items():
                        assert torch.equal(full(value), full(after.state[y][key]))
        else:
            assert not after.state
        for expected in (0.001, 0.002):
            row = child.train_step(extended.batches_for_step(child.cursor, 2, dist.get_rank(), 2))
            assert not row["skipped"] and row["lr"] == pytest.approx(expected)
        saved = manager.save(child)
        assert (saved / "COMMITTED").exists() and (saved / "dcp" / ".metadata").exists()
        info = json.loads((saved / "manifest.json").read_bytes())
        assert info["step"] == 2 and info["parent_checkpoint_hash"] == digest


def test_eval_every_step(shared_root, device, parallel, small_config, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from scripts import train
    from scripts.evaluate import load_weights

    root = shared_root
    tok = ByteLevelBPEScratch.train(["ab", "ab"], vocab_size=384, pad_to_multiple=128)
    config = replace(small_config, vocab_size=tok.vocab_size)
    # One row per document so single- and 2-rank forward shapes match; rank 1 has no documents in the code domain.
    texts = {"en": ["x" * 16, "y" * 16, "z" * 16], "code": ["01234567" * 2]}
    if dist.get_rank() == 0:
        tok.save(root / "tokenizer.json")
        config.to_json(root / "model.json")
        shards = []
        for domain, docs in texts.items():
            with ShardWriter(root, domain=domain, vocab_size=tok.vocab_size) as writer:
                for doc in docs:
                    writer.add_doc(tok.encode(doc), len(doc.encode()))
            shards.extend(writer.shards)
        DatasetManifest(shards).save(root / "val.json")
    dist.barrier()

    read = []
    get_doc = ShardReader.get_doc

    def track_doc(shard, doc_idx):
        read.append(doc_idx)
        return get_doc(shard, doc_idx)

    monkeypatch.setattr(ShardReader, "get_doc", track_doc)
    bf16 = parallel == "fsdp2"
    argv = [
        "train.py",
        f"--parallelism={parallel}",
        "--precision=bf16" if bf16 else "--precision=fp32",
        "--steps=2",
        "--eval-every=1",
        "--save-every=1",
        "--seq-len=16",
        f"--model-config={root / 'model.json'}",
        f"--tokenizer={root / 'tokenizer.json'}",
        f"--val-manifest={root / 'val.json'}",
        f"--output-dir={root}",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    train.main()

    rows = [json.loads(line) for line in (root / "metrics.jsonl").read_text().splitlines()]
    assert [row["step"] for row in rows] == [1, 2]
    assert read == ([0, 0, 2] if dist.get_rank() == 0 else [1]) * 2
    for row in rows:
        model = ZerotoOneForCausalLM(config).to(device)
        load_weights(model, root / f"step_{row['step']:08d}")
        if bf16:
            model.bfloat16()
        if dist.get_rank() == 0:
            reference = evaluate_bpb_texts(
                model, tok, texts, seq_len=16, batch_size=1, autocast_bf16=bf16, distributed=False
            )
            assert row["val_bpb"] == reference.overall.bpb
            assert row["val_bpb_by_domain"] == {d: r.bpb for d, r in reference.domains.items()}

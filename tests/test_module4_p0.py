import json
import subprocess
import sys
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest
import torch
import torch.distributed as dist

from zerotoone.model import ModelConfig, ZerotoOneForCausalLM, build_packed_layout, get_preset
from zerotoone.model.accounting import summarize_config
from zerotoone.model.attention import GatedGQA
from zerotoone.model.rope import RotaryEmbedding
from zerotoone.train import TrainConfig, Trainer
from zerotoone.train.checkpoint import CheckpointManager
from zerotoone.train.cursor import TopologySafeCursor, batch_fingerprint, combine_fingerprints

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("bad", [0, -1, 1.5, True])
def test_original_window_validation(small_config, bad):
    with pytest.raises(ValueError, match="original_max_position_embeddings"):
        replace(small_config, original_max_position_embeddings=bad)
    with pytest.raises(ValueError, match="original_max_position_embeddings"):
        RotaryEmbedding(128, 10000, 1, original_max_position_embeddings=bad)


def test_global_yarn_preserves_original_boundary(small_config):
    base = replace(small_config, head_dim=128, global_rotary_fraction=1.0)
    extended = replace(base, max_seq_len=32768, original_max_position_embeddings=4096, yarn_scale=8)

    def spectrum(config, layer):
        return GatedGQA(config, layer).rope.frequencies("cpu")

    # Neither local-layer frequency spectrum nor attention temperature should change under global context extension.
    local = GatedGQA(extended, 0).rope
    assert local.yarn_scale == local.mscale == 1
    assert torch.equal(local.frequencies("cpu"), spectrum(base, 0))
    glob = GatedGQA(extended, 1).rope
    assert glob.yarn_scale == 8 and glob.mscale > 1
    freq = glob.frequencies("cpu")
    assert not torch.equal(freq, spectrum(base, 1))
    assert torch.equal(freq, spectrum(replace(base, yarn_scale=8), 1))
    assert not torch.equal(
        freq, spectrum(replace(extended, original_max_position_embeddings=None), 1)
    )


@torch.no_grad()
def test_challenger_accounting_and_forward():
    c = get_preset("moe_4.99b_a0.91b")
    assert c == ModelConfig.from_json(ROOT / "configs/moe_4.99b_a0.91b.json")
    assert c.n_routed_experts == 40 and c.n_active_experts == 4
    assert (c.d_ff_expert, c.d_ff_shared) == (768, 1024)
    counts = summarize_config(c).params
    assert (counts.total_params, counts.active_params) == (4_985_497_088, 908_633_600)
    with torch.device("meta"):
        model = ZerotoOneForCausalLM(c)
    assert sum(p.numel() for p in model.parameters()) == counts.total_params

    # Reuse a read-only weight buffer to run all 32 layers and real routing on CPU.
    storage = torch.randn(max(p.numel() for p in model.parameters())).mul_(0.01)
    state = {}
    for name, tensor in model.state_dict().items():
        if name.endswith("expert_bias"):
            state[name] = torch.zeros(tensor.shape)
        elif tensor.ndim == 1:
            state[name] = torch.ones(tensor.shape)
        else:
            state[name] = storage[: tensor.numel()].view(tensor.shape)
    model.load_state_dict(state, assign=True)
    logits, aux, _ = model(torch.tensor([[1, 65535]]), logits_to_keep=1)
    assert logits.shape == (1, 1, c.vocab_size) and torch.isfinite(logits).all()
    assert torch.isfinite(aux) and len(model.latest_moe_stats) == c.n_layers
    assert all(s.expert_counts.sum() == 8 for s in model.latest_moe_stats)


def test_cursor_fork_and_legacy_state(small_config):
    cfg = TrainConfig(seed=17, seq_len=8)
    t = Trainer(ZerotoOneForCausalLM(small_config), cfg)
    assert t.cursor.dataset_seed == 17
    old = dict(
        dataset_seed=17,
        seq_len=8,
        epoch=2,
        global_sample_offset=9,
        domain_cursors={"zh": 4},
        packing_residual=[1],
    )
    t.cursor.load_state_dict(old)
    assert t.cursor == TopologySafeCursor(**old)
    assert t.cursor.fork_for_stage(seq_len=16) == TopologySafeCursor(17, 16, stage="stage2")
    child = t.cursor.fork_for_stage(seq_len=32, dataset_seed=0, stage="long", manifest_hash="new")
    assert child == TopologySafeCursor(0, 32, stage="long", manifest_hash="new")
    assert t.cursor.domain_cursors == {"zh": 4} and t.cursor.packing_residual == [1]


def test_step_fingerprint(small_config, monkeypatch):
    t = Trainer(ZerotoOneForCausalLM(small_config), TrainConfig(grad_accum_steps=2, seq_len=4))
    x = torch.arange(4)[None]
    docs = torch.tensor([[0, 0, 1, 1]])
    layout = build_packed_layout(docs)
    sample = torch.tensor([19])
    batches = [
        dict(input_ids=x, target_ids=x + 1, packed_layout=layout, sample_ids=sample),
        (x + 2, x, docs),
    ]
    first = batch_fingerprint(x, x + 1, layout.doc_ids, sample)
    last = batch_fingerprint(x + 2, x, docs)
    local = combine_fingerprints([first, last])
    assert local != combine_fingerprints([last, first])
    t.train_step(batches)
    assert t.batch_fingerprint == local

    # Simulate another rank to verify gathered inputs cover all local micro-batches and output is ordered by rank.
    remote = combine_fingerprints([last, last])

    def gather(out, value):
        assert len(out) == 2 and value == local
        out[:] = [value, remote]

    t.dp_size = 2
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "all_reduce", lambda x, op: x.mul_(2))
    monkeypatch.setattr(dist, "all_gather_object", gather)
    t.train_step(batches)
    assert t.batch_fingerprint == combine_fingerprints([local, remote])
    assert t.cursor.global_sample_offset == 6


@pytest.fixture
def anchor(small_config, tmp_path):
    cfg = TrainConfig(
        optimizer="hybrid_muon",
        mode="zclip",
        seq_len=8,
        dataset_seed=0,
        tokenizer_sha256="tok",
        dataset_manifest_hash="data1",
        recipe_hash="r1",
    )
    parent = Trainer(ZerotoOneForCausalLM(small_config), cfg)
    x = torch.arange(8)[None]
    parent.train_step([(x, x + 1)])
    return CheckpointManager(tmp_path), parent


def test_resume_and_fork_guards(anchor, small_config, tmp_path):
    manager, parent = anchor
    path = manager.save(parent)
    cfg = parent.config

    def make(**changes):
        return Trainer(ZerotoOneForCausalLM(small_config), replace(cfg, **changes))

    with pytest.raises(ValueError, match="not committed"):
        manager.fork(make(), tmp_path)
    for key in (
        "tokenizer_sha256",
        "dataset_manifest_hash",
        "recipe_hash",
        "stage",
        "planner_version",
    ):
        with pytest.raises(ValueError, match=key):
            manager.load(make(**{key: "other"}), path)
    with pytest.raises(ValueError, match="tokenizer_sha256"):
        manager.fork(make(tokenizer_sha256="other"), path, load_optimizer=False)
    for key, value in dict(
        optimizer="adamw", mode="global", muon_router=True, muon_gate=True
    ).items():
        other = make(**{key: value})
        for method in (manager.load, manager.fork):
            with pytest.raises(ValueError, match=key):
                method(other, path)
    # Changing active expert count leaves weight shapes identical and must be rejected before loading.
    changed = Trainer(ZerotoOneForCausalLM(replace(small_config, n_active_experts=1)), cfg)
    with pytest.raises(ValueError, match="n_active_experts"):
        manager.fork(changed, path, load_optimizer=False)
    with pytest.raises(ValueError, match="context length"):
        manager.load(make(seq_len=16), path)
    with pytest.raises(ValueError, match="seed"):
        manager.load(make(dataset_seed=1), path)
    manager.load(make(recipe_hash=None), path)


def test_resume_legacy(anchor, small_config):
    manager, parent = anchor
    path = manager.save(parent)
    manifest_path = path / "manifest.json"
    old = json.loads(manifest_path.read_bytes())
    del old["model"]["original_max_position_embeddings"]
    for key in (
        "stage",
        "planner_version",
        "tokenizer_sha256",
        "dataset_manifest_hash",
        "recipe_hash",
        "parent_checkpoint_path",
        "parent_checkpoint_hash",
    ):
        del old[key]
    manifest_path.write_text(json.dumps(old))
    state = torch.load(path / "trainer.pt", weights_only=False)
    del state["cursor"]["stage"], state["cursor"]["manifest_hash"]
    torch.save(state, path / "trainer.pt")
    resumed = Trainer(ZerotoOneForCausalLM(small_config), parent.config)
    manager.load(resumed, path)
    assert resumed.cursor.global_sample_offset == 1 and resumed.cursor.stage == "stage1"
    assert resumed.valid_tokens == 8 and resumed.step == 1


@pytest.fixture(params=["pt", "dcp"])
def checkpoint_format(request):
    yield request.param == "dcp"


@pytest.mark.parametrize("load_optimizer", [True, False])
def test_stage_fork(anchor, small_config, checkpoint_format, load_optimizer):
    manager, parent = anchor
    path = manager.save(parent, stable_anchor=True, use_dcp=checkpoint_format)
    raw = (path / "manifest.json").read_bytes()
    model = replace(
        small_config,
        max_seq_len=32768,
        original_max_position_embeddings=4096,
        yarn_scale=8,
        local_rope_theta=20000,
        global_rope_theta=2e6,
        sliding_window=6,
        z_loss_coeff=1e-4,
    )
    cfg = replace(
        parent.config,
        optimizer="hybrid_muon" if load_optimizer else "adamw",
        stage="stage2",
        dataset_manifest_hash="data2",
        recipe_hash="r2",
        planner_version="v2",
        seq_len=16,
        schedule="cosine",
        lr=1e-4,
        warmup_steps=4,
        zclip_alpha=0.8,
    )
    child = Trainer(ZerotoOneForCausalLM(model), cfg)
    with pytest.raises(ValueError, match="Model config"):
        manager.load(child, path)
    plan, clip = child.scheduler.state_dict(), child.zclip.state_dict()
    manifest = manager.fork(child, path, load_optimizer=load_optimizer)
    assert manifest == json.loads(raw) and manifest["stable_anchor"]
    assert child.valid_tokens == parent.valid_tokens == 8 and child.step == 0
    assert child.cursor == TopologySafeCursor(0, 16, stage="stage2", manifest_hash="data2")
    assert child.scheduler.state_dict() == plan and child.zclip.state_dict() == clip
    torch.testing.assert_close(child.model.state_dict(), parent.model.state_dict(), rtol=0, atol=0)
    for name, opt in child.optimizer.state_dict().items():
        if load_optimizer:
            assert opt["state"]
            torch.testing.assert_close(
                opt["state"], parent.optimizer.state_dict()[name]["state"], rtol=0, atol=0
            )
        else:
            assert not opt["state"]

    # Resuming after a fork must preserve parent anchor provenance and the new stage's first-step learning rate.
    saved = manager.save(child)
    resumed = Trainer(ZerotoOneForCausalLM(model), cfg)
    provenance = manager.load(resumed, saved)
    for key in (
        "stage",
        "tokenizer_sha256",
        "dataset_manifest_hash",
        "recipe_hash",
        "planner_version",
    ):
        assert provenance[key] == getattr(cfg, key)
    assert (
        resumed.parent_checkpoint_path
        == provenance["parent_checkpoint_path"]
        == str(path.resolve())
    )
    assert (
        resumed.parent_checkpoint_hash
        == provenance["parent_checkpoint_hash"]
        == sha256(raw).hexdigest()
    )
    x = torch.arange(16)[None]
    metrics = resumed.train_step([(x, x + 1)])
    assert metrics["lr"] == cfg.lr / 4
    assert metrics["step"] == 1 and metrics["cumulative_valid_tokens"] == 24


def test_underfilled_tokenizer_cli(tmp_path):
    corpus = tmp_path / "tiny.txt"
    corpus.write_text("abc abc abc\n" * 4)
    out = tmp_path / "out"
    cmd = [
        sys.executable,
        "-W",
        "error",
        str(ROOT / "scripts/train_tokenizer.py"),
        "--input",
        str(corpus),
        "--preset",
        "toy_512",
        "--output-dir",
        str(out),
        "--no-progress",
    ]
    for allow in (False, True):
        result = subprocess.run(
            cmd + (["--allow-underfilled"] if allow else []), capture_output=True, text=True
        )
        assert result.returncode == (0 if allow else 1), result.stderr
        report = json.loads((out / "audit_report.json").read_bytes())
        checks = report["gate_checks"]
        assert report["passed"] is allow and checks["vocab_aligned_to_multiple"]
        assert checks["exact_target_vocab_size"] is allow
        assert checks["exact_expected_special_tokens"] is allow

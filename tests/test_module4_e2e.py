"""Real-subprocess end-to-end test covering tokenization, sharding, resume, context extension, and evaluation."""

import json
import math
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest

from zerotoone.data import (
    DatasetManifest,
    DataSourceSpec,
    ShardReader,
    StageRecipe,
    tokenizer_sha256,
)
from zerotoone.tokenizer import ByteLevelBPEScratch, FastBPETokenizer

ROOT = Path(__file__).resolve().parents[1]


def run(script, *args, success=True):
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / f"{script}.py"), *map(str, args)],
        cwd=ROOT,
        env={**os.environ, "OMP_NUM_THREADS": "1", "RAYON_NUM_THREADS": "2"},
        text=True,
        capture_output=True,
        timeout=120,
    )
    assert (result.returncode == 0) == success, result.stdout + result.stderr
    return result


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]


def corpus(root):
    root.mkdir()
    samples = {"en": [], "zh": [], "math": [], "code": []}
    for n in range(1, 241):
        samples["en"].append(
            f"The secret word in box {n} is for the passkey exercise on page {n + 17}. Passkey number {n * 7} opens drawer {n % 31}."
        )
        samples["zh"].append(
            f"第{n}次观测记录显示，清晨河岸的水位上升了{n % 17}厘米。调查人员在桥下设置了{n + 3}个标记点，并在午后沿着东侧小路复查了其中的{n // 2}处。当天气温平稳，水流速度也逐渐减慢。"
        )
        samples["code"].append(
            f"def transform_{n}(value):\n    shifted = value + {n + 33}\n    return shifted * {n} - {n % 7}\n"
        )
        samples["math"].append(
            f"Given x + {n} = {n * 4}, subtract {n} from both sides to find x = {n * 3}. Check that {n * 3} + {n} equals {n * 4}."
        )
    for d, docs in samples.items():
        path = root / d / "part.jsonl" if d == "code" else root / f"{d}.jsonl"
        path.parent.mkdir(exist_ok=True)
        path.write_text(
            "".join(
                json.dumps({"text": s}, ensure_ascii=False) + "\n"
                for s in ["short", docs[0], *docs]
            ),
            encoding="utf-8",
        )


def test_empty_domain(tmp_path):
    path = tmp_path / "mixed.jsonl"
    path.write_text(
        json.dumps(
            dict(
                domain="en",
                text="The library has many books about local wildlife and plants along the river.",
            )
        )
    )
    out = tmp_path / "out"
    result = run(
        "sample_tokenizer_corpus", "--local-input", path, "--output-dir", out, success=False
    )
    assert "0 字节" in result.stderr and "zh" in result.stderr
    assert not (out / "corpus_manifest.json").exists()


def test_source_fallback(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as parquet

    text = "The library has many books about local wildlife and plants along the river."
    sources = []
    for repo, field in (("broken", "wrong"), ("backup", "text")):
        index = tmp_path / "api/datasets" / repo / "parquet"
        index.parent.mkdir(parents=True)
        shard = tmp_path / f"{repo}.parquet"
        parquet.write_table(pa.table({field: [text]}), shard)
        index.write_text(json.dumps({"default": {"train": [shard.name]}}))
        sources.append(DataSourceSpec(repo, "en", repo))
    recipe = tmp_path / "recipe.json"
    StageRecipe("test", 0, 32, {"en": 1.0}, tuple(sources)).to_json(recipe)
    out = tmp_path / "out"
    scratch = tmp_path / "scratch"
    result = run(
        "sample_tokenizer_corpus",
        "--recipe-json",
        recipe,
        "--endpoint",
        tmp_path.as_uri(),
        "--scratch-dir",
        scratch,
        "--target-bytes",
        1000,
        "--output-dir",
        out,
    )
    assert "WARNING en/broken" in result.stderr
    assert lines(out / "en.jsonl") == [dict(text=text, source="backup", domain="en")]
    assert not list(scratch.iterdir())


def test_scratch_shards_through_symlink(tmp_path):
    tokenizer = tmp_path / "scratch.json"
    ByteLevelBPEScratch([]).save(tokenizer)
    source = tmp_path / "en.txt"
    text = "The ground was soaked after the long rain but birds were still singing above the green fields."
    source.write_text("\n".join(f"{text} {i}" for i in range(30)))
    dest = tmp_path / "real"
    dest.mkdir()
    link = tmp_path / "alias"
    link.symlink_to(dest, target_is_directory=True)
    run(
        "build_shards",
        "--tokenizer",
        tokenizer,
        "--local-dir",
        source,
        "--output-dir",
        link,
        "--no-enable-minhash",
        "--max-tokens-total",
        500,
        "--val-ratio",
        0,
    )
    manifest = DatasetManifest.load(dest / "train/manifest.json")
    assert 400 < sum(s.num_tokens for s in manifest.shards) <= 500
    assert ShardReader(manifest.shards[0].path, verify=True).num_docs == 5


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("pipeline")
    raw, sample, tok, output = [tmp / name for name in ("raw", "sample", "tok", "shards")]
    corpus(raw)
    run(
        "sample_tokenizer_corpus",
        "--local-input",
        raw,
        "--target-bytes",
        "50KB",
        "--output-dir",
        sample,
    )
    stats = read(sample / "corpus_manifest.json")
    assert stats["filter"]["rejected_docs"]["too_short"] == 4
    assert stats["dedup"]["duplicate_docs"] >= 4
    for domain, weight in dict(en=0.30, zh=0.30, code=0.25, math=0.15).items():
        docs = lines(sample / f"{domain}.jsonl")
        data = stats["domains"][domain]
        assert all(r["domain"] == domain and r["source"] for r in docs)
        assert len(docs) == data["num_docs"]
        size = sum(len(r["text"].encode()) for r in docs)
        assert size == data["utf8_bytes"]
        assert 50000 * weight - 300 <= size <= 50000 * weight
    run(
        "train_tokenizer",
        "--preset",
        "toy_512",
        "--allow-underfilled",
        "--input",
        sample,
        "--output-dir",
        tok,
        "--no-progress",
    )
    assert read(tok / "audit_report.json")["passed"]
    tokenizer = tok / "tokenizer.json"
    benchmark = tmp / "bench"
    benchmark.mkdir()
    (benchmark / "item.jsonl").write_text(json.dumps(lines(sample / "en.jsonl")[0]) + "\n")
    run(
        "build_shards",
        "--local-dir",
        sample,
        "--tokenizer",
        tokenizer,
        "--output-dir",
        output,
        "--val-ratio",
        0.25,
        "--batch-size",
        17,
        "--max-tokens-per-shard",
        512,
        "--decontam-dir",
        benchmark,
    )
    return tokenizer, output


def test_shards(built):
    tokenizer, output = built
    tok = FastBPETokenizer.load(tokenizer)
    report = read(output / "build_report.json")
    assert report["decontam"]["contaminated_docs"] >= 1
    assert report["minhash"]["unique_docs"] > 0
    docs = set()
    for split in ("train", "val"):
        manifest = DatasetManifest.load(output / split / "manifest.json")
        assert {s.domain for s in manifest.shards} == {"code", "en", "zh", "math"}
        for s in manifest.shards:
            assert s.dtype_code == 1 and s.tokenizer_sha256 == tokenizer_sha256(tokenizer)
            reader = ShardReader(s.path, verify=True)
            assert reader.dtype.name == "uint16"
            for i in range(reader.num_docs):
                text = tok.decode(reader.get_doc(i).tolist())
                assert text not in docs
                docs.add(text)
        assert report["splits"][split]["num_tokens"] == sum(s.num_tokens for s in manifest.shards)
    assert len(docs) == sum(s["num_docs"] for s in report["splits"].values())


def test_train_resume_fork_evaluate(tmp_path, built):
    tokenizer, output = built
    config = tmp_path / "model.json"
    config.write_text(
        json.dumps(
            dict(
                d_model=32,
                n_layers=2,
                n_heads=2,
                n_kv_heads=1,
                head_dim=16,
                d_ff=64,
                vocab_size=512,
                sliding_window=12,
                local_global_ratio=1,
                max_seq_len=32,
            )
        )
    )
    train, val = (output / d / "manifest.json" for d in ("train", "val"))
    base = [
        "--model-config",
        config,
        "--manifest",
        train,
        "--tokenizer",
        tokenizer,
        "--domain-weights",
        '{"en":0.25,"zh":0.25,"code":0.25,"math":0.25}',
        "--seed",
        17,
        "--dataset-seed",
        0,
        "--fim-rate",
        0.5,
        "--fim-mode",
        "spm",
        "--grad-accum-steps",
        2,
        "--micro-batch-size",
        2,
        "--device",
        "cpu",
        "--save-every",
        2,
    ]
    first = tmp_path / "stage1"
    stable = [
        *base,
        "--seq-len",
        32,
        "--stable-steps",
        4,
        "--decay-steps",
        6,
        "--val-manifest",
        val,
        "--eval-every",
        2,
        "--eval-max-tokens",
        256,
    ]
    run("train", *stable, "--output-dir", first, "--steps", 4)
    anchor = first / "step_00000004"
    parent = read(anchor / "manifest.json")
    assert parent["stable_anchor"] and read(first / "step_00000002/manifest.json")["best"]
    assert parent["dataset_manifest_hash"] == DatasetManifest.load(train).manifest_hash
    assert parent["tokenizer_sha256"] == tokenizer_sha256(tokenizer)
    run("train", *stable, "--output-dir", first, "--steps", 6, "--resume", "latest")
    metrics = lines(first / "metrics.jsonl")
    assert [m["step"] for m in metrics] == list(range(1, 7))
    assert all(m["bpb"] > 0 and not m["skipped"] for m in metrics)
    assert [m["step"] for m in metrics if "val_bpb" in m] == [2, 4, 6]
    assert all(m["val_bpb"] > 0 and len(m["val_bpb_by_domain"]) == 4 for m in metrics[1::2])
    latest = first / read(first / "latest.json")["path"]
    assert read(latest / "manifest.json")["step"] == 6
    reference = tmp_path / "uninterrupted"
    run("train", *stable, "--output-dir", reference, "--steps", 6)
    other = reference / latest.name
    assert (
        read(latest / "manifest.json")["batch_fingerprint"]
        == read(other / "manifest.json")["batch_fingerprint"]
    )

    import torch

    from zerotoone.model import ModelConfig, ZerotoOneForCausalLM

    def state(path):
        return torch.load(path, map_location="cpu", weights_only=True)

    a, b = state(latest / "weights.pt"), state(other / "weights.pt")
    torch.testing.assert_close(a["model"], b["model"], rtol=0, atol=0)
    for key, optimizer in a["optim"].items():
        assert optimizer["param_groups"] == b["optim"][key]["param_groups"]
        torch.testing.assert_close(optimizer["state"], b["optim"][key]["state"], rtol=0, atol=0)
    cursor = state(latest / "trainer.pt")["cursor"]
    assert cursor["global_sample_offset"] == 24 and cursor["dataset_seed"] == 0
    second = tmp_path / "stage2"
    run(
        "train",
        *base,
        "--fork",
        anchor,
        "--stage",
        "stage2",
        "--seq-len",
        64,
        "--model-override",
        "max_seq_len=64",
        "--model-override",
        "original_max_position_embeddings=32",
        "--model-override",
        "yarn_scale=2.0",
        "--model-override",
        "global_rotary_fraction=0.5",
        "--model-override",
        "partial_rope_mode=truncated",
        "--model-override",
        "qk_norm=true",
        "--lr",
        0.001,
        "--warmup-steps",
        2,
        "--steps",
        2,
        "--output-dir",
        second,
    )
    child = second / "step_00000002"
    info = read(child / "manifest.json")
    assert info["step"] == 2 and info["stage"] == "stage2"
    assert (
        info["parent_checkpoint_hash"]
        == sha256((anchor / "manifest.json").read_bytes()).hexdigest()
    )
    rows = lines(second / "metrics.jsonl")
    assert [m["step"] for m in rows] == [1, 2]
    assert [m["lr"] for m in rows] == pytest.approx([0.0005, 0.001])
    assert state(child / "trainer.pt")["cursor"]["global_sample_offset"] == 8
    model = ZerotoOneForCausalLM(ModelConfig.from_dict(info["model"]))
    model.load_state_dict(state(child / "weights.pt")["model"])
    local, glob = [block.mixer.rope for block in model.layers]
    assert local.yarn_scale == local.mscale == 1 and glob.yarn_scale == 2 and glob.mscale > 1
    assert glob.original_max_position_embeddings == 32 and model.config.max_seq_len == 64
    report = tmp_path / "eval.json"
    run(
        "evaluate",
        "--checkpoint",
        child,
        "--tokenizer",
        tokenizer,
        "--val-manifest",
        val,
        "--seq-len",
        64,
        "--max-tokens-per-domain",
        256,
        "--niah-lengths",
        32,
        64,
        "--output",
        report,
        "--device",
        "cpu",
    )
    result = read(report)
    assert result["checkpoint_step"] == 2 and result["model_config"] == info["model"]
    assert math.isfinite(result["bpb"]["overall"]["bpb"]) and len(result["bpb"]["domains"]) == 4
    assert len(result["cloze"]) == 4
    grid = result["long_context"]["grid"]
    assert set(grid) == {"32", "64"}
    assert all(set(depths) == {"0.1", "0.5", "0.9"} for depths in grid.values())

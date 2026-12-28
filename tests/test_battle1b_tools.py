"""Verify both CLI entry points with real shards and records matching EvalSuiteResult."""

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from zerotoone.data import DatasetManifest, ShardReader, ShardWriter
from zerotoone.model import get_preset
from zerotoone.model.accounting import summarize_config

ROOT = Path(__file__).resolve().parents[1]
TASKS = ("arc_easy", "arc_challenge", "sciq", "hellaswag", "mmlu_val", "ceval_zh")


def run(script, *args, error=None):
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / f"{script}.py"), *map(str, args)],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        text=True,
        timeout=60,
    )
    if error:
        assert result.returncode != 0
        assert error in result.stderr
    else:
        assert result.returncode == 0, result.stderr
    return result.stdout


def manifest(root, domain, *docs, digest="a" * 64):
    with ShardWriter(
        root, domain=domain, vocab_size=128, tokenizer_sha256=digest, max_tokens_per_shard=4
    ) as writer:
        for doc in docs:
            writer.add_doc(doc, len(doc))
    path = root / "manifest.json"
    DatasetManifest(writer.shards).save(path)
    return path


def test_merge_round_trip(tmp_path):
    first = manifest(tmp_path / "stage1_12b/train", "en", [1, 2, 3], [4, 5])
    second = manifest(tmp_path / "stage2/train", "zh", [6], [7])
    third = manifest(tmp_path / "extra/train", "en", [8])
    out = tmp_path / "merged/train/manifest.json"
    stdout = run(
        "merge_manifests",
        "--inputs",
        first,
        second,
        third,
        "--output",
        out,
        "--verify-same-tokenizer",
    )
    assert [line.split() for line in stdout.splitlines()] == [
        ["domain", "tokens", "docs", "shards"],
        ["en", "6", "3", "3"],
        ["zh", "2", "2", "1"],
        ["total", "8", "5", "4"],
    ]
    paths = [s["path"] for s in json.loads(out.read_bytes())["shards"]]
    assert paths == [
        "../../stage1_12b/train/en-000000.bin",
        "../../stage1_12b/train/en-000001.bin",
        "../../stage2/train/zh-000000.bin",
        "../../extra/train/en-000000.bin",
    ]
    loaded = DatasetManifest.load(out)
    assert loaded.shards == [
        s for path in (first, second, third) for s in DatasetManifest.load(path).shards
    ]
    assert [ShardReader(s.path, verify=True).tokens.tolist() for s in loaded.shards] == [
        [1, 2, 3],
        [4, 5],
        [6, 7],
        [8],
    ]


@pytest.mark.parametrize(
    "field,value", [("vocab_size", 256), ("tokenizer_sha256", "b" * 64), ("tokenizer_sha256", "")]
)
def test_merge_checks_every_shard(tmp_path, field, value):
    a = manifest(tmp_path / "a", "en", [1])
    b = manifest(tmp_path / "b", "zh", [2, 3, 4], [5, 6])
    data = DatasetManifest.load(b)
    data.shards[-1] = replace(data.shards[-1], **{field: value})
    data.save(b)
    out = tmp_path / "out.json"
    run("merge_manifests", "--inputs", a, b, "--output", out, "--allow-duplicates", error=field)
    assert not out.exists()


def test_merge_duplicate_content_and_missing_digest(tmp_path):
    a = manifest(tmp_path / "a", "en", [1], digest="")
    b = manifest(tmp_path / "b", "zh", [1], digest="")
    out = tmp_path / "out.json"
    args = ("merge_manifests", "--inputs", a, b, "--output", out)
    run(*args, error="--allow-duplicates")
    run(*args, "--allow-duplicates", "--verify-same-tokenizer", error="tokenizer_sha256")
    run(*args, "--allow-duplicates")
    assert len(DatasetManifest.load(out).shards) == 2
    before = out.read_bytes()
    run("merge_manifests", "--inputs", a, "--output", out, error="至少")
    DatasetManifest([]).save(b)
    run(*args, error="空分片")
    b.write_text('{"shards": [], "manifest_hash": "invalid"}')
    run(*args, error="hash")
    assert out.read_bytes() == before


def write(path, **data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def metrics(root, *rows):
    root.mkdir(exist_ok=True)
    (root / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def cloze(task, index=0):
    return dict(
        task=task,
        num_examples=100 + index,
        acc_raw=0.25 + index / 100,
        acc_norm=0.5,
        mean_gold_bpb=1.5,
        mean_margin_bits=-2.75,
    )


def test_comparison(tmp_path):
    dense, moe = tmp_path / "dense", tmp_path / "moe"
    metrics(
        dense,
        dict(
            step=1,
            skipped=False,
            seconds=1200,
            valid_tokens=90,
            cumulative_valid_tokens=1090,
            tokens_per_s=100000,
            mfu_model=0.3,
            optimizer_time_fraction=0.1,
            peak_vram_gib=61,
        ),
        dict(step=1, skipped=True, reason="zero_valid_tokens"),
        dict(
            step=2,
            skipped=False,
            seconds=2400,
            valid_tokens=80,
            cumulative_valid_tokens=1170,
            tokens_per_s=200000,
            mfu_model=0.5,
            optimizer_time_fraction=0.2,
            peak_vram_gib=59,
            val_bpb=9,
            val_bpb_by_domain={"en": 9},
        ),
    )
    write(
        dense / "step_00000002/manifest.json",
        step=2,
        world_size=8,
        model=get_preset("dense_1.58b").to_dict(),
    )
    write(
        dense / "eval_native_4k.json",
        checkpoint_step=2,
        bpb=dict(overall={"bpb": 1.13}, domains={"en": {"bpb": 1}, "zh": {"bpb": 1.2}}),
        cloze={"math_basic": cloze("math_basic")},
        long_context={"by_length": {"4096": dict(needle_bpb=0.2, exact_match=1.0)}},
    )
    write(
        dense / "eval_external.json",
        checkpoint_step=2,
        bpb=None,
        long_context=None,
        cloze={t: cloze(t, i) for i, t in enumerate(TASKS)},
    )
    write(
        dense / "step_00000002/eval_yarn_8k.json",
        checkpoint_step=None,
        long_context={
            "by_length": {
                "4096": dict(needle_bpb=0.25, exact_match=0.5),
                "8192": dict(needle_bpb=0.3, exact_match=0),
            }
        },
    )
    write(
        dense / "eval_yarn_16k.json",
        checkpoint_step=2,
        long_context={
            "by_length": {
                "8192": dict(needle_bpb=0.35, exact_match=1),
                "16384": dict(needle_bpb=0.4, exact_match=None),
            }
        },
    )
    metrics(
        moe,
        dict(
            step=1,
            seconds=1800,
            world_size=2,
            valid_tokens=99,
            mfu_model=None,
            peak_vram_gib=None,
            val_bpb=1.25,
            val_bpb_by_domain={"code": 0.74},
        ),
    )
    output, md = tmp_path / "out/report.json", tmp_path / "slides/report.md"
    run(
        "battle1b_report",
        "--runs",
        f"dense_1.58b:{dense}",
        f"moe_4.99b:{moe}",
        "--output",
        output,
        "--markdown",
        md,
    )
    a, b = json.loads(output.read_bytes())
    assert a["run"] == "dense_1.58b" and b["run"] == "moe_4.99b"
    assert (a["steps"], a["skipped"], a["valid_tokens"]) == (2, 1, 1170)
    assert (a["mean_tps"], a["billion_tokens_per_day"]) == pytest.approx((150000, 12.96))
    assert (a["mean_mfu"], a["mfu_pct"], a["opt_pct"]) == pytest.approx((0.4, 40, 15))
    assert (a["peak_vram_gib"], a["wall_hours"], a["gpu_hours"]) == (61, 1, 8)
    assert not a["hours_estimated"]
    (check,) = a["checkpoints"]
    assert check["checkpoint_step"] == 2
    assert check["val_overall"] == 1.13 and check["val_domains"] == {"en": 1, "zh": 1.2}
    assert set(check["ext"]) == set(TASKS)
    assert check["ext"]["ceval_zh"] == dict(
        acc_raw=0.3, acc_norm=0.5, gold_bpb=1.5, margin_bits=-2.75, n=105
    )
    assert check["ext_macro_raw"] == pytest.approx(0.275)
    assert check["niah_native"]["4096"]["needle_bpb"] == 0.2
    assert check["niah_yarn8k"]["4096"]["needle_bpb"] == 0.25
    assert check["niah_yarn8k"]["8192"] == dict(needle_bpb=0.3, exact_match=0)
    assert check["niah_yarn16k"]["16384"] == dict(needle_bpb=0.4, exact_match=None)
    assert b["valid_tokens"] == 99 and b["gpu_hours"] == 1
    assert b["mean_mfu"] is None and b["peak_vram_gib"] is None
    assert b["checkpoints"][0]["val_domains"] == {"code": 0.74}
    for record, preset in [(a, "dense_1.58b"), (b, "moe_4.99b_a0.91b")]:
        memory = summarize_config(get_preset(preset)).memory
        budget = record["rtx4080"]
        assert budget["w4a16_gib"] == memory.w4a16_bytes / 2**30
        for k in (32, 128):
            kv = memory.kv_by_length[k * 1024] / 2**30
            assert budget[f"kv_{k}k_gib"] == kv
            assert budget[f"total_{k}k_gib"] == budget["w4a16_gib"] + kv
            assert budget[f"free_{k}k_gib"] == 12 - budget[f"total_{k}k_gib"]
    text = md.read_text(encoding="utf-8")
    for part in (
        *TASKS,
        "40.00%",
        "15.00%",
        "12.960",
        "1.1300",
        "-2.7500",
        "0.3000 / 0.00%",
        "0.4000 / —",
        "RTX 4080",
        "32K",
        "128K",
    ):
        assert part in text
    assert "math_basic" not in text and "None" not in text


def test_partial_checkpoints_and_sparse_log(tmp_path, small_config):
    a, b = tmp_path / "eval", tmp_path / "train"
    write(
        a / "step_10/eval_external.json",
        model_config=small_config.to_dict(),
        cloze={"sciq": cloze("sciq")},
    )
    write(
        a / "step_2/eval_report.json",
        checkpoint_step=2,
        bpb=dict(overall={"bpb": 2}, domains={}),
        cloze={},
        long_context=None,
    )
    metrics(b, dict(step=10, seconds=36, cumulative_valid_tokens=54321))
    out = tmp_path / "report.json"
    text = run(
        "battle1b_report",
        "--runs",
        f"custom:{a}",
        f"sparse:{b}",
        "--world-size",
        4,
        "--output",
        out,
    )
    custom, sparse = json.loads(out.read_bytes())
    early, late = custom["checkpoints"]
    assert [early["checkpoint_step"], late["checkpoint_step"]] == [2, 10]
    assert early["ext"] == {} and late["val_overall"] is None
    assert late["ext"]["sciq"]["acc_norm"] == 0.5 and "ext_macro_raw" not in late
    assert custom["mean_tps"] is None and custom["wall_hours"] is None
    assert custom["rtx4080"]["total_params"] == summarize_config(small_config).params.total_params
    assert sparse["rtx4080"] is None and sparse["hours_estimated"]
    assert sparse["wall_hours"] == 0.1 and sparse["gpu_hours"] == 0.4
    assert "估算" in text and "sciq" in text


def test_report_invalid_input(tmp_path):
    path = tmp_path / "metrics.jsonl"
    path.write_text("\n{bad json}")
    out = tmp_path / "report.json"
    args = ("battle1b_report", "--runs", f"bad:{tmp_path}", "--output", out)
    run(*args, error="metrics.jsonl 第 2 行")
    write(tmp_path / "step_2/eval_external.json", checkpoint_step=3)
    run(*args, error="checkpoint_step")
    assert not out.exists()


def test_missing_gpu_count_and_eval_only(tmp_path):
    metrics(tmp_path, dict(step=1, seconds=3600, valid_tokens=123))
    out = tmp_path / "report.json"
    args = ("battle1b_report", "--runs", f"custom:{tmp_path}", "--output", out)
    text = run(*args)
    (record,) = json.loads(out.read_bytes())
    assert record["wall_hours"] == 1 and record["gpu_hours"] is None
    assert "NIAH" not in text and "验证 BPB" not in text
    standalone = tmp_path / "standalone"
    write(standalone / "eval_external.json", checkpoint_step=None, cloze={"sciq": cloze("sciq")})
    text = run("battle1b_report", "--runs", f"external:{standalone}", "--output", out)
    assert "sciq" in text and "训练成本" not in text and "NIAH" not in text

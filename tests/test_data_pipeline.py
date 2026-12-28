"""End-to-end coverage from raw UTF-8 to real training steps, verifying shard formats and distributed resume contracts."""

import gzip
import hashlib
import io
import json
import math
import multiprocessing as mp
import pickle
import random
import re
import struct
import subprocess
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from urllib.error import HTTPError
from zlib import crc32

import numpy as np
import pytest
import torch

from zerotoone.data import (
    BenchmarkDecontaminator,
    BestFitDocumentPacker,
    DatasetManifest,
    DataSourceSpec,
    DecontamConfig,
    DocumentFilter,
    ExactDocumentDeduper,
    HFMirrorParquetStreamer,
    MinHashLSHDeduper,
    PackedShardDataLoader,
    ShardReader,
    ShardWriter,
    StageRecipe,
    apply_fim,
    build_token_nbytes_table,
    count_valid_utf8_bytes,
    iter_local_texts,
    safe_encode_batch,
    sources,
    stage1_base_recipe,
    stage2_reasoning_recipe,
    stage3_longctx_recipe,
    tokenizer_corpus_recipe,
    tokenizer_sha256,
)
from zerotoone.model import ZerotoOneForCausalLM, build_packed_layout
from zerotoone.model.config import tiny_debug
from zerotoone.tokenizer import HAS_HF_TOKENIZERS, ByteLevelBPEScratch, FastBPETokenizer
from zerotoone.train import TrainConfig, Trainer
from zerotoone.train.cursor import TopologySafeCursor


@pytest.mark.parametrize("fast", [False, True] if HAS_HF_TOKENIZERS else [False])
def test_safe_tokenization(fast, tmp_path):
    tokenizer = ByteLevelBPEScratch([])
    if fast:
        tokenizer = FastBPETokenizer.from_scratch(tokenizer)
    texts = ["汉字🙂", "some<|eos|>body", "", "<|unknown|>", "<|fim_middle|>"]
    encoded = safe_encode_batch(tokenizer, texts)
    assert encoded == [tokenizer.encode(s, allowed_special="none") for s in texts]
    assert all(tokenizer.id_to_special.keys().isdisjoint(ids) for ids in encoded)
    assert [tokenizer.decode(ids) for ids in encoded] == texts
    table = build_token_nbytes_table(tokenizer)
    assert table.shape == (tokenizer.vocab_size,) and table.dtype == np.int32
    assert not table[list(tokenizer.id_to_special)].any()
    assert count_valid_utf8_bytes(np.array([*encoded[0], -100, tokenizer.eos_id]), table) == 10
    path = tmp_path / "tokenizer.json"
    tokenizer.save(path)
    assert tokenizer_sha256(path) == hashlib.sha256(path.read_bytes()).hexdigest()


def test_recipes(tmp_path):
    corpus = tokenizer_corpus_recipe()
    budgets = Counter()
    for s in corpus.sources:
        budgets[s.domain] += s.max_bytes
    assert budgets == dict(en=480_000_000, zh=480_000_000, code=400_000_000, math=240_000_000)
    assert sum(s.max_bytes for s in tokenizer_corpus_recipe(101).sources) == 101
    for recipe in (
        corpus,
        stage1_base_recipe(),
        stage2_reasoning_recipe(),
        stage3_longctx_recipe(),
        stage3_longctx_recipe(65536),
    ):
        path = tmp_path / "recipe.json"
        assert StageRecipe.from_json(recipe.to_json(path)) == StageRecipe.from_json(path) == recipe
        assert recipe.packing_cfg.seq_len == recipe.seq_len
        assert recipe.recipe_hash() == hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        assert (
            recipe.recipe_hash()
            == replace(
                recipe, domain_weights=dict(reversed(recipe.domain_weights.items()))
            ).recipe_hash()
        )
        assert recipe.recipe_hash() != replace(recipe, name="changed").recipe_hash()
        assert "HuggingFaceTB/stack-edu" not in {s.repo_id for s in recipe.sources}


def test_local_sources(tmp_path):
    raw = '{"content":" 汉字🙂 ","license":"mit"}\n{"content":"hidden","license":"no_license"}\n'.encode()
    for suffix, data in [(".jsonl", raw), (".jsonl.gz", gzip.compress(raw))]:
        path = tmp_path / ("records" + suffix)
        path.write_bytes(data)
        assert list(
            iter_local_texts(path, text_field="content", exclude_values={"license": ["no_license"]})
        ) == [(" 汉字🙂 ", {"license": "mit"})]
    txt = tmp_path / "docs.txt"
    txt.write_text(" Å \n\nA\u030a\n", encoding="utf-8")
    assert list(iter_local_texts(txt)) == [(" Å ", {}), ("A\u030a", {})]
    repo = tmp_path / "repo.jsonl"
    repo.write_text(
        json.dumps(
            {
                "files": [
                    {"content": "x", "license_type": "permissive"},
                    {"content": "bad", "license_type": "no_license"},
                    {"content": "y", "license_type": "permissive"},
                ]
            }
        )
    )
    spec = next(s for s in stage1_base_recipe().sources if s.name == "stack-v3")
    assert list(
        iter_local_texts(repo, text_field=spec.text_field, exclude_values=spec.exclude_values)
    ) == [("x\nbad\ny", {})]
    assert list(
        iter_local_texts(repo, text_field="files", exclude_values={"license_type": ["no_license"]})
    ) == [("x\ny", {})]


def test_mirror_index(monkeypatch):
    calls = []

    def open_index(url, timeout):
        calls.append(url)
        if len(calls) == 1:
            raise HTTPError(url, 502, "retry", {}, None)
        paths = [f"https://huggingface.co/{i}.parquet" for i in range(6)]
        return io.BytesIO(json.dumps({"default": {"train": paths}}).encode())

    monkeypatch.setattr(sources, "urlopen", open_index)
    monkeypatch.setattr(sources.time, "sleep", lambda _: None)
    monkeypatch.setenv("HF_ENDPOINT", "https://test.invalid/")
    spec = DataSourceSpec("a", "en", "org/test")
    full = HFMirrorParquetStreamer(spec, seed=7).list_files()
    assert len(calls) == 2 and all(url.startswith("https://test.invalid/") for url in full)
    assert (
        HFMirrorParquetStreamer(spec, seed=7, max_files=2, skip_files=1).list_files() == full[1:3]
    )


def test_mirror_stream(tmp_path, monkeypatch):
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        with pytest.raises(ImportError, match="pyarrow"):
            list(iter_local_texts(tmp_path / "a.parquet"))
        return
    buf = io.BytesIO()
    pq.write_table(
        pa.table({"text": ["first", "汉字", "🙂", "last"], "idx": range(4)}), buf, row_group_size=2
    )
    data = buf.getvalue()
    calls = []

    def request(url, timeout):
        target = url.full_url if hasattr(url, "full_url") else url
        calls.append(target)
        if target.endswith("/parquet"):
            return io.BytesIO(b'{"default":{"train":["/a.parquet","/b.parquet"]}}')
        response = io.BytesIO(data)
        response.headers = {"Content-Length": str(len(data))}
        return response

    monkeypatch.setattr(sources, "urlopen", request)
    monkeypatch.setattr(sources, "_temp_dir", lambda _: tmp_path)
    spec = DataSourceSpec("local", "zh", "test/docs")
    assert list(HFMirrorParquetStreamer(spec, skip_docs=1, max_bytes=10)) == [
        ("汉字", {"idx": 1}),
        ("🙂", {"idx": 2}),
    ]
    assert len(calls) == 2 and not list(tmp_path.iterdir())
    assert len(list(HFMirrorParquetStreamer(spec, max_docs=1))) == 1
    rows = iter(HFMirrorParquetStreamer(spec))
    assert next(rows) == ("first", {"idx": 0}) and len(list(tmp_path.iterdir())) == 1
    rows.close()
    assert not list(tmp_path.iterdir())
    data = b"not a parquet file"
    with pytest.raises(pa.ArrowInvalid):
        list(HFMirrorParquetStreamer(spec))
    assert not list(tmp_path.iterdir())


ZH = "沿着河岸向上游走，研究人员在一处浅滩发现了几枚清晰的足迹。对比前一周的水位记录，他们推断，这片湿地在雨季会成为候鸟迁徙途中的重要停歇地。"
EN = "When the tide retreats, small pools of water remain between the rocks and shelter young fish until the waves return."


def test_filter():
    gate = DocumentFilter()
    code = Path(sources.__file__).read_text(encoding="utf-8")
    for text, domain in [
        (ZH, "en"),
        (EN, "en"),
        (code, "code"),
        ("Proof by induction. " + EN, "math"),
    ]:
        assert gate.accept(text, domain)
    bad = [
        ("重复垃圾\n" * 80, "zh"),
        ("var x=1;" * 200, "code"),
        ("ab cd 12 34 " * 8, "code"),
        (
            "Let us carefully examine the same premise again before attempting another proof. "
            * 40,
            "math",
        ),
        ("首页\n联系我们\n注册账号\n返回菜单\n" * 10, "zh"),
        (EN + "\x00" * 5, "en"),
        ("短", "zh"),
    ]
    for text, domain in bad:
        assert not gate.accept(text, domain)
    assert gate.stats.accepted_docs == 4
    assert gate.stats.rejected_docs.total() == len(bad)
    assert gate.stats.rejected_bytes.total() == sum(len(t.encode()) for t, _ in bad)
    assert gate.stats.rejected_bytes["too_short"] == 3


def test_dedup():
    exact = ExactDocumentDeduper()
    assert not exact.is_duplicate(EN)
    assert exact.is_duplicate("   " + EN.upper().replace(" ", "\t\n"))
    assert not exact.is_duplicate(ZH)
    assert exact.stats.unique_docs == 2 and exact.stats.duplicate_docs == 1
    near = MinHashLSHDeduper()
    for doc in (
        " ".join(f"word{i}" for i in range(250)),
        ZH + "".join(f"迁徙路线{i}" for i in range(80)),
    ):
        assert not near.is_duplicate(doc)
        assert near.is_duplicate(doc + " 附录 appendix")
        assert np.array_equal(near.signature(doc), MinHashLSHDeduper().signature(doc))
    assert near.stats.duplicate_docs == 2 and near.stats.unique_docs == 2


def test_decontam():
    guard = BenchmarkDecontaminator()
    words = EN.split()[:13]
    guard.register("science", [" ".join(words)])
    guard.register("阅读", [ZH[:18]])
    guard.add_canary("secret-Probe")
    assert not guard.check(" ".join(words[:-1]))
    assert not guard.check(ZH[:17])
    assert guard.check(EN.upper() + " secret-probe " + ZH) == {"science", "阅读", "canary"}
    assert guard.check(ZH + ZH) == {"阅读"}
    assert guard.report.hits == {"science": 1, "阅读": 2, "canary": 1}
    assert guard.report.scanned_docs == 4 and guard.report.contaminated_docs == 2


def test_decontam_mixed_windows_and_pickle():
    guard = BenchmarkDecontaminator(DecontamConfig(3, 5, ("secret probe",)))
    guard.register("en", ["Alpha beta gamma"])
    guard.register("shared", ["alpha-beta gamma", "春江花月夜"])
    guard.register("zh", ["春江花月夜", "甲乙，丙丁", "中文问答abcde"])
    assert guard.check("alpha beta") == set()
    restored = pickle.loads(pickle.dumps(guard))
    for text, hits in [
        ("ALPHA.beta/gamma", {"en", "shared"}),
        ("春 江花月夜", {"zh", "shared"}),
        (EN + " 春江花月夜 " + EN, {"zh", "shared"}),
        ("甲乙，丙丁", {"zh"}),
        ("ab cde", {"zh"}),
        ("SECRET\t probe", {"canary"}),
        ("Secret probe 春江花月夜 alpha beta gamma", {"canary", "zh", "en", "shared"}),
        ("春江花月", set()),
    ]:
        assert restored.check(text) == hits
    assert guard.report.scanned_docs == 1
    assert restored.report.scanned_docs == 9
    assert restored.report.contaminated_docs == 7
    assert restored.report.hits == {"en": 2, "shared": 4, "zh": 5, "canary": 2}


def test_decontam_window_offsets():
    guard = BenchmarkDecontaminator()
    words = " ".join(EN.split()[:13])
    chars = ZH[:18]
    guard.register("en", [words])
    guard.register("zh", [chars])
    guard = pickle.loads(pickle.dumps(guard))
    for offset in range(36):
        assert guard.check("prefix " * offset + words) == {"en"}
        assert guard.check("前" * offset + chars) == {"zh"}
    # Even if the bitset matches everything, full windows must still be verified.
    for index in (guard._words, guard._chars):
        index.bits[:] = b"\xff" * len(index.bits)
    assert not guard.check("unrelated " * 20 + "无关" * 12)


def test_minhash_reference_signature():
    near = MinHashLSHDeduper()
    prime = 4_294_967_291
    for text, cjk in [
        (EN, False),
        (ZH, True),
        ("a_b。c＋D!e f", False),
        ("hi", False),
        (" ".join(f"w{i}" for i in range(2100)), False),
    ]:
        normalized = " ".join(text.lower().split())
        units = "".join(normalized.split()) if cjk else re.findall(r"\w+", normalized)
        width = near.cfg.shingle_size
        sep = "" if cjk else " "
        grams = [sep.join(units[i : i + width]) for i in range(len(units) - width + 1)]
        hashes = [crc32(g.encode()) % prime for g in grams or [normalized]]
        expected = [
            min((int(a) * x + int(b)) % prime for x in hashes)
            for a, b in zip(near._a, near._b, strict=True)
        ]
        np.testing.assert_array_equal(near.signature(text), expected)


@pytest.mark.parametrize(
    "method", [m for m in ("spawn", "fork") if m in mp.get_all_start_methods()]
)
def test_build_domains(tmp_path, method):
    tokenizer = ByteLevelBPEScratch([])
    if HAS_HF_TOKENIZERS:
        tokenizer = FastBPETokenizer.from_scratch(tokenizer)
    tok_path = tmp_path / "tokenizer.json"
    tokenizer.save(tok_path)
    benchmarks = tmp_path / "benchmarks"
    benchmarks.mkdir()
    (benchmarks / "questions.jsonl").write_text(json.dumps(EN) + "\n" + json.dumps(ZH))
    clean = (
        "The expedition reached a quiet valley where several wild horses grazed beside a stream."
    )
    specs = []
    for name, domain, docs in [
        ("first", "en", [EN, EN, clean]),
        ("second", "en", [ZH]),
        ("third", "zh", [ZH, clean]),
    ]:
        path = tmp_path / f"{name}.jsonl"
        path.write_text("".join(json.dumps({"text": t}) + "\n" for t in docs))
        specs.append(DataSourceSpec(name, domain, local_paths=(str(path),)))
    recipe = StageRecipe("test", 1, 4096, {"en": 0.5, "zh": 0.5}, tuple(specs))
    recipe_path = tmp_path / "recipe.json"
    recipe.to_json(recipe_path)

    def build(workers, out):
        return subprocess.run(
            [
                sys.executable,
                "-c",
                f"import multiprocessing as mp; mp.set_start_method('{method}'); "
                "import sys; sys.path.insert(0, 'src'); from scripts.build_shards import main; main()",
                "--recipe",
                str(recipe_path),
                "--tokenizer",
                str(tok_path),
                "--output-dir",
                str(out),
                "--workers",
                str(workers),
                "--decontam-dir",
                str(benchmarks),
                "--val-ratio",
                "0",
                "--max-tokens-total",
                "10000",
                "--batch-size",
                "1",
            ],
            cwd=Path(__file__).resolve().parents[1],
            timeout=60,
            capture_output=True,
            text=True,
        )

    reports = []
    for workers in (1, 2):
        out = tmp_path / str(workers)
        result = build(workers, out)
        assert result.returncode == 0, result.stderr
        report = json.loads((out / "build_report.json").read_text())
        del report["elapsed_seconds"]
        reports.append(report)
        assert report["decontam"] == {
            "scanned_docs": 5,
            "contaminated_docs": 3,
            "hits": {"questions.jsonl": 3},
        }
        assert report["exact"] == {"unique_docs": 5, "duplicate_docs": 1}
        assert report["minhash"] == {"unique_docs": 5, "duplicate_docs": 0}
        manifest = DatasetManifest.load(out / "train/manifest.json")
        assert [s.domain for s in manifest.shards] == ["en", "zh"]
        for shard in manifest.shards:
            reader = ShardReader(shard.path, verify=True)
            assert tokenizer.decode(reader.get_doc(0).tolist()) == clean
        assert not list(out.glob(".build-*"))
    assert reports[0] == reports[1]

    # If another record fails to parse after shard writing has begun, the entire build must roll back.
    with (tmp_path / "third.jsonl").open("a") as stream:
        stream.write("{broken")
    out = tmp_path / "failed"
    result = build(2, out)
    assert result.returncode != 0 and "JSONDecodeError" in result.stderr
    assert not list(out.iterdir())


@pytest.mark.parametrize(("vocab", "dtype", "code"), [(65536, "<u2", 1), (65537, "<u4", 2)])
def test_shards(tmp_path, vocab, dtype, code):
    docs = [[0, vocab - 1], [5], [26, 27, 28], [97, 98, 99, 100, 101, 102, 103]]
    with ShardWriter(tmp_path, domain="en", vocab_size=vocab, max_tokens_per_shard=6) as writer:
        for ids in docs:
            writer.add_doc(ids, len(ids) * 2)
        for bad in ([-1], [vocab], [1.5], []):
            with pytest.raises(ValueError):
                writer.add_doc(bad)
    assert len(writer.shards) == 2
    path = Path(writer.shards[0].path)
    assert struct.unpack("<8sIIIIQQQ16s", path.read_bytes()[:64]) == (
        b"Z1SHARD1",
        1,
        code,
        vocab,
        0,
        6,
        3,
        12,
        bytes(16),
    )
    shard = ShardReader(path, verify=True)
    assert shard.dtype == np.dtype(dtype)
    assert isinstance(shard.tokens, np.memmap)
    assert shard.offsets.tolist() == [0, 2, 3, 6]
    for i in (2, 0, 1):
        assert np.shares_memory(shard.get_doc(i), shard.tokens)
        assert shard.get_doc(i).tolist() == docs[i]
    assert ShardReader(writer.shards[1].path).get_doc(0).tolist() == docs[3]
    with pytest.raises(IndexError):
        shard.get_doc(-1)
    manifest = DatasetManifest(writer.shards)
    json_path = tmp_path / "manifest.json"
    manifest.save(json_path)
    assert DatasetManifest.load(json_path) == manifest
    json_path.write_text(json_path.read_text().replace('"domain":"en"', '"domain":"zh"'))
    with pytest.raises(ValueError, match="hash"):
        DatasetManifest.load(json_path)
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize(
    "fault", ["magic", "version", "dtype", "length", "offset", "idx_size", "sha256"]
)
def test_corrupt_shard(tmp_path, fault):
    with ShardWriter(tmp_path, domain="zh", vocab_size=128) as writer:
        for i in range(3):
            writer.add_doc([i] * 2)
    path = Path(writer.shards[0].path)
    idx = path.with_suffix(".idx")
    if fault == "length":
        path.write_bytes(path.read_bytes()[:-1])
    elif fault == "offset":
        idx.write_bytes(struct.pack("<4Q", 0, 4, 2, 6))
    elif fault == "idx_size":
        idx.write_bytes(idx.read_bytes()[:-1])
    else:
        with path.open("r+b") as f:
            f.seek({"magic": 0, "version": 8, "dtype": 12, "sha256": 64}[fault])
            f.write(b"\x08")
    with pytest.raises(ValueError):
        ShardReader(path, verify=fault == "sha256")


def test_writer_abort(tmp_path):
    with pytest.raises(ValueError), ShardWriter(tmp_path, domain="code", vocab_size=128) as writer:
        writer.add_doc([1, 2, 3])
        writer.add_doc([-100])
    assert not list(tmp_path.iterdir())


FIM = dict(fim_rate=1, prefix_id=120, middle_id=121, suffix_id=122)


@pytest.mark.parametrize("mode", ["psm", "spm"])
def test_fim(mode):
    original = list(range(20))
    args = dict(**FIM, mode=mode, rng=random.Random(2))
    assert apply_fim(original[:7], **args) == original[:7]
    result = apply_fim(original, **args)
    assert result[0] == 120 and len(result) == len(original) + 3
    s, m = result.index(122), result.index(121)
    assert 0 < s < m
    if mode == "spm":
        assert s == 1
    else:
        assert s > 1
    assert result[1:s] + result[m + 1 :] + result[s + 1 : m] == original
    assert apply_fim(original, **(args | {"fim_rate": 0})) == original


def test_packing_targets():
    table = np.array([0, 0, 1, 2, 3, 4], dtype=np.int32)
    packer = BestFitDocumentPacker(8, eos_id=1, pad_id=0, nbytes_table=table)
    (packed,) = packer.pack([[2, 3], [4, 5, 1]])
    assert packed.input_ids.tolist() == [2, 3, 1, 4, 5, 1, 0, 0]
    assert packed.target_ids.tolist() == [3, 1, -100, 5, 1, -100, -100, -100]
    assert packed.utf8_byte_count == 6 and packed.num_docs == 2 and packed.truncated_docs == 0
    assert packed.doc_ids.tolist() == [0, 0, 0, 1, 1, 1, -1, -1]
    layout = build_packed_layout(
        torch.from_numpy(packed.doc_ids)[None], torch.from_numpy(packed.target_ids)[None]
    )
    assert layout.position_ids.tolist() == [[0, 1, 2, 0, 1, 2, 0, 1]]
    assert layout.cu_seqlens.tolist() == [0, 3, 6, 8]
    assert layout.valid_tokens == 4


def test_best_fit_and_long_document():
    packer = BestFitDocumentPacker(10, 1, 0, best_fit_window=2)
    results = list(packer.pack([[2] * 5, [3] * 6, [4] * 2, [5] * 3]))
    assert len(results) == 2 and all(
        seq.num_docs == 2 and 0 not in seq.input_ids for seq in results
    )
    doc = list(range(10, 34))
    chunks = list(packer.pack([doc]))
    assert len(chunks) == 3 and all(s.truncated_docs == 1 for s in chunks)
    assert np.concatenate([s.target_ids[s.target_ids >= 0] for s in chunks]).tolist() == doc[1:] + [
        1
    ]


@pytest.fixture
def manifest(tmp_path):
    shards = []
    for domain, base in [("en", 10), ("code", 60)]:
        with ShardWriter(
            tmp_path, domain=domain, vocab_size=128, max_tokens_per_shard=47
        ) as writer:
            for i in range(27):
                doc = [base + (i + j) % 43 for j in range(8 + i % 17)]
                writer.add_doc(doc + ([1] if i % 5 == 0 else []), len(doc))
        shards.extend(writer.shards)
    return DatasetManifest(shards)


def _loader(manifest):
    table = np.arange(128, dtype=np.int32) % 4 + 1
    table[[0, 1, 120, 121, 122]] = 0
    return PackedShardDataLoader(manifest, {"en": 0.375, "code": 0.625}, 16, 71, 1, 0, table, FIM)


def _step(loader, cursor, dp_size):
    batches = [
        batch
        for rank in range(dp_size)
        for batch in loader.batches_for_step(cursor, 16, rank, dp_size, micro_batch_size=2)
    ]
    for batch in batches:
        x, y, d = batch["input_ids"], batch["target_ids"], batch["doc_ids"]
        assert x.dtype == y.dtype == torch.long and d.dtype == torch.int32
        assert batch["packed_layout"].valid_tokens == int((y != -100).sum())
        assert batch["utf8_byte_count"] == count_valid_utf8_bytes(
            y.numpy(), loader.packer.nbytes_table
        )
        assert (y[(x == 0) | (x == 1)] == -100).all()
        assert (y[:, :-1][d[:, :-1] != d[:, 1:]] == -100).all()
    keys = ["sample_ids", "input_ids", "target_ids", "doc_ids"]
    arrays = [torch.cat([b[k] for b in batches]) for k in keys]
    assert arrays[0].tolist() == list(
        range(cursor.global_sample_offset, cursor.global_sample_offset + 16)
    )
    cursor.global_sample_offset += 16
    return [a.numpy().tobytes() for a in arrays]


def test_topology_and_resume(manifest):
    loader = _loader(manifest)
    cursor = TopologySafeCursor(71, 16)
    serial = [_step(loader, cursor, 1) for _ in range(5)]
    for size in [2, 4, 8]:
        cursor = TopologySafeCursor(71, 16)
        assert [_step(loader, cursor, size) for _ in range(2)] == serial[:2]
        state = json.loads(json.dumps(cursor.state_dict()))
        restored = TopologySafeCursor(71, 16)
        restored.load_state_dict(state)
        fresh = _loader(manifest)
        assert [_step(fresh, restored, 8 // size) for _ in range(3)] == serial[2:]
    samples = [loader.sample(i).input_ids for i in range(16)]
    assert sum(bool(np.any((x >= 10) & (x < 60))) for x in samples) == 6
    assert any(120 in x for x in samples)
    assert all(120 not in x for x in samples if np.any((x >= 10) & (x < 60)))
    cursor = TopologySafeCursor(71, 16, epoch=3, global_sample_offset=10**12)
    clone = TopologySafeCursor(**cursor.state_dict())
    assert _step(loader, cursor, 1) == _step(_loader(manifest), clone, 8)


def test_stream_conservation(tmp_path):
    # Varying lengths, cross-shard spans, and pre-existing EOS tokens: every valid supervision pair must appear exactly once per full pass.
    docs = [[i + 10] * ((i * 7) % 23 + 1) for i in range(140)]
    expected = Counter()
    with ShardWriter(tmp_path, domain="en", vocab_size=256, max_tokens_per_shard=1024) as writer:
        for i, doc in enumerate(docs):
            writer.add_doc(doc + ([1] if i % 3 == 0 else []))
            expected.update(zip(doc, doc[1:] + [1], strict=True))
    manifest = DatasetManifest(writer.shards)
    size = sum(s.num_tokens + s.num_docs for s in writer.shards)
    length = 17
    # Rotation starts on sequence boundaries; making total length a multiple of seq_len ensures one pass covers the full domain.
    with ShardWriter(tmp_path / "tail", domain="en", vocab_size=256) as tail:
        doc = [201] * ((-size - 1) % length or length)
        tail.add_doc(doc)
        expected.update(zip(doc, doc[1:] + [1], strict=True))
    manifest.shards.extend(tail.shards)
    loader = PackedShardDataLoader(manifest, {"en": 1}, length, 42, 1, 0)
    samples = (size + len(doc) + 1) // length
    actual = Counter()
    for idx in random.Random(31).sample(range(samples), samples):
        row = loader.sample(idx)
        actual.update(
            (int(x), int(y)) for x, y in zip(row.input_ids, row.target_ids, strict=True) if y >= 0
        )
    assert actual == expected
    cursor = TopologySafeCursor(42, length, manifest_hash="different")
    with pytest.raises(ValueError, match="manifest"):
        next(loader.batches_for_step(cursor, 1))


def test_trainer_tiny_debug(tmp_path):
    tokenizer = ByteLevelBPEScratch([])
    with ShardWriter(tmp_path, domain="zh", vocab_size=tokenizer.vocab_size) as writer:
        for text in ["汉字🙂", ZH, EN]:
            writer.add_doc(safe_encode_batch(tokenizer, [text])[0], len(text.encode()))
    loader = PackedShardDataLoader(
        DatasetManifest(writer.shards),
        {"zh": 1},
        16,
        42,
        tokenizer.eos_id,
        tokenizer.pad_id,
        build_token_nbytes_table(tokenizer),
    )
    trainer = Trainer(
        ZerotoOneForCausalLM(tiny_debug()), TrainConfig(seq_len=16, grad_accum_steps=2)
    )
    batches = list(loader.batches_for_step(trainer.cursor, 2, micro_batch_size=1))
    assert trainer.cursor.global_sample_offset == 0
    stats = trainer.train_step(batches)
    assert stats["step"] == 1 and not stats["skipped"] and trainer.cursor.global_sample_offset == 2
    nbytes = sum(b["utf8_byte_count"] for b in batches)
    assert math.isfinite(stats["bpb"]) and stats["bpb"] > 0
    assert stats["bpb"] == pytest.approx(stats["ce"] * stats["valid_tokens"] / math.log(2) / nbytes)


def test_shard_writer_file_prefix_and_domain_budget(tmp_path, monkeypatch):
    import importlib.util
    from concurrent.futures import ThreadPoolExecutor

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "build_shards.py"
    monkeypatch.syspath_prepend(str(script_path.parent))
    spec = importlib.util.spec_from_file_location("build_shards_mod", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    DomainBudget = mod.DomainBudget

    with (
        ShardWriter(tmp_path, domain="zh", file_prefix="zh_wiki", vocab_size=128) as w1,
        ShardWriter(tmp_path, domain="zh", file_prefix="zh_ultra", vocab_size=128) as w2,
    ):
        w1.add_doc([1, 2, 3], 3)
        w2.add_doc([4, 5, 6], 3)
    assert [Path(s.path).name for s in w1.shards] == ["zh_wiki-000000.bin"]
    assert [Path(s.path).name for s in w2.shards] == ["zh_ultra-000000.bin"]
    assert all(s.domain == "zh" for s in [*w1.shards, *w2.shards])

    # Concurrent coordination: small source exhausts early and larger sources seamlessly take over to fill the exact cap.
    budget = DomainBudget(["small", "big_a", "big_b"], 100, coordinate=True)

    def run_source(name, max_supply):
        produced = 0
        try:
            while produced < max_supply:
                if not budget.claim(name, 10):
                    break
                produced += 10
        finally:
            budget.mark_exhausted(name)
        return produced

    with ThreadPoolExecutor(max_workers=3) as pool:
        futs = [
            pool.submit(run_source, "small", 10),
            pool.submit(run_source, "big_a", 200),
            pool.submit(run_source, "big_b", 200),
        ]
        got = [f.result() for f in futs]
    assert got[0] == 10 and sum(got) == 100 and budget.total_tokens == 100

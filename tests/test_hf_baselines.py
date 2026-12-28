"""Offline verification against per-sequence likelihoods, real Z1 shards, and unified leaderboard reports."""

import json
import math
import random
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from zerotoone.data import DatasetManifest, ShardWriter, tokenizer_sha256
from zerotoone.eval import ClozeExample, build_niah_prompt, evaluate_bpb_shards, token_nbytes_table
from zerotoone.model import ZerotoOneForCausalLM, get_preset
from zerotoone.tokenizer import ByteLevelBPEScratch


@pytest.fixture
def hf(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts import eval_hf_baselines

    return eval_hf_baselines


class DummyTokenizer:
    bos_token_id = eos_token_id = 256
    pad_token_id = None

    def __init__(self, merge=True):
        self.merge = merge
        self.vocab_size = 257 + int(merge)
        self.pieces = [""] * 256
        for char in range(33, 127):
            self.pieces[char] = chr(char)
        for char in [*range(161, 173), *range(174, 256)]:
            self.pieces[char] = chr(char)
        for i, idx in enumerate(j for j, c in enumerate(self.pieces) if not c):
            self.pieces[idx] = chr(256 + i)
        self.pieces.append("<eos>")
        if merge:
            self.pieces.append("ab")

    def __len__(self):
        return self.vocab_size

    def get_vocab(self):
        return {piece: i for i, piece in enumerate(self.pieces)}

    def convert_ids_to_tokens(self, token):
        return self.pieces[token]

    def encode(self, text, *, add_special_tokens=False):
        assert not add_special_tokens
        ids = []
        for b in text.encode():
            if self.merge and b == 98 and ids and ids[-1] == 97:
                ids[-1] = 257
            else:
                ids.append(b)
        return ids

    def decode(self, ids):
        return b"".join(b"ab" if i == 257 else bytes([i]) for i in ids).decode(errors="replace")


class DummyLM(torch.nn.Module):
    def __init__(self, tokenizer, window=96):
        super().__init__()
        self.config = SimpleNamespace(max_position_embeddings=window, model_type="dummy")
        self.shapes = []
        self.weight = torch.nn.Parameter(torch.arange(len(tokenizer), dtype=torch.float32))

    def forward(self, input_ids, use_cache=False):
        self.shapes.append(tuple(input_ids.shape))
        assert input_ids.size(1) <= self.config.max_position_embeddings
        context = input_ids.cumsum(1).unsqueeze(-1)
        return SimpleNamespace(logits=torch.cos((context + self.weight) * 0.09))


@torch.no_grad()
def reference(model, ids, start):
    x = torch.tensor(ids)
    logits = model(x[None, :-1]).logits[0, start - 1 :]
    return -F.log_softmax(logits.double(), -1).gather(1, x[start:, None]).sum().item()


def test_cloze(hf):
    tok = DummyTokenizer()
    model = DummyLM(tok, 8)
    examples = [
        ClozeExample("mix", "x a", ("b", "b汉", "ab"), 1),
        ClozeExample("mix", "a prompt much longer than the window", (" 1", " 汉字"), 0),
        ClozeExample("mix", "", ("ab", "abc"), 1),
    ]
    assert tok.encode("x ab") != tok.encode("x a") + tok.encode("b")
    raw = norm = gold_bpb = margin = 0
    lengths = []
    for ex in examples:
        bits, bpb = [], []
        for choice in ex.choices:
            suffix = tok.encode(choice)
            prefix = tok.encode(ex.prompt) or [tok.bos_token_id]
            prefix = prefix[-(9 - len(suffix)) :]
            lengths.append(len(prefix) + len(suffix) - 1)
            bits.append(reference(model, prefix + suffix, len(prefix)) / math.log(2))
            bpb.append(bits[-1] / len(choice.encode()))
        gold = ex.gold_idx
        raw += bits.index(min(bits)) == gold
        norm += bpb.index(min(bpb)) == gold
        gold_bpb += bpb[gold]
        margin += min(bits[:gold] + bits[gold + 1 :]) - bits[gold]
    model.shapes.clear()
    r = hf.evaluate_cloze(model, hf.HFTokenizer(tok), {"mix": examples}, 8, batch_size=4)["mix"]
    assert model.shapes == [(4, sorted(lengths)[3]), (3, 8)]
    assert r.num_examples == len(examples)
    actual = (r.acc_raw, r.acc_norm, r.mean_gold_bpb, r.mean_margin_bits)
    expected = [v / len(examples) for v in (raw, norm, gold_bpb, margin)]
    assert actual == pytest.approx(expected, abs=1e-5, rel=0)


def test_projection_and_long_choice(hf):
    tok = DummyTokenizer()
    model = DummyLM(tok, 4)
    model.config.model_type = "gpt_neox"
    projected = []

    def backbone(input_ids, use_cache):
        assert input_ids.shape[1] <= 4
        return SimpleNamespace(last_hidden_state=input_ids.cumsum(1).unsqueeze(-1))

    def head(states):
        projected.append(states.shape)
        return torch.cos((states + model.weight) * 0.09)

    model.base_model = backbone
    model.get_output_embeddings = lambda: head
    ex = ClozeExample("mix", "x", ("ab", "123456789"), 1)
    row = hf.evaluate_cloze(model, hf.HFTokenizer(tok), {"mix": [ex]}, 4)["mix"]
    ids = tok.encode("x123456789")
    nll = reference(model, ids[:5], 1)
    for start in (2, 4, 6):
        nll += reference(model, ids[start : start + 5], 3)
    assert row.mean_gold_bpb == pytest.approx(nll / (9 * math.log(2)), abs=1e-6)
    assert projected == [(1, 1), (4, 1), (2, 1), (2, 1), (1, 1)]


@pytest.fixture
def corpus(tmp_path):
    source = ByteLevelBPEScratch.train(["ab", "ab"], vocab_size=384, pad_to_multiple=128)
    tok_path = tmp_path / "source.json"
    source.save(tok_path)
    docs = ["xab汉字🙂ab0123456789", "汉ab🙂"]
    with ShardWriter(
        tmp_path,
        domain="mix",
        vocab_size=source.vocab_size,
        max_tokens_per_shard=8,
        tokenizer_sha256=tokenizer_sha256(tok_path),
    ) as writer:
        for text in docs:
            writer.add_doc(source.encode(text), len(text.encode()))
    manifest = tmp_path / "manifest.json"
    DatasetManifest(writer.shards).save(manifest)
    return source, tok_path, docs, manifest, {"mix": [s.path for s in writer.shards]}


def test_bpb(hf, corpus):
    source, _, docs, _, paths = corpus
    assert len(paths["mix"]) == 2
    # The second doc's first token and the budget boundary split a CJK character and an emoji respectively.
    limit = len(source.encode(docs[0])) + 6

    native = ZerotoOneForCausalLM(replace(get_preset("tiny_debug"), vocab_size=384))
    original = evaluate_bpb_shards(
        native, token_nbytes_table(source), paths, seq_len=6, max_tokens_per_domain=limit
    )
    results = []
    for merge in (False, True):
        tok = DummyTokenizer(merge)
        model = DummyLM(tok, 6)
        report = hf.evaluate_bpb(model, hf.HFTokenizer(tok), source, paths, 6, limit)
        r = report.overall
        assert report.domains["mix"].bpb == r.bpb
        assert r.num_docs == 2
        assert (
            r.total_utf8_bytes == original.overall.total_utf8_bytes == len(docs[0].encode()) - 1 + 6
        )
        nll = count = 0
        for ids in (tok.encode(docs[0]), tok.encode("汉ab") + list("🙂".encode()[:2])):
            count += len(ids) - 1
            for pos in range(1, len(ids)):
                start = max(0, (pos - 4) // 3 * 3)
                nll += reference(model, ids[start : pos + 1], pos - start)
        assert r.valid_tokens == count and math.isfinite(r.bpb)
        assert r.bpb == pytest.approx(nll / (r.total_utf8_bytes * math.log(2)), abs=1e-6)
        assert r.ce_nats == pytest.approx(nll / count, abs=1e-6)
        results.append(r)
    assert results[0].valid_tokens != results[1].valid_tokens


def test_partial_utf8_byte_alphabet(hf):
    """Pythia omits 13 invalid UTF-8 bytes, but valid UTF-8 continuation/fragment bytes must still encode byte-wise."""
    tok = DummyTokenizer(merge=False)
    invalid = {192, 193, *range(245, 256)}
    orig_vocab = tok.get_vocab()
    tok.get_vocab = lambda: {p: i for p, i in orig_vocab.items() if i not in invalid}
    ht = hf.HFTokenizer(tok)
    assert len(ht.byte_ids) == 243
    broken = "汉".encode()[:2] + b"ab" + "🙂".encode()[2:]
    assert ht.encode_bytes(broken) == list(broken)
    with pytest.raises(ValueError, match="0xc0"):
        ht.encode_bytes(bytes([0xC0]))


def test_niah(hf):
    tok = DummyTokenizer()
    model = DummyLM(tok)
    result = hf.evaluate_niah(model, hf.HFTokenizer(tok), [64, 96, 128], [0.5], 96)
    assert result["skipped_lengths"] == [128]
    assert set(result["by_length"]) == {64, 96}
    assert result["by_length"][64]["needle_bpb"] > 0
    assert result["by_length"][64]["exact_match"] == 0
    prompt, key = build_niah_prompt(
        "K",
        str(random.Random(42).randrange(10000, 100000)),
        tokenizer=hf.HFTokenizer(tok),
        target_tokens=96,
        depth_ratio=0.5,
    )
    ids = tok.encode(prompt + key)
    nll = sum(reference(model, ids[i : i + 97], 96) for i in range(len(key)))
    assert result["by_length"][96]["needle_bpb"] == pytest.approx(
        nll / (len(key) * math.log(2)), abs=1e-6
    )
    model.shapes.clear()
    skipped = hf.evaluate_niah(model, hf.HFTokenizer(tok), [4096], [0.5], 96)
    assert skipped == {"grid": {}, "by_length": {}, "skipped_lengths": [4096]}
    assert model.shapes == []


def test_cli_and_report(hf, tmp_path, corpus, monkeypatch):
    from scripts import battle1b_report

    _, tok_path, _, manifest, _ = corpus
    cloze = tmp_path / "tasks"
    cloze.mkdir()
    rows = [dict(task=t, prompt="a", choices=["b", " 汉"], answer=0) for t in battle1b_report.TASKS]
    (cloze / "tasks.jsonl").write_text("\n".join(map(json.dumps, rows)))
    models = ["org/tiny", "org/merged"]

    def tokenizer(name, trust_remote_code):
        assert not trust_remote_code
        return DummyTokenizer(name == models[1])

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoTokenizer=SimpleNamespace(from_pretrained=tokenizer),
            AutoModelForCausalLM=SimpleNamespace(
                from_pretrained=lambda name, **kw: DummyLM(tokenizer(name, **kw))
            ),
        ),
    )
    monkeypatch.setattr(hf, "local_device", lambda: torch.device("cpu"))
    root = tmp_path / "out"
    argv = [
        "eval_hf_baselines",
        "--output-dir",
        str(root),
        "--cloze-dir",
        str(cloze),
        "--val-manifest",
        str(manifest),
        "--zerotoone-tokenizer",
        str(tok_path),
        "--niah-lengths",
        "64",
        "4096",
        "--niah-depths",
        "0.5",
        "--max-seq-len",
        "128",
    ]
    monkeypatch.setattr(sys, "argv", [*argv, "--models", *models])
    hf.main()
    for i, name in enumerate(["tiny", "merged"]):
        data = json.loads((root / name / "eval_external_and_val.json").read_bytes())
        assert data["model_id"] == models[i] and data["total_params"] == 257 + i
        assert data["max_position_embeddings"] == data["max_seq_len"] == 96
        assert data["long_context"]["skipped_lengths"] == [4096]
    dense = tmp_path / "dense"
    dense.mkdir()
    (dense / "metrics.jsonl").write_text('{"step":1,"seconds":2,"val_bpb":2.5}\n')
    out, md = tmp_path / "report.json", tmp_path / "report.md"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "battle1b_report",
            "--runs",
            f"dense_1.58b:{dense}",
            f"baseline:{root / 'merged'}",
            "--output",
            str(out),
            "--markdown",
            str(md),
        ],
    )
    battle1b_report.main()
    train, base = json.loads(out.read_bytes())
    assert train["steps"] == 1 and train["rtx4080"]
    assert base["steps"] is None and base["rtx4080"] is None
    (check,) = base["checkpoints"]
    assert set(check["ext"]) == set(battle1b_report.TASKS)
    assert check["val_overall"] == data["bpb"]["overall"]["bpb"]
    assert check["niah_native"] == data["long_context"]["by_length"]
    text = md.read_text()
    assert "baseline" not in text.split("## 验证 BPB")[0]
    for title in ("验证 BPB", "外部零样本评测", "NIAH"):
        assert "| baseline | — |" in text.split("## " + title)[1].split("##")[0]
    assert "超窗跳过" in text and "**六项宏平均**" in text

"""Independently verify the evaluation pipeline against per-token cross-entropy and full-sequence decoding."""

import json
import math
from dataclasses import replace
from itertools import product

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from zerotoone.eval import (
    MINI_LADDER_TASKS,
    ClozeExample,
    EvalSuiteConfig,
    ScalingRun,
    build_niah_prompt,
    evaluate_bpb_shards,
    evaluate_bpb_texts,
    evaluate_cloze_tasks,
    evaluate_long_context_niah,
    fit_chinchilla_power_law,
    fit_isoflop_curve,
    greedy_generate,
    load_cloze_jsonl,
    run_eval_suite,
    safe_encode_text,
    score_continuation_nll,
    token_nbytes_table,
)
from zerotoone.model import KVCache, ZerotoOneForCausalLM, get_preset
from zerotoone.tokenizer import ByteLevelBPEScratch


@pytest.fixture(scope="module")
def tokenizer():
    return ByteLevelBPEScratch.train(["ab", "ab"], vocab_size=384, pad_to_multiple=128)


@pytest.fixture(scope="module")
def model():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        config = replace(get_preset("tiny_debug"), vocab_size=384, z_loss_coeff=0.01)
        return ZerotoOneForCausalLM(config)


def test_token_bytes(tokenizer):
    table = token_nbytes_table(tokenizer)
    assert table.dtype == np.int32
    assert table.shape == (tokenizer.vocab_size,)
    assert table[tokenizer.encode("汉字🙂")].sum() == 10
    assert table[tokenizer.encode("ab")].tolist() == [2]
    assert not table[list(tokenizer.id_to_special)].any()
    ids = safe_encode_text(tokenizer, "<|eos|>")
    assert tokenizer.eos_id not in ids
    assert tokenizer.decode(ids) == "<|eos|>"


@torch.no_grad()
def _nll(model, ids, offset=1):
    tokens = torch.tensor(ids)
    logits = model(tokens[None, :-1])[0][0]
    return F.cross_entropy(logits[offset - 1 :], tokens[offset:], reduction="sum").item()


def test_packed_bpb_isolation(model, tokenizer):
    first = "x汉字🙂ab"
    a = safe_encode_text(tokenizer, first)
    first_loss = _nll(model, a)
    for second in ("B<|eos|>C", "second🙂"):
        b = safe_encode_text(tokenizer, second)
        report = evaluate_bpb_texts(model, tokenizer, {"mix": [first, second]}, seq_len=40)
        r = report.domains["mix"]
        assert r.valid_tokens == len(a) + len(b) - 2
        assert r.num_docs == 2
        assert r.total_utf8_bytes == len((first[1:] + second[1:]).encode())
        # Subtract the second document's standalone forward loss from the packed row to catch leakage in both directions.
        assert r.ce_nats * r.valid_tokens - _nll(model, b) == pytest.approx(first_loss, rel=1e-6)
        assert r.bpb == pytest.approx(r.ce_nats * r.valid_tokens / r.total_utf8_bytes / math.log(2))
        assert 0 < r.bpb < 20
        assert 1 < r.ppl == pytest.approx(math.exp(r.ce_nats))
        assert report.overall.bpb == r.bpb
    assert model.training


def test_window_targets_once(model, tokenizer):
    text = "ab汉字🙂0123456789abc"
    ids = safe_encode_text(tokenizer, text)
    r = evaluate_bpb_texts(model, tokenizer, {"x": [text]}, seq_len=8, batch_size=3).overall
    ce = _nll(model, ids[:9])
    for start in range(4, len(ids) - 5, 4):
        ce += _nll(model, ids[start : start + 9], offset=5)
    assert r.valid_tokens == len(ids) - 1
    assert r.total_utf8_bytes == len(text.encode()) - 2
    assert r.ce_nats * r.valid_tokens == pytest.approx(ce, rel=1e-6)


def test_bpb_shards(model, tokenizer, tmp_path):
    from zerotoone.data.shards import ShardWriter

    docs = ["x汉字🙂", "ab0123456789", "other"]
    with ShardWriter(
        tmp_path, domain="mix", vocab_size=tokenizer.vocab_size, max_tokens_per_shard=12
    ) as writer:
        for text in docs:
            writer.add_doc(safe_encode_text(tokenizer, text), len(text.encode()))
    paths = [s.path for s in writer.shards]
    assert len(paths) == 3
    actual = evaluate_bpb_shards(
        model, token_nbytes_table(tokenizer), {"mix": paths}, seq_len=6, max_tokens_per_domain=16
    )
    expected = evaluate_bpb_texts(model, tokenizer, {"mix": [docs[0], "ab0123"]}, seq_len=6)
    assert actual == expected


def test_continuation_boundary(model, tokenizer):
    assert tokenizer.encode("ab") != tokenizer.encode("a") + tokenizer.encode("b")
    for prompt, tail in (("x a", "b🙂"), ("汉字", "ab🙂")):
        prefix = tokenizer.encode(prompt)
        suffix = tokenizer.encode(tail)
        nll, count, size = score_continuation_nll(model, tokenizer, prompt, tail)
        assert nll == pytest.approx(_nll(model, prefix + suffix, len(prefix)), rel=1e-6)
        assert count == len(suffix)
        assert size == len(tail.encode())


def test_batched_cloze(model, tokenizer, monkeypatch):
    examples = [
        ClozeExample("mix", "x a", ("b", "b🙂", "ab"), 1),
        ClozeExample("mix", "长江流入", ("东海", "海"), 0),
        ClozeExample("mix", "", ("ab", "abc", "a longer answer"), 2),
        ClozeExample("mix", "A much longer prompt ends in", (" x", "yz"), 0),
    ]
    assert tokenizer.encode("x ab") != tokenizer.encode("x a") + tokenizer.encode("b")
    raw = norm = token_count = 0
    gold_bpb, margins, lengths = [], [], []
    for ex in examples:
        bits, bpb = [], []
        for choice in ex.choices:
            nll, count, size = score_continuation_nll(model, tokenizer, ex.prompt, choice)
            token_count += count
            lengths.append((len(tokenizer.encode(ex.prompt)) or 1) + count - 1)
            bits.append(nll / math.log(2))
            bpb.append(bits[-1] / size)
        gold = ex.gold_idx
        raw += np.argmin(bits) == gold
        norm += np.argmin(bpb) == gold
        gold_bpb.append(bpb[gold])
        margins.append(min(b for i, b in enumerate(bits) if i != gold) - bits[gold])

    tasks = {"mix": examples}
    single = evaluate_cloze_tasks(model, tokenizer, tasks, batch_size=1)["mix"]
    shapes, projected = [], []
    forward_hidden = model.forward_hidden

    def traced(ids):
        shapes.append(tuple(ids.shape))
        return forward_hidden(ids)

    monkeypatch.setattr(model, "forward_hidden", traced)
    with model.lm_head.register_forward_pre_hook(lambda _, args: projected.append(args[0].shape)):
        batch = evaluate_cloze_tasks(model, tokenizer, tasks, batch_size=8)["mix"]
    assert shapes == [(8, sorted(lengths)[7]), (2, max(lengths))]
    assert all(len(shape) == 2 for shape in projected)
    assert sum(shape[0] for shape in projected) == token_count
    assert batch.num_examples == single.num_examples == len(examples)
    assert batch.acc_raw == single.acc_raw == raw / len(examples)
    assert batch.acc_norm == single.acc_norm == norm / len(examples)
    actual = (batch.mean_gold_bpb, batch.mean_margin_bits)
    np.testing.assert_allclose(
        actual, (single.mean_gold_bpb, single.mean_margin_bits), atol=1e-4, rtol=0
    )
    np.testing.assert_allclose(actual, (np.mean(gold_bpb), np.mean(margins)), atol=1e-4, rtol=0)
    assert model.training
    with pytest.raises(ValueError, match="batch_size"):
        evaluate_cloze_tasks(model, tokenizer, tasks, batch_size=0)


def test_ladder(model, tokenizer):
    results = evaluate_cloze_tasks(model, tokenizer, MINI_LADDER_TASKS)
    assert results.keys() == {"en_commonsense", "zh_knowledge", "math_basic", "code_python"}
    for task, r in results.items():
        assert 4 <= r.num_examples == len(MINI_LADDER_TASKS[task]) <= 6
        assert 0 <= r.acc_raw <= 1 and 0 <= r.acc_norm <= 1
        assert 0 < r.mean_gold_bpb < 20
        assert math.isfinite(r.mean_margin_bits)


def test_external_tasks(tmp_path):
    path = tmp_path / "tasks.jsonl"
    rows = [
        dict(task="mmlu", question="Q", choices=["one", "two"], answer=1),
        dict(task="ceval", question="题", A="甲", B="乙", C="丙", D="丁", answer="B"),
        dict(task="hellaswag", ctx="A", endings=["b", "c"], label="1"),
        dict(
            task="arc", question="Q", choices=dict(text=["a", "b"], label=["A", "B"]), answerKey="B"
        ),
    ]
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    tasks = load_cloze_jsonl(path)
    assert [items[0].gold_idx for items in tasks.values()] == [1] * 4


@torch.no_grad()
def test_greedy_cache(model, tokenizer, monkeypatch):
    prompt = "river " * 88
    ids = tokenizer.encode(prompt)
    expected = []
    for _ in range(4):
        logits = model(torch.tensor([ids + expected]))[0]
        expected.append(logits[0, -1].argmax().item())
    forward = model.forward
    calls = []

    def traced(x, *, kv_cache, logits_to_keep):
        assert isinstance(kv_cache, KVCache) and logits_to_keep == 1
        calls.append((x.shape[1], kv_cache.seq_len))
        return forward(x, kv_cache=kv_cache, logits_to_keep=logits_to_keep)

    monkeypatch.setattr(model, "forward", traced)
    actual = greedy_generate(model, tokenizer, prompt, max_new_tokens=4, stop_on_eos=False)
    assert actual == tokenizer.decode(expected)
    assert calls == [(512, 0), (16, 512), (1, 528), (1, 529), (1, 530)]


def test_niah(model, tokenizer):
    lengths, depths = (64, 128), (0.1, 0.5, 0.9)
    for length, depth in product(lengths, depths):
        prompt, value = build_niah_prompt(
            "K", "12345", tokenizer=tokenizer, target_tokens=length, depth_ratio=depth
        )
        assert value == "12345" and len(tokenizer.encode(prompt)) == length
        assert "�" not in prompt
        needle = "The secret passkey for K is 12345.\n"
        before, after = prompt.split(needle)
        budget = length - len(tokenizer.encode(needle + "Passkey for K: "))
        assert len(tokenizer.encode(before)) == round(depth * budget)
        assert after.endswith("Passkey for K: ")
    report = evaluate_long_context_niah(
        model,
        tokenizer,
        context_lengths=lengths,
        depth_ratios=depths,
        num_trials=2,
        max_new_tokens=2,
    )
    assert tuple(report.grid) == lengths
    for length, row in report.grid.items():
        assert tuple(row) == depths
        assert all(0 < r.needle_bpb < 20 and 0 <= r.exact_match <= 1 for r in row.values())
        assert report.by_length[length]["needle_bpb"] == pytest.approx(
            np.mean([r.needle_bpb for r in row.values()])
        )


def test_suite_json(model, tokenizer, tmp_path):
    path = tmp_path / "eval.json"
    report = run_eval_suite(
        model,
        tokenizer,
        EvalSuiteConfig(context_lengths=(64,), depth_ratios=(0.5,), check_generation=False),
        domain_texts={"zh": ["日出江花红胜火"]},
        cloze_tasks={"math_basic": MINI_LADDER_TASKS["math_basic"]},
        output_path=path,
        checkpoint_step=123,
    )
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["checkpoint_step"] == 123 and data["timestamp"]
    assert data["num_params"] == sum(p.numel() for p in model.parameters())
    assert data["model_config"]["n_layers"] == 4
    assert data["config"]["cloze_batch_size"] == 32
    assert data["bpb"]["overall"]["bpb"] == report.bpb.overall.bpb
    assert data["cloze"]["math_basic"]["num_examples"] == 4
    assert data["long_context"]["grid"]["64"]["0.5"]["exact_match"] is None
    assert list(tmp_path.iterdir()) == [path]


def test_chinchilla():
    def law(n, d):
        return 1.69 + 406 * n**-0.34 + 410 * d**-0.28

    runs = [
        ScalingRun(n, d, 6 * n * d, law(n, d))
        for n, d in product((1e7, 5e7, 2e8, 1e9), (1e8, 4e8, 1e9, 5e9))
    ]
    fit = fit_chinchilla_power_law(runs)
    for name, value in dict(E=1.69, A=406, B=410, alpha=0.34, beta=0.28).items():
        assert fit[name] == pytest.approx(value, rel=1e-7)
    assert fit["rmse"] < 1e-10
    assert fit["predict"](3e9, 2e10) == pytest.approx(law(3e9, 2e10), rel=1e-9)


def test_isoflop():
    optimum = 1.51e8
    runs = [
        ScalingRun(n, 1e19 / (6 * n), 1e19, 2.5 + 0.13 * math.log(n / optimum) ** 2)
        for n in (3e7, 8e7, 1e8, 2e8, 4e8)
    ]
    fit = fit_isoflop_curve(runs)
    assert fit["N_star"] == pytest.approx(optimum, rel=1e-10)
    assert fit["L_star"] == pytest.approx(2.5, abs=1e-12)

"""Verify hybrid attention and MoE RL against full forward passes, analytic gradients, and CLI checkpoints."""

import json
import math
import random
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from zerotoone.model import ZerotoOneForCausalLM, get_preset
from zerotoone.rl import (
    GRPOConfig,
    GRPOTrainer,
    NGUConfig,
    SamplingConfig,
    best_of_n,
    collect_ngu_batch,
    compute_group_advantages,
    compute_policy_logprobs_and_entropy,
    evaluate_test_time_scaling,
    generate_rollouts,
    grpo_loss,
    load_offline_rollouts,
    majority_vote,
    pass_at_k,
    rollout,
)
from zerotoone.tokenizer import ByteLevelBPEScratch


@pytest.fixture
def tok():
    return ByteLevelBPEScratch([])


@pytest.fixture
def model():
    torch.manual_seed(23)
    config = replace(get_preset("tiny_debug"), d_model=32, head_dim=8, d_ff=64, vocab_size=384)
    return ZerotoOneForCausalLM(config)


@pytest.fixture
def cli(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts import eval_reasoning, train_grpo

    return eval_reasoning, train_grpo


@torch.no_grad()
def _check_full_forward(model, output):
    x = torch.tensor([output.prompt_ids + output.response_ids])
    start = len(output.prompt_ids)
    lp = model(x)[0][0, start - 1 : -1].log_softmax(-1)
    reference = lp.gather(1, x[0, start:, None]).flatten()
    actual = torch.tensor(output.response_logprobs)
    assert (actual - reference * torch.tensor(output.response_mask)).abs().max() < 1e-5


def test_batched_kv_matches_full_forward_across_chunks_and_ring(model, tok):
    calls = []
    hook = model.register_forward_pre_hook(
        lambda m, args, kwargs: calls.append((args[0].shape, kwargs["logits_to_keep"])),
        with_kwargs=True,
    )
    prefixes = ["abcd" * 130, "短题"]
    samples = generate_rollouts(
        model,
        tok,
        prefixes,
        SamplingConfig(8, temperature=0.63, top_p=0.91, min_p=0.02),
        num_samples_per_prompt=2,
    )
    hook.remove()
    assert model.training and len(samples) == 4
    assert calls[:2] == [((4, 512), 1), ((4, 8), 1)]
    assert all(shape == (4, 1) and keep == 1 for shape, keep in calls[2:])
    for i, sample in enumerate(samples):
        assert sample.prompt_ids == tok.encode(prefixes[i // 2])
        assert sample.response_mask == [1] * len(sample.response_ids)
        _check_full_forward(model, sample)


def test_filters_stop_and_unmodified_policy(model, tok):
    logits = torch.tensor([0.5, 0.3, 0.18, 0.02]).log().expand(256, -1)
    for config in (
        SamplingConfig(top_p=0.75, temperature=1),
        SamplingConfig(min_p=0.5, temperature=1, top_p=1),
    ):
        ids, lp = rollout._sample(logits, config, 4)
        assert set(ids.flatten().tolist()) == {0, 1}
        torch.testing.assert_close(lp, logits.gather(1, ids).flatten())
    samples = generate_rollouts(
        model,
        tok,
        ["abc", ""],
        SamplingConfig(max_new_tokens=32, greedy=True, stop_token_ids=tuple(range(tok.vocab_size))),
    )
    for sample in samples:
        assert sample.finished_reason == "stop" and sample.text == ""
        assert len(sample.response_ids) == 1
        _check_full_forward(model, sample)


@pytest.mark.parametrize("mixed", [True, False])
def test_two_tool_turns_pause_and_resume_with_real_kv(model, tok, monkeypatch, mixed):
    calls = []

    def tool(code):
        calls.append(code)
        return {"1+2": "3", "3*4": "12"}[code]

    parts = [
        ("<|tool_call|>1+2</tool_call>", 1),
        ("<|tool_response|>3</tool_response>", 0),
        ("<|tool_call|>3*4</tool_call>", 1),
        ("<|tool_response|>12</tool_response>", 0),
        ("answer 12<|eos|>", 1),
    ]
    scripted = [(i, m) for text, m in parts for i in tok.encode(text)]
    tracks = [scripted]
    if mixed:
        tracks += [[(i, 1) for i in tok.encode("a" * len(scripted) + "<|eos|>")]]
    draws = []
    for pos in range(max(map(len, tracks))):
        ids = [t[pos][0] for t in tracks if pos < len(t) and t[pos][1]]
        if ids:
            draws.append(ids)

    def force(logits, sampling, vocab):
        # Force only sampled token IDs; post-tool conditional log-probs still come from the real KV cache.
        ids = torch.tensor(draws.pop(0))[:, None]
        assert len(logits) == len(ids)
        return ids, logits.log_softmax(-1).gather(1, ids).flatten()

    monkeypatch.setattr(rollout, "_sample", force)
    results = generate_rollouts(
        model,
        tok,
        ["Question"] * len(tracks),
        SamplingConfig(80),
        tool_executor=tool,
        max_tool_turns=2,
    )
    assert not draws and calls == ["1+2", "3*4"]
    assert results[0].tool_turns == 2 and results[0].text.endswith("answer 12")
    for result, track in zip(results, tracks, strict=True):
        assert result.response_ids == [i for i, _ in track]
        assert result.response_mask == [m for _, m in track]
        assert result.finished_reason == "stop"
        _check_full_forward(model, result)


def test_sparse_chunked_projection_entropy_and_backward(model):
    x = torch.randint(0, 384, (2, 12))
    mask = torch.zeros_like(x)
    mask[0, 4:8] = 1
    mask[1, 5:] = 1
    shapes = []
    hook = model.lm_head.register_forward_pre_hook(lambda m, args: shapes.append(args[0].shape))
    lp, entropy, aux = compute_policy_logprobs_and_entropy(model, x, mask, chunk_size=3)
    (lp.sum() + 0.25 * entropy.sum() + aux).backward()
    hook.remove()
    assert shapes and all(len(s) == 2 and s[0] <= 3 for s in shapes)
    grad = model.lm_head.weight.grad.clone()
    model.zero_grad(set_to_none=True)
    full = model(x[:, :-1])[0].log_softmax(-1)
    target = full.gather(-1, x[:, 1:, None]).squeeze(-1) * mask[:, 1:]
    ref_entropy = -(full.exp() * full).sum(-1) * mask[:, 1:]
    torch.testing.assert_close(lp[:, 1:], target)
    torch.testing.assert_close(entropy[:, 1:], ref_entropy)
    assert not lp[:, 0].any() and not entropy[:, 0].any()
    (target.sum() + 0.25 * ref_entropy.sum()).backward()
    torch.testing.assert_close(model.lm_head.weight.grad, grad, atol=2e-6, rtol=1e-5)
    shifted = compute_policy_logprobs_and_entropy(model, x, mask[:, 1:])[0]
    torch.testing.assert_close(shifted, target)


def test_group_advantages_interleaved_singletons_and_zero_variance():
    rewards = torch.tensor([1, 0.1, -0.5, 0, 0.1, 1, 0.1, 1, 9])
    ids = [4, 90, 7, 4, 90, 7, 90, 7, 2]
    dr = compute_group_advantages(rewards, ids)
    gr = compute_group_advantages(rewards, torch.tensor(ids), variant="grpo")
    expected = torch.tensor([0.5, 0, -1, -0.5, 0, 0.5, 0, 0.5, 0])
    std = torch.tensor([0.5, 0, 0.5**0.5, 0.5, 0, 0.5**0.5, 0, 0.5**0.5, 0])
    torch.testing.assert_close(dr, expected)
    torch.testing.assert_close(gr, expected / (std + 1e-6))
    assert not gr[std == 0].any() and torch.isfinite(gr).all()


def test_clip_higher_k3_and_exact_gradient():
    ratios = torch.tensor([[1.29, 1.25, 0.7, 1], [0.79, 0.9, 1.4, 1]], dtype=torch.float64)
    old = torch.full_like(ratios, -3, requires_grad=True)
    cur = (ratios.log() - 3).requires_grad_()
    ref = (cur.detach() + torch.tensor([0, 0.3, -0.2, 1000.0])).requires_grad_()
    mask = torch.tensor([[1, 1, 1, 0]] * 2)
    config = GRPOConfig(kl_coeff=0.3)
    out = grpo_loss(cur, old, torch.tensor([1, -1]), mask, ref_logprobs=ref, config=config)
    assert out.pg_loss.item() == pytest.approx((-1.28 - 1.25 - 0.7 + 0.8 + 0.9 + 1.4) / 6)
    assert out.valid_tokens == 6 and out.clip_frac.item() == pytest.approx(4 / 6)
    delta = (ref.detach() - cur.detach())[:, :3]
    assert out.kl.item() == pytest.approx((delta.exp() - 1 - delta).mean().item())
    assert out.kl.item() > 0 and out.approx_kl.item() > 0
    out.loss.backward()
    pg_grad = torch.tensor([[0, -1.25, -0.7], [0, 0.9, 1.4]], dtype=torch.float64)
    torch.testing.assert_close(cur.grad[:, :3], (pg_grad + 0.3 * (1 - delta.exp())) / 6)
    assert not cur.grad[:, 3].any() and old.grad is None and ref.grad is None
    zero = grpo_loss(cur, cur, torch.zeros(2), mask, ref_logprobs=cur)
    assert zero.kl.item() == 0 and zero.loss.item() == 0
    assert not torch.autograd.grad(zero.loss, cur)[0].any()


def test_token_sequence_and_empty_mask():
    mask = torch.tensor([[1, 1, 1], [1, 0, 0]])
    cur = torch.zeros(2, 3, requires_grad=True)
    adv = torch.tensor([1.0, -1.0])
    token = grpo_loss(cur, cur, adv, mask, entropy=cur + 2, config=GRPOConfig(entropy_coeff=0.1))
    assert token.loss.item() == pytest.approx(-0.7)
    seq = grpo_loss(cur, cur, adv, mask, config=GRPOConfig(variant="grpo", loss_agg="sequence"))
    assert seq.loss.item() == 0
    empty = grpo_loss(cur, cur, adv, mask * 0)
    empty.loss.backward()
    assert not cur.grad.any() and empty.loss.item() == empty.valid_tokens == 0


def test_ngu_filter_rescue_cap_and_telemetry():
    rewards = {"easy": [1, 1], "mixed": [1, 0], "hard": [0, 0, -0.5, 1], "fail": [0] * 5}
    calls = []

    def draw(prompt, n):
        calls.append((prompt, n))
        return [(prompt, rewards[prompt].pop(0)) for _ in range(n)]

    config = NGUConfig(2, 2, 5)
    result = collect_ngu_batch(rewards, draw, config, random.Random(5))
    assert calls == [
        ("easy", 2),
        ("mixed", 2),
        ("hard", 2),
        ("hard", 2),
        ("fail", 2),
        ("fail", 2),
        ("fail", 1),
    ]
    assert result.group_ids == [1, 1, 2, 2, 2, 2]
    assert result.rewards == [1, 0, 0, 0, -0.5, 1]
    assert result.easy_filtered == result.hard_rescued == result.still_all_wrong == 1
    assert result.total_rollouts == 13 and result.mean_group_size == 13 / 4
    assert result.effective_grad_fraction == 6 / 13
    no_expand = collect_ngu_batch(["x"], lambda p, n: [(p, 0)] * n, replace(config, expand_prob=0))
    assert not no_expand.rollouts and no_expand.total_rollouts == 2


def test_pass_vote_best_and_budgets():
    assert pass_at_k(5, 2, 2) == 0.7
    assert pass_at_k(10, 0, 10) == 0
    assert pass_at_k(8, 7, 2) == 1
    assert pass_at_k(10**12, 1, 1) == 1e-12
    with pytest.raises(ValueError):
        pass_at_k(3, 2, 4)
    assert majority_vote(["B", "A", "A", "B"]) == "B"
    assert majority_vote(["x", "0.5", " 1/2 "]) == "1/2"
    assert majority_vote(["a", "b", "b"], [3, 1, 1]) == "a"
    assert best_of_n(["first", "second"], [1, 1]) == "first"
    groups = {
        "a": [dict(answer=i, correct=i == 2, tokens=2) for i in [1, 2, 2]],
        "b": [dict(answer=i, correct=i == 2, tokens=4) for i in [2, 2, 2]],
    }
    result = evaluate_test_time_scaling(groups, ks=(1, 3))
    assert result[1] == pytest.approx({"pass@k": 5 / 6, "maj@k": 0.5, "mean_tokens": 3})
    assert result[3] == {"pass@k": 1, "maj@k": 1, "mean_tokens": 9}


def test_online_tiny_moe_two_steps(tok):
    torch.manual_seed(15)
    model = ZerotoOneForCausalLM(replace(get_preset("tiny_moe_debug"), vocab_size=384))
    before = model.layers[1].ffn.w_down.detach().clone()
    rewards = iter([0, 0, 0, 1] * 2)
    trainer = GRPOTrainer(
        model,
        tok,
        torch.optim.AdamW(model.parameters(), lr=1e-4),
        sampling=SamplingConfig(4),
        ngu_config=NGUConfig(2, 2, 4),
        verifier_fn=lambda p, text: next(rewards),
    )
    for step in [1, 2]:
        stats = trainer.online_step(["2+2="])
        assert stats["step"] == step and stats["hard_rescued"] == 1
        assert stats["valid_tokens"] > 0 and stats["aux_loss"] > 0 and stats["grad_norm"] > 0
        assert all(math.isfinite(value) for value in stats.values())
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert not torch.equal(before, model.layers[1].ffn.w_down)
    assert torch.equal(before, trainer.ref_model.layers[1].ffn.w_down)
    assert stats["kl"] > 0
    filtered = trainer.online_step(["easy"], lambda p, text: 1)
    assert filtered["skipped"] and filtered["easy_filtered"] == 1 and trainer.step == 2


def _offline_data(path):
    rows = [
        dict(group_id="a", prompt="A", completion="x", reward=1, advantage=0.25),
        dict(group_id="b", prompt="B", completion="z", reward=-0.5, advantage=-1),
        dict(group_id="a", prompt="A", completion="y", reward=0, advantage=-0.25),
        dict(
            group_id="b",
            prompt="B",
            completion="<|tool_response|>42</tool_response>w",
            reward=1,
            advantage=1,
        ),
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_offline_openfrontier_grouping_and_frozen_old(tmp_path, model, tok):
    path = tmp_path / "rollouts.jsonl"
    _offline_data(path)
    assert [[r["group_id"] for r in g] for g in load_offline_rollouts(path)] == [
        ["a", "a"],
        ["b", "b"],
    ]
    trainer = GRPOTrainer(
        model,
        tok,
        torch.optim.SGD(model.parameters(), lr=1e-3),
        GRPOConfig(ppo_epochs=2, mini_batch_size=2),
    )
    result = trainer.offline_step(path)
    assert result["mean_reward"] == 0.375 and result["valid_tokens"] == 8
    assert result["optimizer_steps"] == 4 and result["approx_kl"] > 0
    one = trainer.offline_step(
        [dict(group_id="X", prompt="x", completion="z", reward=1, advantage=0.125)]
    )
    assert one["mean_advantage"] == 0.125


def test_cli_resume_fork_and_leaderboard(tmp_path, monkeypatch, model, tok, cli):
    evaluate, train = cli
    initial = tmp_path / "raw.pt"
    torch.save(model.state_dict(), initial)
    config = tmp_path / "model.json"
    model.config.to_json(config)
    tokenizer = tok.save(tmp_path / "tokenizer.json")
    data = tmp_path / "rollouts.jsonl"
    _offline_data(data)
    common = ["--device", "cpu", "--tokenizer", str(tokenizer)]

    def run(module, *args):
        monkeypatch.setattr(sys, "argv", [module.__file__, *common, *map(str, args)])
        module.main()

    saved = tmp_path / "saved"
    straight = tmp_path / "straight"
    for output in [saved, straight]:
        run(
            train,
            "--checkpoint",
            initial,
            "--model-config",
            config,
            "--output-dir",
            output,
            "--mode",
            "offline",
            "--data",
            data,
            "--steps",
            1 if output == saved else 2,
        )
    run(
        train,
        "--checkpoint",
        saved / "step_00000001",
        "--output-dir",
        saved,
        "--mode",
        "offline",
        "--data",
        data,
        "--steps",
        2,
    )
    ckpt = saved / "step_00000002"
    actual = torch.load(ckpt / "weights.pt", weights_only=True)["model"]
    expected = torch.load(straight / ckpt.name / "weights.pt", weights_only=True)["model"]
    assert all(torch.equal(actual[k], v) for k, v in expected.items())
    assert not torch.equal(actual["lm_head.weight"], model.lm_head.weight)

    questions = tmp_path / "gsm8k.jsonl"
    questions.write_text(json.dumps(dict(question="1 + 1?", answer="Sum. #### 2")) + "\n")
    branch = tmp_path / "fork"
    run(
        train,
        "--fork",
        ckpt,
        "--output-dir",
        branch,
        "--mode",
        "online",
        "--data",
        questions,
        "--max-new-tokens",
        3,
        "--group-size",
        2,
        "--use-ngu",
        "--max-group-size",
        4,
    )
    fork = branch / "step_00000001"
    assert json.loads((fork / "manifest.json").read_text())["parent_checkpoint_path"] == str(
        ckpt.resolve()
    )
    leaderboard = tmp_path / "ranking.json"
    run(
        evaluate,
        "--backend",
        "zerotoone",
        "--checkpoint",
        fork,
        "--gsm8k",
        questions,
        "--k",
        1,
        4,
        8,
        "--temperature",
        0,
        "--max-new-tokens",
        3,
        "--output",
        leaderboard,
    )
    report = json.loads(leaderboard.read_bytes())
    budgets = report["tasks"]["gsm8k"]["budgets"]
    assert report["backend"] == "zerotoone" and set(budgets) == {"1", "4", "8"}
    assert budgets["8"]["mean_tokens"] == 8 * budgets["1"]["mean_tokens"]


def test_math_and_humaneval_grading(cli, monkeypatch):
    evaluate, _ = cli
    assert evaluate.extract_math_answer("a #### -1,024.5") == "-2049/2"
    assert evaluate.extract_math_answer("<|think|>42</think>") == ""
    example = evaluate.prepare_example(dict(problem="1/2?", answer=r"\frac{1}{2}"))
    assert evaluate.grade(example, r"Some steps. \boxed{\dfrac{1}{2}}") == ("1/2", True)
    assert evaluate.grade(example, r"\boxed{.5}")[1]
    assert not evaluate.grade(example, r"\boxed{5}")[1]
    example = evaluate.prepare_example(
        dict(
            prompt='def twice(x):\n    """Double."""\n',
            entry_point="twice",
            test="def check(candidate):\n    assert candidate(7) == 14",
        )
    )
    assert "candidate" not in example["prompt"]
    # Run only the hardcoded fixtures below in the local interpreter to verify stdin wrapping, exit codes, and sentinel markers.
    run = subprocess.run

    def trusted_fixture(command, **kwargs):
        assert "--network=none" in command and "--read-only" in command
        result = run([sys.executable, "-I", "-B", "-S", "-"], **kwargs)
        return subprocess.CompletedProcess(command, 0, result.stdout + result.stderr)

    monkeypatch.setattr(subprocess, "run", trusted_fixture)
    assert evaluate.grade(example, "    return x + x")[1]
    assert evaluate.grade(example, "```python\ndef twice(x):\n    return x * 2\n```")[1]
    assert not evaluate.grade(example, "    return x")[1]
    assert not evaluate.grade(example, "    raise SystemExit(0)")[1]


def test_hf_qwen2_kv_matches_full_forward(cli, tok):
    hf = pytest.importorskip("transformers")
    evaluate, _ = cli
    torch.manual_seed(11)
    config = hf.Qwen2Config(
        vocab_size=384,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=1024,
        bos_token_id=tok.bos_id,
        eos_token_id=tok.eos_id,
    )
    model = hf.Qwen2ForCausalLM(config).eval()
    outputs = evaluate.generate_hf(model, tok, "a" * 515, SamplingConfig(4), 3, None, 0)
    for out in outputs:
        x = torch.tensor([out.prompt_ids + out.response_ids])
        start = len(out.prompt_ids)
        logits = model(x).logits[0, start - 1 : -1]
        ref = logits.log_softmax(-1).gather(1, x[0, start:, None]).flatten()
        assert (ref - torch.tensor(out.response_logprobs)).abs().max() < 1e-5

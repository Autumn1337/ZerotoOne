"""Evaluate multiple inference budgets over shared candidate pools, averaged uniformly across prompts."""

import math
from collections.abc import Mapping
from fractions import Fraction
from itertools import repeat


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased probability that drawing k of n samples without replacement hits at least one of c correct answers."""
    if not 0 <= c <= n or not 1 <= k <= n:
        raise ValueError("Require 0 <= c <= n and 1 <= k <= n")
    total = math.comb(n, k)
    return (total - math.comb(n - c, k)) / total


def _canonical(answer):
    if not isinstance(answer, str):
        return answer
    answer = answer.strip()
    if len(answer) <= 128 and "e" not in answer.lower():
        try:
            return str(Fraction(answer))
        except (ValueError, ZeroDivisionError):
            pass
    return answer


def majority_vote(answers, weights=None):
    """Merge numerically equivalent answers; break ties by first appearance."""
    totals = {}
    if weights is None:
        answers = list(answers)
        weights = repeat(1, len(answers))
    for answer, weight in zip(answers, weights, strict=True):
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("Vote weights must be finite and non-negative")
        key = _canonical(answer)
        totals[key] = totals.get(key, 0) + weight
    if not totals:
        raise ValueError("No answers to vote on")
    return max(totals, key=totals.get)


def best_of_n(candidates, scores):
    return max(zip(candidates, scores, strict=True), key=lambda pair: pair[1])[0]


def evaluate_test_time_scaling(samples_by_prompt, ks=(1, 4, 8, 16)):
    """Accepts per-prompt sequences of {answer, correct, tokens} dicts; majority vote and token cost use the first k."""
    groups = (
        samples_by_prompt.values() if isinstance(samples_by_prompt, Mapping) else samples_by_prompt
    )
    groups = list(groups)
    if not groups:
        raise ValueError("No prompts to evaluate")
    result = {}
    for k in ks:
        passed = votes = tokens = 0
        for group in groups:
            correct = [bool(s["correct"]) for s in group]
            passed += pass_at_k(len(group), sum(correct), k)
            answers = [_canonical(s["answer"]) for s in group[:k]]
            winner = majority_vote(answers)
            votes += correct[answers.index(winner)]
            tokens += sum(s["tokens"] for s in group[:k])
        result[k] = {
            "pass@k": passed / len(groups),
            "maj@k": votes / len(groups),
            "mean_tokens": tokens / len(groups),
        }
    return result

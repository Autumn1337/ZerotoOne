"""Compare context lengths, insertion depths, and positional encodings on the same distractor pool and passkeys."""

import math
import random
import re
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import fmean

from .bpb import safe_encode_text
from .cloze import greedy_generate, score_continuation_nll

_HAYSTACK = (
    "The tide left a thin line of shells along the beach.",
    "雨后的石阶上落着几片新叶，山下的小店还亮着灯。",
    "Two grey birds landed on the fence before noon.",
    "货车沿着旧公路向北行驶，路旁的果园渐渐消失了。",
    "The clerk filed the blue receipt in a narrow drawer.",
    "木匠把松木切成等长的板条，靠墙放好。",
)


@dataclass(frozen=True)
class NIAHResult:
    context_len: int
    depth_ratio: float
    needle_bpb: float
    exact_match: float | None
    generated_preview: str


@dataclass(frozen=True)
class LongContextReport:
    grid: dict[int, dict[float, NIAHResult]]
    by_length: dict[int, dict[str, float | None]]


def build_niah_prompt(
    needle_key: str,
    needle_value: str,
    *,
    tokenizer,
    target_tokens: int,
    depth_ratio: float,
    haystack_pool: Sequence[str] | None = None,
    seed: int = 42,
) -> tuple[str, str]:
    """Define depth as a fraction of the available haystack token budget; question and needle do not count toward depth."""
    pool = _HAYSTACK if haystack_pool is None else haystack_pool
    if not 0 <= depth_ratio <= 1 or not pool or not all(pool):
        raise ValueError(
            "depth_ratio must be in [0, 1] and haystack_pool must contain non-empty strings"
        )
    rng = random.Random(seed)
    needle = f"The secret passkey for {needle_key} is {needle_value}.\n"
    question = f"Passkey for {needle_key}: "

    def length(text):
        return len(safe_encode_text(tokenizer, text))

    budget = target_tokens - length(needle + question)
    if budget < 0:
        raise ValueError("target_tokens is too small to fit the needle and question")
    # Slice prefix and suffix from the same random sequence so distractors stay as consistent as possible across depths.
    lines = [safe_encode_text(tokenizer, line.strip() + "\n") for line in pool]
    tokens = []
    while len(tokens) < budget:
        i = rng.randrange(len(lines))
        tokens.extend(lines[i])
    split = round(budget * depth_ratio)

    def fragment(ids):
        # Cut only at valid UTF-8 boundaries; single-digit pretokenization lets us pad gaps to exact token precision.
        if not ids:
            return ""
        text = b"".join(tokenizer.decode_token_bytes(i) for i in ids[:-1]).decode(
            "utf-8", errors="ignore"
        )
        return text + "0" * (len(ids) - 1 - length(text)) + "\n"

    left = fragment(tokens[:split])
    right = fragment(tokens[split:budget])
    prompt = left + needle + right + question
    # Newlines and adjacent punctuation may re-merge during tokenization.
    missing = target_tokens - length(prompt)
    if missing > 0:
        prompt = left + needle + right + "0" * missing + question
    return prompt, needle_value


def evaluate_long_context_niah(
    model,
    tokenizer,
    *,
    context_lengths: Sequence[int],
    depth_ratios: Sequence[float] = (0.1, 0.5, 0.9),
    num_trials: int = 1,
    check_generation: bool = True,
    max_new_tokens: int = 16,
    device=None,
    autocast_bf16: bool = False,
) -> LongContextReport:
    """Average over trials per cell, then average uniformly over depths per length; skipped generation recall is marked as None."""

    def score(prompt, expected):
        return score_continuation_nll(
            model, tokenizer, prompt, expected, device=device, autocast_bf16=autocast_bf16
        )

    def generate(prompt):
        return greedy_generate(
            model, tokenizer, prompt, max_new_tokens=max_new_tokens, device=device
        )

    return _niah_grid(
        tokenizer,
        context_lengths,
        depth_ratios,
        num_trials,
        score,
        generate if check_generation else None,
    )


def _niah_grid(tokenizer, context_lengths, depth_ratios, num_trials, score, generate):
    if num_trials < 1 or not context_lengths or not depth_ratios:
        raise ValueError(
            "num_trials must be positive and context_lengths and depth_ratios must be non-empty"
        )
    grid, by_length = {}, {}
    rng = random.Random(42)
    values = [str(rng.randrange(10000, 100000)) for _ in range(num_trials)]
    for length in context_lengths:
        row = {}
        for depth in depth_ratios:
            losses, matches = [], []
            preview = ""
            for trial, value in enumerate(values):
                prompt, expected = build_niah_prompt(
                    "K",
                    value,
                    tokenizer=tokenizer,
                    target_tokens=length,
                    depth_ratio=depth,
                    seed=42 + trial,
                )
                nll, _, size = score(prompt, expected)
                losses.append(nll / (size * math.log(2)))
                if generate is not None:
                    answer = generate(prompt)
                    # The leading answer must match the exact passkey token, not a substring of a longer number.
                    matches.append(bool(re.match(rf"\s*{expected}\b", answer)))
                    if trial == 0:
                        preview = answer[:80]
            row[depth] = NIAHResult(
                length, depth, fmean(losses), fmean(matches) if matches else None, preview
            )
        grid[length] = row
        by_length[length] = {
            "needle_bpb": fmean(cell.needle_bpb for cell in row.values()),
            "exact_match": fmean(cell.exact_match for cell in row.values())
            if generate is not None
            else None,
        }
    return LongContextReport(grid, by_length)

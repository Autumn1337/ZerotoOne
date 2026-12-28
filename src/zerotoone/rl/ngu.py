"""Never Give Up: dynamically expand rollouts only on prompts that have not yet passed."""

import math
import random
from dataclasses import dataclass, field

from .rollout import RolloutOutput


@dataclass(frozen=True)
class NGUConfig:
    init_group_size: int = 4
    expand_step: int = 4
    max_group_size: int = 20
    expand_prob: float = 1.0
    filter_all_correct: bool = True
    filter_all_wrong: bool = True
    pass_threshold: float = 0.0

    def __post_init__(self):
        if not 0 < self.init_group_size <= self.max_group_size or self.expand_step <= 0:
            raise ValueError("init_group_size must be in (0, max_group_size] and expand_step must be positive")
        if not 0 <= self.expand_prob <= 1 or not math.isfinite(self.pass_threshold):
            raise ValueError("Invalid expand_prob or pass_threshold")


@dataclass
class NGUBatch:
    rollouts: list[RolloutOutput] = field(default_factory=list)
    group_ids: list[int] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
    easy_filtered: int = 0
    hard_rescued: int = 0
    still_all_wrong: int = 0
    total_rollouts: int = 0
    mean_group_size: float = 0.0
    effective_grad_fraction: float = 0.0

    @property
    def stats(self):
        return {k: v for k, v in vars(self).items() if isinstance(v, (int, float))}


def collect_ngu_batch(prompts, rollout_and_verify_fn, config: NGUConfig, rng=None) -> NGUBatch:
    """Callback (prompt, n) returns n (rollout, reward) pairs. Telemetry denominators include filtered rollouts."""
    rng = random if rng is None else rng
    c = config
    batch = NGUBatch()
    effective = count = 0
    for count, prompt in enumerate(prompts, 1):
        group, rewards = [], []
        n = c.init_group_size
        while True:
            pairs = list(rollout_and_verify_fn(prompt, n))
            if len(pairs) != n:
                raise ValueError("Callback returned a different number of samples than requested")
            for rollout, reward in pairs:
                if not math.isfinite(reward):
                    raise ValueError("Rewards must be finite")
                group.append(rollout)
                rewards.append(float(reward))
            batch.total_rollouts += n
            n = min(c.expand_step, c.max_group_size - len(group))
            if max(rewards) > c.pass_threshold or not n or rng.random() >= c.expand_prob:
                break

        if min(rewards) > c.pass_threshold:
            if c.filter_all_correct:
                batch.easy_filtered += 1
                continue
        elif max(rewards) <= c.pass_threshold:
            batch.still_all_wrong += 1
            if c.filter_all_wrong:
                continue
        elif len(group) > c.init_group_size:
            batch.hard_rescued += 1
        if max(rewards) > min(rewards):
            effective += len(group)
        batch.rollouts.extend(group)
        batch.rewards.extend(rewards)
        batch.group_ids.extend([count - 1] * len(group))
    batch.mean_group_size = batch.total_rollouts / max(1, count)
    batch.effective_grad_fraction = effective / max(1, batch.total_rollouts)
    return batch

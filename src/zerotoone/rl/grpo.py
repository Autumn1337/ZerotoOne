"""Group-relative advantage estimation with a shared PPO update for online and offline rollouts."""

import json
import math
import re
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
from itertools import batched
from pathlib import Path
from typing import Literal

import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence
from torch.utils.checkpoint import checkpoint

from .ngu import NGUConfig, collect_ngu_batch
from .rollout import RolloutOutput, SamplingConfig, _prompt_ids, generate_rollouts


@dataclass(frozen=True)
class GRPOConfig:
    variant: Literal["grpo", "dr_grpo"] = "dr_grpo"
    clip_low: float = 0.2
    clip_high: float = 0.28
    kl_coeff: float = 0.01
    entropy_coeff: float = 0.0
    loss_agg: Literal["token", "sequence"] = "token"
    ppo_epochs: int = 1
    mini_batch_size: int = 4
    moe_aux_weight: float = 1.0

    def __post_init__(self):
        if self.variant not in ("grpo", "dr_grpo") or self.loss_agg not in ("token", "sequence"):
            raise ValueError("Invalid advantage variant or loss aggregation mode")
        coeffs = (
            self.clip_low,
            self.clip_high,
            self.kl_coeff,
            self.entropy_coeff,
            self.moe_aux_weight,
        )
        if self.clip_low >= 1 or not all(math.isfinite(x) and x >= 0 for x in coeffs):
            raise ValueError("Invalid clipping bounds or regularization coefficients")
        if min(self.ppo_epochs, self.mini_batch_size) < 1:
            raise ValueError("ppo_epochs and mini_batch_size must be positive")


def compute_group_advantages(
    rewards: Tensor, group_ids: Sequence[int] | Tensor, *, variant="dr_grpo", eps=1e-6
) -> Tensor:
    """Center rewards per group. GRPO divides by group population std; Dr.GRPO preserves reward scale."""
    ids = torch.as_tensor(group_ids, device=rewards.device)
    if rewards.ndim != 1 or rewards.shape != ids.shape:
        raise ValueError("rewards and group_ids must be 1D tensors of equal length")
    if variant not in ("grpo", "dr_grpo") or eps <= 0:
        raise ValueError("Invalid advantage variant or eps")
    r = rewards if rewards.dtype == torch.float64 else rewards.float()
    groups, idx, counts = torch.unique(ids, return_inverse=True, return_counts=True)
    zeros = r.new_zeros(len(groups))

    def group_mean(x):
        return (zeros.scatter_add(0, idx, x) / counts)[idx]

    # Subtract the per-group minimum first so identical float rewards cancel to exact zero.
    r = r - zeros.scatter_reduce(0, idx, r, "amin", include_self=False)[idx]
    adv = r - group_mean(r)
    if variant == "grpo":
        adv = adv / (group_mean(adv.square()).sqrt() + eps)
    return adv


def compute_policy_logprobs_and_entropy(model, input_ids, response_mask, *, chunk_size=1024):
    """Position j-1 predicts j. Returns tensors matching response_mask shape ([B, T] or shifted [B, T-1])."""
    if input_ids.ndim != 2 or input_ids.size(1) < 2 or chunk_size < 1:
        raise ValueError("Need at least one prompt token and one target token, and chunk_size must be positive")
    aligned = response_mask.shape == input_ids.shape
    mask = response_mask[:, 1:] if aligned else response_mask
    if mask.shape != input_ids[:, 1:].shape:
        raise ValueError("response_mask shape does not match input_ids")
    h, aux, _ = model.forward_hidden(input_ids[:, :-1])
    rows, cols = mask.nonzero(as_tuple=True)
    out = h.new_zeros(response_mask.shape, dtype=torch.float32)
    if not len(rows):
        return out + h.sum() * 0, out, aux

    def project(states, targets):
        logp = model.lm_head(states).float().log_softmax(-1)
        return logp.gather(1, targets[:, None]).squeeze(1), -(logp.exp() * logp).sum(-1)

    values, entropies = [], []
    # Index hidden states once so backward does not allocate a [B, T, D] gradient buffer per projection chunk.
    selected, labels = h[rows, cols], input_ids[rows, cols + 1]
    for states, targets in zip(selected.split(chunk_size), labels.split(chunk_size), strict=True):
        # Recompute only the current chunk on backward to avoid saving vocab activations for all chunks.
        if torch.is_grad_enabled():
            lp, ent = checkpoint(
                project, states, targets, use_reentrant=False, preserve_rng_state=False
            )
        else:
            lp, ent = project(states, targets)
        values.append(lp)
        entropies.append(ent)
    index = rows, cols + int(aligned)
    return out.index_put(index, torch.cat(values)), out.index_put(index, torch.cat(entropies)), aux


@dataclass(frozen=True)
class GRPOLossOutput:
    loss: Tensor
    pg_loss: Tensor
    kl: Tensor
    clip_frac: Tensor
    approx_kl: Tensor
    entropy: Tensor
    valid_tokens: int
    ratio_mean: Tensor


def _k3(delta):
    # expm1 preserves precision near zero, keeping both value and gradient strictly zero at delta=0.
    return (torch.expm1(delta) - delta).clamp_min(0)


def grpo_loss(
    cur_logprobs,
    old_logprobs,
    advantages,
    response_mask,
    *,
    ref_logprobs=None,
    entropy=None,
    config=GRPOConfig(),
) -> GRPOLossOutput:
    """DAPO asymmetric clipping. Defaults to uniform reduction over valid tokens without length-scaling advantages."""
    c = config
    shape = cur_logprobs.shape
    if len(shape) != 2 or any(
        x is not None and x.shape != shape
        for x in (old_logprobs, response_mask, ref_logprobs, entropy)
    ):
        raise ValueError("Log-probs, response_mask, and entropy must share shape [B, T]")
    if advantages.shape not in ((shape[0],), (shape[0], 1), shape):
        raise ValueError("advantages must provide one value per trajectory or per token")
    mask = response_mask.bool()
    lengths = mask.sum(-1)
    valid = int(lengths.sum())

    def reduce(x):
        sums = x.masked_fill(~mask, 0).sum(-1)
        if c.loss_agg == "sequence":
            return (sums / lengths.clamp_min(1)).sum() / (lengths > 0).sum().clamp_min(1)
        return sums.sum() / max(valid, 1)

    adv = advantages.detach()
    if adv.ndim == 1:
        adv = adv[:, None]
    log_ratio = (cur_logprobs - old_logprobs.detach()).masked_fill(~mask, 0)
    ratio = log_ratio.exp()
    clipped = ratio.clamp(1 - c.clip_low, 1 + c.clip_high)
    pg = -reduce(torch.minimum(ratio * adv, clipped * adv))
    kl = ent = pg.new_zeros(())
    if ref_logprobs is not None:
        kl = reduce(_k3((ref_logprobs.detach() - cur_logprobs).masked_fill(~mask, 0)))
    if entropy is not None:
        ent = reduce(entropy)
    loss = pg + c.kl_coeff * kl - c.entropy_coeff * ent
    return GRPOLossOutput(
        loss,
        pg,
        kl,
        reduce((ratio != clipped).float()),
        reduce(_k3(log_ratio)),
        ent,
        valid,
        reduce(ratio),
    )


def load_offline_rollouts(path):
    """Merge non-contiguous lines by group_id so callers can batch complete prompt groups."""
    groups = {}
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                groups.setdefault(row["group_id"], []).append(row)
    return list(groups.values())


def _offline_sample(tokenizer, row):
    prompt = _prompt_ids(tokenizer, row["prompt"])
    text = row["completion"]
    ids, mask = [], []
    # Text rollouts may include tool responses; encode segments separately so mask boundaries stay aligned with BPE tokens.
    parts = re.split(r"(<\|tool_response\|>.*?(?:</tool_response>|$))", text, flags=re.S)
    for i, part in enumerate(parts):
        tokens = tokenizer.encode(part)
        ids.extend(tokens)
        mask.extend([1 - i % 2] * len(tokens))
    if not any(mask):
        raise ValueError("Offline rollout has no trainable response tokens")
    return RolloutOutput(prompt, ids, [], mask, text, "offline", len(parts) // 2)


def _pack(samples, device):
    ids, masks, old = [], [], []
    for sample in samples:
        n = len(sample.prompt_ids)
        size = len(sample.response_ids)
        if not n or len(sample.response_mask) != size or not any(sample.response_mask):
            raise ValueError("Each rollout must have a prompt, aligned mask, and trainable response tokens")
        if len(sample.response_logprobs) not in (0, size):
            raise ValueError("response_logprobs length does not match response_ids")
        ids.append(torch.tensor(sample.prompt_ids + sample.response_ids))
        masks.append(torch.tensor([0] * n + sample.response_mask, dtype=torch.bool))
        if sample.response_logprobs:
            old.append(torch.tensor([0.0] * n + sample.response_logprobs))

    def pad(rows):
        return pad_sequence(rows, batch_first=True).to(device)

    if old and len(old) != len(samples):
        raise ValueError("response_logprobs must be provided for all rollouts in a mini-batch or omitted for all")
    return pad(ids), pad(masks), pad(old) if old else None


class GRPOTrainer:
    """verifier_fn(prompt_item, response_text) returns a scalar reward; tool_executor_fn(code) returns tool output."""

    def __init__(
        self,
        model,
        tokenizer,
        optimizer,
        config=GRPOConfig(),
        *,
        sampling: SamplingConfig | None = None,
        group_size=4,
        ngu_config: NGUConfig | None = None,
        verifier_fn=None,
        tool_executor_fn=None,
        max_tool_turns=2,
        ref_model=None,
        autocast_bf16=False,
        max_grad_norm=1.0,
    ):
        self.model, self.tokenizer, self.optimizer = model, tokenizer, optimizer
        self.config, self.sampling = config, sampling or SamplingConfig()
        self.group_size, self.ngu_config = group_size, ngu_config
        self.verifier_fn, self.tool_executor_fn = verifier_fn, tool_executor_fn
        self.max_tool_turns = max_tool_turns
        self.device = next(model.parameters()).device
        self.autocast_bf16, self.max_grad_norm = autocast_bf16, max_grad_norm
        if group_size < 1 or max_grad_norm <= 0 or ref_model is model:
            raise ValueError("Invalid group_size, max_grad_norm, or reference model aliasing")
        self.ref_model = None
        if config.kl_coeff:
            reference = deepcopy(model) if ref_model is None else ref_model
            self.ref_model = reference.requires_grad_(False).eval()
        self.step = 0

    def online_step(self, prompts, verifier_fn=None, *, rng=None):
        """Prompts may be strings, token sequences, or item dicts containing a 'prompt' key."""
        verify = self.verifier_fn if verifier_fn is None else verifier_fn
        if verify is None:
            raise ValueError("Online training requires verifier_fn")
        prompts = list(prompts)

        def draw(items, n):
            outputs = generate_rollouts(
                self.model,
                self.tokenizer,
                [item["prompt"] if isinstance(item, dict) else item for item in items],
                self.sampling,
                num_samples_per_prompt=n,
                tool_executor=self.tool_executor_fn,
                max_tool_turns=self.max_tool_turns,
                autocast_bf16=self.autocast_bf16,
            )
            return [(out, float(verify(items[i // n], out.text))) for i, out in enumerate(outputs)]

        if self.ngu_config is not None:
            batch = collect_ngu_batch(prompts, lambda p, n: draw([p], n), self.ngu_config, rng)
            return self.update(batch.rollouts, batch.rewards, batch.group_ids) | batch.stats
        pairs = draw(prompts, self.group_size)
        return self.update(
            [x for x, _ in pairs],
            [r for _, r in pairs],
            [i // self.group_size for i in range(len(pairs))],
        )

    def offline_step(self, rows):
        """Uses precomputed OpenFrontier advantages when provided; otherwise recomputes them from rewards."""
        if isinstance(rows, (str, Path)):
            rows = [row for group in load_offline_rollouts(rows) for row in group]
        rows = list(rows)
        ids = {}
        advantages = [row["advantage"] for row in rows if row.get("advantage") is not None]
        if advantages and len(advantages) != len(rows):
            raise ValueError("Offline batch must provide advantage for all rows or omit it for all")
        return self.update(
            [_offline_sample(self.tokenizer, row) for row in rows],
            [row["reward"] for row in rows],
            [ids.setdefault(row["group_id"], len(ids)) for row in rows],
            advantages=advantages or None,
        )

    def _policy(self, model, ids, mask):
        with torch.autocast(self.device.type, torch.bfloat16, enabled=self.autocast_bf16):
            return compute_policy_logprobs_and_entropy(model, ids, mask)

    def update(self, rollouts, rewards, group_ids, *, advantages=None):
        c = self.config
        if not rollouts:
            return dict(step=self.step, skipped=True, valid_tokens=0, optimizer_steps=0)
        if not len(rollouts) == len(rewards) == len(group_ids):
            raise ValueError("rollouts, rewards, and group_ids must have equal length")
        rewards = torch.as_tensor(rewards, device=self.device, dtype=torch.float32)
        adv = (
            compute_group_advantages(rewards, group_ids, variant=c.variant)
            if advantages is None
            else torch.as_tensor(advantages, device=self.device, dtype=torch.float32)
        )
        if adv.shape != rewards.shape or not torch.isfinite(torch.stack((adv, rewards))).all():
            raise ValueError("Each rollout must have finite reward and advantage")
        batches = []
        # Offline data lacks behavior log-probs, so snapshot all mini-batches before the first parameter update.
        with torch.no_grad():
            for indices in batched(torch.randperm(len(rollouts)).tolist(), c.mini_batch_size):
                ids, mask, old = _pack([rollouts[i] for i in indices], self.device)
                if old is None:
                    old, _, _ = self._policy(self.model, ids, mask)
                ref = None
                if self.ref_model is not None:
                    ref, _, _ = self._policy(self.ref_model, ids, mask)
                batches.append((ids, mask, old, ref, adv[list(indices)]))

        self.model.train()
        totals = {}
        weight_sum = tokens = 0
        for _ in range(c.ppo_epochs):
            for ids, mask, old, ref, advantages_batch in batches:
                self.optimizer.zero_grad(set_to_none=True)
                cur, entropy, aux = self._policy(self.model, ids, mask)
                out = grpo_loss(
                    cur,
                    old,
                    advantages_batch,
                    mask,
                    ref_logprobs=ref,
                    entropy=entropy,
                    config=c,
                )
                loss = out.loss + c.moe_aux_weight * aux
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite policy loss")
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.max_grad_norm, error_if_nonfinite=True
                )
                self.optimizer.step()
                if self.model.config.use_moe:
                    self.model.step_moe_biases()
                weight = out.valid_tokens if c.loss_agg == "token" else len(ids)
                tokens += out.valid_tokens
                weight_sum += weight
                stats = vars(out) | dict(loss=loss, aux_loss=aux, grad_norm=norm)
                for key, value in stats.items():
                    if key != "valid_tokens":
                        totals[key] = totals.get(key, 0) + value.detach() * weight

        self.step += 1
        means = (torch.stack(list(totals.values())) / weight_sum).tolist()
        return dict(
            zip(totals, means, strict=True),
            step=self.step,
            skipped=False,
            valid_tokens=tokens,
            optimizer_steps=c.ppo_epochs * len(batches),
            mean_reward=rewards.mean().item(),
            mean_advantage=adv.mean().item(),
        )

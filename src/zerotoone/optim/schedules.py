import math

import torch


def step_to_tokens(step, micro_batch_size, grad_accum_steps, seq_len, dp_size=1):
    if step < 0 or min(micro_batch_size, grad_accum_steps, seq_len, dp_size) < 1:
        raise ValueError("Invalid batch or step count")
    return step * micro_batch_size * grad_accum_steps * seq_len * dp_size


def wsd_lr_multiplier(
    step, warmup_steps, stable_steps, decay_steps, *, decay_style="1-sqrt", min_lr_ratio=0.0
):
    if (
        any(type(v) is not int or v < 0 for v in (step, warmup_steps, stable_steps, decay_steps))
        or not 0 <= min_lr_ratio <= 1
        or decay_style not in ("linear", "1-sqrt", "cosine")
    ):
        raise ValueError("Invalid learning rate schedule")
    if step < warmup_steps:
        return step / warmup_steps
    if not decay_steps:
        return 1.0
    t = min(1.0, max(0.0, (step - warmup_steps - stable_steps) / decay_steps))
    tail = {"linear": 1 - t, "1-sqrt": 1 - math.sqrt(t), "cosine": (1 + math.cos(math.pi * t)) / 2}[
        decay_style
    ]
    return min_lr_ratio + (1 - min_lr_ratio) * tail


def cosine_lr_multiplier(step, warmup_steps, total_steps, *, min_lr_ratio=0.1):
    if total_steps <= warmup_steps:
        raise ValueError("Cosine decay requires a positive decay horizon")
    return wsd_lr_multiplier(
        step,
        warmup_steps,
        0,
        total_steps - warmup_steps,
        decay_style="cosine",
        min_lr_ratio=min_lr_ratio,
    )


class LRScheduler:
    def __init__(self, optimizer, config):
        self.optimizer = optimizer
        self.base_lrs = [g["lr"] for g in optimizer.param_groups]
        self.plan = dict(
            warmup_steps=config.warmup_steps,
            stable_steps=config.stable_steps,
            decay_steps=config.decay_steps,
            decay_style=config.decay_style,
            min_lr_ratio=config.min_lr_ratio,
        )
        if config.schedule == "cosine":
            self.plan.update(
                stable_steps=0,
                decay_steps=config.stable_steps + config.decay_steps,
                decay_style="cosine",
            )
        self.steps = 0
        self._apply()

    def _apply(self):
        # Ensure the first update is non-zero and the post-warmup stable phase begins at peak LR.
        factor = wsd_lr_multiplier(
            self.steps + int(self.steps < self.plan["warmup_steps"]), **self.plan
        )
        for group, base in zip(self.optimizer.param_groups, self.base_lrs, strict=True):
            group["lr"] = base * factor

    def step(self):
        self.steps += 1
        self._apply()

    def state_dict(self):
        return dict(base_lrs=self.base_lrs, steps=self.steps, plan=self.plan)

    def load_state_dict(self, state):
        self.base_lrs, self.steps, self.plan = state["base_lrs"], state["steps"], state["plan"]
        self._apply()


@torch.no_grad()
def merge_checkpoints_fp32(state_dicts):
    """Running mean keeps a single FP32 copy of floating-point parameters; non-float buffers come from the first checkpoint."""
    result = None
    for i, state in enumerate(state_dicts, 1):
        if result is None:
            result = {
                k: v.to(dtype=torch.float32 if v.is_floating_point() else v.dtype, copy=True)
                for k, v in state.items()
            }
            continue
        if state.keys() != result.keys():
            raise ValueError("Checkpoint keys mismatch")
        for k, v in state.items():
            if v.shape != result[k].shape or v.is_floating_point() != result[k].is_floating_point():
                raise ValueError(k)
            if v.is_floating_point():
                result[k].lerp_(v.float(), 1 / i)
    if result is None:
        raise ValueError("No checkpoints provided")
    return result

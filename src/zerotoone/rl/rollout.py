"""Batched autoregressive rollout sampling. Sampling may truncate, while PPO always logs raw policy log-probs."""

import math
import re
from collections import deque
from dataclasses import dataclass

import torch

from zerotoone.eval.bpb import _evaluating
from zerotoone.model import KVCache


@dataclass(frozen=True)
class SamplingConfig:
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.95
    min_p: float = 0.0
    greedy: bool = False
    stop_token_ids: tuple[int, ...] = ()

    def __post_init__(self):
        if self.max_new_tokens < 1 or not math.isfinite(self.temperature) or self.temperature < 0:
            raise ValueError("max_new_tokens must be positive and temperature must be finite and non-negative")
        if not 0 < self.top_p <= 1 or not 0 <= self.min_p <= 1:
            raise ValueError("Require 0 < top_p <= 1 and 0 <= min_p <= 1")


@dataclass
class RolloutOutput:
    prompt_ids: list[int]
    response_ids: list[int]
    response_logprobs: list[float]
    response_mask: list[int]
    text: str
    finished_reason: str
    tool_turns: int


def _plain_ids(tokenizer, text):
    if hasattr(tokenizer, "id_to_special"):
        return tokenizer.encode(text, allowed_special="none")
    return tokenizer.encode(text)


def _prompt_ids(tokenizer, prompt):
    if isinstance(prompt, str):
        ids = _plain_ids(tokenizer, prompt)
    elif isinstance(prompt, torch.Tensor):
        ids = prompt.tolist()
    else:
        ids = list(prompt)
    if ids:
        return ids
    if getattr(tokenizer, "bos_id", None) is None:
        raise ValueError("Empty prompt requires a tokenizer BOS token")
    return [tokenizer.bos_id]


def _sample(logits, sampling, vocab_size):
    # Padded vocab rows are excluded from sampling, while log-probs remain normalized over the full lm_head.
    logits = logits.float()
    scores = logits[:, :vocab_size]
    if sampling.greedy or sampling.temperature == 0:
        tokens = scores.argmax(-1, keepdim=True)
    else:
        scores = scores - scores.amax(-1, keepdim=True)
        probs = (scores / sampling.temperature).softmax(-1)
        if sampling.min_p:
            probs = probs.masked_fill(probs < probs.amax(-1, keepdim=True) * sampling.min_p, 0)
        if sampling.top_p < 1:
            probs, order = probs.sort(dim=-1, descending=True)
            # Keep tokens up to the first crossing of top_p over the probability mass remaining after min_p.
            cutoff = sampling.top_p * probs.sum(-1, keepdim=True)
            probs.masked_fill_(probs.cumsum(-1) - probs >= cutoff, 0)
            tokens = order.gather(1, torch.multinomial(probs, 1))
        else:
            tokens = torch.multinomial(probs, 1)
    return tokens, logits.log_softmax(-1).gather(1, tokens).squeeze(1)


_TOOL_END = "</tool_call>"


def _tool_reply(tokenizer, output, executor):
    # BPE may split the closing tag across tokens or merge its end with a trailing newline.
    if not tokenizer.decode(output.response_ids[-len(_TOOL_END) :]).rstrip().endswith(_TOOL_END):
        return []
    body = tokenizer.decode(output.response_ids).rsplit(_TOOL_END, 1)[0]
    code = re.split(r"<\|tool_call\|>|<tool_call>|</tool_response>", body)[-1].strip()
    fence = re.fullmatch(r"```(?:python|py)?\s*(.*?)\s*```", code, re.S)
    result = executor(fence[1] if fence else code)
    return (
        tokenizer.encode("<|tool_response|>")
        + _plain_ids(tokenizer, str(result))
        + tokenizer.encode("</tool_response>")
    )


def _decode(tokenizer, prefixes, sampling, logits, advance, window, tool_executor, max_tool_turns):
    """Shared decoding loop. Tool outputs consume context only; max_new_tokens counts policy-sampled tokens."""
    batch = len(prefixes)
    outputs = [RolloutOutput(p, [], [], [], "", "length", 0) for p in prefixes]
    stop = set(sampling.stop_token_ids)
    if getattr(tokenizer, "eos_id", None) is not None:
        stop.add(tokenizer.eos_id)
    pending = [deque() for _ in prefixes]
    active = list(range(batch))
    sampled = [0] * batch
    # Defer log-prob host reads so each decode step synchronizes only the sampled token IDs.
    logps = logits.new_zeros((batch, sampling.max_new_tokens), dtype=torch.float32)
    while active:
        # Rows pause independently: prefill in blocks when all active rows await tool output, else step token-by-token.
        width = min(len(pending[i]) for i in active)
        if width:
            width = min(width, 512)
            block = [[q.popleft() for _ in range(width)] if q else [0] * width for q in pending]
            logits = advance(torch.tensor(block, device=logits.device))
            continue
        rows = [i for i in active if not pending[i]]
        full = len(rows) == batch
        scores = logits if full else logits[rows]
        tokens, lp = _sample(scores, sampling, getattr(tokenizer, "vocab_size", None))
        if full and min(sampled) == max(sampled):
            logps[:, sampled[0]] = lp
        else:
            logps[rows, [sampled[i] for i in rows]] = lp
        if full:
            next_ids = tokens
        else:
            next_ids = torch.tensor(
                [[q.popleft() if q else 0] for q in pending], device=logits.device
            )
            next_ids[rows] = tokens
        for i, token in zip(rows, tokens.flatten().tolist(), strict=True):
            out = outputs[i]
            out.response_ids.append(token)
            out.response_mask.append(1)
            sampled[i] += 1
            if token in stop:
                out.finished_reason = "stop"
                active.remove(i)
                continue
            remaining = window - len(out.prompt_ids) - len(out.response_ids)
            if sampled[i] == sampling.max_new_tokens or remaining <= 0:
                active.remove(i)
                continue
            if tool_executor is not None and out.tool_turns < max_tool_turns:
                reply = _tool_reply(tokenizer, out, tool_executor)
                if reply:
                    if len(reply) >= remaining:
                        active.remove(i)
                        continue
                    out.tool_turns += 1
                    pending[i].extend(reply)
                    out.response_ids.extend(reply)
                    out.response_mask.extend([0] * len(reply))
        if active:
            logits = advance(next_ids)
    for out, values in zip(outputs, logps.tolist(), strict=True):
        it = iter(values)
        out.response_logprobs = [next(it) if m else 0.0 for m in out.response_mask]
        ids = out.response_ids[:-1] if out.finished_reason == "stop" else out.response_ids
        out.text = tokenizer.decode(ids)
    return outputs


def generate_rollouts(
    model,
    tokenizer,
    prompts,
    sampling: SamplingConfig,
    *,
    num_samples_per_prompt=1,
    tool_executor=None,
    max_tool_turns=0,
    device=None,
    autocast_bf16=False,
) -> list[RolloutOutput]:
    """Return rollouts in prompt-major order. Stop tokens remain in training targets but are stripped from decoded text."""
    if num_samples_per_prompt < 1 or max_tool_turns < 0:
        raise ValueError("num_samples_per_prompt must be positive and max_tool_turns must be non-negative")
    prefixes = [_prompt_ids(tokenizer, p) for p in prompts]
    if not prefixes:
        return []
    window = model.config.max_seq_len
    width = max(map(len, prefixes))
    if width >= window:
        raise ValueError("Prompt fills or exceeds the model context window")
    # Mark left padding as a separate document so local RoPE positions and visible KV match unbatched inference.
    pads = [width - len(p) for p in prefixes]
    budget = window if tool_executor and max_tool_turns else sampling.max_new_tokens
    capacity = min(width + budget, window + max(pads))
    with _evaluating(model, device, autocast_bf16) as device:
        x = torch.tensor([[0] * n + p for n, p in zip(pads, prefixes, strict=True)], device=device)
        docs = None
        if any(pads):
            docs = torch.arange(width, device=device) >= torch.tensor(pads, device=device)[:, None]
            docs = docs.repeat_interleave(num_samples_per_prompt, 0)
        x = x.repeat_interleave(num_samples_per_prompt, 0)
        prefixes = [p for p in prefixes for _ in range(num_samples_per_prompt)]
        dtype = torch.bfloat16 if autocast_bf16 else next(model.parameters()).dtype
        cache = KVCache.from_config(model.config, len(prefixes), capacity, device, dtype)

        def advance(tokens, doc_ids=None):
            kwargs = {"doc_ids": doc_ids} if doc_ids is not None else {}
            logits, _, _ = model(tokens, kv_cache=cache, logits_to_keep=1, **kwargs)
            return logits[:, -1]

        for start in range(0, width, 512):
            sl = slice(start, start + 512)
            logits = advance(x[:, sl], docs[:, sl] if docs is not None else None)
        return _decode(
            tokenizer, prefixes, sampling, logits, advance, window, tool_executor, max_tool_turns
        )

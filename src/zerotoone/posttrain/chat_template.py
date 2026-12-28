"""Shared ChatML template for training and generation. Each target corresponds to the next token."""

import re
from collections.abc import Iterable, Sequence

from ..tokenizer.config import SPECIAL_TOKENS

CHAT_TOKENS = SPECIAL_TOKENS[:11]
BOS, EOS, PAD, START, END, THINK, END_THINK, CALL, END_CALL, RESPONSE, END_RESPONSE = CHAT_TOKENS
IGNORE_INDEX = -100
_TAGS = re.compile("(" + "|".join(map(re.escape, CHAT_TOKENS[5:])) + ")")
_CONTROLS = re.compile("|".join(map(re.escape, SPECIAL_TOKENS)))


def normalize_messages(example: list[dict] | dict) -> list[dict[str, str]]:
    """Accepts both full OpenFrontier conversations and split-column records, preserving whitespace."""
    if isinstance(example, dict):
        if example.get("messages") is not None:
            example = example["messages"]
        else:
            reasoning = example.get("reasoning")
            answer = example.get("solution")
            if not isinstance(answer, str) or (
                reasoning is not None and not isinstance(reasoning, str)
            ):
                raise ValueError("solution and reasoning must be strings")
            if reasoning:
                trace = (
                    reasoning.removeprefix("<think>").removeprefix(THINK).removesuffix(END_THINK)
                )
                answer = f"{THINK}{trace}{END_THINK}\n" + answer
            example = [
                {"role": "user", "content": example["prompt"]},
                {"role": "assistant", "content": answer},
            ]
    if not isinstance(example, list):
        raise ValueError("messages must be a list of message dicts")
    messages = []
    for msg in example:
        role, text = msg["role"], msg["content"]
        if role not in ("system", "user", "assistant", "tool") or not isinstance(text, str):
            raise ValueError("Each message must have a valid role and string content")
        if role == "assistant":
            text = text.replace("<think>", THINK)
        elif role == "tool":
            if text.startswith(RESPONSE) and text.endswith(END_RESPONSE):
                text = text[len(RESPONSE) : -len(END_RESPONSE)]
            text = RESPONSE + _escape_controls(text) + END_RESPONSE
        else:
            text = _escape_controls(text)
        messages.append({"role": role, "content": text})
    return messages


def _escape_controls(text):
    # Generation prompts are re-tokenized as raw text, so input text must not forge role or tool boundaries.
    return _CONTROLS.sub(lambda m: "&lt;" + m[0][1:], text)


def _segments(messages, supervise_from=0):
    yield BOS, False
    for i, msg in enumerate(normalize_messages(messages)):
        role, text = msg["role"], msg["content"]
        yield START, False
        yield role + "\n", False
        assistant = role == "assistant" and i >= supervise_from
        depth = 0
        for part in _TAGS.split(text) if role in ("assistant", "tool") else [text]:
            if part:
                if part not in CHAT_TOKENS[5:] and role == "assistant":
                    part = _escape_controls(part)
                depth += part == RESPONSE
                yield part, assistant and not depth and part != END_RESPONSE
                if part == END_RESPONSE and depth:
                    depth -= 1
        yield END, assistant
        yield "\n", False


def build_generation_prompt(messages, add_generation_prompt=True, enable_think=True) -> str:
    """Return a prompt string ready for continuation; stops at the assistant header when thinking is disabled."""
    text = "".join(part for part, _ in _segments(messages))
    if add_generation_prompt:
        text += START + "assistant\n" + (THINK if enable_think else "")
    return text


def encode_sft_example(example, tokenizer, *, supervise_from=0) -> tuple[list[int], list[int]]:
    """Label tokens before shifting left. Preference pairs use supervise_from to mask shared assistant turns."""
    specials = tokenizer.special_tokens
    ids, targets = [], []
    for part, supervised in _segments(example, supervise_from):
        tokens = (
            [specials[part]]
            if part in CHAT_TOKENS
            else tokenizer.encode(part, allowed_special="none")
        )
        ids.extend(tokens)
        targets.extend(tokens if supervised else [IGNORE_INDEX] * len(tokens))
    return ids, targets[1:] + [IGNORE_INDEX]


def _packed_rows(examples: Iterable, max_seq_len: int | None, pack: bool):
    """Pack each conversation once without splitting documents across rows; pad lazily per micro-batch."""
    import torch

    row, used = [], 0
    for x, y in examples:
        if not len(x) or len(x) != len(y) or (max_seq_len is not None and len(x) > max_seq_len):
            raise ValueError("Invalid conversation length, target alignment, or packing window")
        if row and (not pack or (max_seq_len is not None and used + len(x) > max_seq_len)):
            yield torch.cat(row, dim=1)
            row, used = [], 0
        doc = torch.empty((3, len(x)), dtype=torch.int32)
        doc[0] = torch.as_tensor(x)
        doc[1] = torch.as_tensor(y)
        doc[1, -1] = IGNORE_INDEX
        doc[2].fill_(len(row))
        row.append(doc)
        used += len(x)
    if row:
        yield torch.cat(row, dim=1)


def _pad_rows(rows: Sequence, width: int | None, pad_id: int):
    import torch

    if not rows:
        raise ValueError("No conversations to pack")
    width = width or max(row.size(1) for row in rows)
    x = torch.full((len(rows), width), pad_id, dtype=torch.long)
    y = torch.full_like(x, IGNORE_INDEX)
    docs = torch.full_like(x, -1, dtype=torch.int32)
    for i, row in enumerate(rows):
        n = row.size(1)
        x[i, :n], y[i, :n], docs[i, :n] = row
    return x, y, docs


def pack_sft_examples(examples: Iterable, max_seq_len: int, pad_id: int = 2):
    """Pack encoded (input_ids, target_ids) pairs into three [B, T] tensors."""
    return _pad_rows(list(_packed_rows(examples, max_seq_len, True)), max_seq_len, pad_id)

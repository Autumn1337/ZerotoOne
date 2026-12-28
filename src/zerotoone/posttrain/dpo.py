"""Pairwise preference training. DPO caches frozen reference scores before step 1; SimPO uses only the active policy."""

import math
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.checkpoint import checkpoint

from ..optim import LRScheduler, ZClip, build_optimizers, clip_grad_norm
from ..train import TrainConfig
from ..train.activation import apply_activation_checkpointing, apply_regional_compile
from ..train.cursor import TopologySafeCursor, batch_fingerprint, combine_fingerprints
from ..train.parallel import setup_parallel, sync_context
from .chat_template import IGNORE_INDEX, encode_sft_example, normalize_messages
from .sft import evaluating, evaluation_batches, read_jsonl


@dataclass(frozen=True)
class PreferenceConfig:
    method: str = "dpo"
    beta: float = 0.1
    gamma_margin: float = 0.0
    sft_loss_weight: float = 0.0
    chunk_size: int = 1024
    max_seq_len: int | None = 4096
    seed: int = 42
    shuffle: bool = True

    def __post_init__(self):
        if self.method not in ("dpo", "simpo"):
            raise ValueError("method must be 'dpo' or 'simpo'")
        if self.chunk_size < 1 or (self.max_seq_len is not None and self.max_seq_len < 1):
            raise ValueError("chunk_size and max_seq_len must be positive")
        values = self.beta, self.gamma_margin, self.sft_loss_weight
        if self.beta == 0 or not all(math.isfinite(v) and v >= 0 for v in values):
            raise ValueError("Invalid beta, gamma_margin, or sft_loss_weight")


@dataclass(frozen=True)
class PreferenceExample:
    chosen: list[dict]
    rejected: list[dict]
    ref_chosen: float | None = None
    ref_rejected: float | None = None

    @classmethod
    def from_dict(cls, row):
        prompt = row.get("prompt", [])
        if isinstance(prompt, str):
            prompt = [dict(role="user", content=prompt)]

        def messages(value):
            if isinstance(value, str):
                value = [dict(role="assistant", content=value)]
            if value and value[0]["role"] == "assistant":
                value = prompt + value
            return normalize_messages(value)

        def ref(key):
            value = row.get(f"ref_{key}", row.get(f"ref_{key}_logp", row.get(f"ref_{key}_logps")))
            return float(value) if value is not None else None

        return cls(
            messages(row["chosen"]), messages(row["rejected"]), ref("chosen"), ref("rejected")
        )

    def encode(self, tokenizer):
        # Full TRL conversations may share prior turns; length normalization and NLL apply only after divergence.
        start = 0
        while start < min(len(self.chosen), len(self.rejected)):
            if self.chosen[start] != self.rejected[start]:
                break
            start += 1
        pair = self.chosen, self.rejected
        if any(len(msgs) <= start or msgs[start]["role"] != "assistant" for msgs in pair):
            raise ValueError("Preference pairs must diverge at an assistant turn after a shared prompt")
        return tuple(encode_sft_example(msgs, tokenizer, supervise_from=start) for msgs in pair)


def load_preferences_jsonl(path, *, seed=None):
    for row in read_jsonl(path, seed):
        if not row.get("is_infra_error", False):
            yield PreferenceExample.from_dict(row)


class PreferenceDataset:
    def __init__(self, path, tokenizer, config: PreferenceConfig = PreferenceConfig()):
        self.config, self.pad_id = config, tokenizer.pad_id
        self.pairs = []
        refs = []
        self.filtered = 0
        for example in load_preferences_jsonl(path, seed=config.seed if config.shuffle else None):
            pair = example.encode(tokenizer)
            if config.max_seq_len and any(len(x) > config.max_seq_len for x, _ in pair):
                # Truncation could erase the divergence point and invalidate precomputed reference scores.
                self.filtered += 1
                continue
            self.pairs.append(tuple(torch.tensor(side, dtype=torch.int32) for side in pair))
            refs.append((example.ref_chosen, example.ref_rejected))
        if not self.pairs:
            raise ValueError(f"No valid preference pairs in {path}")
        self.refs = None
        if config.method == "dpo" and any(v is not None for pair in refs for v in pair):
            if not all(v is not None and math.isfinite(v) for pair in refs for v in pair):
                raise ValueError("Precomputed reference scores must be finite pairs covering all examples")
            self.refs = torch.tensor(refs, dtype=torch.float32)

    def __len__(self):
        return len(self.pairs)

    def batch(self, indices, device="cpu"):
        indices = list(indices)
        sides = [self.pairs[i][side] for side in (0, 1) for i in indices]
        x, y = (
            pad_sequence([row[j] for row in sides], batch_first=True, padding_value=pad).to(
                device=device, dtype=torch.long
            )
            for j, pad in enumerate((self.pad_id, IGNORE_INDEX))
        )
        batch = dict(input_ids=x, target_ids=y, sample_ids=torch.tensor(indices))
        if self.refs is not None:
            batch["ref_chosen"], batch["ref_rejected"] = self.refs[indices].to(device).unbind(1)
        return batch


def compute_sequence_logprobs(model, input_ids, target_ids, doc_ids=None, chunk_size=1024):
    """Return [B] summed conditional log-probs, recomputing projection chunks on backward to save softmax memory."""
    if chunk_size < 1 or input_ids.ndim != 2 or input_ids.shape != target_ids.shape:
        raise ValueError("input_ids and target_ids must share shape [B, T], and chunk_size must be positive")
    hidden, _, _ = model.forward_hidden(input_ids, doc_ids=doc_ids)
    valid = target_ids != IGNORE_INDEX
    h, labels = hidden[valid], target_ids[valid].long()

    def score(x, y):
        logits = model.lm_head(x)
        if logits.dtype in (torch.bfloat16, torch.float16):
            logits = logits.float()
        return F.log_softmax(logits, dim=-1).gather(1, y[:, None]).squeeze(1)

    parts = []
    for x, y in zip(h.split(chunk_size), labels.split(chunk_size), strict=True):
        if torch.is_grad_enabled():
            parts.append(checkpoint(score, x, y, use_reentrant=False, preserve_rng_state=False))
        else:
            parts.append(score(x, y))
    scores = torch.cat(parts)
    return scores.new_zeros(valid.shape).masked_scatter_(valid, scores).sum(dim=1)


def preference_loss(
    chosen,
    rejected,
    chosen_lengths,
    rejected_lengths,
    config,
    *,
    ref_chosen=None,
    ref_rejected=None,
):
    """Expects summed response log-probs. SFT anchor normalizes per response length before averaging over pairs."""
    if (
        chosen.ndim != 1
        or not chosen.numel()
        or any(x.shape != chosen.shape for x in (rejected, chosen_lengths, rejected_lengths))
    ):
        raise ValueError("Scores and lengths must be non-empty 1D tensors of equal shape")
    if ((chosen_lengths <= 0) | (rejected_lengths <= 0)).any():
        raise ValueError("Each response must have at least one supervised target token")
    avg_chosen = chosen / chosen_lengths
    if config.method == "dpo":
        if ref_chosen is None or ref_rejected is None:
            raise ValueError("DPO requires a frozen reference model or precomputed reference scores")
        if ref_chosen.shape != chosen.shape or ref_rejected.shape != chosen.shape:
            raise ValueError("Reference scores do not match the number of preference pairs")
        positive = chosen - ref_chosen.detach()
        negative = rejected - ref_rejected.detach()
        offset = 0.0
    else:
        positive, negative = avg_chosen, rejected / rejected_lengths
        offset = config.gamma_margin
    delta = positive - negative
    logits = config.beta * (delta - offset)
    nll = -avg_chosen.mean()
    margin = config.beta * delta.detach()
    return dict(
        loss=-F.logsigmoid(logits).mean() + config.sft_loss_weight * nll,
        chosen_reward=config.beta * positive.detach().mean(),
        rejected_reward=config.beta * negative.detach().mean(),
        reward_margin=margin.mean(),
        reward_acc=(margin > 0).float().mean(),
        chosen_nll=nll.detach(),
    )


class _PreferenceLM(nn.Module):
    """Keep lm_head projection inside the FSDP root forward while preserving TrainLM checkpoint keys."""

    def __init__(self, model, config):
        super().__init__()
        self.model, self.config = model, config

    def forward(self, x, y, docs, chunk_size):
        if self.config.regional_compile:
            for block in self.model.layers:
                if hasattr(block.mixer, "rope"):
                    block.mixer.rope.prepare_cache(x.device, x.size(1))
        with torch.autocast(x.device.type, torch.bfloat16, enabled=self.config.precision == "bf16"):
            return compute_sequence_logprobs(self.model, x, y, docs, chunk_size)


def _scores(model, batch, config):
    args = batch["input_ids"], batch["target_ids"], batch.get("doc_ids"), config.chunk_size
    if hasattr(model, "forward_hidden"):
        return compute_sequence_logprobs(model, *args)
    return model(*args)


def compute_preference_loss(model, batch, config: PreferenceConfig, reference_model=None):
    """First half of micro-batch is chosen, second half is rejected. SimPO never calls the reference model."""
    refs = batch.get("ref_chosen"), batch.get("ref_rejected")
    if config.method == "dpo" and all(v is None for v in refs) and reference_model is not None:
        with evaluating(reference_model):
            refs = _scores(reference_model, batch, config).chunk(2)
    lengths = (batch["target_ids"] != IGNORE_INDEX).sum(1)
    if not len(lengths) or len(lengths) % 2:
        raise ValueError("Preference micro-batch must contain an even, non-zero number of sequences")
    chosen, rejected = _scores(model, batch, config).chunk(2)
    return preference_loss(
        chosen, rejected, *lengths.chunk(2), config, ref_chosen=refs[0], ref_rejected=refs[1]
    )


class PreferenceTrainer:
    """Reduces loss per preference pair while reusing pretraining parallelism, optimizers, cursor, and checkpoints."""

    def __init__(self, model, config: TrainConfig, preference: PreferenceConfig):
        c = self.config = config
        self.preference, self.model = preference, model
        self.device = next(model.parameters()).device
        apply_activation_checkpointing(model, c.checkpointing)
        if c.regional_compile:
            apply_regional_compile(model)
        self.train_model = setup_parallel(_PreferenceLM(model, c), c)
        self.dp_size = 1 if c.parallelism == "single" else dist.get_world_size()
        self.optimizer = build_optimizers(model, model.config, c)
        self.scheduler = LRScheduler(self.optimizer, c)
        self.zclip = (
            ZClip(c.zclip_alpha, c.zclip_z_thresh, c.zclip_warmup_steps, c.max_norm)
            if c.mode == "zclip"
            else None
        )
        self.cursor = TopologySafeCursor(
            preference.seed, c.seq_len, stage=c.stage, manifest_hash=c.dataset_manifest_hash
        )
        self.step = self.valid_tokens = 0
        self.parent_checkpoint_path = self.parent_checkpoint_hash = self.batch_fingerprint = None

    def cache_reference(self, dataset):
        """Score the frozen initial policy before updates, all-reducing only two floats per pair across ranks."""
        if self.preference.method == "simpo" or dataset.refs is not None:
            return
        if self.step:
            raise ValueError("Reference scores can only be cached from the initial policy at step 0")
        scores = torch.zeros((len(dataset), 2), device=self.device)
        with evaluating(self.train_model):
            for ids, batch in evaluation_batches(self, dataset):
                values = _scores(self.train_model, batch, self.preference)
                if ids:
                    scores[ids] = values.view(2, -1).T
        if self.dp_size > 1:
            dist.all_reduce(scores)
        if not scores.isfinite().all():
            raise FloatingPointError("Non-finite reference scores")
        dataset.refs = scores.cpu()

    def _metrics(self, batches, *, training):
        totals = None
        count = tokens = 0
        for i, (n, batch) in enumerate(batches):
            last = i + 1 == self.config.grad_accum_steps
            with sync_context(
                self.train_model,
                last or not training,
                reshard_after_forward=self.config.fsdp_reshard_after_forward,
            ):
                values = compute_preference_loss(self.train_model, batch, self.preference)
                if training:
                    values["loss"].div(self.config.grad_accum_steps).backward()
            if totals is None:
                totals = torch.zeros(len(values) + 2, device=self.device, dtype=torch.float64)
            if n:
                totals[:-2] += torch.stack(list(values.values())).detach() * n
                tokens += (batch["target_ids"] != IGNORE_INDEX).sum()
                count += n
        totals[-2], totals[-1] = count, tokens
        if self.dp_size > 1:
            dist.all_reduce(totals)
        *sums, count, tokens = totals.tolist()
        metrics = {key: value / count for key, value in zip(values, sums, strict=True)}
        return metrics, int(count), int(tokens)

    def validate(self, dataset):
        with evaluating(self.train_model):
            batches = ((len(ids), b) for ids, b in evaluation_batches(self, dataset))
            metrics, _, _ = self._metrics(batches, training=False)
        return {"val_" + key: value for key, value in metrics.items()}

    def train_step(self, batches):
        c = self.config
        batches = list(batches)
        if len(batches) != c.grad_accum_steps or any(
            len(b["input_ids"]) != 2 * c.micro_batch_size for b in batches
        ):
            raise ValueError("Number of preference pairs does not match micro-batch configuration")
        self.optimizer.zero_grad(set_to_none=True)
        metrics, count, tokens = self._metrics(
            ((c.micro_batch_size, b) for b in batches), training=True
        )
        clip = clip_grad_norm(
            self.model.parameters(),
            self.zclip or c.max_norm,
            dp_group=False if self.dp_size == 1 else None,
        )
        if not clip.all_finite or not math.isfinite(metrics["loss"]):
            raise FloatingPointError("Non-finite preference loss or gradients")
        lr = self.optimizer.param_groups[-1]["lr"]
        self.optimizer.step()
        self.scheduler.step()
        self.step += 1
        self.valid_tokens += tokens
        self.cursor.global_sample_offset += count
        self.batch_fingerprint = combine_fingerprints(
            batch_fingerprint(
                b["input_ids"], b["target_ids"], b.get("doc_ids"), b.get("sample_ids")
            )
            for b in batches
        )
        if self.dp_size > 1:
            gathered = [None] * self.dp_size
            dist.all_gather_object(gathered, self.batch_fingerprint)
            self.batch_fingerprint = combine_fingerprints(gathered)
        return dict(
            metrics,
            step=self.step,
            skipped=False,
            lr=lr,
            grad_norm=float(clip.global_norm),
            valid_tokens=tokens,
            cumulative_valid_tokens=self.valid_tokens,
        )

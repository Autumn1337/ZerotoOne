from time import perf_counter

import torch
import torch.distributed as dist

from ..kernels.attention import build_block_masks
from ..kernels.dispatch import capabilities
from ..model.moe import DeepSeekMoE
from ..optim import LRScheduler, ZClip, build_optimizers, clip_grad_norm
from .activation import apply_activation_checkpointing, apply_regional_compile
from .config import TrainConfig
from .cursor import TopologySafeCursor, batch_fingerprint, combine_fingerprints
from .metrics import batch_flops, bits_per_byte, moe_health, throughput
from .model_adapter import TrainLM
from .parallel import setup_parallel, sync_context


def _batch(batch):
    if isinstance(batch, dict):
        return batch
    if isinstance(batch, tuple):
        return dict(zip(("input_ids", "target_ids", "doc_ids"), batch, strict=False))
    return vars(batch)


class Trainer:
    def __init__(self, model, config=None, cursor=None):
        c = self.config = config or TrainConfig()
        self.model = model
        self.device = next(model.parameters()).device
        # Pre-populate the device capability cache to avoid importlib/CUDA property graph breaks inside torch.compile + SAC.
        capabilities(self.device)
        # Wrap inner non-reentrant SAC before outer regional compile so FlexAttention and recompute stay in one graph.
        apply_activation_checkpointing(model, c.checkpointing)
        if c.regional_compile:
            apply_regional_compile(model)
        self.train_model = setup_parallel(TrainLM(model, c), c)
        self.dp_size = 1 if c.parallelism == "single" else dist.get_world_size()
        self.optimizer = build_optimizers(model, model.config, c)
        self.scheduler = LRScheduler(self.optimizer, c)
        self.zclip = (
            ZClip(c.zclip_alpha, c.zclip_z_thresh, c.zclip_warmup_steps, c.max_norm)
            if c.mode == "zclip"
            else None
        )
        self.cursor = cursor or TopologySafeCursor(
            c.seed if c.dataset_seed is None else c.dataset_seed,
            c.seq_len,
            stage=c.stage,
            manifest_hash=c.dataset_manifest_hash,
        )
        self.parent_checkpoint_path: str | None = None
        self.parent_checkpoint_hash: str | None = None
        self.step = self.valid_tokens = 0
        self.batch_fingerprint = None
        self.experts = [block.ffn for block in model.layers if isinstance(block.ffn, DeepSeekMoE)]

    def _reduce(self, x, op=dist.ReduceOp.SUM):
        if self.dp_size > 1:
            dist.all_reduce(x, op=op)
        return x

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elif self.device.type == "mps":
            torch.mps.synchronize()

    def train_step(self, batches, *, cursor_after_batch=None):
        c = self.config
        batches = [_batch(b) for b in batches]
        if len(batches) != c.grad_accum_steps:
            raise ValueError("Micro-batch count does not match grad_accum_steps")
        self._sync()
        start = perf_counter()
        self.optimizer.zero_grad(set_to_none=True)
        counts = torch.zeros(
            len(self.experts), self.model.config.n_routed_experts, device=self.device
        )
        totals = torch.zeros(2, dtype=torch.long, device=self.device)
        for batch in batches:
            totals[0] += (batch["target_ids"] != -100).sum()
            totals[1] += len(batch["input_ids"])
        valid, sequences = self._reduce(totals).tolist()

        def commit_cursor():
            if cursor_after_batch is None:
                self.cursor.global_sample_offset += sequences
            else:
                self.cursor.load_state_dict(
                    cursor_after_batch.state_dict()
                    if isinstance(cursor_after_batch, TopologySafeCursor)
                    else cursor_after_batch
                )
            fingerprints = []
            for batch in batches:
                layout = batch.get("packed_layout", batch.get("layout"))
                fingerprints.append(
                    batch_fingerprint(
                        batch["input_ids"],
                        batch["target_ids"],
                        layout.doc_ids if layout else batch.get("doc_ids"),
                        batch.get("sample_ids"),
                    )
                )
            local = combine_fingerprints(fingerprints)
            if self.dp_size > 1 and dist.is_initialized():
                gathered = [None] * self.dp_size
                dist.all_gather_object(gathered, local)
                self.batch_fingerprint = combine_fingerprints(gathered)
            else:
                self.batch_fingerprint = local

        if valid == 0:
            commit_cursor()
            return dict(step=self.step, skipped=True, reason="zero_valid_tokens")
        stats = torch.zeros(4, device=self.device)
        detailed = c.telemetry_every and (self.step + 1) % c.telemetry_every == 0
        samples = []
        for i, batch in enumerate(batches):
            x, y = batch["input_ids"], batch["target_ids"]
            layout = batch.get("packed_layout", batch.get("layout"))
            docs = layout.doc_ids if layout else batch.get("doc_ids")
            masks = build_block_masks(
                docs,
                self.model.config.sliding_window,
                input_ids=x,
                packed_layout=layout,
                backend=c.attention_backend,
            )
            if detailed and i == 0:
                masks.samples = samples
            with sync_context(
                self.train_model,
                i + 1 == len(batches),
                reshard_after_forward=c.fsdp_reshard_after_forward,
            ):
                out = self.train_model(x, y, docs, layout, masks)
                # DP averages gradients by default; denominator is window-global, so ranks with zero local targets must still run backward.
                loss = (out.ce_sum + out.z_sum) * (self.dp_size / valid) + out.aux_sum * (
                    self.dp_size / sequences
                )
                loss.backward()
            counts += out.expert_counts_gpu
            stats += torch.stack(
                [out.ce_sum, out.z_sum, out.aux_sum, out.log_z_mean * out.valid_tokens]
            ).detach()
        clip = clip_grad_norm(
            self.model.parameters(),
            self.zclip or c.max_norm,
            dp_group=False if c.parallelism == "single" else None,
        )
        if not clip.all_finite:
            commit_cursor()
            return dict(step=self.step, skipped=True, reason="nonfinite")
        before = self.optimizer.snapshot() if detailed else None
        self._sync()
        t = perf_counter()
        lrs = [g["lr"] for g in self.optimizer.param_groups]
        self.optimizer.step()
        self._sync()
        opt_seconds = perf_counter() - t
        if self.experts:
            gamma = (
                0.0
                if c.moe_bias_freeze_step is not None and self.step >= c.moe_bias_freeze_step
                else c.moe_bias_gamma
            )
            self.model.step_moe_biases(gamma, self._reduce(counts))
        self.scheduler.step()
        self.step += 1
        self.valid_tokens += valid
        commit_cursor()
        self._sync()
        seconds = perf_counter() - start
        ce, z, aux, lz = self._reduce(stats).tolist()
        metrics = dict(
            step=self.step,
            skipped=False,
            valid_tokens=valid,
            cumulative_valid_tokens=self.valid_tokens,
            lr=lrs[-1],
            muon_lr=lrs[0] if self.optimizer.muon else None,
            grad_norm=float(clip.global_norm),
            clip_coef=clip.clip_coef,
            ce=ce / valid,
            z=z / valid,
            aux=aux / sequences,
            loss=(ce + z) / valid + aux / sequences,
            log_z_mean=lz / valid,
            seconds=seconds,
        )
        local = [
            sum(b["input_ids"].numel() for b in batches),
            sum(batch_flops(self.model.config, b) for b in batches),
            sum(b.get("utf8_byte_count", 0) for b in batches),
        ]
        tokens, flops, nbytes = self._reduce(
            torch.tensor(local, dtype=torch.long, device=self.device)
        ).tolist()
        metrics.update(
            throughput(
                tokens, valid, flops, seconds, opt_seconds, self.dp_size, c.peak_tflops, self.device
            )
        )
        if nbytes:
            metrics["bpb"] = bits_per_byte(ce, nbytes)
        if self.experts:
            metrics.update(moe_health(counts, torch.stack([m.expert_bias for m in self.experts])))
        if detailed:
            metrics.update(self.optimizer.compute_update_rms_stats(before))
            if samples:
                metrics["sampled_max_attn_logit"] = float(
                    self._reduce(torch.stack(samples).max(), dist.ReduceOp.MAX)
                )
        return metrics

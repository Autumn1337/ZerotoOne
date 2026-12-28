"""Publish checkpoint directories only after all shards hit disk; reads and pruning recognize only COMMITTED."""

import json
import os
import random
import shutil
import warnings
from contextlib import nullcontext
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
import torch.distributed as dist

from ..optim.orthogonal import POLAR_COEFFICIENTS

# Forking constrains only weight structure; window, RoPE settings, and loss coeffs come from the new stage.
_STRUCTURE_KEYS = (
    "d_model",
    "n_layers",
    "n_heads",
    "n_kv_heads",
    "head_dim",
    "d_ff",
    "vocab_size",
    "attn_type",
    "ffn_type",
    "use_moe",
    "n_routed_experts",
    "n_active_experts",
    "d_ff_expert",
    "d_ff_shared",
    "n_dense_first_layers",
    "tie_word_embeddings",
    "gate_granularity",
    "local_global_ratio",
    "norm_placement",
    "qk_norm",
    "use_value_residual",
    "mla_d_c_kv",
    "mla_d_nope",
    "mla_d_rope",
    "mla_d_v",
    "mtp_depth",
)


def _rng():
    return dict(
        python=random.getstate(),
        numpy=np.random.get_state(),
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
    )


def _restore(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state(state["cuda"])


def _json(path, obj):
    temp = path.with_suffix(".json." + uuid4().hex)
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str))
    os.replace(temp, path)


def _dcp(trainer, path, load, process_group=None, *, load_optimizer=True):
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import (
        get_model_state_dict,
        get_state_dict,
        set_model_state_dict,
        set_state_dict,
    )

    model = trainer.train_model
    no_dist = trainer.config.parallelism == "single" or not dist.is_initialized()

    def _dcp_ctx():
        if not no_dist:
            return nullcontext()
        ctx = warnings.catch_warnings()
        return ctx

    if load and not load_optimizer:
        state = {"model": get_model_state_dict(model)}
        with _dcp_ctx():
            if no_dist:
                warnings.filterwarnings(
                    "ignore",
                    message=r"torch\.distributed is disabled, unavailable or uninitialized.*",
                    category=UserWarning,
                )
            dcp.load(state, checkpoint_id=path, process_group=process_group, no_dist=no_dist)
        set_model_state_dict(model, state["model"])
        return
    optim = trainer.optimizer.optimizers
    if trainer.optimizer.muon:
        trainer.optimizer.muon.init_state()
    ms, osd = get_state_dict(model, optim)
    state = {"model": ms, "optim": osd}
    with _dcp_ctx():
        if no_dist:
            warnings.filterwarnings(
                "ignore",
                message=r"torch\.distributed is disabled, unavailable or uninitialized.*",
                category=UserWarning,
            )
        if load:
            dcp.load(state, checkpoint_id=path, process_group=process_group, no_dist=no_dist)
        else:
            dcp.save(state, checkpoint_id=path, process_group=process_group, no_dist=no_dist)
    if load:
        set_state_dict(
            model, optim, model_state_dict=state["model"], optim_state_dict=state["optim"]
        )


def _manifest(path, trainer, *, fork, load_optimizer):
    if not (path / "COMMITTED").is_file():
        raise ValueError("Checkpoint is not committed")
    raw = (path / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    saved = manifest["model"]
    current = trainer.model.config.to_dict()
    checks = ["tokenizer_sha256"]
    if fork:
        for key in _STRUCTURE_KEYS:
            if saved.get(key) != current[key]:
                raise ValueError(f"Model structure mismatch: {key}")
    else:
        # Legacy configs omit original_max_position_embeddings, defaulting to max_seq_len.
        if {"original_max_position_embeddings": None, **saved} != current:
            raise ValueError("Model config mismatch")
        checks.extend(("dataset_manifest_hash", "recipe_hash", "stage", "planner_version"))
    for key in checks:
        before, after = manifest.get(key), getattr(trainer.config, key)
        if before is not None and after is not None and before != after:
            raise ValueError(f"{key} mismatch")
    if load_optimizer:
        for key in ("optimizer", "mode", "muon_router", "muon_gate"):
            if manifest["config"].get(key) != getattr(trainer.config, key):
                raise ValueError(f"Optimizer mismatch: {key}")
    return manifest, raw


def _read(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def _load_weights(trainer, path, manifest, process_group, *, load_optimizer=True):
    if manifest["dcp"]:
        _dcp(trainer, path / "dcp", True, process_group, load_optimizer=load_optimizer)
    else:
        weights = _read(path / "weights.pt")
        trainer.model.load_state_dict(weights["model"])
        if load_optimizer:
            trainer.optimizer.load_state_dict(weights["optim"])


class CheckpointManager:
    def __init__(self, output_dir, keep_last=2, keep_stable_anchor=True):
        self.root = Path(output_dir)
        self.keep_last = keep_last
        self.keep_stable_anchor = keep_stable_anchor
        if keep_last < 1:
            raise ValueError("keep_last must be at least 1")

    def _commits(self):
        return sorted(
            (p for p in self.root.glob("step_*") if (p / "COMMITTED").is_file()),
            key=lambda p: int(p.name[5:]),
        )

    def latest(self):
        pointer = self.root / "latest.json"
        if pointer.exists():
            path = self.root / json.loads(pointer.read_text())["path"]
            if (path / "COMMITTED").is_file():
                return path
        paths = self._commits()
        if not paths:
            raise FileNotFoundError("No committed checkpoints found")
        return paths[-1]

    def save(self, trainer, *, best=False, stable_anchor=False, use_dcp=False):
        t = trainer
        distributed = t.config.parallelism != "single"
        rank = dist.get_rank() if distributed else 0
        use_dcp = use_dcp or distributed
        dest = self.root / f"step_{t.step:08d}"
        shared = [uuid4().hex]
        if distributed:
            dist.broadcast_object_list(shared, src=0)
        tmp = self.root / f".{dest.name}.{shared[0]}.tmp"
        if (dest / "COMMITTED").exists():
            raise FileExistsError(dest)
        tmp.mkdir(parents=True, exist_ok=True)
        torch.save(dict(rng=_rng(), fingerprint=t.batch_fingerprint), tmp / f"rank_{rank}.pt")
        if use_dcp:
            _dcp(t, tmp / "dcp", False)
        elif not rank:
            torch.save(
                dict(model=t.model.state_dict(), optim=t.optimizer.state_dict()), tmp / "weights.pt"
            )
        if distributed:
            dist.barrier()
        error = [None]
        if rank == 0:
            try:
                torch.save(
                    dict(
                        scheduler=t.scheduler.state_dict(),
                        zclip=t.zclip.state_dict() if t.zclip else None,
                        cursor=t.cursor.state_dict(),
                        valid_tokens=t.valid_tokens,
                    ),
                    tmp / "trainer.pt",
                )
                required = [tmp / f"rank_{r}.pt" for r in range(t.dp_size)] + [
                    tmp / "trainer.pt",
                    tmp / "dcp" / ".metadata" if use_dcp else tmp / "weights.pt",
                ]
                if use_dcp:
                    shards = list((tmp / "dcp").glob("*.distcp"))
                    if not shards:
                        raise OSError("Missing DCP data shards")
                    required.extend(shards)
                if any(not p.stat().st_size for p in required):
                    raise OSError("Incomplete checkpoint")
                manifest = dict(
                    step=t.step,
                    world_size=t.dp_size,
                    dcp=use_dcp,
                    config=asdict(t.config),
                    model=t.model.config.to_dict(),
                    torch=torch.__version__,
                    cuda=torch.version.cuda,
                    polar_coefficients=POLAR_COEFFICIENTS[: t.config.ns_steps],
                    batch_fingerprint=t.batch_fingerprint,
                    stage=t.config.stage,
                    tokenizer_sha256=t.config.tokenizer_sha256,
                    dataset_manifest_hash=t.config.dataset_manifest_hash,
                    recipe_hash=t.config.recipe_hash,
                    planner_version=t.config.planner_version,
                    parent_checkpoint_path=t.parent_checkpoint_path,
                    parent_checkpoint_hash=t.parent_checkpoint_hash,
                    best=best,
                    stable_anchor=stable_anchor,
                )
                if dest.exists():
                    dest.rename(self.root / f".{dest.name}.{uuid4().hex}.tmp")
                tmp.rename(dest)
                _json(dest / "manifest.json", manifest)
                (dest / "COMMITTED").touch()
                _json(self.root / "latest.json", {"path": dest.name})
                commits = self._commits()
                keep = set(commits[-self.keep_last :]) | {dest}
                for key in ["best", "stable_anchor"] if self.keep_stable_anchor else ["best"]:
                    for p in reversed(commits):
                        if json.loads((p / "manifest.json").read_text())[key]:
                            keep.add(p)
                            break
                for p in commits:
                    if p not in keep:
                        shutil.rmtree(p)
            except Exception as exc:
                error[0] = repr(exc)
        if distributed:
            dist.broadcast_object_list(error, src=0)
        if error[0]:
            raise OSError(error[0])
        return dest

    def load(self, trainer, path=None, *, process_group=None):
        t = trainer
        path = self.latest() if path is None else Path(path)
        manifest, _ = _manifest(path, t, fork=False, load_optimizer=True)
        state = _read(path / "trainer.pt")
        t.cursor.load_state_dict(state["cursor"])
        _load_weights(t, path, manifest, process_group)
        t.scheduler.load_state_dict(state["scheduler"])
        if t.zclip:
            t.zclip.load_state_dict(state["zclip"])
        t.step, t.valid_tokens = manifest["step"], state["valid_tokens"]
        t.parent_checkpoint_path = manifest.get("parent_checkpoint_path")
        t.parent_checkpoint_hash = manifest.get("parent_checkpoint_hash")
        rank = 0 if t.config.parallelism == "single" else dist.get_rank()
        local = _read(path / f"rank_{rank % manifest['world_size']}.pt")
        t.batch_fingerprint = local["fingerprint"]
        _restore(local["rng"])
        return manifest

    def fork(self, trainer, path, *, load_optimizer: bool = True, process_group=None):
        """Inherit parent weights, optional optimizer state, and cumulative tokens while keeping the new stage's schedule and data stream."""
        path = Path(path)
        manifest, raw = _manifest(path, trainer, fork=True, load_optimizer=load_optimizer)
        state = _read(path / "trainer.pt")
        if load_optimizer:
            # Loading optimizer state replaces param group hyperparameters, so restore the new stage's options before the first step.
            options = [
                {k: v for k, v in group.items() if k != "params"}
                for group in trainer.optimizer.param_groups
            ]
        _load_weights(trainer, path, manifest, process_group, load_optimizer=load_optimizer)
        if load_optimizer:
            for group, values in zip(trainer.optimizer.param_groups, options, strict=True):
                group.update(values)
        trainer.step = 0
        trainer.valid_tokens = state["valid_tokens"]
        trainer.parent_checkpoint_path = str(path.resolve())
        trainer.parent_checkpoint_hash = sha256(raw).hexdigest()
        return manifest

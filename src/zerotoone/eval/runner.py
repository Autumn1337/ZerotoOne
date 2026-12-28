"""Unified evaluation entrypoint and scaling law fits by non-embedding parameter count."""

import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from itertools import product
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch.distributed as dist

from .bpb import BPBReport, evaluate_bpb_shards, evaluate_bpb_texts, token_nbytes_table
from .cloze import MINI_LADDER_TASKS, ClozeTaskResult, evaluate_cloze_tasks
from .long_context import LongContextReport, evaluate_long_context_niah


@dataclass(frozen=True)
class EvalSuiteConfig:
    seq_len: int = 1024
    batch_size: int = 4
    max_tokens_per_domain: int | None = None
    autocast_bf16: bool = False
    context_lengths: tuple[int, ...] = ()
    depth_ratios: tuple[float, ...] = (0.1, 0.5, 0.9)
    num_trials: int = 1
    check_generation: bool = True
    max_new_tokens: int = 16
    cloze_batch_size: int = 32


@dataclass(frozen=True)
class EvalSuiteResult:
    timestamp: str
    checkpoint_step: int | None
    model_config: dict
    num_params: int
    config: EvalSuiteConfig
    bpb: BPBReport | None
    cloze: dict[str, ClozeTaskResult]
    long_context: LongContextReport | None


def run_eval_suite(
    model,
    tokenizer,
    config: EvalSuiteConfig = EvalSuiteConfig(),
    *,
    domain_texts=None,
    domain_shard_paths=None,
    cloze_tasks=None,
    checkpoint_step: int | None = None,
    output_path: str | Path | None = None,
    device=None,
) -> EvalSuiteResult:
    """Provide either texts or shards; empty cloze_tasks skips Cloze, and non-empty context_lengths enables long-context eval."""
    if domain_texts is not None and domain_shard_paths is not None:
        raise ValueError("Specify only one BPB data source")
    options = dict(device=device, autocast_bf16=config.autocast_bf16)
    packing = dict(seq_len=config.seq_len, batch_size=config.batch_size, **options)
    bpb = long_context = None
    if domain_texts is not None:
        bpb = evaluate_bpb_texts(model, tokenizer, domain_texts, **packing)
    if domain_shard_paths is not None:
        bpb = evaluate_bpb_shards(
            model,
            token_nbytes_table(tokenizer),
            domain_shard_paths,
            max_tokens_per_domain=config.max_tokens_per_domain,
            **packing,
        )
    cloze = evaluate_cloze_tasks(
        model,
        tokenizer,
        MINI_LADDER_TASKS if cloze_tasks is None else cloze_tasks,
        batch_size=config.cloze_batch_size,
        **options,
    )
    if config.context_lengths:
        long_context = evaluate_long_context_niah(
            model,
            tokenizer,
            context_lengths=config.context_lengths,
            depth_ratios=config.depth_ratios,
            num_trials=config.num_trials,
            check_generation=config.check_generation,
            max_new_tokens=config.max_new_tokens,
            **options,
        )
    report = EvalSuiteResult(
        datetime.now(UTC).isoformat(),
        checkpoint_step,
        model.config.to_dict(),
        sum(p.numel() for p in model.parameters()),
        config,
        bpb,
        cloze,
        long_context,
    )
    if output_path is not None and (not dist.is_initialized() or dist.get_rank() == 0):
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
        try:
            tmp.write_text(
                json.dumps(asdict(report), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    return report


@dataclass(frozen=True)
class ScalingRun:
    params_non_embed: float
    tokens: float
    flops: float
    loss: float
    label: str = ""


def _data(runs, minimum):
    data = np.array([(r.params_non_embed, r.tokens, r.flops, r.loss) for r in runs], dtype=float)
    if len(data) < minimum or not np.isfinite(data).all() or (data[:, :3] <= 0).any():
        raise ValueError(
            f"At least {minimum} finite runs are required, with positive params, tokens, and FLOPs"
        )
    return data.T


def _gauss_newton(residual, jacobian, p):
    """Solve damped steps via augmented least squares to avoid forming J^T J, which squares the condition number."""
    damping = 1e-3
    r = residual(p)
    for _ in range(300):
        jac = jacobian(p)
        scales = np.maximum(np.linalg.norm(jac, axis=0), 1e-12)
        lhs = np.vstack((jac, math.sqrt(damping) * np.diag(scales)))
        step = np.linalg.lstsq(lhs, np.r_[-r, np.zeros(len(p))], rcond=None)[0]
        candidate = np.maximum(p + step, 0.0)
        new = residual(candidate)
        if new @ new < r @ r:
            p, r = candidate, new
            damping = max(damping / 4, 1e-15)
            if np.linalg.norm(r) < 1e-13:
                break
        else:
            damping *= 10
        if np.linalg.norm(step) < 1e-13 * (1 + np.linalg.norm(p)):
            break
    return p


def fit_chinchilla_power_law(runs: Sequence[ScalingRun]) -> dict:
    """Fit E + A/N^alpha + B/D^beta; rescaled coefficients represent loss contributions at the smallest sample scale."""
    try:
        from scipy.optimize import least_squares
    except ImportError:
        least_squares = None

    n, d, _, loss = _data(runs, 5)
    x, y = np.log(n / n.min()), np.log(d / d.min())
    if min(len(np.unique(x)), len(np.unique(y))) < 3:
        raise ValueError(
            "N and D each require at least three distinct values to identify exponents"
        )

    def basis(alpha, beta):
        return np.column_stack((np.ones_like(x), np.exp(-alpha * x), np.exp(-beta * y)))

    def residual(p):
        return basis(*p[3:]) @ p[:3] - loss

    def jacobian(p):
        cols = basis(*p[3:])
        return np.column_stack((cols, -p[1] * x * cols[:, 1], -p[2] * y * cols[:, 2]))

    best = None
    error = math.inf
    for alpha, beta in product((0.15, 0.35, 0.7), repeat=2):
        linear = np.linalg.lstsq(basis(alpha, beta), loss, rcond=None)[0]
        p = np.r_[np.maximum(linear, 1e-8), alpha, beta]
        if least_squares is None:
            p = _gauss_newton(residual, jacobian, p)
        else:
            p = least_squares(
                residual,
                p,
                jac=jacobian,
                bounds=(0, np.inf),
                x_scale="jac",
                ftol=1e-13,
                xtol=1e-13,
                gtol=1e-13,
            ).x
        rmse = float(np.sqrt(np.mean(residual(p) ** 2)))
        if rmse < error:
            best, error = p, rmse
        if error < 1e-13:
            break
    if best is None or np.linalg.matrix_rank(jacobian(best)) < 5:
        raise ValueError(
            "Runs are insufficient to independently identify all five scaling law parameters"
        )
    e, a, b, alpha, beta = best.tolist()
    a *= float(n.min()) ** alpha
    b *= float(d.min()) ** beta

    def predict(params_non_embed, tokens):
        return (
            e
            + a / np.asarray(params_non_embed, float) ** alpha
            + b / np.asarray(tokens, float) ** beta
        )

    return dict(E=e, A=a, B=b, alpha=alpha, beta=beta, rmse=error, predict=predict)


def fit_isoflop_curve(runs_at_fixed_c: Sequence[ScalingRun]) -> dict:
    """At fixed compute, fit a quadratic in centered log N, then recover original-coordinate coefficients and minimum."""
    n, _, flops, loss = _data(runs_at_fixed_c, 3)
    if not np.allclose(flops, flops[0], atol=0) or len(np.unique(n)) < 3:
        raise ValueError("At least three model sizes at the same compute budget are required")
    x = np.log(n)
    center = x.mean()
    a, b, c = np.polyfit(x - center, loss, 2)
    if a <= np.finfo(float).eps * max(1, abs(c)):
        raise ValueError("Curve has no identifiable minimum")
    return dict(
        a=float(a),
        b=float(b - 2 * a * center),
        c=float(c - b * center + a * center**2),
        N_star=math.exp(center - b / (2 * a)),
        L_star=float(c - b**2 / (4 * a)),
    )

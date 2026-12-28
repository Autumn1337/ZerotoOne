"""Per-domain compression (BPB), conditional likelihood, long-context retrieval, and scaling laws."""

from .bpb import (
    BPBReport,
    DomainBPBResult,
    evaluate_bpb_shards,
    evaluate_bpb_texts,
    safe_encode_text,
    token_nbytes_table,
)
from .cloze import (
    MINI_LADDER_TASKS,
    ClozeExample,
    ClozeTaskResult,
    evaluate_cloze_tasks,
    greedy_generate,
    load_cloze_jsonl,
    score_continuation_nll,
)
from .long_context import (
    LongContextReport,
    NIAHResult,
    build_niah_prompt,
    evaluate_long_context_niah,
)
from .runner import (
    EvalSuiteConfig,
    EvalSuiteResult,
    ScalingRun,
    fit_chinchilla_power_law,
    fit_isoflop_curve,
    run_eval_suite,
)

__all__ = [
    "BPBReport",
    "DomainBPBResult",
    "evaluate_bpb_shards",
    "evaluate_bpb_texts",
    "safe_encode_text",
    "token_nbytes_table",
    "MINI_LADDER_TASKS",
    "ClozeExample",
    "ClozeTaskResult",
    "evaluate_cloze_tasks",
    "greedy_generate",
    "load_cloze_jsonl",
    "score_continuation_nll",
    "LongContextReport",
    "NIAHResult",
    "build_niah_prompt",
    "evaluate_long_context_niah",
    "EvalSuiteConfig",
    "EvalSuiteResult",
    "ScalingRun",
    "fit_chinchilla_power_law",
    "fit_isoflop_curve",
    "run_eval_suite",
]

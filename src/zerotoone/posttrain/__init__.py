"""Module 5A. Templates, tools, and verifiers are standalone; training APIs lazy-load PyTorch."""

from importlib import import_module

from .chat_template import (
    build_generation_prompt,
    encode_sft_example,
    normalize_messages,
    pack_sft_examples,
)
from .sandbox import PythonSandbox, SandboxResult, extract_tool_call, format_tool_response
from .verifiers import (
    VerificationResult,
    detect_repetition_loop,
    extract_math_answer,
    verify_code,
    verify_math,
)

_SFT = ("SFTConfig", "SFTDataset", "training_batches", "validate_sft", "run_training")
_DPO = (
    "PreferenceConfig",
    "PreferenceExample",
    "PreferenceDataset",
    "PreferenceTrainer",
    "load_preferences_jsonl",
    "compute_sequence_logprobs",
    "preference_loss",
    "compute_preference_loss",
)


def __getattr__(name):
    if name not in _SFT and name not in _DPO:
        raise AttributeError(name)
    module = import_module(".sft" if name in _SFT else ".dpo", __name__)
    return getattr(module, name)


__all__ = [
    *_SFT,
    *_DPO,
    "build_generation_prompt",
    "encode_sft_example",
    "normalize_messages",
    "pack_sft_examples",
    "PythonSandbox",
    "SandboxResult",
    "extract_tool_call",
    "format_tool_response",
    "VerificationResult",
    "detect_repetition_loop",
    "extract_math_answer",
    "verify_code",
    "verify_math",
]

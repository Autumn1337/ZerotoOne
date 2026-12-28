#!/usr/bin/env python3
"""
ZerotoOne Module 1 · Production GB-Scale Byte-Level BPE Tokenizer Trainer & 4-Audit Release Gate CLI

Production training entrypoint targeting Linux RTX 4080 / 2x A800 corpora:
1. **Memory-bounded streaming I/O**: accepts multiple files or directories via `--input`
   (recursively discovering `.txt`, `.txt.gz`, `.jsonl`, `.jsonl.gz`) and strictly caps
   streamed UTF-8 bytes with `--max-bytes` (e.g., `2GB` / `500MB`) to avoid host OOM on
   100+ GB raw corpora.
2. **2026-standard Rust pipeline**: uses `FastBPETokenizer` (`normalizer=None` +
   `MODERN_SINGLE_DIGIT_PATTERN` + `ByteLevel(add_prefix_space=False, use_regex=False)` +
   14 lifecycle `SPECIAL_TOKENS` + strict 128-multiple vocab alignment).
3. **Automated hard release gates**: reloads `tokenizer.json` from disk after training and
   runs all 4 audits in `audit.py` (multi-domain fertility, single-digit invariance, 100%
   lossless round-trip, glitch/unreachable & low-frequency scan, golden-vector drift
   fingerprint), writing 4 artifacts to `--output-dir`:
   - `tokenizer.json`        : standard HuggingFace / vLLM / SGLang tokenizer file
   - `tokenizer_config.json` : vocab config, special token ID map, and training provenance
   - `audit_report.json`     : structured metrics and gate verdicts across all 4 audits
   - `golden_vectors.json`   : golden vectors and SHA-256 fingerprint for CI drift checks
   If any release gate fails, the script prints diagnostics and exits with code 1 to block
   broken vocabularies from reaching downstream training.

Example usage:
    uv run --extra tokenizer python scripts/train_tokenizer.py \\
        --input data/clean_zh.jsonl.gz data/clean_en_code/ \\
        --text-field text \\
        --preset base_64k \\
        --max-bytes 2GB \\
        --output-dir artifacts/tokenizer_64k
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
import time
from collections.abc import Iterator, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from zerotoone.tokenizer import (
    HF_TOKENIZERS_VERSION,
    FastBPETokenizer,
    TokenizerConfig,
    audit_fertility,
    audit_glitch_and_frequency,
    audit_roundtrip,
    audit_single_digit_invariance,
    compute_golden_fingerprint,
    format_audit_report,
    make_preset_config,
    verify_golden_fingerprint,
)

# Fixed multi-domain benchmark samples so audit_report.json stays comparable across corpora and vocab sizes
BENCHMARK_DOMAIN_SAMPLES: dict[str, list[str]] = {
    "english": [
        (
            "Modern large language models rely on byte-level BPE tokenization because raw UTF-8 "
            "bytes completely eliminate unknown tokens and guarantee lossless round-trip decoding. "
            "Don't underestimate pre-tokenization regexes: they're critical for downstream quality."
        ),
        (
            "Scaling laws with vocabulary size demonstrate that larger compute budgets benefit "
            "from larger vocabularies, shortening sequence lengths and speeding up serving decode."
        ),
    ],
    "chinese": [
        (
            "从零开始构建现代大语言模型时，分词器是最不可逆的地基。词表配比与预分词正则"
            "直接决定了中文、英文、代码与数学的上下文压缩效率以及推理速度。"
        ),
        (
            "在投入大规模算力预训练前，必须执行多领域压缩率审计、百分百无损往返验证、"
            "不可达与零频词元扫描，以及跨运行时黄金向量指纹防漂移校验。"
        ),
    ],
    "python_code": [
        (
            "def scaled_dot_product(q: list[float], k: list[float], inv_sqrt_d: float) -> float:\n"
            "    total = 0.0\n"
            "    for q_i, k_i in zip(q, k, strict=True):\n"
            "        total += q_i * k_i\n"
            "    return total * inv_sqrt_d\n"
        ),
    ],
    "cpp_code": [
        (
            "template <typename T>\n"
            "inline T clamp_value(T x, T lo, T hi) {\n"
            "    return x < lo ? lo : (x > hi ? hi : x);\n"
            "}\n"
        ),
    ],
    "latex_math": [
        r"$$\mathrm{BPB} = \frac{\sum \mathcal{L}_{\mathrm{nats}}}{\ln(2) \cdot B_{\mathrm{UTF8}}}, \quad N_v^{\mathrm{opt}} \propto N_{nv}^{0.83}$$",
    ],
    "json_structured": [
        '{"model": "zerotoone", "vocab_size": 65536, "single_digit": true, "langs": ["zh", "en", "code"]}\n',
    ],
    "arithmetic": [
        "12345 + 67890 = 80235\n912345 - 12345 = 900000\n3.14159265358979\n",
    ],
}

SUPPORTED_SUFFIXES: tuple[str, ...] = (".txt", ".txt.gz", ".jsonl", ".jsonl.gz")
_BYTE_SIZE_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(b|kb|mb|gb|tb|kib|mib|gib|tib)?\s*$", re.I)


def parse_byte_size(spec: str | None) -> int | None:
    """Parse a human-readable byte limit string (e.g., '2GB', '500MB', '1048576')."""
    if spec is None:
        return None
    match = _BYTE_SIZE_RE.match(spec)
    if match is None:
        raise ValueError(
            f"Cannot parse --max-bytes {spec!r}; expected an integer or size with unit such as 500MB / 2GB / 100KB."
        )
    value = float(match.group(1))
    unit = (match.group(2) or "b").lower()
    multipliers = {
        "b": 1,
        "kb": 1_000,
        "mb": 1_000_000,
        "gb": 1_000_000_000,
        "tb": 1_000_000_000_000,
        "kib": 1024,
        "mib": 1024**2,
        "gib": 1024**3,
        "tib": 1024**4,
    }
    byte_limit = int(value * multipliers[unit])
    if byte_limit <= 0:
        raise ValueError(f"--max-bytes must be > 0, got: {byte_limit}")
    return byte_limit


def _is_supported_corpus_file(path: Path) -> bool:
    lower_name = path.name.lower()
    return any(lower_name.endswith(suffix) for suffix in SUPPORTED_SUFFIXES)


def discover_input_files(inputs: Sequence[Path]) -> list[Path]:
    """Expand input files and directories into a deterministic sorted list of supported corpus files."""
    discovered: list[Path] = []
    seen: set[Path] = set()
    for raw_path in inputs:
        path = raw_path.expanduser()
        if not path.exists():
            raise FileNotFoundError(f"Input path does not exist: {path}")
        if path.is_file():
            if not _is_supported_corpus_file(path):
                raise ValueError(
                    f"Unsupported file format: {path} (supported: {', '.join(SUPPORTED_SUFFIXES)})"
                )
            resolved = path.resolve()
            if resolved not in seen:
                seen.add(resolved)
                discovered.append(path)
        elif path.is_dir():
            for candidate in sorted(p for p in path.rglob("*") if p.is_file()):
                if _is_supported_corpus_file(candidate):
                    resolved = candidate.resolve()
                    if resolved not in seen:
                        seen.add(resolved)
                        discovered.append(candidate)
    if not discovered:
        raise ValueError("No supported corpus files (.txt/.jsonl/.gz) found under --input paths.")
    return discovered


def _iter_single_file_texts(
    path: Path,
    *,
    text_field: str,
    txt_chunk_bytes: int = 65_536,
) -> Iterator[str]:
    """Stream a single .txt / .txt.gz / .jsonl / .jsonl.gz file without loading large files into memory."""
    lower_name = path.name.lower()
    is_gz = lower_name.endswith(".gz")
    is_jsonl = lower_name.endswith(".jsonl") or lower_name.endswith(".jsonl.gz")

    opener = gzip.open if is_gz else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        if is_jsonl:
            for line_no, raw_line in enumerate(fh, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Failed to parse JSONL at {path}:{line_no}: {exc}") from exc
                if not isinstance(record, dict):
                    continue
                val = record.get(text_field)
                if isinstance(val, str) and val:
                    yield val
        else:
            # Buffer plain text lines (~64 KB per chunk) to preserve line boundaries with bounded memory
            buf: list[str] = []
            buf_bytes = 0
            for line in fh:
                buf.append(line)
                buf_bytes += len(line.encode("utf-8"))
                if buf_bytes >= txt_chunk_bytes:
                    yield "".join(buf)
                    buf.clear()
                    buf_bytes = 0
            if buf:
                yield "".join(buf)


def iter_streaming_corpus(
    files: Sequence[Path],
    *,
    text_field: str = "text",
    max_bytes: int | None = None,
    stats_out: dict[str, int] | None = None,
    sample_docs_out: list[str] | None = None,
    eval_max_docs: int = 2_000,
) -> Iterator[str]:
    """Stream training documents across multiple files under a max_bytes cap while retaining deterministic audit samples."""
    total_bytes = 0
    total_docs = 0

    for path in files:
        for doc in _iter_single_file_texts(path, text_field=text_field):
            doc_bytes = len(doc.encode("utf-8"))
            if max_bytes is not None and total_bytes >= max_bytes:
                break
            if max_bytes is not None and total_bytes + doc_bytes > max_bytes:
                # Truncate cleanly at the last valid UTF-8 character boundary to stay within --max-bytes
                remaining = max_bytes - total_bytes
                truncated = doc.encode("utf-8")[:remaining].decode("utf-8", errors="ignore")
                if not truncated:
                    break
                doc = truncated
                doc_bytes = len(doc.encode("utf-8"))

            total_docs += 1
            total_bytes += doc_bytes
            if sample_docs_out is not None and len(sample_docs_out) < eval_max_docs:
                sample_docs_out.append(doc)
            yield doc

            if max_bytes is not None and total_bytes >= max_bytes:
                break

        if max_bytes is not None and total_bytes >= max_bytes:
            break

    if stats_out is not None:
        stats_out["total_docs"] = total_docs
        stats_out["total_utf8_bytes"] = total_bytes


def build_config_from_args(args: argparse.Namespace) -> TokenizerConfig:
    """Build a TokenizerConfig from CLI preset and override arguments."""
    base = make_preset_config(args.preset)
    vocab_size = args.vocab_size if args.vocab_size is not None else base.vocab_size
    return TokenizerConfig(
        vocab_size=vocab_size,
        min_frequency=args.min_frequency,
        pad_to_multiple=args.pad_to_multiple,
        special_tokens=base.special_tokens,
        extra_reserved_special_tokens=args.extra_reserved_special_tokens,
        pattern=base.pattern,
        stdlib_pattern=base.stdlib_pattern,
    )


def run_training_pipeline(args: argparse.Namespace) -> int:
    """Run the full train -> save -> reload -> 4-audit release gate pipeline; returns exit code (0=pass, 1=blocked)."""
    files = discover_input_files(args.input)
    max_bytes = parse_byte_size(args.max_bytes)
    config = build_config_from_args(args)
    output_dir: Path = args.output_dir.expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("ZerotoOne · Production Rust Byte-Level BPE Tokenizer Training & Release Gate")
    print("=" * 78)
    print(f"tokenizers version : {HF_TOKENIZERS_VERSION}")
    print(f"Input files        : {len(files)}")
    print(
        f"Target vocab       : V={config.vocab_size} -> aligned {config.aligned_vocab_size} (multiple={config.pad_to_multiple})"
    )
    print(
        f"Byte stream cap    : {f'{max_bytes:,} bytes' if max_bytes is not None else 'unlimited (full corpus)'}"
    )
    print(f"Output directory   : {output_dir}")

    stream_stats: dict[str, int] = {"total_docs": 0, "total_utf8_bytes": 0}
    sampled_eval_docs: list[str] = []

    t0 = time.perf_counter()
    corpus_iter = iter_streaming_corpus(
        files,
        text_field=args.text_field,
        max_bytes=max_bytes,
        stats_out=stream_stats,
        sample_docs_out=sampled_eval_docs,
        eval_max_docs=args.eval_max_docs,
    )
    tokenizer = FastBPETokenizer.train_from_iterator(
        corpus_iter,
        config=config,
        show_progress=not args.no_progress,
    )
    elapsed_s = time.perf_counter() - t0
    streamed_mb = stream_stats["total_utf8_bytes"] / 1_000_000.0
    throughput_mbs = streamed_mb / max(elapsed_s, 1e-6)

    print(
        f"\nTraining complete! Streamed {stream_stats['total_docs']:,} docs / "
        f"{streamed_mb:.2f} MB in {elapsed_s:.2f}s ({throughput_mbs:.2f} MB/s)"
    )
    print(f"Final tokenizer    : {tokenizer}")

    # 1. Save standard tokenizer.json and immediately reload from disk to catch serialization drift
    tokenizer_json_path = tokenizer.save(output_dir / "tokenizer.json")
    golden_in_memory = compute_golden_fingerprint(tokenizer)
    reloaded = FastBPETokenizer.load(tokenizer_json_path, config=config)
    reload_parity_ok, golden_reloaded = verify_golden_fingerprint(
        reloaded, golden_in_memory.sha256_hash
    )

    # 2. Run all 4 production release audits on the reloaded artifact
    fertility_domains: dict[str, Sequence[str]] = dict(BENCHMARK_DOMAIN_SAMPLES)
    if sampled_eval_docs:
        fertility_domains["train_sample"] = sampled_eval_docs[: min(200, len(sampled_eval_docs))]

    fertility_report = audit_fertility(reloaded, fertility_domains)
    single_digit_report = audit_single_digit_invariance(reloaded)
    roundtrip_report = audit_roundtrip(reloaded)
    glitch_eval_docs = sampled_eval_docs or [
        s for samples in BENCHMARK_DOMAIN_SAMPLES.values() for s in samples
    ]
    glitch_report = audit_glitch_and_frequency(
        reloaded,
        glitch_eval_docs,
        low_freq_threshold=args.low_freq_threshold,
    )

    # 3. Evaluate hard release gates
    gate_checks: dict[str, bool] = {
        "exact_target_vocab_size": args.allow_underfilled
        or reloaded.vocab_size == config.aligned_vocab_size,
        "exact_expected_special_tokens": args.allow_underfilled
        or set(reloaded.special_tokens) == set(config.all_special_tokens),
        "vocab_aligned_to_multiple": (reloaded.vocab_size % config.pad_to_multiple) == 0,
        "single_digit_invariance": single_digit_report.passed,
        "roundtrip_100_percent": roundtrip_report.pass_rate == 1.0,
        "zero_unreachable_special_tokens": len(glitch_report.unreachable_special_tokens) == 0,
        "zero_unreachable_valid_utf8_tokens": len(glitch_report.unreachable_valid_utf8_tokens) == 0,
        "save_reload_golden_parity": reload_parity_ok,
    }
    all_gates_passed = all(gate_checks.values())

    # 4. Write tokenizer_config.json / audit_report.json / golden_vectors.json
    config_payload: dict[str, Any] = {
        "config": config.to_dict(),
        "actual_vocab_size": reloaded.vocab_size,
        "special_tokens": reloaded.special_tokens,
        "provenance": {
            "hf_tokenizers_version": HF_TOKENIZERS_VERSION,
            "input_file_count": len(files),
            "input_files": [str(p) for p in files],
            "streamed_docs": stream_stats["total_docs"],
            "streamed_utf8_bytes": stream_stats["total_utf8_bytes"],
            "train_elapsed_seconds": round(elapsed_s, 4),
            "golden_sha256": golden_reloaded.sha256_hash,
        },
    }
    (output_dir / "tokenizer_config.json").write_text(
        json.dumps(config_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    audit_payload: dict[str, Any] = {
        "passed": all_gates_passed,
        "gate_checks": gate_checks,
        "fertility": asdict(fertility_report),
        "single_digit": asdict(single_digit_report),
        "roundtrip": asdict(roundtrip_report),
        "glitch_and_frequency": asdict(glitch_report),
        "golden_sha256": golden_reloaded.sha256_hash,
    }
    (output_dir / "audit_report.json").write_text(
        json.dumps(audit_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    golden_payload: dict[str, Any] = {
        "sha256_hash": golden_reloaded.sha256_hash,
        "num_vectors": golden_reloaded.num_vectors,
        "total_tokens": golden_reloaded.total_tokens,
        "records": golden_reloaded.records,
    }
    (output_dir / "golden_vectors.json").write_text(
        json.dumps(golden_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # 5. Print audit summary and final release gate verdict
    print(
        format_audit_report(
            fertility=fertility_report,
            single_digit=single_digit_report,
            roundtrip=roundtrip_report,
            glitch=glitch_report,
            golden=golden_reloaded,
        )
    )
    print("\n[Release Gate Checks]")
    for check_name, passed in gate_checks.items():
        print(f"  - {check_name:<38}: {'PASS' if passed else 'FAIL'}")
    print(f"\nAll artifacts written to: {output_dir.resolve()}")

    if not all_gates_passed:
        print(
            "\n[ERROR] Tokenizer failed one or more release gates and is blocked from pretraining! See audit_report.json.",
            file=sys.stderr,
        )
        return 1

    print("\n[OK] All 4 release audits and save/reload drift gates passed (100%)!")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="ZerotoOne production fast Byte-Level BPE tokenizer trainer and 4-audit release gate CLI"
    )
    parser.add_argument(
        "--input",
        type=Path,
        nargs="+",
        required=True,
        help="Input corpus files or directories (supports .txt / .txt.gz / .jsonl / .jsonl.gz)",
    )
    parser.add_argument(
        "--text-field",
        type=str,
        default="text",
        help="JSONL field name containing document text (default: text)",
    )
    parser.add_argument(
        "--preset",
        type=str,
        choices=("toy_512", "small_32k", "mid_48k", "base_64k"),
        default="base_64k",
        help="Vocabulary size preset (default: base_64k)",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=None,
        help="Optional custom vocab size overriding the preset (still rounded up to --pad-to-multiple)",
    )
    parser.add_argument(
        "--min-frequency",
        type=int,
        default=2,
        help="Minimum frequency threshold for BPE merges (default: 2)",
    )
    parser.add_argument(
        "--pad-to-multiple",
        type=int,
        default=128,
        help="Tensor Core alignment multiple (default: 128)",
    )
    parser.add_argument(
        "--extra-reserved-special-tokens",
        type=int,
        default=0,
        help="Extra reserved special token slots beyond the 14 core tokens (default: 0)",
    )
    parser.add_argument(
        "--max-bytes",
        type=str,
        default=None,
        help="Max UTF-8 bytes to stream (e.g., 500MB / 2GB) to prevent host OOM on huge corpora",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for tokenizer.json, tokenizer_config.json, audit_report.json, and golden_vectors.json",
    )
    parser.add_argument(
        "--eval-max-docs",
        type=int,
        default=2_000,
        help="Max streamed documents sampled for glitch and low-frequency audits (default: 2000)",
    )
    parser.add_argument(
        "--low-freq-threshold",
        type=int,
        default=5,
        help="Low-frequency warning threshold (default: 5; use e.g. 100 on large audit sets)",
    )
    parser.add_argument(
        "--allow-underfilled",
        action="store_true",
        help="Debug-only flag for tiny corpora allowing vocab below target size or extra padding tokens",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable Rust trainer progress bar (useful for log redirection or CI)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    return run_training_pipeline(args)


if __name__ == "__main__":
    raise SystemExit(main())

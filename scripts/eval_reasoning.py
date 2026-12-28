"""Evaluate ZerotoOne and HF causal LMs with consistent prompts, decode budgets, and verifiers."""

import argparse
import json
import re
import subprocess
import textwrap
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path
from uuid import uuid4

import torch

from zerotoone.data import tokenizer_sha256
from zerotoone.model import ZerotoOneForCausalLM
from zerotoone.rl import SamplingConfig, evaluate_test_time_scaling, generate_rollouts
from zerotoone.rl.rollout import _decode, _prompt_ids
from zerotoone.train.parallel import local_device

if __package__:
    from .eval_hf_baselines import _forward
    from .evaluate import add_model_options, load_tokenizer, load_weights, model_config
else:
    from eval_hf_baselines import _forward
    from evaluate import add_model_options, load_tokenizer, load_weights, model_config

TASKS = ("gsm8k", "math500", "humaneval")
_TOOL_INSTRUCTION = (
    "You may run Python using <|tool_call|>print(expression)</tool_call>. "
    "Use its output to give your final answer.\n"
)


def _boxed(text):
    pos = text.rfind(r"\boxed{")
    if pos < 0:
        return None
    start = pos + len(r"\boxed{")
    depth = 1
    for i in range(start, len(text)):
        depth += (text[i] == "{") - (text[i] == "}")
        if depth == 0:
            return text[start:i]
    return None


def _canonical_math(value):
    value = value.strip().rstrip(".").strip("$ ").replace("−", "-")
    value = re.sub(r"\\(?:left|right|,|!|;|quad)|\s+", "", value)
    value = re.sub(r"^([a-zA-Z]=)", "", value)
    value = re.sub(r"\\[dt]?frac\{(-?\d+)\}\{(\d+)\}", r"\1/\2", value)
    if re.fullmatch(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?", value):
        value = value.replace(",", "")
    if re.fullmatch(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+|\d+/\d+)", value) and len(value) < 128:
        try:
            return str(Fraction(value))
        except ZeroDivisionError:
            return ""
    return value


def extract_math_answer(text, task="gsm8k"):
    """Prefer explicit final answers; supports nested braces and exact rational comparison."""
    text = text.rsplit("</think>", 1)[-1].rsplit("</tool_response>", 1)[-1].strip()
    if not text:
        return ""
    if "####" in text:
        text = text.rsplit("####", 1)[1].strip()
    boxed = _boxed(text)
    if boxed is not None:
        return _canonical_math(boxed)
    if task == "gsm8k":
        numbers = re.findall(r"[-+]?(?:\d[\d,]*(?:\.\d+)?(?:/\d+)?|\.\d+)", text)
        return _canonical_math(numbers[-1].rstrip(",")) if numbers else ""
    last = text.splitlines()[-1] if text else ""
    return _canonical_math(re.split(r"(?i)(?:final )?answer(?: is|:)\s*", last)[-1])


def extract_code(text):
    """Preserve function-body indentation while also accepting full Python code blocks."""
    text = text.rsplit("</think>", 1)[-1].rsplit("</tool_response>", 1)[-1]
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, re.S | re.I)
    return (blocks[-1] if blocks else text.split("```", 1)[0]).strip("\n").rstrip()


def run_python(code, *, image="python:3.12-slim"):
    """Execute generated code in a local read-only, network-disabled container; environment errors must not count as wrong answers."""
    name = "zto-" + uuid4().hex
    marker = uuid4().hex
    command = [
        "docker",
        "run",
        "--rm",
        "-i",
        "--pull=never",
        "--name",
        name,
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--user=65534:65534",
        "--memory=512m",
        "--pids-limit=32",
        "--cpus=1",
        image,
        "sh",
        "-c",
        "timeout -k 1 6 python -I -B -S - 2>&1 | head -c 16384",
    ]
    # Completion marker guards against early exit(0) and truncated output; program enters container only via stdin.
    program = f"exec({code!r}, {{'__name__': '__main__'}})\nprint({marker!r})\n"
    try:
        result = subprocess.run(command, input=program.encode(), capture_output=True, timeout=12)
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=5)
        return False, "Timeout"
    except FileNotFoundError as e:
        raise RuntimeError("HumanEval and Python tools require local Docker") from e
    if result.returncode:
        raise RuntimeError(
            f"Python container execution failed; check Docker and local image {image}: {result.stderr.decode(errors='replace')}"
        )
    output = result.stdout.decode(errors="replace").rstrip()
    return output.endswith(marker), output.removesuffix(marker).strip()


def run_python_sandbox(code, *, timeout_s=6.0):
    """Reuse the repo's restricted Python subprocess sandbox so HumanEval and TIR run on training nodes without Docker."""
    from zerotoone.posttrain.sandbox import PythonSandbox

    res = PythonSandbox(timeout_s=timeout_s).run(code)
    if res.ok:
        return True, res.stdout.strip()
    detail = res.error if res.timed_out else (res.stderr or res.error or "").strip()
    output = f"{res.stdout.strip()}\n{detail}".strip() if res.stdout.strip() else detail
    return False, output


def python_callbacks(args, *, humaneval):
    executor_kind = getattr(args, "python_executor", "sandbox")

    def runner(code):
        if executor_kind == "docker":
            return run_python(code, image=args.python_image)
        return run_python_sandbox(code)

    def tool(code):
        ok, output = runner(code)
        return output if ok or output else "Python execution failed"

    if args.enable_tir or humaneval:
        ok, output = runner("pass")
        if not ok:
            raise RuntimeError(f"Python executor self-check failed: {output}")
    return runner, tool if args.enable_tir else None


def prepare_example(row, task=None, enable_tir=False):
    """Normalize raw JSONL problems while keeping reference answers and tests strictly on the verifier side."""
    task = task or row.get("task")
    if task is None:
        task = "humaneval" if "entry_point" in row else "math500" if "problem" in row else "gsm8k"
    prefix = _TOOL_INSTRUCTION if enable_tir else ""
    if task == "humaneval":
        if not row["entry_point"].isidentifier() or not row["test"].strip():
            raise ValueError("HumanEval requires non-empty valid entry_point and test")
        source = row["prompt"]
        return dict(
            task=task,
            prompt=prefix + source,
            source=source,
            test=row["test"],
            entry=row["entry_point"],
        )
    if task not in TASKS:
        raise ValueError(f"Unknown task {task}")
    question = row.get("question") or row.get("problem") or row["prompt"]
    instruction = (
        "End with #### followed by the number."
        if task == "gsm8k"
        else r"Put your final answer in \boxed{}."
    )
    answer = row.get("answer", row.get("solution"))
    gold = "" if answer is None else extract_math_answer(str(answer), task)
    if not gold:
        raise ValueError("Math problem lacks an extractable gold answer")
    prompt = f"{prefix}Question: {question}\nSolve step by step. {instruction}\nAnswer:"
    return dict(task=task, prompt=prompt, gold=gold)


def grade(example, text, runner=run_python):
    task = example["task"]
    if task != "humaneval":
        answer = extract_math_answer(text, task)
        return answer, bool(answer) and answer == example["gold"]
    code = extract_code(text)
    if not code.strip():
        return "", False
    entry = example["entry"]
    source = example["source"]
    if re.search(rf"(?m)^def\s+{re.escape(entry)}\s*\(", code):
        # Full solutions reuse imports from the prompt; completions reuse the signature and docstring.
        source = source.split(f"def {entry}(", 1)[0]
    elif not code[0].isspace():
        code = textwrap.indent(code, "    ")
    candidate = f"{source.rstrip()}\n{code}\n"
    passed, _ = runner(f"{candidate}\n{example['test']}\ncheck({entry})\n")
    return candidate, passed


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def checkpoint_info(args, path):
    root = path.parent if path.name in ("weights.pt", "dcp") else path
    meta = root / "manifest.json"
    saved = json.loads(meta.read_bytes()) if meta.is_file() else {}
    tokenizer = load_tokenizer(args.tokenizer)
    digest = tokenizer_sha256(args.tokenizer)
    if saved.get("tokenizer_sha256") and digest != saved["tokenizer_sha256"]:
        raise ValueError("Tokenizer digest does not match checkpoint")
    config = model_config(args, saved.get("model"))
    if config.vocab_size < tokenizer.vocab_size:
        raise ValueError("Model vocab_size is smaller than tokenizer vocab_size")
    return ZerotoOneForCausalLM(config), tokenizer, digest, saved


class _HFTokenizer:
    def __init__(self, tokenizer):
        self.raw = tokenizer
        self.eos_id = tokenizer.eos_token_id
        self.bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else self.eos_id
        self.vocab_size = len(tokenizer)

    def encode(self, text):
        return self.raw.encode(text, add_special_tokens=False)

    def decode(self, ids):
        return self.raw.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


@torch.inference_mode()
def generate_hf(model, tokenizer, prompt, sampling, count, executor, max_tool_turns):
    """For Qwen2 base_model, project only the chunk-end hidden state while reusing native sampling and tool logic."""
    prefix = _prompt_ids(tokenizer, prompt)
    window = model.config.max_position_embeddings
    if len(prefix) >= window:
        raise ValueError("Prompt fills or exceeds the model context window")
    past = None

    def advance(tokens):
        nonlocal past
        states, head, past = _forward(model, tokens, cache=True, past=past)
        if past is None:
            raise ValueError("HF model did not return KV cache")
        return head(states[:, -1]) if head is not None else states[:, -1]

    ids = torch.tensor([prefix], device=next(model.parameters()).device).expand(count, -1)
    for chunk in ids.split(512, dim=1):
        logits = advance(chunk)
    return _decode(
        tokenizer, [prefix] * count, sampling, logits, advance, window, executor, max_tool_turns
    )


def add_sampling_options(parser):
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--min-p", type=float, default=0.0)
    parser.add_argument("--enable-tir", action="store_true", help="Enable isolated Python tool execution")
    parser.add_argument("--max-tool-turns", type=int, default=2)
    parser.add_argument(
        "--python-executor",
        choices=("sandbox", "docker"),
        default="sandbox",
        help="HumanEval / TIR executor (default: restricted subprocess sandbox; optional: isolated Docker container)",
    )
    parser.add_argument(
        "--python-image", default="python:3.12-slim", help="Local Docker image used in docker mode"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bf16", action="store_true")


def sampling_config(args, tokenizer):
    if args.enable_tir and args.max_tool_turns < 1:
        raise ValueError("max-tool-turns must be positive when TIR is enabled")
    # Both ChatML <|im_end|> and document EOS can terminate an answer.
    end = tokenizer.encode("<|im_end|>")
    stops = tuple(end) if len(end) == 1 and tokenizer.decode(end) == "<|im_end|>" else ()
    return SamplingConfig(
        args.max_new_tokens, args.temperature, args.top_p, args.min_p, stop_token_ids=stops
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    add_model_options(parser)
    add_sampling_options(parser)
    parser.add_argument("--backend", choices=("zerotoone", "hf"), required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--data", type=Path, help="Single JSONL file paired with --task")
    for task in TASKS:
        parser.add_argument(f"--{task}", type=Path)
    parser.add_argument("--k", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--batch-size", type=int, default=8, help="Max parallel samples per problem")
    parser.add_argument("--output", type=Path, default=Path("reasoning_leaderboard.json"))
    args = parser.parse_args()
    files = {task: getattr(args, task) for task in TASKS if getattr(args, task)}
    if bool(args.task) != bool(args.data) or args.task in files:
        parser.error("--task and --data must be paired, and each task may be specified only once")
    if args.task:
        files[args.task] = args.data
    if not files or min(*args.k, args.batch_size) < 1:
        parser.error("Provide at least one JSONL dataset and positive k and batch size")
    runner, executor = python_callbacks(args, humaneval="humaneval" in files)
    device = local_device(args.device)
    if args.backend == "hf":
        if not args.model:
            parser.error("HF evaluation requires --model")
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer, __version__
        except ImportError as e:
            raise SystemExit("HF evaluation requires transformers") from e
        tokenizer = _HFTokenizer(AutoTokenizer.from_pretrained(args.model))
        dtype_key = "dtype" if int(__version__.split(".")[0]) >= 5 else "torch_dtype"
        dtype = torch.bfloat16 if args.bf16 else torch.float32
        model = AutoModelForCausalLM.from_pretrained(args.model, **{dtype_key: dtype})
        model_id = args.model
    else:
        if not args.checkpoint or not args.tokenizer:
            parser.error("ZerotoOne evaluation requires --checkpoint and --tokenizer")
        model, tokenizer, _, _ = checkpoint_info(args, args.checkpoint)
        load_weights(model, args.checkpoint)
        model_id = str(args.checkpoint)
    model.to(device).eval()
    torch.manual_seed(args.seed)
    sampling = sampling_config(args, tokenizer)

    report = dict(
        backend=args.backend,
        model=model_id,
        seed=args.seed,
        sampling=asdict(sampling),
        bf16=args.bf16,
        batch_size=args.batch_size,
        k=args.k,
        max_tool_turns=args.max_tool_turns if executor else 0,
        tasks={},
    )
    for task, path in files.items():
        groups = []
        for row in read_jsonl(path):
            example = prepare_example(row, task, args.enable_tir)
            group = []
            while len(group) < max(args.k):
                n = min(args.batch_size, max(args.k) - len(group))
                prompt = example["prompt"]
                if args.backend == "hf":
                    outputs = generate_hf(
                        model, tokenizer, prompt, sampling, n, executor, args.max_tool_turns
                    )
                else:
                    outputs = generate_rollouts(
                        model,
                        tokenizer,
                        [prompt],
                        sampling,
                        num_samples_per_prompt=n,
                        tool_executor=executor,
                        max_tool_turns=args.max_tool_turns,
                        autocast_bf16=args.bf16,
                    )
                for out in outputs:
                    answer, correct = grade(example, out.text, runner)
                    group.append(
                        dict(answer=answer, correct=correct, tokens=sum(out.response_mask))
                    )
            groups.append(group)
        report["tasks"][task] = dict(
            path=str(path),
            num_examples=len(groups),
            budgets=evaluate_test_time_scaling(groups, args.k),
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_name(f".{uuid4().hex}.tmp")
    try:
        tmp.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        tmp.replace(args.output)
    finally:
        tmp.unlink(missing_ok=True)
    print(args.output)


if __name__ == "__main__":
    main()

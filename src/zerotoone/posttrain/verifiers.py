"""Ternary verifiable rewards for math and Python. Untrusted text never touches eval or symbolic string parsers."""

import ast
import math
import operator
import re
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction

from .sandbox import PythonSandbox


@dataclass(frozen=True)
class VerificationResult:
    passed: bool
    reward: float
    reason: str
    extracted: str | None = None


def detect_repetition_loop(text: str) -> bool:
    """Detect trailing periodicity and dense repeated 4-grams, handling spaceless text and short post-loop tails."""
    tail = " ".join(text[-8192:].casefold().split()).removesuffix("<|im_end|>").rstrip()
    for size in range(1, min(512, len(tail) // 4) + 1):
        count = max(4, math.ceil(24 / size))
        if tail.endswith(tail[-size:] * count):
            return True
    words = re.findall(r"\w+|[^\s\w]", tail)
    if len(words) < 12:
        return False
    grams = Counter(zip(words, words[1:], words[2:], words[3:], strict=False))
    return max(grams.values()) >= 5 and len(grams) < (len(words) - 3) * 0.4


def _visible(text):
    # Generation prompts may already include the opening think tag, leaving only the closing tag in completions.
    if "</think>" in text and "<think>" not in text and "<|think|>" not in text:
        text = text.rsplit("</think>", 1)[-1]
    for tag in ("think", "tool_call", "tool_response"):
        text = re.sub(rf"(?:<\|{tag}\|>|<{tag}>).*?(?:</{tag}>|\Z)", " ", text, flags=re.S)
    return text.replace("<|im_end|>", "").replace("<|eos|>", "").strip()


_NUMBER = r"[−+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?"
_FINAL_NUMBER = re.compile(
    rf"(?:[−+-]?\\[dt]?frac\s*\{{[^{{}}]+\}}\s*\{{[^{{}}]+\}}|"
    rf"{_NUMBER}(?:\s*/\s*{_NUMBER}|\s*(?:\\times|×)\s*10\^\{{?[+-]?\d+\}}?)?)"
    r"(?:\s*\\?%)?"
)


def extract_math_answer(text: str) -> str | None:
    text = _visible(text)
    boxes = list(re.finditer(r"\\boxed\s*\{", text))
    if boxes:
        start = boxes[-1].end()
        depth = 1
        for i in range(start, len(text)):
            depth += (text[i] == "{") - (text[i] == "}")
            if not depth:
                return text[start:i].strip() or None
        return None
    if "####" in text:
        return text.rsplit("####", 1)[1].split("\n", 1)[0].strip() or None
    # Keep standalone expressions intact instead of extracting only the trailing digit from forms like x^2 or 3/4.
    last = text.rsplit("\n", 1)[-1].strip().rstrip("。.")
    if (
        0 < len(last) <= 256
        and re.fullmatch(r"[a-zA-Z0-9_+\-−*/^().,\\{}$%×\s]+", last)
        and not re.search(r"(?<!\\)\b(?!(?:sqrt|pi)\b)[a-zA-Z]{2,}\b", last)
        and not re.search(r"\d\s+\d", last)
    ):
        return last
    numbers = list(_FINAL_NUMBER.finditer(text))
    return numbers[-1].group() if numbers else None


def _normalize(value):
    s = value.strip().rstrip(".。").replace("−", "-").replace(r"\%", "%")
    s = re.sub(r"\\(?:left|right|[()\[\],!; ])|\$", "", s)
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    s = re.sub(r"\s+", "", s)
    s = re.sub(r"\\(?:times|cdot)|×", "*", s)
    s = re.sub(r"\\(?:text|mathrm)\{([^{}]+)\}", r"\1", s)
    s = re.sub(r"\\[dt]?frac(\d)(\d)", r"(\1/\2)", s)
    for _ in range(12):
        previous = s
        s = re.sub(r"\\[dt]?frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", s)
        s = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", s)
        s = re.sub(r"\^\{([^{}]+)\}", r"^(\1)", s)
        if s == previous:
            break
    s = s.replace(r"\pi", "pi").replace("^", "**")
    # Insert implicit multiplication while preserving scientific notation such as 1e-3.
    s = re.sub(r"(?<=\d)(?=[a-df-zA-DF-Z(])|(?<=\))(?=[A-Za-z0-9(])", "*", s)
    return f"({s[:-1]})/100" if s.endswith("%") else s


_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def _expression(text, sym=None):
    """Evaluate a restricted arithmetic AST into exact rationals or symbolic expressions with bounded size and exponents."""
    if len(text) > 256:
        raise ValueError
    tree = ast.parse(text, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 64:
        raise ValueError

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            number = Decimal(ast.get_source_segment(text, node))
            if not number.is_finite() or abs(number.as_tuple().exponent) > 1000:
                raise ValueError
            value = Fraction(number)
            return sym.Rational(value.numerator, value.denominator) if sym else value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value
        if isinstance(node, ast.BinOp):
            a, b = visit(node.left), visit(node.right)
            if type(node.op) in _OPS:
                if isinstance(node.op, ast.Div) and b == 0:
                    raise ValueError
                return _OPS[type(node.op)](a, b)
            if (
                isinstance(node.op, ast.Pow)
                and isinstance(node.right, (ast.Constant, ast.UnaryOp))
                and abs(b) <= 32
                and int(b) == b
                and not any(isinstance(n, ast.Pow) for n in ast.walk(node.left))
            ):
                return a ** int(b)
        if sym and isinstance(node, ast.Name):
            if node.id == "pi":
                return sym.pi
            if re.fullmatch("[A-Za-z]", node.id):
                return sym.Symbol(node.id)
        if (
            sym
            and isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "sqrt"
            and len(node.args) == 1
            and not node.keywords
        ):
            return sym.sqrt(visit(node.args[0]))
        raise ValueError

    return visit(tree.body)


def _equivalent(answer, gold):
    a, b = _normalize(answer), _normalize(gold)
    if not a or not b:
        return False
    if a == b:
        return True
    try:
        return _expression(a) == _expression(b)
    except (ArithmeticError, ValueError, SyntaxError, TypeError):
        if not re.search("[a-zA-Z]", a + b):
            return False
    try:
        import sympy

        diff = _expression(a, sympy) - _expression(b, sympy)
        return sympy.simplify(diff) == 0
    except (ImportError, ArithmeticError, ValueError, SyntaxError, TypeError):
        return False


def verify_math(response: str, gold) -> VerificationResult:
    if detect_repetition_loop(response):
        return VerificationResult(False, -0.5, "loop_detected")
    answer = extract_math_answer(response)
    if not answer:
        return VerificationResult(False, 0.0, "no_answer")
    gold = str(gold).strip()
    # Extract from gold only if it contains raw GSM8K/boxed solutions; otherwise keep full expressions (e.g. intervals, matrices, equations).
    expected = extract_math_answer(gold) if ("\\boxed" in gold or "####" in gold) else gold
    expected = expected or gold
    passed = _equivalent(answer, expected)
    return VerificationResult(passed, float(passed), "correct" if passed else "incorrect", answer)


def verify_code(
    response: str, test_code: str, sandbox: PythonSandbox | None = None
) -> VerificationResult:
    if detect_repetition_loop(response):
        return VerificationResult(False, -0.5, "loop_detected")
    visible = _visible(response)
    blocks = re.findall(r"```(?:python3?|py)?[ \t]*\r?\n(.*?)```", visible, re.S | re.I)
    code = (blocks[-1] if blocks else visible).strip()
    if not code or not test_code.strip():
        return VerificationResult(False, 0.0, "missing_code_or_tests")
    result = (sandbox or PythonSandbox()).run(code, test_code=test_code)
    reason = "passed" if result.ok else "timeout" if result.timed_out else "test_failed"
    return VerificationResult(result.ok, float(result.ok), reason, code)

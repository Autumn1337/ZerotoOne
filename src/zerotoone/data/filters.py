"""Evaluate only raw text. Temporary whitespace stripping or line splitting never alters bytes seen by downstream tokenizers."""

import re
from collections import Counter
from dataclasses import dataclass, field
from itertools import islice

from .config import FilterConfig

_CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af]+")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_NAV = re.compile(
    r"(?:home|menu|next|previous|log\s*in|sign\s*(in|up)|privacy|copyright|subscribe)\b|"
    r"首页|导航|登录|注册|[上下]一?页|返回|更多|点击|版权|联系我们",
    re.I,
)
_HEX = re.compile(r"(?:(?:0x)?[0-9a-f]{2}[, \t:]*){16}", re.I)


def cjk_count(text: str) -> int:
    return sum(m.end() - m.start() for m in _CJK.finditer(text))


def is_cjk(text: str) -> bool:
    return cjk_count(text) > 0.25 * len(text)


def _repetition(text: str, max_ratio: float, math: bool) -> str | None:
    """Accumulate local high-frequency coverage in 32K-character chunks, carrying over the last 7 characters across chunk boundaries."""
    tail = ""
    windows = peaks = unique = 0
    for i in range(0, len(text), 32768):
        chunk = re.sub(r"\s+", " ", tail + text[i : i + 32768])
        tail = chunk[-7:]
        if len(chunk) < 8:
            continue
        grams = Counter(chunk[j : j + 8] for j in range(len(chunk) - 7))
        windows += len(chunk) - 7
        unique += len(grams)
        top = max(grams.values())
        if top >= 3:
            peaks += top
    if peaks * 8 > (windows + 7) * max_ratio:
        return "repeated_ngram"
    # A single span in a long loop may have low frequency, but repeated windows dominate the reasoning trace.
    if math and unique < windows * 0.4:
        return "reasoning_loop"
    return None


@dataclass
class FilterStats:
    accepted_docs: int = 0
    accepted_bytes: int = 0
    rejected_docs: Counter[str] = field(default_factory=Counter)
    rejected_bytes: Counter[str] = field(default_factory=Counter)


class DocumentFilter:
    def __init__(self, cfg: FilterConfig | None = None):
        self.cfg = cfg or FilterConfig()
        self.stats = FilterStats()

    def accept(self, text: str, domain: str = "en") -> bool:
        """Attribute each document to its first rejection reason so byte counts conserve input totals."""
        size = len(text.encode("utf-8"))
        reason = self.rejection_reason(text, domain)
        if reason:
            self.stats.rejected_docs[reason] += 1
            self.stats.rejected_bytes[reason] += size
            return False
        self.stats.accepted_docs += 1
        self.stats.accepted_bytes += size
        return True

    def rejection_reason(self, text: str, domain: str = "en") -> str | None:
        c = self.cfg
        n = len(text)
        if n < c.min_chars or not n:
            return "too_short"
        if n > c.max_chars:
            return "too_long"
        if len(_CONTROL.findall(text)) > n * c.max_control_ratio:
            return "control_chars"
        if sum(map(str.isspace, text)) > n * c.max_whitespace_ratio:
            return "whitespace"

        raw = text.splitlines()
        lines = [s for line in raw if (s := line.strip())]
        count = len(lines)
        if not count or len(raw) - count > len(raw) * c.max_blank_line_ratio:
            return "blank_lines"
        tags = set(domain.lower().split("_"))
        code = "code" in tags
        math = bool(tags & {"math", "reasoning", "science"})
        if code:
            if max(map(len, raw)) > c.max_code_line_length:
                return "code_line_length"
            if sum(map(len, raw)) > count * c.max_code_mean_length:
                return "code_mean_length"
            if sum(map(str.isalnum, text)) < n * c.min_code_alnum_ratio:
                return "code_alnum"
            if sum(bool(_HEX.search(line)) for line in lines) > count / 2:
                return "hex_dump"
        elif not math:
            # Han characters carry semantics individually; in mixed text, remaining Latin words and numbers still count as one unit each.
            han = cjk_count(text)
            units = han if han > n * 0.25 else 0
            if units < c.min_words:
                other = _CJK.sub(" ", text) if units else text
                words = islice(re.finditer(r"\w+", other), c.min_words)
                if units + sum(1 for _ in words) < c.min_words:
                    return "too_few_words"
            if sum(map(str.isalnum, text)) < n * c.min_text_density:
                return "text_density"
            nav = sum(len(s) <= 32 and bool(_NAV.match(s)) for s in lines)
            if nav > count * c.max_boilerplate_ratio:
                return "boilerplate"

        # Structural lines in code such as standalone closing braces are not evidence of duplicate content.
        content = [s for s in lines if any(map(str.isalnum, s))] if code else lines
        if len(content) - len(set(content)) > len(content) * c.max_duplicate_line_ratio:
            return "duplicate_lines"
        return _repetition(text, c.max_ngram_ratio, math)

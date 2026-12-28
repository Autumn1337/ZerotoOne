"""Keep only the benchmark inverted index and cumulative hit counts; never retain inspected training documents."""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from threading import Lock
from zlib import crc32

from .config import DecontamConfig
from .dedup import WORD_RE, ngrams, normalize
from .filters import cjk_count, is_cjk


@dataclass
class DecontamReport:
    scanned_docs: int = 0
    contaminated_docs: int = 0
    hits: Counter[str] = field(default_factory=Counter)

    def merge(self, other: "DecontamReport"):
        self.scanned_docs += other.scanned_docs
        self.contaminated_docs += other.contaminated_docs
        self.hits.update(other.hits)


# 2 MiB per index. Python string hash seeds vary across processes, so the bitset uses stable CRC32.
_PROBE_MASK = (1 << 24) - 1


def _probe_key(gram: str) -> int:
    return crc32(gram.encode(errors="surrogatepass")) & _PROBE_MASK


class _WindowIndex:
    """Adjacent width - probe + 1 windows share one probe. The bitset only skips groups guaranteed to miss."""

    def __init__(self, width: int, probe: int):
        self.width = width
        self.probe = min(width, probe)
        self.names: dict[str, tuple[str, ...]] = {}
        self.bits = bytearray()

    def add_probes(self, text: str, cjk: bool):
        if self.width == self.probe:
            return
        if not self.bits:
            self.bits = bytearray((_PROBE_MASK + 1) // 8)
        for gram in ngrams(text, self.probe, cjk):
            key = _probe_key(gram)
            self.bits[key >> 3] |= 1 << (key & 7)

    def scan(self, units: str | list[str], hits: set[str]):
        width = self.width
        count = len(units) - width + 1
        if count <= 0:
            return
        chars = isinstance(units, str)
        lookup = self.names.get
        bits = self.bits
        stride = width - self.probe + 1
        for start in range(0, count, stride):
            if bits:
                part = units[start + stride - 1 : start + width]
                key = _probe_key(part if chars else " ".join(part))
                if not bits[key >> 3] & (1 << (key & 7)):
                    continue
            # Bitset collisions only trigger extra lookups; attribution always checks full windows.
            for i in range(start, min(start + stride, count)):
                gram = units[i : i + width]
                if names := lookup(gram if chars else " ".join(gram)):
                    hits.update(names)


class BenchmarkDecontaminator:
    def __init__(self, cfg: DecontamConfig | None = None):
        c = self.cfg = cfg or DecontamConfig()
        if min(c.word_ngram, c.cjk_ngram) < 1:
            raise ValueError("Benchmark n-gram length must be positive")
        self._words = _WindowIndex(c.word_ngram, 3)
        self._chars = _WindowIndex(c.cjk_ngram, 6)
        self._min_han = c.cjk_ngram
        self._has_ascii = False
        self._canaries: set[str] = set()
        self.report = DecontamReport()
        self._report_lock = Lock()
        for text in c.canaries:
            self.add_canary(text)

    def __getstate__(self):
        state = vars(self).copy()
        del state["_report_lock"]
        return state

    def __setstate__(self, state):
        vars(self).update(state)
        self._report_lock = Lock()

    def add_canary(self, text: str):
        probe = normalize(text)
        if not probe:
            raise ValueError("Empty probe would match all documents")
        self._canaries.add(probe)

    def register(self, name: str, texts: Iterable[str]):
        """A span can belong to multiple benchmarks; registration order does not affect attribution."""
        singleton = (name,)
        for text in texts:
            text = normalize(text)
            cjk = is_cjk(text)
            width = self.cfg.cjk_ngram if cjk else self.cfg.word_ngram
            windows = self._chars if cjk else self._words
            windows.add_probes(text, cjk)
            index = windows.names
            for gram in ngrams(text, width, cjk):
                if names := index.get(gram):
                    if name not in names:
                        index[gram] = names + singleton
                    continue
                # Most spans belong to a single benchmark; share one tuple to avoid allocating a set per entry.
                index[gram] = singleton
                if cjk:
                    self._has_ascii |= gram.isascii()
                    if self._min_han:
                        self._min_han = min(self._min_han, cjk_count(gram))

    def check(self, text: str) -> set[str]:
        return self.check_normalized(normalize(text))

    def check_normalized(self, text: str) -> set[str]:
        hits = set()
        if self._canaries and any(probe in text for probe in self._canaries):
            hits.add("canary")

        if self._words.names:
            self._words.scan(WORD_RE.findall(text), hits)

        # Punctuation, digits, and Latin text in Chinese items also occupy windows; prune only by the lower bound of Han characters across registered windows.
        width = self.cfg.cjk_ngram
        if (
            self._chars.names
            and len(text) >= width
            and (
                self._has_ascii
                if text.isascii()
                else not self._min_han or cjk_count(text) >= self._min_han
            )
        ):
            self._chars.scan(text.replace(" ", ""), hits)

        with self._report_lock:
            self.report.scanned_docs += 1
            if hits:
                self.report.contaminated_docs += 1
                self.report.hits.update(sorted(hits))
        return hits

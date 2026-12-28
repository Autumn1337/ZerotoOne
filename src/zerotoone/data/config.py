"""Stage recipes pin data selection, filtering rules, and packing strategies together."""

import hashlib
import json
import math
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path


@dataclass(frozen=True)
class DataSourceSpec:
    name: str
    domain: str
    repo_id: str | None = None
    subset: str | None = None
    split: str = "train"
    text_field: str | tuple[str, ...] = "text"
    license: str | None = None
    language: str | None = None
    max_bytes: int | None = None
    max_docs: int | None = None
    local_paths: tuple[str, ...] = ()
    exclude_values: dict[str, list[str]] = field(default_factory=dict)

    def __post_init__(self):
        if isinstance(self.text_field, list):
            object.__setattr__(self, "text_field", tuple(self.text_field))
        object.__setattr__(self, "local_paths", tuple(map(str, self.local_paths)))
        if any(n is not None and n < 0 for n in (self.max_bytes, self.max_docs)):
            raise ValueError("Data source budget cannot be negative")


@dataclass(frozen=True)
class FilterConfig:
    min_chars: int = 64
    max_chars: int = 1_000_000
    max_blank_line_ratio: float = 0.5
    max_whitespace_ratio: float = 0.5
    max_control_ratio: float = 0.01
    min_words: int = 10
    min_text_density: float = 0.4
    max_duplicate_line_ratio: float = 0.3
    max_ngram_ratio: float = 0.2
    max_boilerplate_ratio: float = 0.6
    max_code_line_length: int = 1000
    max_code_mean_length: float = 120
    min_code_alnum_ratio: float = 0.25


@dataclass(frozen=True)
class DedupConfig:
    exact: bool = True
    minhash: bool = True
    num_perm: int = 128
    bands: int = 16
    rows: int = 8
    seed: int = 42
    shingle_size: int = 5


@dataclass(frozen=True)
class DecontamConfig:
    word_ngram: int = 13
    cjk_ngram: int = 18
    canaries: tuple[str, ...] = ()


@dataclass(frozen=True)
class PackingConfig:
    seq_len: int = 4096
    fim_rate: float = 0.0
    fim_domains: tuple[str, ...] = ("code",)
    fim_mode: str = "psm"
    best_fit_window: int = 64
    eos_token: str = "<|eos|>"
    pad_token: str = "<|pad|>"

    def __post_init__(self):
        if self.seq_len < 1 or self.best_fit_window < 1:
            raise ValueError("Sequence length and packing window must be positive")
        if not 0 <= self.fim_rate <= 1 or self.fim_mode not in ("psm", "spm"):
            raise ValueError("Invalid FIM parameters")


@dataclass(frozen=True)
class StageRecipe:
    name: str
    stage: int
    seq_len: int
    domain_weights: dict[str, float]
    sources: tuple[DataSourceSpec, ...]
    filter_cfg: FilterConfig = FilterConfig()
    dedup_cfg: DedupConfig = DedupConfig()
    decontam_cfg: DecontamConfig = DecontamConfig()
    packing_cfg: PackingConfig | None = None

    def __post_init__(self):
        if self.packing_cfg is None:
            object.__setattr__(self, "packing_cfg", PackingConfig(self.seq_len))
        if self.packing_cfg.seq_len != self.seq_len:
            raise ValueError("Recipe and packing sequence lengths do not match")
        weights = self.domain_weights
        if set(weights) != {s.domain for s in self.sources}:
            raise ValueError("Domain weights do not match data sources")
        if any(w < 0 for w in weights.values()) or not math.isclose(sum(weights.values()), 1):
            raise ValueError("Domain weights must be non-negative and sum to 1")
        object.__setattr__(self, "sources", tuple(self.sources))

    def to_json(self, path: str | Path | None = None) -> str:
        data = json.dumps(
            asdict(self), sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        )
        if path is not None:
            Path(path).write_text(data, encoding="utf-8")
        return data

    def recipe_hash(self) -> str:
        return hashlib.sha256(self.to_json().encode()).hexdigest()[:16]

    @classmethod
    def from_json(cls, data: str | Path):
        if isinstance(data, Path) or not data.lstrip().startswith("{"):
            data = Path(data).read_text(encoding="utf-8")
        obj = json.loads(data)
        obj["sources"] = tuple(DataSourceSpec(**s) for s in obj["sources"])
        obj["filter_cfg"] = FilterConfig(**obj["filter_cfg"])
        obj["dedup_cfg"] = DedupConfig(**obj["dedup_cfg"])
        obj["decontam_cfg"]["canaries"] = tuple(obj["decontam_cfg"]["canaries"])
        obj["decontam_cfg"] = DecontamConfig(**obj["decontam_cfg"])
        obj["packing_cfg"]["fim_domains"] = tuple(obj["packing_cfg"]["fim_domains"])
        obj["packing_cfg"] = PackingConfig(**obj["packing_cfg"])
        return cls(**obj)


def _stack():
    return DataSourceSpec(
        "stack-v3",
        "code",
        "HuggingFaceCode/stack-v3-train",
        text_field="files",
    )


def _replay():
    return (
        DataSourceSpec(
            "fineweb-edu", "en", "HuggingFaceFW/fineweb-edu", language="en"
        ),
        DataSourceSpec(
            "edu-zh", "zh", "opencsg/Fineweb-Edu-Chinese-V2.1", language="zh"
        ),
    )


def stage1_base_recipe() -> StageRecipe:
    """Stage 1 bilingual + code + math + synthetic textbook recipe optimized solely for model quality."""
    sources = (
        *_replay(),
        *(
            DataSourceSpec(
                f"ultra-{lang}",
                lang,
                "openbmb/Ultra-FineWeb",
                split=lang,
                text_field="content",
                language=lang,
            )
            for lang in ("en", "zh")
        ),
        DataSourceSpec(
            "fineweb2", "zh", "epfml/FineWeb2-HQ", "cmn_Hani", language="zh"
        ),
        DataSourceSpec(
            "wiki-zh", "zh", "yuhuanstudio/wikipedia-zh", language="zh"
        ),
        DataSourceSpec(
            "stack-edu-filtered", "code", "common-pile/stackv2_edu_filtered"
        ),
        _stack(),
        *(
            DataSourceSpec(
                f"ultra-code-l3-{lang}",
                "code",
                "openbmb/UltraData-Code",
                "UltraData-Code-L3",
                split=lang,
                text_field="content",
                language=lang,
            )
            for lang in ("py", "cpp", "js")
        ),
        DataSourceSpec(
            "finemath-4plus", "math", "HuggingFaceTB/finemath", "finemath-4plus"
        ),
        DataSourceSpec(
            "ultra-math-l2",
            "math",
            "openbmb/UltraData-Math",
            "UltraData-Math-L2-preview",
            text_field="content",
        ),
        DataSourceSpec(
            "ultra-math-l3",
            "math",
            "openbmb/UltraData-Math",
            "UltraData-Math-L3-Multi-Style-Synthetic",
            text_field="content",
        ),
        *(
            DataSourceSpec(
                f"l3-{lang}-{style}",
                "synth",
                "openbmb/Ultra-FineWeb-L3",
                f"Ultra-FineWeb-L3-{lang}-{style}-Synthetic",
                text_field="content",
                language=lang,
            )
            for lang in ("en", "zh")
            for style in ("Multi-Style", "QA")
        ),
    )
    return StageRecipe(
        "stage1_base",
        1,
        4096,
        dict(en=0.28, zh=0.27, code=0.2, math=0.15, synth=0.1),
        sources,
        packing_cfg=PackingConfig(4096, fim_rate=0.5),
    )


def stage2_reasoning_recipe() -> StageRecipe:
    math_source = DataSourceSpec(
        "openmath",
        "math_sci",
        "nvidia/OpenMathReasoning",
        split="cot",
        text_field=("problem", "generated_solution"),
        license="cc-by-4.0",
    )
    sources = (
        math_source,
        DataSourceSpec(
            "openr1",
            "math_sci",
            "open-r1/OpenR1-Math-220k",
            text_field=("problem", "solution"),
            license="apache-2.0",
        ),
        DataSourceSpec(
            "openthoughts",
            "math_sci",
            "open-thoughts/OpenThoughts3-1.2M",
            text_field="conversations",
            license="apache-2.0",
            exclude_values={"domain": ["code"]},
        ),
        DataSourceSpec(
            "opencode",
            "code_debug",
            "nvidia/OpenCodeReasoning",
            "split_0",
            "split_0",
            ("input", "output"),
            "cc-by-4.0",
        ),
        DataSourceSpec(
            "openstax",
            "synth_textbook",
            "HuggingFaceTB/cosmopedia",
            "openstax",
            license="apache-2.0",
        ),
        replace(math_source, name="openmath-tir", domain="tool", split="tir"),
        *(replace(s, domain="replay") for s in _replay()),
    )
    return StageRecipe(
        "stage2_reasoning",
        2,
        16384,
        dict(math_sci=0.35, code_debug=0.25, synth_textbook=0.1, tool=0.1, replay=0.2),
        sources,
    )


def stage3_longctx_recipe(seq_len: int = 32768) -> StageRecipe:
    if seq_len not in (32768, 65536):
        raise ValueError("Long-context stage only supports 32K / 64K")
    sources = (
        _stack(),
        DataSourceSpec(
            "gutenberg", "long_doc", "common-pile/project_gutenberg", license="public-domain"
        ),
        *(replace(s, domain="replay") for s in _replay()),
    )
    return StageRecipe(
        "stage3_longctx",
        3,
        seq_len,
        dict(code=0.4, long_doc=0.4, replay=0.2),
        sources,
        filter_cfg=FilterConfig(max_chars=32_000_000),
    )


def ablation_baseline_recipe() -> StageRecipe:
    """Ablation baseline: classic curated web + base code/math (excluding 2026 L3 synthetic textbooks and 4+ curated tiers)."""
    sources = (
        DataSourceSpec(
            "fineweb-edu", "en", "HuggingFaceFW/fineweb-edu", language="en"
        ),
        DataSourceSpec(
            "fineweb2", "zh", "epfml/FineWeb2-HQ", "cmn_Hani", language="zh"
        ),
        DataSourceSpec(
            "wiki-zh", "zh", "yuhuanstudio/wikipedia-zh", language="zh"
        ),
        DataSourceSpec(
            "stack-edu-filtered", "code", "common-pile/stackv2_edu_filtered"
        ),
        _stack(),
        DataSourceSpec(
            "finemath-3plus", "math", "HuggingFaceTB/finemath", "finemath-3plus"
        ),
    )
    return StageRecipe(
        "ablation_baseline",
        1,
        4096,
        dict(en=0.32, zh=0.32, code=0.21, math=0.15),
        sources,
        packing_cfg=PackingConfig(4096, fim_rate=0.5),
    )


def ablation_high_density_recipe() -> StageRecipe:
    """Ablation treatment: 2026 high-density L3/4+ synthetic textbooks and high-scoring code/math recipe."""
    sources = (
        DataSourceSpec(
            "ultra-en",
            "en",
            "openbmb/Ultra-FineWeb",
            split="en",
            text_field="content",
            language="en",
        ),
        DataSourceSpec(
            "ultra-zh",
            "zh",
            "openbmb/Ultra-FineWeb",
            split="zh",
            text_field="content",
            language="zh",
        ),
        DataSourceSpec(
            "edu-zh", "zh", "opencsg/Fineweb-Edu-Chinese-V2.1", language="zh"
        ),
        _stack(),
        *(
            DataSourceSpec(
                f"ultra-code-l3-{lang}",
                "code",
                "openbmb/UltraData-Code",
                "UltraData-Code-L3",
                split=lang,
                text_field="content",
                language=lang,
            )
            for lang in ("py", "cpp", "js")
        ),
        DataSourceSpec(
            "finemath-4plus", "math", "HuggingFaceTB/finemath", "finemath-4plus"
        ),
        DataSourceSpec(
            "ultra-math-l2",
            "math",
            "openbmb/UltraData-Math",
            "UltraData-Math-L2-preview",
            text_field="content",
        ),
        DataSourceSpec(
            "ultra-math-l3",
            "math",
            "openbmb/UltraData-Math",
            "UltraData-Math-L3-Multi-Style-Synthetic",
            text_field="content",
        ),
        *(
            DataSourceSpec(
                f"l3-{lang}-{style}",
                "synth",
                "openbmb/Ultra-FineWeb-L3",
                f"Ultra-FineWeb-L3-{lang}-{style}-Synthetic",
                text_field="content",
                language=lang,
            )
            for lang in ("en", "zh")
            for style in ("Multi-Style", "QA")
        ),
    )
    return StageRecipe(
        "ablation_high_density",
        1,
        4096,
        dict(en=0.28, zh=0.27, code=0.2, math=0.15, synth=0.1),
        sources,
        packing_cfg=PackingConfig(4096, fim_rate=0.5),
    )


def tokenizer_corpus_recipe(target_bytes: int = 1_600_000_000) -> StageRecipe:
    """Split byte caps evenly within each domain using cumulative integer differences to avoid rounding drift on small budgets."""
    if target_bytes < 0:
        raise ValueError("Byte budget cannot be negative")
    weights = dict(en=30, zh=30, code=25, math=15)
    sources = [s for s in stage1_base_recipe().sources if s.domain in weights]
    counts = Counter(s.domain for s in sources)
    budgets = {}
    cumulative = 0
    for domain, percent in weights.items():
        start = target_bytes * cumulative // 100
        cumulative += percent
        budgets[domain] = target_bytes * cumulative // 100 - start
    limited = []
    for source in sources:
        d = source.domain
        quota = budgets[d] // counts[d]
        budgets[d] -= quota
        counts[d] -= 1
        limited.append(replace(source, max_bytes=quota))
    return StageRecipe(
        "tokenizer_corpus", 0, 4096, {d: w / 100 for d, w in weights.items()}, tuple(limited)
    )

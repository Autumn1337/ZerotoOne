"""From raw corpora to topology-independent resumable fixed-length micro-batches."""

from .config import (
    DataSourceSpec,
    DecontamConfig,
    DedupConfig,
    FilterConfig,
    PackingConfig,
    StageRecipe,
    ablation_baseline_recipe,
    ablation_high_density_recipe,
    stage1_base_recipe,
    stage2_reasoning_recipe,
    stage3_longctx_recipe,
    tokenizer_corpus_recipe,
)
from .decontam import BenchmarkDecontaminator, DecontamReport
from .dedup import DedupStats, ExactDocumentDeduper, MinHashLSHDeduper
from .filters import DocumentFilter, FilterStats
from .loader import PackedShardDataLoader
from .packing import BestFitDocumentPacker, PackedSequence, apply_fim
from .shards import DatasetManifest, ShardMeta, ShardReader, ShardWriter
from .sources import HFMirrorParquetStreamer, iter_local_texts
from .tokenizer_utils import (
    build_token_nbytes_table,
    count_valid_utf8_bytes,
    safe_encode_batch,
    tokenizer_sha256,
)

__all__ = [
    "BenchmarkDecontaminator",
    "BestFitDocumentPacker",
    "DataSourceSpec",
    "DatasetManifest",
    "DecontamConfig",
    "DecontamReport",
    "DedupConfig",
    "DedupStats",
    "DocumentFilter",
    "ExactDocumentDeduper",
    "FilterConfig",
    "FilterStats",
    "HFMirrorParquetStreamer",
    "MinHashLSHDeduper",
    "PackedSequence",
    "PackedShardDataLoader",
    "PackingConfig",
    "ShardMeta",
    "ShardReader",
    "ShardWriter",
    "StageRecipe",
    "ablation_baseline_recipe",
    "ablation_high_density_recipe",
    "apply_fim",
    "build_token_nbytes_table",
    "count_valid_utf8_bytes",
    "iter_local_texts",
    "safe_encode_batch",
    "stage1_base_recipe",
    "stage2_reasoning_recipe",
    "stage3_longctx_recipe",
    "tokenizer_corpus_recipe",
    "tokenizer_sha256",
]

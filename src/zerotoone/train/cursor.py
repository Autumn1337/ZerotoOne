from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from hashlib import blake2b


def batch_fingerprint(input_ids, target_ids, doc_ids=None, sample_ids=None):
    digest = blake2b(digest_size=8)
    for value in (input_ids, target_ids, doc_ids, sample_ids):
        if value is None:
            digest.update(b"-")
        else:
            x = value.detach().cpu().contiguous()
            digest.update(str((tuple(x.shape), x.dtype)).encode())
            digest.update(memoryview(x.numpy()).cast("B"))
    return digest.hexdigest()


def combine_fingerprints(fingerprints: Sequence[str]) -> str:
    """Combine fingerprints in micro-batch or rank order while preserving input boundaries."""
    digest = blake2b(digest_size=8)
    for fingerprint in fingerprints:
        digest.update(fingerprint.encode())
        digest.update(b"\0")
    return digest.hexdigest()


@dataclass
class TopologySafeCursor:
    dataset_seed: int
    seq_len: int
    epoch: int = 0
    global_sample_offset: int = 0
    domain_cursors: dict = field(default_factory=dict)
    packing_residual: list = field(default_factory=list)
    stage: str = "stage1"
    manifest_hash: str | None = None

    def fork_for_stage(
        self,
        *,
        seq_len: int,
        dataset_seed: int | None = None,
        stage: str = "stage2",
        manifest_hash: str | None = None,
    ) -> "TopologySafeCursor":
        return TopologySafeCursor(
            self.dataset_seed if dataset_seed is None else dataset_seed,
            seq_len,
            stage=stage,
            manifest_hash=manifest_hash,
        )

    def slice_for_step(self, global_batch_samples, dp_rank, dp_size):
        if not 0 <= dp_rank < dp_size or global_batch_samples < 0:
            raise ValueError("Invalid parallel slice parameters")
        q, r = divmod(global_batch_samples, dp_size)
        start = self.global_sample_offset + q * dp_rank + min(dp_rank, r)
        return range(start, start + q + int(dp_rank < r))

    def state_dict(self):
        return asdict(self)

    def load_state_dict(self, state):
        if self.seq_len != state["seq_len"] or self.dataset_seed != state["dataset_seed"]:
            raise ValueError("Dataset seed or context length changed")
        vars(self).update(asdict(type(self)(**state)))

"""torchrun --standalone --nproc_per_node=2 scripts/verify_distributed.py"""

import os
from pathlib import Path

import pytest

if __name__ == "__main__":
    if int(os.getenv("WORLD_SIZE", "1")) != 2:
        raise SystemExit(__doc__)
    raise SystemExit(
        pytest.main(
            [
                "-v",
                "-x",
                "-p",
                "no:cacheprovider",
                str(Path(__file__).resolve().parents[1] / "tests/distributed"),
            ]
        )
    )

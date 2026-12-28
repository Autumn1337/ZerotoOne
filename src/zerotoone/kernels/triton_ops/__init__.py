"""Triton ops package: set FP fusion policy explicitly for Triton 3.9/3.10 consistency."""

import os

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

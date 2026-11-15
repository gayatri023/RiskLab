"""Deterministic seed derivation.

Python's built-in ``hash(str)`` is randomised per process (``PYTHONHASHSEED``), so seeds derived from it
differ between runs even when the user passes the same ``--seed``.  :func:`stable_seed` uses SHA-256 instead.
"""

from __future__ import annotations

import hashlib

from risklab._validation import check_int


def stable_seed(base_seed: int, label: str) -> int:
    """64-bit seed derived from ``(base_seed, label)``; identical in every process and on every platform."""
    base_seed = check_int("base_seed", base_seed, minimum=0)
    if not isinstance(label, str) or not label:
        raise ValueError("label must be a non-empty string")
    digest = hashlib.sha256(f"{base_seed}:{label}".encode()).digest()
    return int.from_bytes(digest[:8], "big")
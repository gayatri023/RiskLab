"""Small input-validation helpers shared across the package.

Rule: invalid mathematical input must raise ``ValueError``; it must never flow through to a
plausible-looking number.  NaN is the classic trap: ``nan <= 0`` and ``nan < 0`` are both False,
so range checks alone do not reject it -- finiteness is therefore checked first.
"""

from __future__ import annotations

import numpy as np


def check_int(name: str, value, minimum: int | None = None) -> int:
    """Return ``value`` as ``int``; reject bools, floats (even ``2.0``) and out-of-range values."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    value = int(value)
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def check_finite(name: str, value) -> float:
    """Return ``value`` as ``float``; reject NaN and +-inf."""
    try:
        x = float(value)
    except (TypeError, ValueError) as err:
        raise ValueError(f"{name} must be a real number, got {value!r}") from err
    if not np.isfinite(x):
        raise ValueError(f"{name} must be finite, got {x}")
    return x


def check_discount(name: str, value) -> float:
    x = check_finite(name, value)
    if not (0.0 < x <= 1.0):
        raise ValueError(f"{name} must satisfy 0 < {name} <= 1, got {x}")
    return x


def frozen_float_array(name: str, a, ndim: int | None = None) -> np.ndarray:
    """Finite float copy of ``a`` that is read-only, so a validated object cannot be corrupted later."""
    arr = np.array(a, dtype=float, copy=True)
    if ndim is not None and arr.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-dimensional, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    arr.flags.writeable = False
    return arr


def check_nonnegative(name: str, arr: np.ndarray) -> None:
    if np.any(arr < 0.0):
        raise ValueError(f"{name} must contain only non-negative probabilities")


def check_rows_sum_to_one(
    name: str, arr: np.ndarray, allow_zero_rows: bool = False, tol: float = 1e-8
) -> None:
    sums = arr.sum(axis=-1)
    ok = np.abs(sums - 1.0) <= tol
    if allow_zero_rows:
        ok = ok | (np.abs(sums) <= tol)
    if not np.all(ok):
        raise ValueError(f"every row of {name} must sum to 1")


def check_positive(name: str, value) -> float:
    x = check_finite(name, value)
    if x <= 0.0:
        raise ValueError(f"{name} must be > 0, got {x}")
    return x


def check_nonneg(name: str, value) -> float:
    x = check_finite(name, value)
    if x < 0.0:
        raise ValueError(f"{name} must be >= 0, got {x}")
    return x


def check_bool_mask(name: str, mask, n: int) -> np.ndarray:
    """Boolean mask of shape ``(n,)``: bool arrays or exact 0/1 numbers; rejects e.g. ``0.7`` or ``2``."""
    arr = np.asarray(mask)
    if arr.shape != (n,):
        raise ValueError(f"{name} must have shape ({n},), got {arr.shape}")
    if arr.dtype == bool:
        return arr.copy()
    if arr.dtype.kind in "iuf" and np.all(np.isin(arr, (0, 1))):
        return arr.astype(bool)
    raise ValueError(f"{name} must be a boolean mask (bool or exact 0/1 values)")


def check_int_array(name: str, a, shape: tuple[int, ...]) -> np.ndarray:
    """Integer-dtype array of exactly ``shape`` (floats such as ``0.0`` and bools are rejected)."""
    arr = np.asarray(a)
    if arr.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {arr.shape}")
    if arr.dtype.kind not in "iu":
        raise ValueError(f"{name} must have an integer dtype, got {arr.dtype}")
    return arr.astype(int)


def check_belief(belief, n_states: int, tol: float = 1e-8) -> np.ndarray:
    """Validate a belief vector and return a *cleaned copy*.

    Rounding noise within ``tol`` (e.g. ``-1e-10``) is clipped to 0 and the vector renormalised, so downstream
    code never sees a negative probability.  Anything outside ``tol`` raises ``ValueError``.
    """
    try:
        b = np.array(belief, dtype=float, copy=True)
    except (TypeError, ValueError) as err:
        raise ValueError("belief must be a numeric vector") from err
    if b.shape != (n_states,):
        raise ValueError(f"belief must have shape ({n_states},), got {b.shape}")
    if not np.all(np.isfinite(b)) or np.any(b < -tol):
        raise ValueError("belief must be finite and non-negative")
    b = np.clip(b, 0.0, None)
    total = b.sum()
    if abs(total - 1.0) > tol:
        raise ValueError(f"belief must sum to 1, got {total:.10f}")
    return b / total
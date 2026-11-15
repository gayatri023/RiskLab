"""Quantitative metrics: behaviour summaries, parameter recovery and statistical reporting.

Every public function validates shapes, finiteness and bounds and raises ``ValueError``; NaN or
mismatched shapes never turn into a plausible-looking number (NumPy would otherwise broadcast them silently).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from risklab._validation import check_finite, check_int


def _vector(name: str, x, size: int | None = None) -> np.ndarray:
    """Finite, non-empty 1-D float array, optionally of an exact length."""
    try:
        arr = np.array(x, dtype=float)
    except (TypeError, ValueError) as err:
        raise ValueError(f"{name} must be a numeric sequence") from err
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name}: empty sample")
    if size is not None and arr.size != size:
        raise ValueError(f"{name} must have length {size}, got {arr.size}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _weights(weights, size: int) -> np.ndarray:
    w = _vector("weights", weights, size=size)
    if np.any(w < 0.0) or w.sum() <= 0.0:
        raise ValueError("weights must be non-negative with a positive sum")
    return w


def mean_ci(
    x: Sequence[float], level: float = 0.95, n_boot: int = 2000, seed: int = 0
) -> tuple[float, float, float]:
    """Mean and percentile-bootstrap confidence interval."""
    x = _vector("x", x)
    level = check_finite("level", level)
    if not (0.0 < level < 1.0):
        raise ValueError(f"level must be in (0, 1), got {level}")
    n_boot = check_int("n_boot", n_boot, minimum=1)
    if x.size == 1:
        return float(x[0]), float(x[0]), float(x[0])
    rng = np.random.default_rng(seed)
    boots = rng.choice(x, size=(n_boot, x.size), replace=True).mean(axis=1)
    lo, hi = np.quantile(boots, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(x.mean()), float(lo), float(hi)


def recovery_metrics(
    true: np.ndarray, est: np.ndarray, lower: float, upper: float
) -> dict[str, float]:
    """Per-parameter recovery summary across ``K`` synthetic agents (arrays of shape ``(K,)``)."""
    true = _vector("true", true)
    est = _vector("est", est, size=true.size)
    lower, upper = check_finite("lower", lower), check_finite("upper", upper)
    if upper <= lower:
        raise ValueError(f"upper must be greater than lower, got [{lower}, {upper}]")
    err = est - true
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((true - true.mean()) ** 2))
    r = float(np.corrcoef(true, est)[0, 1]) if true.std() > 0 and est.std() > 0 else float("nan")
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "nrmse": float(np.sqrt(np.mean(err**2)) / (upper - lower)),
        "bias": float(err.mean()),
        "pearson_r": r,
        "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
    }


def credible_interval_coverage(true: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    """Fraction of agents whose true value lies inside its credible interval."""
    true = _vector("true", true)
    lo = _vector("lo", lo, size=true.size)
    hi = _vector("hi", hi, size=true.size)
    if np.any(lo > hi):
        raise ValueError("credible interval lower bound exceeds its upper bound")
    return float(np.mean((true >= lo) & (true <= hi)))


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """``q``-quantile of a weighted sample (weights need not be normalised)."""
    values = _vector("values", values)
    weights = _weights(weights, values.size)
    q = check_finite("q", q)
    if not (0.0 <= q <= 1.0):
        raise ValueError(f"q must be in [0, 1], got {q}")
    order = np.argsort(values)
    ws = weights[order]
    cw = np.cumsum(ws)
    cw /= cw[-1]
    idx = max(int(np.searchsorted(cw, q)), int(np.argmax(ws > 0)))  # never pick a zero-weight atom
    return float(values[order][min(idx, values.size - 1)])


def posterior_correlation(theta: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted correlation matrix of posterior particles (identifiability diagnostic).

    ``weights`` are normalised internally (the correlation is invariant to their scale).
    """
    try:
        theta = np.array(theta, dtype=float)
    except (TypeError, ValueError) as err:
        raise ValueError("theta must be a numeric 2-D array") from err
    if theta.ndim != 2 or theta.shape[0] == 0 or theta.shape[1] == 0:
        raise ValueError(f"theta must be a non-empty 2-D array (particles, parameters), got {theta.shape}")
    if not np.all(np.isfinite(theta)):
        raise ValueError("theta must contain only finite values")
    w = _weights(weights, theta.shape[0])
    w = w / w.sum()
    mu = w @ theta
    d = theta - mu
    cov = (d * w[:, None]).T @ d
    sd = np.sqrt(np.diag(cov))
    sd[sd == 0] = np.nan
    return cov / np.outer(sd, sd)
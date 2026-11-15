"""Risk measures for risk-sensitive planning.

The paper (Shen & Dayan, eLife 2025) evaluates a Bayes-adaptive MDP under a
*nested conditional value at risk* (nCVaR) objective (Gagne & Dayan, 2022).

Definitions used here
---------------------
For a discrete random return ``X`` with atoms ``x_i`` and probabilities ``p_i``,
the lower-tail conditional value at risk at level ``alpha`` in (0, 1] is the
expected value of ``X`` over the worst ``alpha`` fraction of probability mass::

    CVaR_alpha(X) = (1 / alpha) * integral_0^alpha  VaR_u(X) du

* ``alpha = 1``  -> CVaR is the ordinary expectation (risk-neutral).
* ``alpha -> 0`` -> CVaR tends to ``min(X)`` (maximally pessimistic).

*Nested* CVaR applies this operator at every step of the Bellman recursion::

    V(s) = max_a  CVaR_alpha_{s' ~ p(.|s,a)} [ r(s,a,s') + gamma * V(s') ]

This is **not** the same as maximising ``E[return] - lambda * P(bad outcome)``.
A reward penalty is linear in the probabilities; CVaR re-weights them by a
state-dependent factor in ``[0, 1/alpha]`` that depends on the *ranking* of the
successor values.  ``tests/test_risk.py`` contains a concrete counter-example.

Three mathematically equivalent forms are implemented so that each can be used
to validate the others:

``cvar``           sort-and-accumulate (used by the planner);
``cvar_dual``      Rockafellar-Uryasev: ``max_rho  rho - E[(rho - X)^+] / alpha``;
``cvar_envelope``  worst-case expectation over the risk envelope
                   ``{q : 0 <= q_i <= p_i / alpha, sum q = 1}``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from risklab._validation import check_finite

_TOL = 1e-9


def validate_distribution(probs: Sequence[float]) -> None:
    """Raise ``ValueError`` unless ``probs`` is a valid probability vector."""
    arr = np.asarray(probs, dtype=float)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("probs must be a non-empty 1-D sequence")
    if np.any(arr < -_TOL) or not np.all(np.isfinite(arr)):
        raise ValueError(f"probabilities must be finite and non-negative, got {arr}")
    if abs(arr.sum() - 1.0) > 1e-7:
        raise ValueError(f"probabilities must sum to 1, got sum={arr.sum():.12f}")


def validate_alpha(alpha: float) -> None:
    """Raise ``ValueError`` unless ``0 < alpha <= 1``."""
    a = check_finite("alpha", alpha)  # NaN/inf/non-numeric rejected before the range test
    if not (0.0 < a <= 1.0):
        raise ValueError(f"alpha must satisfy 0 < alpha <= 1, got {a}")


def _atoms(values: Sequence[float], probs: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """Validated ``(values, probs)`` float arrays: 1-D, equal length, finite values, valid distribution."""
    try:
        x = np.array(values, dtype=float)
        p = np.array(probs, dtype=float)
    except (TypeError, ValueError) as err:
        raise ValueError("values and probs must be numeric sequences") from err
    if x.ndim != 1 or x.size == 0:
        raise ValueError("values must be a non-empty 1-D sequence")
    if x.shape != p.shape:
        raise ValueError("values and probs must have equal length")
    if not np.all(np.isfinite(x)):
        raise ValueError("values must be finite (NaN/inf outcomes make CVaR undefined)")
    validate_distribution(p)
    return x, np.clip(p, 0.0, None)


def cvar(
    values: Sequence[float],
    probs: Sequence[float],
    alpha: float,
    *,
    check: bool = True,
) -> float:
    """Lower-tail CVaR of a discrete distribution.

    Parameters
    ----------
    values, probs
        Atoms and their probabilities.
    alpha
        Risk level in ``(0, 1]``.  Smaller means more risk-averse.
    check
        Validate inputs.  The planner disables this in its inner loop after
        validating parameters once.

    Returns
    -------
    float
        Expected value of the worst ``alpha`` fraction of the distribution.
    """
    if check:
        validate_alpha(alpha)
        x, p = _atoms(values, probs)
        values, probs = x.tolist(), p.tolist()
    n = len(values)
    if n == 1:
        return float(values[0])
    if alpha >= 1.0:
        return float(sum(v * p for v, p in zip(values, probs)))
    order = sorted(range(n), key=values.__getitem__)
    remaining = alpha
    total = 0.0
    for i in order:
        p = probs[i]
        take = p if p < remaining else remaining
        total += take * values[i]
        remaining -= take
        if remaining <= 1e-15:
            break
    return total / alpha


def cvar_dual(values: Sequence[float], probs: Sequence[float], alpha: float) -> float:
    """CVaR via the Rockafellar-Uryasev variational formula.

    ``CVaR_alpha(X) = max_rho { rho - E[(rho - X)^+] / alpha }``.  The objective is
    concave and piecewise linear in ``rho`` with kinks at the atoms, so the maximum
    is attained at one of the ``x_i``.
    """
    validate_alpha(alpha)
    x, p = _atoms(values, probs)
    best = -np.inf
    for rho in x:
        best = max(best, rho - float(np.sum(p * np.maximum(rho - x, 0.0))) / alpha)
    return float(best)


def cvar_envelope(values: Sequence[float], probs: Sequence[float], alpha: float) -> float:
    """CVaR as a worst-case expectation over the risk envelope, via a linear program.

    ``CVaR_alpha(X) = min { sum_i q_i x_i : 0 <= q_i <= p_i / alpha, sum_i q_i = 1 }``.

    This is the formulation used in the paper's proof of its Bellman equation.  It is
    solved with ``scipy.optimize.linprog`` so that it is independent of the
    sort-based implementation.
    """
    from scipy.optimize import linprog

    validate_alpha(alpha)
    x, p = _atoms(values, probs)
    res = linprog(
        c=x,
        A_eq=np.ones((1, x.size)),
        b_eq=[1.0],
        bounds=[(0.0, pi / alpha) for pi in p],
        method="highs",
    )
    if not res.success:  # pragma: no cover - defensive
        raise RuntimeError(f"risk-envelope LP failed: {res.message}")
    return float(res.fun)


def tail_weights(values: Sequence[float], probs: Sequence[float], alpha: float) -> np.ndarray:
    """Distorted probabilities ``q_i`` that realise ``CVaR_alpha`` (``sum q_i x_i``).

    Useful for interpretation: ``q_i / p_i`` is the factor by which outcome ``i`` is
    over-weighted (maximum ``1/alpha``) and is zero for outcomes outside the tail.
    """
    validate_alpha(alpha)
    x, p = _atoms(values, probs)
    q = np.zeros_like(p)
    remaining = alpha
    for i in np.argsort(x, kind="stable"):
        take = min(p[i], remaining)
        q[i] = take / alpha
        remaining -= take
        if remaining <= 1e-15:
            break
    return q
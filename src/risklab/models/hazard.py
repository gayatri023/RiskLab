"""Adaptive noisy-or hazard model (Shen & Dayan 2025, Sec. 2.2.2 and 4.3).

Generative model
----------------
Each ``theta_j`` (``j = 2..T``) is a persistent, unknown propensity of the object to
attract a predator; ``theta_1 = 0`` (the approach turn itself is safe) and

    theta_j ~ Beta(a_j, b_j)   independently.

Every time the agent *reaches* duration ``tau`` (``tau`` consecutive turns at the
object) a detection event is generated as a noisy-or of ``tau`` fresh Bernoulli causes::

    X_tau = Z_1 OR ... OR Z_tau,    Z_j | theta_j ~ Bernoulli(theta_j).

The per-step detection probability is therefore the *hazard function* ``h(tau)``,
which is increasing in ``tau`` (a predator accumulating evidence about its prey).

Results implemented here (each is verified in ``tests/test_hazard.py``)
-----------------------------------------------------------------------
1. Posterior-predictive hazard (paper Eq. 8; exact because the ``theta_j`` are
   independent)::

       h(tau) = P(X_tau = 1 | data) = 1 - prod_{j=2..tau} (1 - mu_j),     mu_j = a_j/(a_j+b_j).

2. Recursion (paper Eq. 9): ``h(tau) = h(tau-1) + (1 - h(tau-1)) * mu_tau``.
   Hence ``h`` is non-decreasing in ``tau`` and *generalises*: anything that lowers
   ``h(tau-1)`` (e.g. surviving short bouts) lowers ``h(tau)`` for every longer duration.

3. Negative observation ``X_tau = 0`` (paper Eq. 7): the likelihood is
   ``prod_{j<=tau} (1 - theta_j)``, which is conjugate to the Beta priors, so the exact
   posterior is obtained by ``b_j += 1`` for **every** ``j = 2..tau``.

4. Positive observation ``X_tau = 1`` (**extension, not in the paper**): the exact
   posterior is a signed mixture of Beta products (the paper notes inference in the
   noisy-or is intractable in general).  We use *assumed-density filtering*: the exact
   marginal mean and variance of each ``theta_j`` are computed in closed form and
   projected back onto a Beta.  Posterior *means* are exact; variances are projected.
   This is only exercised when a simulated world contains a real predator.

5. ``(mean, std)`` -> pseudocounts (paper Sec. 4.3.1): ``kappa = m(1-m)/s^2 - 1``,
   which requires ``s^2 < m(1-m)``.

Beliefs are stored as a flat tuple ``(a_2, b_2, ..., a_T, b_T)`` so that hyperstates are
hashable (the planner memoises on them).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

FIRST_HAZARD_DURATION = 2  # theta_1 = 0 by construction


def beta_from_mean_std(mean: float, std: float) -> tuple[float, float]:
    """Convert (mean, std) of a Beta distribution to pseudocounts ``(a, b)``."""
    if not (0.0 < mean < 1.0):
        raise ValueError(f"mean must be in (0, 1), got {mean}")
    if not std > 0.0:
        raise ValueError(f"std must be positive, got {std}")
    var = std * std
    if var >= mean * (1.0 - mean):
        raise ValueError(
            f"infeasible Beta moments: std^2={var:.6g} must be < mean*(1-mean)={mean * (1 - mean):.6g}"
        )
    kappa = mean * (1.0 - mean) / var - 1.0
    return mean * kappa, (1.0 - mean) * kappa


def mean_std_from_beta(a: float, b: float) -> tuple[float, float]:
    """Inverse of :func:`beta_from_mean_std`."""
    if a <= 0 or b <= 0:
        raise ValueError("pseudocounts must be positive")
    n = a + b
    return a / n, float(np.sqrt(a * b / (n * n * (n + 1.0))))


def counts_from_priors(means: Sequence[float], stds: Sequence[float]) -> tuple[float, ...]:
    """Flat belief tuple ``(a_2, b_2, ..., a_T, b_T)`` from per-duration prior moments."""
    if len(means) != len(stds):
        raise ValueError("means and stds must have the same length")
    out: list[float] = []
    for m, s in zip(means, stds):
        a, b = beta_from_mean_std(float(m), float(s))
        out.extend((a, b))
    return tuple(out)


# --------------------------------------------------------------------------------------
# Pure functions on flat belief tuples (used by the planner's inner loop)
# --------------------------------------------------------------------------------------
def posterior_mean(counts: tuple[float, ...], j: int) -> float:
    """``mu_j = E[theta_j | data]`` (0 for ``j < 2``)."""
    if j < FIRST_HAZARD_DURATION:
        return 0.0
    i = 2 * (j - FIRST_HAZARD_DURATION)
    a, b = counts[i], counts[i + 1]
    return a / (a + b)


def cumulative_hazard(counts: tuple[float, ...], tau: int) -> float:
    """``h(tau) = 1 - prod_{j=2..tau}(1 - mu_j)``; ``h(1) = 0``."""
    surv = 1.0
    for j in range(FIRST_HAZARD_DURATION, tau + 1):
        i = 2 * (j - FIRST_HAZARD_DURATION)
        a, b = counts[i], counts[i + 1]
        surv *= b / (a + b)
    return 1.0 - surv


def _adf_detect_update(counts: tuple[float, ...], tau: int) -> tuple[float, ...]:
    """Assumed-density update after the positive observation ``X_tau = 1``."""
    js = range(FIRST_HAZARD_DURATION, tau + 1)
    surv = [1.0 - posterior_mean(counts, j) for j in js]
    total_surv = 1.0
    for x in surv:
        total_surv *= x
    h = 1.0 - total_surv
    out = list(counts)
    for k, j in enumerate(js):
        i = 2 * (j - FIRST_HAZARD_DURATION)
        a, b = counts[i], counts[i + 1]
        n = a + b
        m1 = a / n
        m2 = a * (a + 1.0) / (n * (n + 1.0))
        m3 = a * (a + 1.0) * (a + 2.0) / (n * (n + 1.0) * (n + 2.0))
        s_other = total_surv / surv[k] if surv[k] > 0 else 0.0
        # posterior of theta_j  ∝  Beta_j(theta) * [1 - (1 - theta) * s_other]
        mean = (m1 - s_other * (m1 - m2)) / h
        second = (m2 - s_other * (m2 - m3)) / h
        var = max(second - mean * mean, 1e-12)
        mean = min(max(mean, 1e-9), 1.0 - 1e-9)
        var = min(var, mean * (1.0 - mean) * (1.0 - 1e-9))
        kappa = mean * (1.0 - mean) / var - 1.0
        out[i], out[i + 1] = mean * kappa, (1.0 - mean) * kappa
    return tuple(out)


def update_counts(counts: tuple[float, ...], tau: int, detected: bool) -> tuple[float, ...]:
    """Posterior update after observing ``X_tau``.

    ``detected = False``: exact conjugate update, ``b_j += 1`` for ``j = 2..tau``.
    ``detected = True``: assumed-density projection (extension, see module docstring).
    """
    if tau < FIRST_HAZARD_DURATION:
        return counts
    if detected:
        return _adf_detect_update(counts, tau)
    out = list(counts)
    for j in range(FIRST_HAZARD_DURATION, tau + 1):
        out[2 * (j - FIRST_HAZARD_DURATION) + 1] += 1.0
    return tuple(out)


# --------------------------------------------------------------------------------------
# User-facing wrapper
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class NoisyOrHazard:
    """Immutable belief over the noisy-or hazard parameters ``theta_2 .. theta_T``."""

    counts: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.counts) == 0 or len(self.counts) % 2 != 0:
            raise ValueError("counts must contain (a, b) pairs, one pair per duration >= 2")
        if any(c <= 0 or not np.isfinite(c) for c in self.counts):
            raise ValueError("all Beta pseudocounts must be positive and finite")

    # -- construction -----------------------------------------------------------------
    @classmethod
    def from_mean_std(cls, means: Sequence[float], stds: Sequence[float]) -> NoisyOrHazard:
        return cls(counts_from_priors(means, stds))

    @classmethod
    def from_pseudocounts(cls, a: Sequence[float], b: Sequence[float]) -> NoisyOrHazard:
        if len(a) != len(b):
            raise ValueError("a and b must have the same length")
        flat: list[float] = []
        for ai, bi in zip(a, b):
            flat.extend((float(ai), float(bi)))
        return cls(tuple(flat))

    # -- basic properties ---------------------------------------------------------------
    @property
    def max_duration(self) -> int:
        return len(self.counts) // 2 + FIRST_HAZARD_DURATION - 1

    def _check_tau(self, tau: int) -> None:
        if not (1 <= tau <= self.max_duration):
            raise ValueError(f"tau must be in [1, {self.max_duration}], got {tau}")

    def pseudocounts(self, tau: int) -> tuple[float, float]:
        self._check_tau(tau)
        if tau < FIRST_HAZARD_DURATION:
            raise ValueError("theta_1 is fixed at 0 and has no Beta belief")
        i = 2 * (tau - FIRST_HAZARD_DURATION)
        return self.counts[i], self.counts[i + 1]

    def mean(self, tau: int) -> float:
        """Posterior mean ``mu_tau``."""
        self._check_tau(tau)
        return posterior_mean(self.counts, tau)

    def std(self, tau: int) -> float:
        """Posterior standard deviation of ``theta_tau`` (0 for ``tau == 1``)."""
        self._check_tau(tau)
        if tau < FIRST_HAZARD_DURATION:
            return 0.0
        return mean_std_from_beta(*self.pseudocounts(tau))[1]

    # -- hazard ---------------------------------------------------------------------------
    def hazard(self, tau: int) -> float:
        """Posterior-predictive detection probability ``h(tau)`` (paper Eq. 8)."""
        self._check_tau(tau)
        return cumulative_hazard(self.counts, tau)

    def hazard_curve(self) -> np.ndarray:
        """``[h(1), ..., h(T)]``."""
        return np.array([self.hazard(t) for t in range(1, self.max_duration + 1)])

    # -- learning -------------------------------------------------------------------------
    def update(self, tau: int, detected: bool) -> NoisyOrHazard:
        """Update after observing ``X_tau`` on reaching duration ``tau``."""
        self._check_tau(tau)
        return NoisyOrHazard(update_counts(self.counts, tau, detected))

    def update_bout(self, duration: int, detected: bool = False) -> NoisyOrHazard:
        """Update for a whole bout of ``duration`` turns at the object.

        Applies :meth:`update` for ``tau = 2..duration``: survival at every step, except
        that ``detected=True`` makes the *last* observation positive (a bout ends on
        detection).
        """
        self._check_tau(duration)
        belief = self
        for tau in range(FIRST_HAZARD_DURATION, duration + 1):
            belief = belief.update(tau, detected and tau == duration)
        return belief

    # -- reporting ------------------------------------------------------------------------
    def summary(self) -> dict[str, list[float]]:
        """Posterior summaries (for experiment logs)."""
        taus = list(range(FIRST_HAZARD_DURATION, self.max_duration + 1))
        return {
            "tau": [float(t) for t in taus],
            "mean": [self.mean(t) for t in taus],
            "std": [self.std(t) for t in taus],
            "hazard": [self.hazard(t) for t in taus],
        }

"""Approximate Bayesian Computation - Sequential Monte Carlo (Toni et al., 2009).

Algorithm
---------
* Prior: uniform on the box ``[lower, upper]``.
* Population 0 is a prior sample accepted unconditionally (``epsilon = inf``).
* Population ``t >= 1`` has ``epsilon_t`` = a low quantile (default 30%) of the distances of
  population ``t - 1``.  A candidate is built by choosing a previous particle with probability
  equal to its weight and perturbing it with a Gaussian kernel whose covariance is the
  weighted covariance of the previous population times Silverman's factor squared.
  It is **accepted only if its distance is <= epsilon_t**.
* Importance weight of an accepted particle: ``prior(theta) / sum_j w_j K(theta | theta_j)``.

Correctness decisions (evidence in ``docs/audits/ABC_SMC_AUDIT.md``)
--------------------------------------------------------------------
1. **No relabelling of rejected particles.**  A population is *completed* only when exactly
   ``n_particles`` candidates have distance <= epsilon.  If the simulation budget is
   exhausted first, the partial population is stored separately as ``result.incomplete`` and
   sampling stops; it is never merged into ``result.populations`` or ``result.posterior``.
2. **Exact importance weights under a bounded prior.**  The kernel acts in an unbounded
   *logit space*, ``z = logit((theta - lower) / (upper - lower))``.  Every Gaussian proposal
   therefore maps back inside the prior box, so no candidate is discarded and no
   truncation normalising constant is needed.  The uniform prior on ``theta`` is the density
   ``prod_i sigmoid(z_i) (1 - sigmoid(z_i))`` in ``z`` space, and the weight is exactly
   ``p_z(z) / sum_j w_j N(z | z_j, Sigma)``.  (This replaces a Gaussian kernel on ``theta``
   truncated by rejection but weighted as if untruncated.)
3. **Log-space arithmetic.**  Weights are computed with log densities and log-sum-exp.

The sampler is model-agnostic: it needs ``simulate(theta, rng) -> statistics`` and a
``distance``.  Correctness is checked on problems with known posteriors
(``tests/test_abc_smc.py``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.special import expit, log_expit, logsumexp

from risklab._validation import check_finite, check_int

_LOG_2PI = float(np.log(2.0 * np.pi))
_U_CLIP = 1e-12  # keeps logit finite for particles numerically on the boundary


class PopulationInvariantError(AssertionError):
    """Raised by :meth:`Population.validate` when a completed population is inconsistent."""


@dataclass
class Population:
    """A *completed* ABC-SMC population: exactly ``n_requested`` accepted particles."""

    theta: np.ndarray  # (N, d), original parameter space
    log_weights: np.ndarray  # (N,), normalised: logsumexp == 0
    distances: np.ndarray  # (N,)
    epsilon: float  # acceptance threshold (inf for population 0)
    n_simulations: int  # simulations used to build this population
    n_requested: int
    status: str = "completed"
    lower: np.ndarray | None = None  # prior box, used to validate particles
    upper: np.ndarray | None = None

    @property
    def weights(self) -> np.ndarray:
        return np.exp(self.log_weights)

    @property
    def n_accepted(self) -> int:
        return int(self.theta.shape[0])

    @property
    def acceptance_rate(self) -> float:
        return self.n_accepted / max(self.n_simulations, 1)

    @property
    def ess(self) -> float:
        """Effective sample size ``1 / sum w^2``."""
        return float(np.exp(-logsumexp(2.0 * self.log_weights)))

    def mean(self) -> np.ndarray:
        return self.weights @ self.theta

    def cov(self) -> np.ndarray:
        d = self.theta - self.mean()
        return (d * self.weights[:, None]).T @ d

    def resample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return self.theta[rng.choice(self.n_accepted, size=n, p=self.weights)]

    def quantile(self, q: float, dim: int) -> float:
        order = np.argsort(self.theta[:, dim])
        cw = np.cumsum(self.weights[order])
        return float(self.theta[order[min(np.searchsorted(cw, q), self.n_accepted - 1)], dim])

    def validate(self, tol: float = 1e-9) -> None:
        """Assert the invariants every completed population must satisfy."""
        if self.status != "completed":
            raise PopulationInvariantError(f"status is {self.status!r}")
        n = self.theta.shape[0] if self.theta.ndim == 2 else -1
        if self.theta.ndim != 2 or self.distances.shape != (n,) or self.log_weights.shape != (n,):
            raise PopulationInvariantError("theta, distances and log_weights must have matching lengths")
        if not np.all(np.isfinite(self.theta)):
            raise PopulationInvariantError("particles must be finite")
        if self.lower is not None and self.upper is not None and (
            np.any(self.theta < self.lower - tol) or np.any(self.theta > self.upper + tol)
        ):
            raise PopulationInvariantError("particles must lie inside the prior bounds")
        if np.isnan(self.epsilon) or self.epsilon < 0:
            raise PopulationInvariantError("epsilon must be non-negative and not NaN")
        if not np.all(np.isfinite(self.distances)) or np.any(self.distances < 0):
            raise PopulationInvariantError("distances must be finite and non-negative")
        if self.n_accepted != self.n_requested:
            raise PopulationInvariantError(
                f"{self.n_accepted} accepted particles but {self.n_requested} were requested"
            )
        if np.any(self.distances > self.epsilon + tol):
            raise PopulationInvariantError(
                f"{int(np.sum(self.distances > self.epsilon + tol))} particles have distance > epsilon"
            )
        w = self.weights
        if not np.all(np.isfinite(w)) or np.any(w < 0) or abs(w.sum() - 1.0) > 1e-8:
            raise PopulationInvariantError("weights must be finite, non-negative and sum to 1")


@dataclass
class IncompletePopulation:
    """Accepted-so-far particles of a population whose simulation budget ran out.

    Kept for diagnostics only; it is *not* a posterior sample.
    """

    theta: np.ndarray
    distances: np.ndarray
    epsilon: float
    n_simulations: int
    n_requested: int
    reason: str = "budget_exhausted"

    @property
    def n_accepted(self) -> int:
        return int(self.theta.shape[0])

    @property
    def acceptance_rate(self) -> float:
        return self.n_accepted / max(self.n_simulations, 1)


@dataclass
class ABCResult:
    populations: list[Population]  # completed populations only
    total_simulations: int
    lower: np.ndarray
    upper: np.ndarray
    n_populations_requested: int
    incomplete: IncompletePopulation | None = None
    history: dict[str, list[float]] = field(default_factory=dict)

    @property
    def is_complete(self) -> bool:
        """True iff all requested populations were completed."""
        return self.incomplete is None and len(self.populations) == self.n_populations_requested

    @property
    def termination_reason(self) -> str:
        if self.is_complete:
            return "completed"
        return self.incomplete.reason if self.incomplete else "stopped"

    @property
    def posterior(self) -> Population:
        """Last *completed* population.  Check :attr:`is_complete` before treating it as final."""
        return self.populations[-1]


class ABCBudgetExhausted(RuntimeError):
    """Raised when ``raise_on_incomplete=True`` and a population cannot be completed."""


# --------------------------------------------------------------------------------------
# helpers (module-level so that they can be unit-tested in isolation)
# --------------------------------------------------------------------------------------
def silverman_factor(n_eff: float, d: int) -> float:
    """Silverman's rule-of-thumb bandwidth multiplier for ``d``-dimensional data."""
    return (4.0 / (d + 2.0)) ** (1.0 / (d + 4.0)) * n_eff ** (-1.0 / (d + 4.0))


def to_logit(theta: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    u = np.clip((np.asarray(theta, float) - lower) / (upper - lower), _U_CLIP, 1.0 - _U_CLIP)
    return np.log(u) - np.log1p(-u)


def from_logit(z: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    return lower + (upper - lower) * expit(z)


def log_uniform_prior_in_logit_space(z: np.ndarray) -> np.ndarray:
    """``log p_z(z)`` for ``theta ~ U(box)``: ``sum_i log sigmoid(z_i) + log sigmoid(-z_i)``.

    Derived from ``p_z(z) = p_theta(theta) |d theta / d z|`` with ``d theta / dz = (u - l) s (1 - s)``;
    constant factors cancel in the normalised weights.
    """
    return np.sum(log_expit(z) + log_expit(-z), axis=-1)


def log_gaussian_kernel_matrix(z_new: np.ndarray, z_prev: np.ndarray, chol: np.ndarray) -> np.ndarray:
    """``log N(z_new[i] | z_prev[j], Sigma)`` for every pair, shape ``(N_new, N_prev)``."""
    d = chol.shape[0]
    diff = z_new[:, None, :] - z_prev[None, :, :]  # (n, m, d)
    # solve L y = diff for every pair; Mahalanobis^2 = |y|^2
    y = np.linalg.solve(chol, diff.reshape(-1, d).T).T.reshape(diff.shape)
    maha = np.sum(y * y, axis=-1)
    log_det = 2.0 * np.sum(np.log(np.diag(chol)))
    return -0.5 * (d * _LOG_2PI + log_det + maha)


def importance_log_weights(
    z_new: np.ndarray, z_prev: np.ndarray, log_w_prev: np.ndarray, chol: np.ndarray
) -> np.ndarray:
    """Normalised log importance weights ``log[ p_z(z_new) / sum_j w_j N(z_new | z_j, Sigma) ]``."""
    log_q = logsumexp(log_gaussian_kernel_matrix(z_new, z_prev, chol) + log_w_prev[None, :], axis=1)
    lw = log_uniform_prior_in_logit_space(z_new) - log_q
    return lw - logsumexp(lw)


def _evaluate(simulate, distance, theta, observed, rng) -> float:
    """One simulation + distance, rejecting malformed statistics and invalid distances."""
    stats = np.asarray(simulate(theta, rng), dtype=float)
    if stats.shape != observed.shape:
        raise ValueError(f"simulate() must return statistics of shape {observed.shape}, got {stats.shape}")
    if not np.all(np.isfinite(stats)):
        raise ValueError("simulate() returned non-finite statistics")
    raw = np.asarray(distance(stats, observed), dtype=float)
    if raw.ndim != 0:
        raise ValueError(f"distance() must return a scalar, got shape {raw.shape}")
    d = float(raw)
    if not np.isfinite(d) or d < 0.0:
        raise ValueError(f"distance() must return a finite non-negative number, got {d}")
    return d


def _weighted_cov(z: np.ndarray, log_w: np.ndarray) -> np.ndarray:
    w = np.exp(log_w)
    mean = w @ z
    dz = z - mean
    denom = 1.0 - float(np.sum(w * w))
    return (dz * w[:, None]).T @ dz / max(denom, 1e-12)


# --------------------------------------------------------------------------------------
# sampler
# --------------------------------------------------------------------------------------
def abc_smc(
    simulate: Callable[[np.ndarray, np.random.Generator], np.ndarray],
    observed: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    distance: Callable[[np.ndarray, np.ndarray], float],
    *,
    n_particles: int = 100,
    n_populations: int = 6,
    quantile: float = 0.3,
    min_epsilon: float = 0.0,
    max_sim_per_population: int | None = None,
    raise_on_incomplete: bool = False,
    seed: int | None = None,
) -> ABCResult:
    """Run ABC-SMC with a uniform prior on ``[lower, upper]``.

    Parameters
    ----------
    max_sim_per_population
        Simulation budget for building one population (default ``200 * n_particles``).  If it
        is exhausted before ``n_particles`` candidates are accepted, the run stops: the partial
        population is returned as ``result.incomplete`` (or :class:`ABCBudgetExhausted` is
        raised when ``raise_on_incomplete``), and ``result.posterior`` remains the last
        *completed* population.
    min_epsilon
        Lower bound on the adaptive threshold.

    Returns
    -------
    ABCResult
        Check ``result.is_complete`` before interpreting ``result.posterior`` as final.
    """
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    observed = np.asarray(observed, dtype=float)
    if not (np.all(np.isfinite(lower)) and np.all(np.isfinite(upper)) and np.all(np.isfinite(observed))):
        raise ValueError("lower, upper and observed must be finite")
    if lower.shape != upper.shape or lower.ndim != 1 or np.any(upper <= lower):
        raise ValueError("lower/upper must be 1-D arrays with upper > lower")
    if not (callable(simulate) and callable(distance)):
        raise ValueError("simulate and distance must be callable")
    if observed.ndim != 1 or observed.size == 0:
        raise ValueError(f"observed must be a non-empty 1-D vector, got shape {observed.shape}")
    n_particles = check_int("n_particles", n_particles, minimum=5)
    n_populations = check_int("n_populations", n_populations, minimum=1)
    quantile = check_finite("quantile", quantile)
    if not (0.0 < quantile < 1.0):
        raise ValueError(f"quantile must be in (0, 1), got {quantile}")
    min_epsilon = check_finite("min_epsilon", min_epsilon)
    if min_epsilon < 0.0:
        raise ValueError(f"min_epsilon must be >= 0, got {min_epsilon}")
    if seed is not None:
        seed = check_int("seed", seed, minimum=0)
    d = lower.size
    rng = np.random.default_rng(seed)
    if max_sim_per_population is None:
        cap = 200 * n_particles
    else:
        cap = check_int("max_sim_per_population", max_sim_per_population, minimum=1)

    # ---- population 0: prior sample, accepted unconditionally (epsilon = inf)
    theta0 = rng.uniform(lower, upper, size=(n_particles, d))
    dist0 = np.array([_evaluate(simulate, distance, t, observed, rng) for t in theta0])
    log_w0 = np.full(n_particles, -np.log(n_particles))
    pop0 = Population(theta0, log_w0, dist0, np.inf, n_particles, n_particles, lower=lower, upper=upper)
    pop0.validate()
    pops = [pop0]
    total = n_particles
    hist: dict[str, list[float]] = {
        "epsilon": [np.inf],
        "n_simulations": [float(n_particles)],
        "acceptance_rate": [1.0],
        "ess": [pop0.ess],
    }
    incomplete: IncompletePopulation | None = None

    for _t in range(1, n_populations):
        prev = pops[-1]
        eps = max(float(np.quantile(prev.distances, quantile)), min_epsilon)
        z_prev = to_logit(prev.theta, lower, upper)
        cov = _weighted_cov(z_prev, prev.log_weights) * silverman_factor(prev.ess, d) ** 2
        cov += 1e-8 * np.eye(d)
        chol = np.linalg.cholesky(cov)
        probs = prev.weights

        acc_z: list[np.ndarray] = []
        acc_d: list[float] = []
        sims = 0
        while len(acc_z) < n_particles and sims < cap:
            base = z_prev[rng.choice(n_particles, p=probs)]
            z = base + chol @ rng.standard_normal(d)
            dist = _evaluate(simulate, distance, from_logit(z, lower, upper), observed, rng)
            sims += 1
            if dist <= eps:  # the ONLY route into a population
                acc_z.append(z)
                acc_d.append(float(dist))
        total += sims

        if len(acc_z) < n_particles:
            th = from_logit(np.array(acc_z), lower, upper) if acc_z else np.empty((0, d))
            incomplete = IncompletePopulation(th, np.array(acc_d), eps, sims, n_particles)
            hist["epsilon"].append(eps)
            hist["n_simulations"].append(float(sims))
            hist["acceptance_rate"].append(len(acc_z) / max(sims, 1))
            hist["ess"].append(float("nan"))
            if raise_on_incomplete:
                raise ABCBudgetExhausted(
                    f"population {len(pops)}: only {len(acc_z)}/{n_particles} particles accepted in "
                    f"{sims} simulations (epsilon={eps:.4g})"
                )
            break

        z_new = np.array(acc_z)
        log_w = importance_log_weights(z_new, z_prev, prev.log_weights, chol)
        pop = Population(from_logit(z_new, lower, upper), log_w, np.array(acc_d), eps, sims, n_particles,
                         lower=lower, upper=upper)
        pop.validate()
        pops.append(pop)
        hist["epsilon"].append(eps)
        hist["n_simulations"].append(float(sims))
        hist["acceptance_rate"].append(pop.acceptance_rate)
        hist["ess"].append(pop.ess)

    return ABCResult(pops, total, lower, upper, n_populations, incomplete, hist)


def normalised_l1(scale: np.ndarray | None = None) -> Callable[[np.ndarray, np.ndarray], float]:
    """Mean absolute difference between statistic vectors, optionally per-statistic scaled."""
    if scale is not None:
        scale = np.asarray(scale, dtype=float)
        if not np.all(np.isfinite(scale)) or np.any(scale <= 0):
            raise ValueError("scale must contain finite, strictly positive values")

    def dist(x: np.ndarray, y: np.ndarray) -> float:
        diff = np.abs(np.asarray(x, float) - np.asarray(y, float))
        if scale is not None:
            diff = diff / scale
        return float(diff.mean())

    return dist

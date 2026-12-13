"""Explicit, validated parameter containers.

Two groups of parameters are kept strictly separate (architectural principle 5):

``TaskParams``
    Constants of the decision problem that are *shared* by every simulated agent
    (costs, death probabilities, depletion rates).  In the paper these are fixed
    across animals; only the agent parameters below are fitted.

``AgentParams``
    The nine individual-difference parameters fitted per animal in the paper:
    risk level ``alpha`` (nCVaR), initial exploration pool ``G0``, forgetting rate
    ``f`` and the Beta hazard prior (``mean`` and ``std`` for each duration >= 2).

.. note::
   The pool constants ``R=1.1`` and ``K=0.89`` follow the published equations.
   Travel/death costs and detection/escape probabilities remain RiskLab calibration
   choices and must not be described as recovered paper parameters.  The explicit
   ``omega_confident`` override exists for legacy exploratory experiments only.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from risklab._validation import check_finite, check_int
from risklab.models.hazard import FIRST_HAZARD_DURATION, counts_from_priors


@dataclass(frozen=True)
class TaskParams:
    """Shared task constants for the exploration model.

    The paper specifies the exploration-pool depletion rates as
    ``omega_confident = R / G0`` and ``omega_cautious = K * omega_confident``,
    with ``R=1.1`` and ``K=0.89``.  Since ``G0`` is an individual-agent parameter,
    the default depletion rate is resolved by :meth:`depletion_rates` for each
    :class:`AgentParams` instance.

    ``omega_confident`` is retained as an optional explicit override for legacy
    exploratory experiments.  Leave it as ``None`` for the paper's parameterisation.
    """

    max_duration: int = 4
    min_duration: int = 2
    omega_confident: float | None = None  # explicit legacy/calibration override
    pool_reward_R: float = 1.1
    k_cautious: float = 0.89
    travel_cost: float = 0.9  # calibrated task cost; not a fitted animal parameter
    death_cost: float = 20.0
    p_death_confident: float = 0.6  # p1 in the model
    p_death_cautious: float = 0.12  # p2 < p1

    def __post_init__(self) -> None:
        check_int("max_duration", self.max_duration)
        check_int("min_duration", self.min_duration)
        for name in ("pool_reward_R", "k_cautious", "travel_cost", "death_cost",
                     "p_death_confident", "p_death_cautious"):
            check_finite(name, getattr(self, name))
        if self.omega_confident is not None:
            check_finite("omega_confident", self.omega_confident)
            if not (0.0 < self.omega_confident < 1.0):
                raise ValueError("omega_confident override must be in (0, 1)")
        if self.max_duration < FIRST_HAZARD_DURATION:
            raise ValueError("max_duration must be >= 2")
        if not (1 <= self.min_duration <= self.max_duration):
            raise ValueError("min_duration must be in [1, max_duration]")
        if self.pool_reward_R <= 0.0:
            raise ValueError("pool_reward_R must be positive")
        if not (0.0 < self.k_cautious <= 1.0):
            raise ValueError("k_cautious must be in (0, 1]")
        if self.travel_cost < 0 or self.death_cost < 0:
            raise ValueError("costs must be non-negative")
        for name in ("p_death_confident", "p_death_cautious"):
            if not (0.0 <= getattr(self, name) <= 1.0):
                raise ValueError(f"{name} must be in [0, 1]")
        if self.p_death_cautious > self.p_death_confident:
            raise ValueError("paper assumes p_death_cautious <= p_death_confident")

    def depletion_rates(self, g0: float) -> tuple[float, float]:
        """Return ``(omega_cautious, omega_confident)`` for an agent's ``G0``.

        The paper's default is ``omega_confident = 1.1 / G0`` and
        ``omega_cautious = 0.89 * omega_confident``.  An explicitly supplied
        ``omega_confident`` overrides the derived rate for legacy experiments.
        """
        g0 = check_finite("g0", g0)
        if g0 <= 0.0:
            raise ValueError("g0 must be positive")
        omega_confident = self.omega_confident
        if omega_confident is None:
            omega_confident = self.pool_reward_R / g0
        if not (0.0 < omega_confident < 1.0):
            raise ValueError(
                "derived omega_confident must be in (0, 1); "
                f"got {omega_confident:g} for G0={g0:g}"
            )
        return self.k_cautious * omega_confident, omega_confident

    @property
    def omega_cautious(self) -> float:
        """Legacy accessor available only when an explicit rate override is set.

        For paper-parameterised configurations, use ``depletion_rates(g0)`` because
        the rate depends on the individual agent's fitted ``G0``.
        """
        if self.omega_confident is None:
            raise AttributeError("omega_cautious depends on G0; call depletion_rates(g0)")
        return self.k_cautious * self.omega_confident

    @property
    def n_hazard_durations(self) -> int:
        return self.max_duration - FIRST_HAZARD_DURATION + 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TaskParams:
        return cls(**d)


@dataclass(frozen=True)
class AgentParams:
    """Individual-difference parameters of one simulated agent."""

    alpha: float = 1.0
    g0: float = 125.0
    forgetting: float = 0.22
    hazard_means: tuple[float, ...] = (0.20, 0.10, 0.05)
    hazard_stds: tuple[float, ...] = (0.18, 0.14, 0.10)
    _counts: tuple[float, ...] = field(init=False, repr=False, compare=False, default=())

    def __post_init__(self) -> None:
        for name in ("alpha", "g0", "forgetting"):
            check_finite(name, getattr(self, name))
        for seq in (self.hazard_means, self.hazard_stds):
            for x in seq:
                check_finite("hazard prior moment", x)
        if not (0.0 < self.alpha <= 1.0):
            raise ValueError("alpha must be in (0, 1]")
        if self.g0 <= 0:
            raise ValueError("g0 must be positive")
        if self.forgetting < 0:
            raise ValueError("forgetting must be non-negative")
        if len(self.hazard_means) != len(self.hazard_stds):
            raise ValueError("hazard_means and hazard_stds must have equal length")
        object.__setattr__(self, "hazard_means", tuple(float(x) for x in self.hazard_means))
        object.__setattr__(self, "hazard_stds", tuple(float(x) for x in self.hazard_stds))
        # Validates feasibility of every (mean, std) pair (raises ValueError otherwise).
        object.__setattr__(self, "_counts", counts_from_priors(self.hazard_means, self.hazard_stds))

    @property
    def prior_counts(self) -> tuple[float, ...]:
        """Flat Beta pseudocounts ``(a_2, b_2, ..., a_T, b_T)`` of the hazard prior."""
        return self._counts

    def check_compatible(self, task: TaskParams) -> None:
        # Resolve the G0-dependent exploration-pool rate and reject impossible rates early.
        task.depletion_rates(self.g0)
        if len(self.hazard_means) != task.n_hazard_durations:
            raise ValueError(
                f"agent has {len(self.hazard_means)} hazard priors but the task needs "
                f"{task.n_hazard_durations} (durations 2..{task.max_duration})"
            )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("_counts", None)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> AgentParams:
        d = dict(d)
        d["hazard_means"] = tuple(d["hazard_means"])
        d["hazard_stds"] = tuple(d["hazard_stds"])
        return cls(**d)

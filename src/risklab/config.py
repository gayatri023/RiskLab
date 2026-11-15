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
   The numerical defaults of :class:`TaskParams` were found by a random search
   (``experiments/calibration/search_task_constants.py``) for constants under which a
   "brave" reference agent shows the qualitative phenotype described in the paper
   (cautious start -> confident approach -> lower steady-state frequency) while a
   "timid" reference agent stays cautious, and then rounded.  They are *not* the paper's
   fitted constants, which cannot be read from the text (the equations are images).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from risklab._validation import check_finite, check_int
from risklab.models.hazard import FIRST_HAZARD_DURATION, counts_from_priors


@dataclass(frozen=True)
class TaskParams:
    """Shared constants of the exploration problem."""

    max_duration: int = 4
    min_duration: int = 2
    omega_confident: float = 0.05
    k_cautious: float = 0.78  # omega_cautious = K * omega_confident, K < 1 (paper reports 0.89)
    travel_cost: float = 0.9  # charged on every approach and every departure
    death_cost: float = 20.0
    p_death_confident: float = 0.6  # p1 in the paper
    p_death_cautious: float = 0.12  # p2 < p1 in the paper

    def __post_init__(self) -> None:
        check_int("max_duration", self.max_duration)
        check_int("min_duration", self.min_duration)
        for name in ("omega_confident", "k_cautious", "travel_cost", "death_cost",
                     "p_death_confident", "p_death_cautious"):
            check_finite(name, getattr(self, name))
        if self.max_duration < FIRST_HAZARD_DURATION:
            raise ValueError("max_duration must be >= 2")
        if not (1 <= self.min_duration <= self.max_duration):
            raise ValueError("min_duration must be in [1, max_duration]")
        if not (0.0 < self.omega_confident < 1.0):
            raise ValueError("omega_confident must be in (0, 1)")
        if not (0.0 < self.k_cautious <= 1.0):
            raise ValueError("k_cautious must be in (0, 1]")
        if self.travel_cost < 0 or self.death_cost < 0:
            raise ValueError("costs must be non-negative")
        for name in ("p_death_confident", "p_death_cautious"):
            if not (0.0 <= getattr(self, name) <= 1.0):
                raise ValueError(f"{name} must be in [0, 1]")
        if self.p_death_cautious > self.p_death_confident:
            raise ValueError("paper assumes p_death_cautious <= p_death_confident")

    @property
    def omega_cautious(self) -> float:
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

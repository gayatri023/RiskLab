"""Physical exploration environment (nest / object / retreat / imagined danger states).

State space (paper Fig. 3)
--------------------------
Real states:       ``NEST``, ``CAU`` (cautious object), ``CON`` (confident object), ``RETREAT``.
Imagined states:   ``DET_CAU``, ``DET_CON`` (detected), ``DEAD`` (absorbing).

The physical state is ``(loc, tau)`` where ``tau`` is the number of consecutive turns
spent at the object in the current bout (``tau = 0`` away from the object).  Hazard
resets on return to the nest because every bout restarts at ``tau = 1``.

Actions
-------
At the nest:    ``WAIT``, ``APPROACH_CAU``, ``APPROACH_CON``.
At the object:  ``STAY`` (allowed while ``tau < max_duration``) and ``LEAVE``
                (allowed once ``tau >= min_duration``; forced at ``max_duration``).
Elsewhere:      the transition is forced (``FORCED``).

This module is deliberately independent of the agent (architectural principle 1): it
knows nothing about beliefs, the exploration pool or risk.  It supplies

* pure transition functions shared by the simulator and by the agent's internal model;
* :class:`ExplorationEnv`, which samples the stochastic events (detection, death) using
  the *true* hazard.  By default there is **no real predator** (``true_theta=None``),
  which matches the experiment modelled in the paper: the hazard exists only in the
  agent's head.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from risklab.config import TaskParams
from risklab.models.hazard import FIRST_HAZARD_DURATION

# locations
NEST, CAU, CON, RETREAT, DET_CAU, DET_CON, DEAD = range(7)
LOC_NAMES = ("NEST", "CAU", "CON", "RETREAT", "DET_CAU", "DET_CON", "DEAD")
OBJECT_LOCS = (CAU, CON)
DETECT_LOCS = (DET_CAU, DET_CON)

# actions
WAIT, APPROACH_CAU, APPROACH_CON, STAY, LEAVE, FORCED = range(6)
ACTION_NAMES = ("WAIT", "APPROACH_CAU", "APPROACH_CON", "STAY", "LEAVE", "FORCED")


def legal_actions(loc: int, tau: int, task: TaskParams) -> tuple[int, ...]:
    """Actions available in physical state ``(loc, tau)``; empty if terminal."""
    if loc == NEST:
        return (WAIT, APPROACH_CAU, APPROACH_CON)
    if loc in OBJECT_LOCS:
        if tau >= task.max_duration:
            return (LEAVE,)
        if tau < task.min_duration:
            return (STAY,)
        return (STAY, LEAVE)
    if loc == DEAD:
        return ()
    return (FORCED,)


def has_chance_event(loc: int, action: int) -> bool:
    """True if the transition ``(loc, action)`` contains a stochastic event."""
    return (loc in OBJECT_LOCS and action == STAY) or loc in DETECT_LOCS


def next_physical(loc: int, tau: int, action: int, event: bool) -> tuple[int, int]:
    """Deterministic physical successor given the realised ``event``.

    ``event`` means *detected* for ``STAY`` transitions and *died* for transitions out of
    a detection state; it is ignored elsewhere.
    """
    if loc == NEST:
        if action == WAIT:
            return NEST, 0
        if action == APPROACH_CAU:
            return CAU, 1
        if action == APPROACH_CON:
            return CON, 1
        raise ValueError(f"illegal action {action} at NEST")
    if loc in OBJECT_LOCS:
        if action == LEAVE:
            return RETREAT, 0
        if action == STAY:
            if event:
                return (DET_CAU if loc == CAU else DET_CON), tau + 1
            return loc, tau + 1
        raise ValueError(f"illegal action {action} at object")
    if loc == RETREAT:
        return NEST, 0
    if loc in DETECT_LOCS:
        return (DEAD, 0) if event else (NEST, 0)
    raise ValueError("DEAD is terminal")


def death_probability(loc: int, task: TaskParams) -> float:
    """Probability of failing to escape once detected (``p1`` confident, ``p2`` cautious)."""
    if loc == DET_CON:
        return task.p_death_confident
    if loc == DET_CAU:
        return task.p_death_cautious
    raise ValueError("death_probability is defined for detection states only")


@dataclass(frozen=True)
class Observation:
    """What the environment reveals after a step."""

    loc: int
    tau: int
    detected: bool  # a detection event occurred on this step
    died: bool  # the agent failed to escape on this step
    event: bool  # the realised chance event (detected for STAY, died for DET_*)


class ExplorationEnv:
    """Stochastic realisation of the exploration problem.

    Parameters
    ----------
    task
        Shared task constants.
    true_theta
        ``None`` (default) means *no real predator*.  Otherwise the true noisy-or
        parameters ``(theta_2, ..., theta_T)``; on reaching duration ``tau`` the
        detection event is ``X_tau ~ Bernoulli(1 - prod_{j<=tau}(1 - theta_j))``.
    seed
        Seed for ``numpy.random.default_rng``.
    """

    def __init__(
        self,
        task: TaskParams,
        true_theta: Sequence[float] | None = None,
        seed: int | None = None,
    ) -> None:
        self.task = task
        if true_theta is not None:
            if len(true_theta) != task.n_hazard_durations:
                raise ValueError("true_theta must have one entry per duration 2..max_duration")
            if any(not (0.0 <= p <= 1.0) for p in true_theta):
                raise ValueError("true_theta entries must be probabilities")
        self.true_theta = None if true_theta is None else tuple(float(p) for p in true_theta)
        self.rng = np.random.default_rng(seed)
        self.loc = NEST
        self.tau = 0

    def true_hazard_at(self, tau: int) -> float:
        """True per-step detection probability ``h(tau)`` (0 if there is no predator)."""
        if self.true_theta is None or tau < FIRST_HAZARD_DURATION:
            return 0.0
        surv = 1.0
        for j in range(FIRST_HAZARD_DURATION, tau + 1):
            surv *= 1.0 - self.true_theta[j - FIRST_HAZARD_DURATION]
        return 1.0 - surv

    def reset(self) -> tuple[int, int]:
        self.loc, self.tau = NEST, 0
        return self.loc, self.tau

    @property
    def terminal(self) -> bool:
        return self.loc == DEAD

    def legal_actions(self) -> tuple[int, ...]:
        return legal_actions(self.loc, self.tau, self.task)

    def step(self, action: int) -> Observation:
        """Apply ``action``; sample any chance event with the true hazard / death probabilities."""
        if action not in self.legal_actions():
            raise ValueError(
                f"action {ACTION_NAMES[action]} is illegal at {LOC_NAMES[self.loc]} (tau={self.tau})"
            )
        event = False
        if self.loc in OBJECT_LOCS and action == STAY and self.true_theta is not None:
            event = bool(self.rng.random() < self.true_hazard_at(self.tau + 1))
        elif self.loc in DETECT_LOCS:
            event = bool(self.rng.random() < death_probability(self.loc, self.task))
        was_stay = self.loc in OBJECT_LOCS and action == STAY
        was_detect_state = self.loc in DETECT_LOCS
        self.loc, self.tau = next_physical(self.loc, self.tau, action, event)
        return Observation(
            loc=self.loc,
            tau=self.tau,
            detected=bool(event and was_stay),
            died=bool(event and was_detect_state),
            event=event,
        )

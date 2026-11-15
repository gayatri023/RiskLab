"""Minimal tabular POMDP: Bayes filter and exact finite-horizon belief-tree planning.

A POMDP is a BAMDP-like model whose hidden quantity is the *state* rather than the
dynamics; both are solved by planning in belief space.  This module provides

* :class:`POMDP` with transition ``T[a, s, s']``, observation ``O[a, s', o]`` and reward
  ``R[s, a]`` tensors, validated on construction and stored as read-only copies;
* :func:`belief_update`, the Bayes filter;
* :func:`belief_value`, exact finite-horizon expectimax over the action-observation tree
  with optional nested CVaR over the observation distribution and a node safeguard;
* :func:`tiger`, the classic benchmark of Kaelbling, Littman & Cassandra (1998).

Every public function raises ``ValueError`` on invalid input (negative probabilities, NaN,
beliefs that are not distributions, bad indices, bad horizon/discount) instead of returning a
plausible-looking number.  Interactive POMDPs (IPOMDP) are not implemented; see ``docs/ROADMAP.md``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from risklab._validation import (
    check_belief,
    check_discount,
    check_int,
    check_nonnegative,
    check_rows_sum_to_one,
    frozen_float_array,
)
from risklab.models.risk import cvar, validate_alpha


@dataclass(frozen=True)
class POMDP:
    T: np.ndarray  # (A, S, S)
    O: np.ndarray  # (A, S, Obs)  P(o | a, s')
    R: np.ndarray  # (S, A)

    def __post_init__(self) -> None:
        T = frozen_float_array("T", self.T, ndim=3)
        O = frozen_float_array("O", self.O, ndim=3)  # noqa: E741
        R = frozen_float_array("R", self.R, ndim=2)
        A, S, S2 = T.shape
        if S != S2:
            raise ValueError(f"T must have shape (A, S, S), got {T.shape}")
        if O.shape[:2] != (A, S):
            raise ValueError(f"O must have shape (A, S, n_obs) = ({A}, {S}, *), got {O.shape}")
        if R.shape != (S, A):
            raise ValueError(f"R must have shape (S, A) = ({S}, {A}), got {R.shape}")
        check_nonnegative("T", T)
        check_nonnegative("O", O)
        check_rows_sum_to_one("T", T)
        check_rows_sum_to_one("O", O)
        object.__setattr__(self, "T", T)
        object.__setattr__(self, "O", O)
        object.__setattr__(self, "R", R)

    @property
    def n_states(self) -> int:
        return self.T.shape[1]

    @property
    def n_actions(self) -> int:
        return self.T.shape[0]

    @property
    def n_obs(self) -> int:
        return self.O.shape[2]


def _check_action(m: POMDP, a) -> int:
    a = check_int("action", a)
    if not (0 <= a < m.n_actions):
        raise ValueError(f"action must be in [0, {m.n_actions}), got {a}")
    return a


def _obs_probs(m: POMDP, b: np.ndarray, a: int) -> np.ndarray:
    return (b @ m.T[a]) @ m.O[a]


def _update(m: POMDP, b: np.ndarray, a: int, o: int) -> np.ndarray:
    unnorm = (b @ m.T[a]) * m.O[a][:, o]
    z = unnorm.sum()
    if z <= 0:
        raise ValueError("observation has zero probability under the belief")
    return unnorm / z


def observation_probs(m: POMDP, b: np.ndarray, a: int) -> np.ndarray:
    """``P(o | b, a) = sum_{s'} O[a, s', o] sum_s T[a, s, s'] b[s]``."""
    return _obs_probs(m, check_belief(b, m.n_states), _check_action(m, a))


def belief_update(m: POMDP, b: np.ndarray, a: int, o: int) -> np.ndarray:
    """Bayes filter ``b'(s') ∝ O[a, s', o] sum_s T[a, s, s'] b(s)``."""
    b = check_belief(b, m.n_states)
    a = _check_action(m, a)
    o = check_int("observation", o)
    if not (0 <= o < m.n_obs):
        raise ValueError(f"observation must be in [0, {m.n_obs}), got {o}")
    return _update(m, b, a, o)


class PlanningBudgetExceeded(RuntimeError):
    """Raised when the belief-tree search would expand more than ``max_nodes`` nodes."""


def belief_value(
    m: POMDP,
    b: np.ndarray,
    horizon: int,
    alpha: float = 1.0,
    gamma: float = 1.0,
    max_nodes: int | None = 2_000_000,
    exact: bool = False,
) -> tuple[float, int]:
    """Optimal (nested-CVaR) value of belief ``b`` and its greedy action.

    Exact search over the action-observation tree: the number of nodes grows like
    ``(A * Obs) ** horizon``.  ``max_nodes`` aborts with :class:`PlanningBudgetExceeded` rather than
    running unboundedly (``None`` disables the guard).  Repeated ``(belief, horizon)`` subproblems are
    memoised.

    **Exactness.**  By default (``exact=False``) the memo key rounds beliefs to 12 decimals and observation
    branches with probability below 1e-15 are skipped; the result is exact only up to that (tiny) tolerance.
    ``exact=True`` keys the cache on the full-precision belief and drops only branches with probability
    *exactly* zero, so no approximation is introduced (slower: fewer cache hits).
    """
    validate_alpha(alpha)
    horizon = check_int("horizon", horizon, minimum=0)
    gamma = check_discount("gamma", gamma)
    b = check_belief(b, m.n_states)
    cache: dict[tuple[bytes, int], tuple[float, int]] = {}
    nodes = 0
    prune = 0.0 if exact else 1e-15

    def value(belief: np.ndarray, h: int) -> tuple[float, int]:
        nonlocal nodes
        if h == 0:
            return 0.0, -1
        key = ((belief if exact else np.round(belief, 12)).tobytes(), h)
        if key in cache:
            return cache[key]
        nodes += 1
        if max_nodes is not None and nodes > max_nodes:
            raise PlanningBudgetExceeded(f"belief-tree search exceeded max_nodes={max_nodes}")
        best_q, best_a = -np.inf, -1
        for a in range(m.n_actions):
            r = float(belief @ m.R[:, a])
            po = _obs_probs(m, belief, a)
            vals, probs = [], []
            for o in range(m.n_obs):
                if po[o] > prune:
                    vals.append(gamma * value(_update(m, belief, a, o), h - 1)[0])
                    probs.append(float(po[o]))
            q = r + cvar(vals, probs, alpha, check=False) if vals else r
            if q > best_q + 1e-12:
                best_q, best_a = q, a
        cache[key] = (best_q, best_a)
        return best_q, best_a

    return value(b, horizon)


def tiger(accuracy: float = 0.85, reward_open_good: float = 10.0, penalty_open_bad: float = -100.0,
          listen_cost: float = -1.0) -> POMDP:
    """The Tiger problem.  States: tiger-left (0) / tiger-right (1).  Actions: listen (0),
    open-left (1), open-right (2).  Opening a door resets the tiger uniformly."""
    T = np.zeros((3, 2, 2))
    T[0] = np.eye(2)
    T[1] = T[2] = 0.5
    O = np.zeros((3, 2, 2))  # noqa: E741
    O[0] = [[accuracy, 1 - accuracy], [1 - accuracy, accuracy]]
    O[1] = O[2] = 0.5
    R = np.array([[listen_cost, penalty_open_bad, reward_open_good],
                  [listen_cost, reward_open_good, penalty_open_bad]])
    return POMDP(T=T, O=O, R=R)
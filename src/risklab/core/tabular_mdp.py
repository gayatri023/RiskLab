"""Finite-horizon tabular MDP with (nested) CVaR backward induction.

A small, dependency-light reference solver.  It is used (i) as a reusable building block
and (ii) as an *independent* implementation against which the hyperstate planner in
:mod:`risklab.agents.planner` is cross-validated (``tests/test_planner.py``).

Terminal states are explicit (``terminal_states`` mask): their value is ``terminal_value`` at every
time step and they have no policy (``-1``).  Every *non*-terminal state must have at least one
available action (a row of ``P`` summing to 1); all-zero rows mark unavailable actions only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from risklab._validation import (
    check_bool_mask,
    check_discount,
    check_int,
    check_nonnegative,
    check_positive,
    check_rows_sum_to_one,
    frozen_float_array,
)
from risklab.models.risk import cvar, validate_alpha


@dataclass(frozen=True)
class FiniteHorizonMDP:
    """``P[s, a, s']`` transition tensor, ``R[s, a, s']`` rewards, ``horizon`` steps."""

    P: np.ndarray
    R: np.ndarray
    horizon: int
    terminal_value: np.ndarray | None = None
    terminal_states: np.ndarray | None = None

    def __post_init__(self) -> None:
        P = frozen_float_array("P", self.P, ndim=3)
        R = frozen_float_array("R", self.R, ndim=3)
        if P.shape[0] != P.shape[2]:
            raise ValueError(f"P must have shape (S, A, S), got {P.shape}")
        if R.shape != P.shape:
            raise ValueError("R must have the same shape as P")
        horizon = check_int("horizon", self.horizon, minimum=1)
        S = P.shape[0]
        check_nonnegative("P", P)
        check_rows_sum_to_one("P", P, allow_zero_rows=True)  # all-zero row = action unavailable
        tv = None
        if self.terminal_value is not None:
            tv = frozen_float_array("terminal_value", self.terminal_value, ndim=1)
            if tv.shape != (S,):
                raise ValueError(f"terminal_value must have shape ({S},), got {tv.shape}")
        term = np.zeros(S, dtype=bool)
        if self.terminal_states is not None:
            term = check_bool_mask("terminal_states", self.terminal_states, S)
        has_action = (P.sum(axis=2) > 0.5).any(axis=1)
        stuck = np.flatnonzero(~has_action & ~term)
        if stuck.size:
            raise ValueError(f"non-terminal states {stuck.tolist()} have no available action; "
                             "declare them in terminal_states")
        term.flags.writeable = False
        object.__setattr__(self, "P", P)
        object.__setattr__(self, "R", R)
        object.__setattr__(self, "horizon", horizon)
        object.__setattr__(self, "terminal_value", tv)
        object.__setattr__(self, "terminal_states", term)

    @property
    def n_states(self) -> int:
        return self.P.shape[0]

    @property
    def n_actions(self) -> int:
        return self.P.shape[1]


@dataclass(frozen=True)
class Solution:
    V: np.ndarray  # (horizon + 1, S); V[horizon] is the terminal value
    Q: np.ndarray  # (horizon, S, A); -inf for unavailable actions and terminal states
    policy: np.ndarray  # (horizon, S); -1 for terminal states


def solve_ncvar(mdp: FiniteHorizonMDP, alpha: float = 1.0, gamma: float = 1.0) -> Solution:
    """Backward induction with nested CVaR at level ``alpha`` (``alpha = 1``: expectation)."""
    validate_alpha(alpha)
    gamma = check_discount("gamma", gamma)
    S, A, H = mdp.n_states, mdp.n_actions, mdp.horizon
    tv = np.zeros(S) if mdp.terminal_value is None else np.asarray(mdp.terminal_value)
    V = np.zeros((H + 1, S))
    V[H] = tv
    Q = np.full((H, S, A), -np.inf)
    policy = np.full((H, S), -1, dtype=int)
    for t in range(H - 1, -1, -1):
        for s in range(S):
            if mdp.terminal_states[s]:
                V[t, s] = tv[s]
                continue
            for a in range(A):
                p = mdp.P[s, a]
                if p.sum() == 0.0:
                    continue
                idx = np.flatnonzero(p > 0)
                vals = [float(mdp.R[s, a, j] + gamma * V[t + 1, j]) for j in idx]
                Q[t, s, a] = cvar(vals, [float(p[j]) for j in idx], alpha, check=False)
            policy[t, s] = int(np.argmax(Q[t, s]))
            V[t, s] = Q[t, s, policy[t, s]]
    return Solution(V=V, Q=Q, policy=policy)


def value_iteration(
    P: np.ndarray,
    R: np.ndarray,
    gamma: float,
    terminal_states: np.ndarray | None = None,
    tol: float = 1e-10,
    max_iter: int = 100_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Infinite-horizon discounted value iteration (model-based reference for model-free learners).

    ``P[s, a, s']`` / ``R[s, a, s']``; all-zero ``P`` rows mark unavailable actions; terminal states
    have value 0 and no future.  Returns ``(V, Q, policy)`` with policy ``-1`` at terminal states.
    """
    P = frozen_float_array("P", P, ndim=3)
    R = frozen_float_array("R", R, ndim=3)
    if R.shape != P.shape or P.shape[0] != P.shape[2]:
        raise ValueError("P and R must both have shape (S, A, S)")
    check_nonnegative("P", P)
    check_rows_sum_to_one("P", P, allow_zero_rows=True)
    gamma = check_discount("gamma", gamma)
    tol = check_positive("tol", tol)
    max_iter = check_int("max_iter", max_iter, minimum=1)
    S, A = P.shape[:2]
    term = np.zeros(S, dtype=bool)
    if terminal_states is not None:
        term = check_bool_mask("terminal_states", terminal_states, S)
    avail = P.sum(axis=2) > 0.5
    if np.any(~avail.any(axis=1) & ~term):
        raise ValueError("non-terminal state without an available action")
    V = np.zeros(S)
    for _ in range(max_iter):
        Q = np.where(avail, (P * (R + gamma * V[None, None, :])).sum(axis=2), -np.inf)
        V_new = np.where(term, 0.0, Q.max(axis=1))
        if np.max(np.abs(V_new - V)) < tol:
            V = V_new
            break
        V = V_new
    else:
        raise RuntimeError("value iteration did not converge")
    Q = np.where(avail, (P * (R + gamma * V[None, None, :])).sum(axis=2), -np.inf)
    policy = np.where(term, -1, Q.argmax(axis=1))
    return V, Q, policy
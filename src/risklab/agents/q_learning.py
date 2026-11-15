"""Tabular Q-learning (model-free) on a tabular MDP given as ``P[s, a, s']``, ``R[s, a, s']``.

    Q(s,a) <- Q(s,a) + eta * [ r + gamma * max_a' Q(s',a') - Q(s,a) ]

* epsilon-greedy exploration over the *available* actions (all-zero ``P`` rows are unavailable);
* terminal states never bootstrap: the target for a transition into a terminal state is just ``r``;
* training is driven by a seeded ``numpy`` generator, so runs are reproducible;
* evaluation uses the greedy policy with exploration switched off.

It is the model-free counterpart of the model-based solvers in :mod:`risklab.core.tabular_mdp`
(``solve_ncvar``, ``value_iteration``) and the Bayes-adaptive planners.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from risklab._validation import (
    check_bool_mask,
    check_discount,
    check_finite,
    check_int,
    check_int_array,
    check_nonnegative,
    check_rows_sum_to_one,
    frozen_float_array,
)


@dataclass(frozen=True)
class QLearningResult:
    Q: np.ndarray  # (S, A); -inf for unavailable actions
    episode_returns: np.ndarray  # discounted return of every training episode
    n_updates: int
    terminal_states: np.ndarray | None = None

    @property
    def policy(self) -> np.ndarray:
        """Greedy policy; terminal states have no action and are marked ``-1`` explicitly."""
        pol = self.Q.argmax(axis=1)
        if self.terminal_states is not None:
            pol = np.where(self.terminal_states, -1, pol)
        return pol


def _prepare(P, R, terminal_states):
    P = frozen_float_array("P", P, ndim=3)
    R = frozen_float_array("R", R, ndim=3)
    if R.shape != P.shape or P.shape[0] != P.shape[2]:
        raise ValueError("P and R must both have shape (S, A, S)")
    check_nonnegative("P", P)
    check_rows_sum_to_one("P", P, allow_zero_rows=True)
    S = P.shape[0]
    term = np.zeros(S, dtype=bool)
    if terminal_states is not None:
        term = check_bool_mask("terminal_states", terminal_states, S)
    avail = P.sum(axis=2) > 0.5
    if np.any(~avail.any(axis=1) & ~term):
        raise ValueError("non-terminal state without an available action")
    return P, R, term, avail


def _check_start(start_state, S: int) -> int:
    s = check_int("start_state", start_state, minimum=0)
    if s >= S:
        raise ValueError(f"start_state must be in [0, {S}), got {s}")
    return s


def _check_policy(policy, avail: np.ndarray, term: np.ndarray) -> np.ndarray:
    """Integer policy of shape (S,): every non-terminal state must pick an *available* action.

    Terminal entries are ignored but must still be a valid index or ``-1`` (the convention used by
    :class:`QLearningResult` and :func:`risklab.core.tabular_mdp.solve_ncvar`).
    """
    S, A = avail.shape
    pol = check_int_array("policy", policy, (S,))
    if np.any((pol < -1) | (pol >= A)):
        raise ValueError(f"policy entries must be in [-1, {A}), got {pol.tolist()}")
    bad = ~term & ((pol < 0) | ~avail[np.arange(S), np.clip(pol, 0, A - 1)])
    if np.any(bad):
        states = np.flatnonzero(bad).tolist()
        raise ValueError(f"policy selects no available action in non-terminal states {states}")
    return pol


def q_learning(
    P: np.ndarray,
    R: np.ndarray,
    *,
    terminal_states: np.ndarray | None = None,
    start_state: int = 0,
    gamma: float = 0.95,
    learning_rate: float = 0.1,
    epsilon: float = 0.1,
    episodes: int = 2000,
    max_steps: int = 200,
    seed: int | None = None,
) -> QLearningResult:
    """Train a tabular Q-learner with epsilon-greedy exploration."""
    P, R, term, avail = _prepare(P, R, terminal_states)
    gamma = check_discount("gamma", gamma)
    eta = check_finite("learning_rate", learning_rate)
    eps = check_finite("epsilon", epsilon)
    if not (0.0 < eta <= 1.0) or not (0.0 <= eps <= 1.0):
        raise ValueError("learning_rate must be in (0, 1] and epsilon in [0, 1]")
    episodes = check_int("episodes", episodes, minimum=1)
    max_steps = check_int("max_steps", max_steps, minimum=1)
    S, A = P.shape[:2]
    start_state = _check_start(start_state, S)
    rng = np.random.default_rng(seed)
    Q = np.where(avail, 0.0, -np.inf)
    returns = np.zeros(episodes)
    n_updates = 0
    for ep in range(episodes):
        s, G, disc = start_state, 0.0, 1.0
        for _ in range(max_steps):
            if term[s]:
                break
            acts = np.flatnonzero(avail[s])
            a = int(rng.choice(acts)) if rng.random() < eps else int(acts[np.argmax(Q[s, acts])])
            s2 = int(rng.choice(S, p=P[s, a]))
            r = float(R[s, a, s2])
            target = r if term[s2] else r + gamma * Q[s2].max()
            Q[s, a] += eta * (target - Q[s, a])
            n_updates += 1
            G += disc * r
            disc *= gamma
            s = s2
        returns[ep] = G
    return QLearningResult(Q=Q, episode_returns=returns, n_updates=n_updates, terminal_states=term.copy())


def evaluate_policy(
    P: np.ndarray,
    R: np.ndarray,
    policy: np.ndarray,
    *,
    terminal_states: np.ndarray | None = None,
    start_state: int = 0,
    gamma: float = 0.95,
    episodes: int = 200,
    max_steps: int = 200,
    seed: int | None = None,
) -> float:
    """Mean discounted return of a fixed policy (no exploration, no learning)."""
    P, R, term, avail = _prepare(P, R, terminal_states)
    gamma = check_discount("gamma", gamma)
    S = P.shape[0]
    start_state = _check_start(start_state, S)
    policy = _check_policy(policy, avail, term)
    episodes = check_int("episodes", episodes, minimum=1)
    max_steps = check_int("max_steps", max_steps, minimum=1)
    rng = np.random.default_rng(seed)
    total = 0.0
    for _ in range(episodes):
        s, disc = start_state, 1.0
        for _ in range(max_steps):
            if term[s]:
                break
            s2 = int(rng.choice(S, p=P[s, int(policy[s])]))
            total += disc * float(R[s, int(policy[s]), s2])
            disc *= gamma
            s = s2
    return total / episodes
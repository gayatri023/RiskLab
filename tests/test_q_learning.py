"""Tabular Q-learning vs the model-based optimum, terminal handling and reproducibility."""
import numpy as np
import pytest

from risklab.agents.q_learning import evaluate_policy, q_learning
from risklab.core.tabular_mdp import value_iteration

GAMMA = 0.9


def chain(n=4):
    """States 0..n-1, last is terminal.  Action 0 = left, 1 = right; every step costs 1, reaching the goal pays 10."""
    P = np.zeros((n, 2, n))
    R = np.zeros((n, 2, n))
    for s in range(n - 1):
        P[s, 0, max(s - 1, 0)] = 1.0
        R[s, 0, max(s - 1, 0)] = -1.0
        P[s, 1, s + 1] = 1.0
        R[s, 1, s + 1] = 10.0 if s + 1 == n - 1 else -1.0
    terminal = np.zeros(n, dtype=bool)
    terminal[-1] = True
    P[n - 1, :, n - 1] = 1.0
    return P, R, terminal


def test_value_iteration_matches_hand_calculation():
    P, R, term = chain(3)                       # 0 -> 1 -> goal: Q(1,right)=10, Q(0,right)=-1+0.9*10=8
    V, Q, pol = value_iteration(P, R, GAMMA, term)
    assert V[1] == pytest.approx(10.0) and V[0] == pytest.approx(8.0) and V[2] == 0.0
    assert pol.tolist() == [1, 1, -1]


def test_q_learning_converges_to_the_model_based_optimum():
    P, R, term = chain(4)
    V, Q_star, pol_star = value_iteration(P, R, GAMMA, term)
    res = q_learning(P, R, terminal_states=term, gamma=GAMMA, learning_rate=0.2, epsilon=0.3,
                     episodes=1500, max_steps=50, seed=0)
    assert res.policy[:3].tolist() == pol_star[:3].tolist()
    assert np.max(np.abs(res.Q[:3, 1] - Q_star[:3, 1])) < 0.1       # greedy-action values converge
    ret = evaluate_policy(P, R, res.policy, terminal_states=term, gamma=GAMMA, episodes=20, seed=1)
    assert ret == pytest.approx(V[0], abs=1e-9)                     # deterministic: greedy policy attains V*


def test_terminal_transitions_do_not_bootstrap():
    """A huge value stored at the terminal state must not leak into the target of the transition into it."""
    P = np.zeros((2, 1, 2))
    R = np.zeros((2, 1, 2))
    P[0, 0, 1] = 1.0
    R[0, 0, 1] = 2.0
    P[1, 0, 1] = 1.0
    term = np.array([False, True])
    res = q_learning(P, R, terminal_states=term, learning_rate=1.0, epsilon=0.0, episodes=5, max_steps=5, seed=0)
    assert res.Q[0, 0] == pytest.approx(2.0)          # target = r exactly, not r + gamma * Q(terminal)
    assert res.n_updates == 5


def test_seed_controls_training_and_is_reproducible():
    P, R, term = chain(4)
    kw = dict(terminal_states=term, gamma=GAMMA, episodes=200, max_steps=30, epsilon=0.5)
    a, b, c = (q_learning(P, R, seed=s, **kw) for s in (3, 3, 4))
    assert np.array_equal(a.Q, b.Q) and np.array_equal(a.episode_returns, b.episode_returns)
    assert not np.array_equal(a.episode_returns, c.episode_returns)


def test_exploration_respects_unavailable_actions():
    P = np.zeros((2, 2, 2))
    R = np.zeros((2, 2, 2))
    P[0, 1, 1] = 1.0
    R[0, 1, 1] = 1.0                                  # action 0 unavailable in state 0
    P[1, :, 1] = 1.0
    res = q_learning(P, R, terminal_states=np.array([False, True]), epsilon=1.0, episodes=50, max_steps=3, seed=0)
    assert res.Q[0, 0] == -np.inf and res.Q[0, 1] == pytest.approx(1.0, abs=0.05) and res.policy[0] == 1


@pytest.mark.parametrize("kw", [dict(learning_rate=0.0), dict(learning_rate=np.nan), dict(epsilon=1.5), dict(gamma=0.0),
                                dict(episodes=0), dict(start_state=9), dict(max_steps=2.5)])
def test_q_learning_rejects_invalid_settings(kw):
    P, R, term = chain(3)
    with pytest.raises(ValueError):
        q_learning(P, R, terminal_states=term, **kw)


def test_q_learning_rejects_invalid_model():
    P, R, term = chain(3)
    bad = P.copy()
    bad[0, 0] = [1.5, -0.5, 0.0]
    with pytest.raises(ValueError):
        q_learning(bad, R, terminal_states=term)
    with pytest.raises(ValueError):
        q_learning(np.zeros((2, 1, 2)), np.zeros((2, 1, 2)))   # no available action in a non-terminal state

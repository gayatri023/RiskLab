"""Generic tabular solvers validated against analytic results."""
import numpy as np
import pytest

from risklab.core.bamdp_bandit import solve_bernoulli_bamdp
from risklab.core.pomdp import belief_update, belief_value, observation_probs, tiger
from risklab.core.tabular_mdp import FiniteHorizonMDP, solve_ncvar


# ---------------------------------------------------------------- tabular MDP
def two_state_mdp(H=3):
    # state 0 = start; action 0 safe (reward 1, stay), action 1 gamble (+10 w.p. .1, -2 w.p. .9)
    P = np.zeros((2, 2, 2)); R = np.zeros((2, 2, 2))
    P[0, 0, 0] = 1; R[0, 0, 0] = 1.0
    P[0, 1, 1] = 0.1; R[0, 1, 1] = 10.0
    P[0, 1, 0] = 0.9; R[0, 1, 0] = -2.0
    P[1, :, 1] = 1.0   # absorbing, zero reward
    return FiniteHorizonMDP(P, R, H)


def test_mdp_risk_neutral_matches_hand_calculation():
    sol = solve_ncvar(two_state_mdp(1), alpha=1.0)
    assert sol.Q[0, 0, 0] == pytest.approx(1.0) and sol.Q[0, 0, 1] == pytest.approx(-0.8)
    assert sol.policy[0, 0] == 0


def test_mdp_risk_neutral_equals_standard_dp():
    mdp = two_state_mdp(4)
    sol = solve_ncvar(mdp, 1.0)
    V = np.zeros((5, 2))
    for t in range(3, -1, -1):
        Qt = (mdp.P * (mdp.R + V[t + 1][None, None, :])).sum(2)
        V[t] = Qt.max(1)
    assert sol.V == pytest.approx(V)


def test_mdp_risk_aversion_changes_policy():
    # gamble has higher mean at alpha=1 when payoff is large; CVaR_0.3 punishes the 0.9 loss mass
    P = np.zeros((2, 2, 2)); R = np.zeros((2, 2, 2))
    P[0, 0, 1] = 1; R[0, 0, 1] = 1.0
    P[0, 1, 1] = 1.0; R[0, 1, 1] = 0.0           # placeholder, replaced by outcomes below
    P = np.zeros((3, 2, 3)); R = np.zeros((3, 2, 3))
    P[0, 0, 2] = 1; R[0, 0, 2] = 1.0              # safe: +1
    P[0, 1, 1] = 0.1; R[0, 1, 1] = 30.0           # gamble: +30 w.p. .1
    P[0, 1, 2] = 0.9; R[0, 1, 2] = -2.0           #         -2 w.p. .9
    P[1, :, 1] = 1; P[2, :, 2] = 1
    mdp = FiniteHorizonMDP(P, R, 1)
    assert solve_ncvar(mdp, 1.0).policy[0, 0] == 1      # E = 1.2 > 1
    assert solve_ncvar(mdp, 0.3).policy[0, 0] == 0      # CVaR_0.3 = -2 < 1
    assert solve_ncvar(mdp, 0.3).Q[0, 0, 1] == pytest.approx(-2.0)


def test_mdp_validation():
    with pytest.raises(ValueError):
        FiniteHorizonMDP(np.full((2, 1, 2), 0.7), np.zeros((2, 1, 2)), 1)


# ---------------------------------------------------------------- Bernoulli BAMDP
def test_bamdp_horizon_one_is_greedy():
    r = solve_bernoulli_bamdp([("beta", 1, 1), ("known", 0.6)], horizon=1)
    assert r["action"] == 1 and r["value"] == pytest.approx(0.6)


def test_bamdp_two_step_value_of_information():
    """Analytic: pull unknown Beta(1,1) arm first, then pick the better arm.
    value = 0.5 + 0.5*max(2/3, .5) + 0.5*max(1/3, .5) = 0.5 + 1/3 + 1/4."""
    r = solve_bernoulli_bamdp([("beta", 1, 1), ("known", 0.5)], horizon=2)
    assert r["action"] == 0
    assert r["value"] == pytest.approx(0.5 + 1 / 3 + 1 / 4)
    assert r["value"] > 2 * 0.5                        # exploration beats exploiting the known arm


def test_bamdp_risk_aversion_reduces_exploration_value():
    risk_neutral = solve_bernoulli_bamdp([("beta", 1, 1), ("known", 0.5)], 4, alpha=1.0)
    averse = solve_bernoulli_bamdp([("beta", 1, 1), ("known", 0.5)], 4, alpha=0.2)
    assert averse["value"] < risk_neutral["value"]


# ---------------------------------------------------------------- POMDP
def test_tiger_belief_update_matches_bayes():
    m = tiger()
    b = belief_update(m, np.array([0.5, 0.5]), 0, 0)         # hear left
    assert b == pytest.approx([0.85, 0.15])
    b2 = belief_update(m, b, 0, 0)
    assert b2[0] == pytest.approx(0.85**2 / (0.85**2 + 0.15**2))
    assert observation_probs(m, np.array([0.5, 0.5]), 0) == pytest.approx([0.5, 0.5])


def test_tiger_known_finite_horizon_values():
    """Hand-derived (see tests comments): V1(.5)=-1, V2(.5)=-2, V3(.5)=2.72 (listen,listen,open)."""
    m = tiger()
    b = np.array([0.5, 0.5])
    assert belief_value(m, b, 1)[0] == pytest.approx(-1.0)
    assert belief_value(m, b, 2)[0] == pytest.approx(-2.0)
    p_same = 0.85 * 0.85 + 0.15 * 0.15
    post = 0.85**2 / p_same
    v1_confident = max(-1.0, post * 10 + (1 - post) * -100)
    v2_at_085 = -1 + p_same * v1_confident + (1 - p_same) * -1.0
    assert belief_value(m, b, 3)[0] == pytest.approx(-1 + v2_at_085)
    assert belief_value(m, b, 3)[0] == pytest.approx(2.72, abs=0.02)
    assert belief_value(m, np.array([0.97, 0.03]), 1)[1] == 2   # open right door when sure tiger left


def test_tiger_risk_aversion_prefers_more_listening():
    m = tiger()
    b = np.array([0.5, 0.5])
    assert belief_value(m, b, 3, alpha=1.0)[0] > belief_value(m, b, 3, alpha=0.1)[0]

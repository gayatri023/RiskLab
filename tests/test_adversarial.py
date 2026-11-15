"""Adversarial tests: every mathematical public API must reject invalid input, never return a number."""

import numpy as np
import pytest

from risklab.agents.q_learning import evaluate_policy, q_learning
from risklab.core.bamdp_bandit import solve_bernoulli_bamdp
from risklab.core.pomdp import belief_update, belief_value, tiger
from risklab.core.tabular_mdp import FiniteHorizonMDP, value_iteration
from risklab.models.exploration_bonus import ExplorationPool, harvest, rest
from risklab.models.risk import cvar, cvar_dual, cvar_envelope, tail_weights

NAN, INF = float("nan"), float("inf")
CVAR_FUNCS = [cvar, cvar_dual, cvar_envelope, tail_weights]


@pytest.fixture
def chain():
    """0 --a0--> 1 (terminal, r=1);  0 --a1--> 2 (terminal, r=0)."""
    P = np.zeros((3, 2, 3)); P[0, 0, 1] = 1.0; P[0, 1, 2] = 1.0
    R = np.zeros_like(P); R[0, 0, 1] = 1.0
    return P, R, np.array([False, True, True])


# ------------------------------------------------------------------ CVaR: all implementations agree
@pytest.mark.parametrize("fn", CVAR_FUNCS)
@pytest.mark.parametrize("values,probs,alpha", [
    ([1.0, NAN], [0.5, 0.5], 0.5), ([1.0, INF], [0.5, 0.5], 0.5), ([-INF, 1.0], [0.5, 0.5], 0.5),
    ([1.0, 2.0], [0.5, 0.5], NAN), ([1.0, 2.0], [0.5, 0.5], 0.0), ([1.0, 2.0], [0.5, 0.5], 1.5),
    ([1.0, 2.0], [-0.1, 1.1], 0.5), ([1.0, 2.0], [0.5, NAN], 0.5), ([1.0, 2.0], [0.4, 0.4], 0.5),
    ([1.0, 2.0, 3.0], [0.5, 0.5], 0.5), ([], [], 0.5), ([[1.0, 2.0]], [[1.0, 0.0]], 0.5),
    (["a", "b"], [0.5, 0.5], 0.5),
])
def test_cvar_family_rejects_invalid(fn, values, probs, alpha):
    with pytest.raises(ValueError):
        fn(values, probs, alpha)


def test_cvar_family_agree_on_valid_and_boundary_cases():
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = int(rng.integers(1, 7))
        x, p = rng.normal(size=n) * 5, rng.dirichlet(np.ones(n))
        alpha = float(rng.choice([1e-3, 0.1, 0.5, 0.9, 1.0]))
        ref = cvar(x, p, alpha)
        assert cvar_dual(x, p, alpha) == pytest.approx(ref, abs=1e-8)
        assert cvar_envelope(x, p, alpha) == pytest.approx(ref, abs=1e-7)
        assert float(tail_weights(x, p, alpha) @ x) == pytest.approx(ref, abs=1e-8)
    assert cvar([3.0], [1.0], 0.2) == 3.0                       # single atom
    assert cvar([1.0, 5.0], [0.5, 0.5], 1.0) == pytest.approx(3.0)   # alpha=1 -> mean
    assert cvar([1.0, 5.0], [0.5, 0.5], 0.5) == pytest.approx(1.0)   # alpha = p_min -> min atom


# ------------------------------------------------------------------ exploration pool invariants
@pytest.mark.parametrize("args", [
    (-1.0, 0.1, 10.0, 0.1), (NAN, 0.1, 10.0, 0.1), (INF, 0.1, 10.0, 0.1), (11.0, 0.1, 10.0, 0.1),
    (1.0, -0.1, 10.0, 0.1), (1.0, 1.5, 10.0, 0.1), (1.0, NAN, 10.0, 0.1),
    (1.0, 0.1, 0.0, 0.1), (1.0, 0.1, -5.0, 0.1), (1.0, 0.1, 10.0, -0.1), (1.0, 0.1, 10.0, NAN),
])
def test_harvest_rejects_invalid_state(args):
    with pytest.raises(ValueError):
        harvest(*args)


@pytest.mark.parametrize("args", [(-1.0, 10.0, 0.1), (11.0, 10.0, 0.1), (NAN, 10.0, 0.1), (1.0, 10.0, -1.0)])
def test_rest_rejects_invalid_state(args):
    with pytest.raises(ValueError):
        rest(*args)


def test_pool_invariants_hold_along_random_trajectories():
    rng = np.random.default_rng(1)
    pool = ExplorationPool(g0=125.0, forgetting=0.22, omega_confident=0.05, k_cautious=0.78)
    G = pool.g0
    for _ in range(500):
        if rng.random() < 0.5:
            r, G = pool.harvest(G, bool(rng.random() < 0.5))
            assert r >= 0.0
        else:
            G = pool.rest(G)
        assert 0.0 <= G <= pool.g0


@pytest.mark.parametrize("kw", [dict(g0=NAN), dict(forgetting=NAN), dict(omega_confident=NAN), dict(k_cautious=NAN)])
def test_pool_config_rejects_nan(kw):
    base = dict(g0=10.0, forgetting=0.1, omega_confident=0.05, k_cautious=0.78)
    with pytest.raises(ValueError):
        ExplorationPool(**{**base, **kw})


# ------------------------------------------------------------------ Beta-Bernoulli BAMDP
@pytest.mark.parametrize("arms,horizon", [
    ([("beta", NAN, 1.0)], 2), ([("beta", 1.0, INF)], 2), ([("beta", 0.0, 1.0)], 2), ([("beta", -1.0, 1.0)], 2),
    ([("known", NAN)], 2), ([("known", 1.5)], 2), ([("beta", 1.0, 1.0)], 2.5), ([("beta", 1.0, 1.0)], 0),
    ([("beta", 1.0, 1.0)], True), ([("beta", 1.0, 1.0)], NAN), ([], 2), ([("beta", 1.0)], 2),
])
def test_bamdp_rejects_invalid(arms, horizon):
    with pytest.raises(ValueError):
        solve_bernoulli_bamdp(arms, horizon)


def test_bamdp_hand_value():
    # one known arm p=0.5, horizon 2 -> value 1.0
    assert solve_bernoulli_bamdp([("known", 0.5)], 2)["value"] == pytest.approx(1.0)


# ------------------------------------------------------------------ Q-learning
def test_q_policy_marks_terminal_states_explicitly(chain):
    P, R, term = chain
    res = q_learning(P, R, terminal_states=term, episodes=200, seed=0)
    assert res.policy.tolist() == [0, -1, -1]


@pytest.mark.parametrize("kw", [
    dict(start_state=-1), dict(start_state=3), dict(start_state=0.0), dict(start_state=True),
    dict(policy=[0]), dict(policy=[0, 0, 0, 0]), dict(policy=[0.0, 0, 0]), dict(policy=[2, 0, 0]),
    dict(policy=[-2, 0, 0]), dict(policy=[[0, 0, 0]]), dict(gamma=NAN), dict(gamma=0.0),
    dict(episodes=0), dict(episodes=2.5), dict(max_steps=0), dict(max_steps=1.5),
    dict(terminal_states=[0.0, 0.7, 1.0]), dict(terminal_states=[False, True]),
])
def test_evaluate_policy_rejects_invalid(chain, kw):
    P, R, term = chain
    args = dict(policy=np.array([0, -1, -1]), terminal_states=term)
    args.update(kw)
    pol = args.pop("policy")
    with pytest.raises(ValueError):
        evaluate_policy(P, R, np.asarray(pol), **args)


def test_evaluate_policy_rejects_unavailable_action():
    P = np.zeros((2, 2, 2)); P[0, 0, 1] = 1.0           # action 1 unavailable in state 0
    R = np.zeros_like(P)
    with pytest.raises(ValueError, match="no available action"):
        evaluate_policy(P, R, np.array([1, -1]), terminal_states=np.array([False, True]))


def test_evaluate_policy_hand_value(chain):
    P, R, term = chain
    assert evaluate_policy(P, R, np.array([0, -1, -1]), terminal_states=term, gamma=0.9, episodes=5, seed=0) == 1.0
    assert evaluate_policy(P, R, np.array([1, -1, -1]), terminal_states=term, gamma=0.9, episodes=5, seed=0) == 0.0


# ------------------------------------------------------------------ POMDP
@pytest.mark.parametrize("b", [[0.5, 0.6], [1.1, -0.1], [NAN, 1.0], [-1e-3, 1.001], [1.0], [0.5, 0.25, 0.25]])
def test_pomdp_rejects_invalid_beliefs(b):
    with pytest.raises(ValueError):
        belief_update(tiger(), np.array(b), 0, 0)


def test_pomdp_cleans_rounding_noise_in_beliefs():
    nb = belief_update(tiger(), np.array([1.0 + 1e-10, -1e-10]), 0, 0)
    assert np.all(nb >= 0.0) and nb.sum() == pytest.approx(1.0)


def test_pomdp_exact_mode_agrees_with_default_within_tolerance():
    m, b = tiger(), np.array([0.5, 0.5])
    v_def, a_def = belief_value(m, b, 4)
    v_ex, a_ex = belief_value(m, b, 4, exact=True)
    assert v_ex == pytest.approx(v_def, abs=1e-9) and a_ex == a_def


# ------------------------------------------------------------------ tabular MDP configuration
@pytest.mark.parametrize("kw", [dict(tol=NAN), dict(tol=0.0), dict(tol=-1.0), dict(tol=INF),
                                dict(max_iter=0), dict(max_iter=2.5), dict(max_iter=True),
                                dict(terminal_states=np.array([0.0, 0.7, 2.0])), dict(terminal_states=np.array([True]))])
def test_value_iteration_rejects_invalid_config(chain, kw):
    P, R, term = chain
    args = dict(gamma=0.9, terminal_states=term); args.update(kw)
    with pytest.raises(ValueError):
        value_iteration(P, R, **args)


def test_finite_horizon_mdp_rejects_non_boolean_terminal_mask(chain):
    P, R, _ = chain
    with pytest.raises(ValueError):
        FiniteHorizonMDP(P, R, 3, terminal_states=np.array([0.0, 0.7, 2.0]))
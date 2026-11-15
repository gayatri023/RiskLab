"""Adversarial inputs must fail loudly (RISKLAB-001..004); none may yield plausible numbers."""
import numpy as np
import pytest

from risklab import AgentParams, TaskParams, simulate
from risklab.agents.planner import NCVaRPlanner, initial_state
from risklab.core.bamdp_bandit import solve_bernoulli_bamdp
from risklab.core.pomdp import POMDP, belief_update, belief_value, tiger
from risklab.core.tabular_mdp import FiniteHorizonMDP, solve_ncvar
from risklab.fitting.abc_smc import Population, PopulationInvariantError, abc_smc, normalised_l1
from risklab.fitting.summary_stats import summarise

# ------------------------------------------------------------------ POMDP
def _pomdp_arrays():
    m = tiger()
    return m.T.copy(), m.O.copy(), m.R.copy()


def test_pomdp_rejects_negative_transition_probability():
    T, O, R = _pomdp_arrays()
    T[0, 0] = [1.2, -0.2]                     # sums to 1 but is not a distribution
    with pytest.raises(ValueError):
        POMDP(T, O, R)


def test_pomdp_rejects_negative_observation_probability():
    T, O, R = _pomdp_arrays()
    O[0, 0] = [1.3, -0.3]
    with pytest.raises(ValueError):
        POMDP(T, O, R)


@pytest.mark.parametrize("which,val", [("T", np.nan), ("O", np.nan), ("R", np.nan), ("R", np.inf)])
def test_pomdp_rejects_non_finite_entries(which, val):
    T, O, R = _pomdp_arrays()
    {"T": T, "O": O, "R": R}[which].flat[0] = val
    with pytest.raises(ValueError):
        POMDP(T, O, R)


@pytest.mark.parametrize("belief", [[2.0, -1.0], [0.5, 0.6], [0.5, np.nan], [0.2, 0.3, 0.5], [[0.5, 0.5]]])
def test_pomdp_rejects_invalid_beliefs(belief):
    m = tiger()
    with pytest.raises(ValueError):
        belief_value(m, np.array(belief, dtype=float), 2)
    with pytest.raises(ValueError):
        belief_update(m, np.array(belief, dtype=float), 0, 0)


def test_pomdp_rejects_bad_indices_horizon_and_discount():
    m, b = tiger(), np.array([0.5, 0.5])
    for a, o in [(-1, 0), (3, 0), (0, -1), (0, 2)]:
        with pytest.raises(ValueError):
            belief_update(m, b, a, o)
    for h in (-1, 2.5, True):
        with pytest.raises(ValueError):
            belief_value(m, b, h)
    for g in (0.0, 1.5, np.nan):
        with pytest.raises(ValueError):
            belief_value(m, b, 2, gamma=g)


def test_pomdp_arrays_are_copied_and_read_only():
    T, O, R = _pomdp_arrays()
    m = POMDP(T, O, R)
    T[0, 0] = [5.0, -4.0]                     # mutating the caller's array must not corrupt the model
    assert m.T[0, 0].tolist() == [1.0, 0.0]
    with pytest.raises(ValueError):
        m.T[0, 0, 0] = 0.3                    # nor can the stored array be mutated in place


# ------------------------------------------------------------------ tabular MDP
def test_mdp_state_without_actions_must_be_declared_terminal():
    with pytest.raises(ValueError):
        FiniteHorizonMDP(np.zeros((1, 1, 1)), np.zeros((1, 1, 1)), 2)
    mdp = FiniteHorizonMDP(np.zeros((1, 1, 1)), np.zeros((1, 1, 1)), 2,
                           terminal_value=np.array([7.0]), terminal_states=np.array([True]))
    sol = solve_ncvar(mdp)
    assert np.all(sol.V == 7.0) and np.all(sol.policy == -1) and np.all(np.isfinite(sol.V))


@pytest.mark.parametrize("field,val", [("R", np.nan), ("R", np.inf), ("P", np.nan), ("P", -0.5)])
def test_mdp_rejects_non_finite_or_negative_data(field, val):
    P, R = np.zeros((2, 1, 2)), np.zeros((2, 1, 2))
    P[:, 0, 0] = 1.0
    {"P": P, "R": R}[field][0, 0, 0] = val
    with pytest.raises(ValueError):
        FiniteHorizonMDP(P, R, 2)


def test_mdp_rejects_bad_horizon_discount_terminal_value_and_mutation():
    P, R = np.zeros((2, 1, 2)), np.zeros((2, 1, 2))
    P[:, 0, 0] = 1.0
    for h in (0, -1, 2.5):
        with pytest.raises(ValueError):
            FiniteHorizonMDP(P, R, h)
    with pytest.raises(ValueError):
        FiniteHorizonMDP(P, R, 2, terminal_value=np.array([np.nan, 0.0]))
    with pytest.raises(ValueError):
        FiniteHorizonMDP(P, R, 2, terminal_value=np.zeros(3))
    mdp = FiniteHorizonMDP(P, R, 2)
    for g in (0.0, 1.2, np.nan):
        with pytest.raises(ValueError):
            solve_ncvar(mdp, gamma=g)
    with pytest.raises(ValueError):
        mdp.P[0, 0, 0] = 0.1
    P[0, 0] = [0.3, 0.3]
    assert mdp.P[0, 0].tolist() == [1.0, 0.0]


# ------------------------------------------------------------------ configuration
@pytest.mark.parametrize("kw", [dict(g0=np.nan), dict(g0=np.inf), dict(forgetting=np.nan), dict(forgetting=np.inf),
                                dict(alpha=np.nan)])
def test_agent_params_reject_non_finite(kw):
    with pytest.raises(ValueError):
        AgentParams(**kw)


@pytest.mark.parametrize("kw", [dict(travel_cost=np.nan), dict(death_cost=np.nan), dict(death_cost=np.inf),
                                dict(omega_confident=np.nan), dict(k_cautious=np.nan), dict(p_death_confident=np.nan),
                                dict(max_duration=4.5), dict(min_duration=2.0), dict(max_duration=True)])
def test_task_params_reject_non_finite_and_non_integer(kw):
    with pytest.raises(ValueError):
        TaskParams(**kw)


@pytest.mark.parametrize("kw", [dict(n_turns=0), dict(n_turns=2.5), dict(horizon=0), dict(gamma=np.nan),
                                dict(gamma=0.0), dict(gamma=1.5)])
def test_simulate_rejects_invalid_settings(kw):
    with pytest.raises(ValueError):
        simulate(TaskParams(), AgentParams(), **{"n_turns": 20, **kw})


# ------------------------------------------------------------------ ABC-SMC
def _good_population():
    th = np.array([[0.2], [0.4], [0.6]])
    return Population(th, np.log(np.full(3, 1 / 3)), np.array([0.0, 0.1, 0.2]), 0.3, 3, 3,
                      lower=np.array([0.0]), upper=np.array([1.0]))


def test_population_validate_accepts_a_good_population_and_rejects_every_bad_field():
    _good_population().validate()
    base = _good_population()
    bad = {
        "nan distance": dict(distances=np.array([np.nan, 0.0, 0.1])),
        "negative distance": dict(distances=np.array([-0.1, 0.0, 0.1])),
        "inf distance": dict(distances=np.array([np.inf, 0.0, 0.1])),
        "nan particle": dict(theta=np.array([[np.nan], [0.4], [0.6]])),
        "particle out of bounds": dict(theta=np.array([[1.5], [0.4], [0.6]])),
        "nan epsilon": dict(epsilon=np.nan),
        "negative epsilon": dict(epsilon=-1.0),
        "nan log weight": dict(log_weights=np.array([np.nan, -1.0, -1.0])),
        "length mismatch": dict(distances=np.array([0.0, 0.1])),
    }
    for name, change in bad.items():
        fields = dict(theta=base.theta, log_weights=base.log_weights, distances=base.distances, epsilon=base.epsilon,
                      n_simulations=3, n_requested=3, lower=base.lower, upper=base.upper)
        fields.update(change)
        with pytest.raises(PopulationInvariantError):
            Population(**fields).validate()
        # (name is only for failure messages)
        assert name


def test_abc_rejects_non_finite_simulator_output_and_bad_distances():
    kw = dict(observed=np.array([0.0]), lower=np.array([0.0]), upper=np.array([1.0]), n_particles=10, n_populations=2,
              seed=0)
    with pytest.raises(ValueError):
        abc_smc(lambda t, r: np.array([np.nan]), distance=normalised_l1(), **kw)
    with pytest.raises(ValueError):
        abc_smc(lambda t, r: t, distance=lambda a, b: float("nan"), **kw)
    with pytest.raises(ValueError):
        abc_smc(lambda t, r: t, distance=lambda a, b: -1.0, **kw)


@pytest.mark.parametrize("scale", [np.array([0.0, 1.0]), np.array([-1.0, 1.0]), np.array([np.nan, 1.0])])
def test_normalised_l1_rejects_invalid_scale(scale):
    with pytest.raises(ValueError):
        normalised_l1(scale)


# ------------------------------------------------------------------ misc hygiene
def test_planner_clear_cache_clears_every_cache():
    ag = AgentParams()
    pl = NCVaRPlanner(TaskParams(), ag, horizon=4)
    pl.value(initial_state(ag), 4)
    assert pl._cache and pl.model._step_cache
    pl.clear_cache()
    assert not pl._cache and not pl.model._step_cache and pl.nodes_expanded == 0


def test_bandit_rejects_empty_or_malformed_arms():
    for arms in ([], [("known",)], [("beta", 1.0)], [("weird", 1.0)]):
        with pytest.raises(ValueError):
            solve_bernoulli_bamdp(arms, horizon=2)


def test_early_death_trajectory_records_executed_length_and_summaries_use_it():
    task, ag = TaskParams(), AgentParams()
    tr = next(t for t in (simulate(task, ag, 200, true_theta=(0.9, 0.9, 0.9), seed=s) for s in range(40)) if t.died)
    assert tr.termination_reason == "death" and tr.n_steps_executed < 200
    s = summarise(tr)
    assert s["n_executed"] == tr.n_steps_executed
    assert 0.0 <= s["frac_time_object"] <= 1.0
    full = simulate(task, ag, 60)
    assert full.termination_reason == "horizon" and full.n_steps_executed == 60

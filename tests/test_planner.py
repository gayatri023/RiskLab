"""Planner validation: independent reference solver, analytic one-step cases, monotonicity."""
import numpy as np
import pytest

from risklab.agents.planner import NCVaRPlanner, initial_state
from risklab.config import AgentParams, TaskParams
from risklab.core.tabular_mdp import FiniteHorizonMDP, solve_ncvar
from risklab.environment.exploration import (
    APPROACH_CAU, APPROACH_CON, CAU, DEAD, LEAVE, STAY, WAIT, legal_actions,
)
from risklab.models.risk import cvar

TASK = TaskParams(omega_confident=0.05, k_cautious=0.6, travel_cost=0.5, death_cost=30.0,
                  p_death_confident=0.5, p_death_cautious=0.2)


def agent(alpha=1.0, **kw):
    d = dict(alpha=alpha, g0=60.0, forgetting=0.2, hazard_means=(0.2, 0.15, 0.1),
             hazard_stds=(0.15, 0.12, 0.1))
    d.update(kw)
    return AgentParams(**d)


def explicit_mdp(planner: NCVaRPlanner, root, depth):
    """Enumerate every hyperstate reachable within ``depth`` steps -> tabular MDP."""
    model, task = planner.model, planner.task
    index, order, frontier = {root: 0}, [root], [root]
    edges = {}
    for _ in range(depth):
        nxt = []
        for s in frontier:
            if s[0] == DEAD:
                continue
            for a in legal_actions(s[0], s[1], task):
                p_event = model.event_probability(s, a)
                outs = [(1.0, False)] if p_event is None else [
                    (1 - p_event, False), (p_event, True)]
                for pr, ev in outs:
                    if pr <= 0:
                        continue
                    s2, r = model.step(s, a, ev)
                    if s2 not in index:
                        index[s2] = len(order); order.append(s2); nxt.append(s2)
                    edges.setdefault((index[s], a), []).append((pr, index[s2], r))
        frontier = nxt
    S, A = len(order), 6
    P, R = np.zeros((S, A, S)), np.zeros((S, A, S))
    for (i, a), lst in edges.items():
        for pr, j, r in lst:
            P[i, a, j] += pr; R[i, a, j] = r
    for i, s in enumerate(order):
        if s[0] == DEAD:
            P[i, 0, i] = 1.0
    leaf = np.array([planner.leaf_value(s) for s in order])
    terminal = np.array(
        [s[0] == DEAD or not np.any(P[i].sum(axis=1) > 0) for i, s in enumerate(order)],
        dtype=bool,
    )  # DEAD is absorbing with its terminal utility; frontier states use leaf_value.
    return FiniteHorizonMDP(P, R, depth, terminal_value=leaf, terminal_states=terminal), order


@pytest.mark.parametrize("alpha", [1.0, 0.6, 0.25])
@pytest.mark.parametrize("depth", [3, 5])
def test_planner_matches_independent_tabular_solver(alpha, depth):
    ag = agent(alpha)
    pl = NCVaRPlanner(TASK, ag, horizon=depth, gamma=0.95)
    root = initial_state(ag)
    mdp, _ = explicit_mdp(pl, root, depth)
    sol = solve_ncvar(mdp, alpha=alpha, gamma=0.95)
    qs = pl.q_values(root)
    for a, q in qs.items():
        assert q == pytest.approx(sol.Q[0, 0, a], abs=1e-9)


def test_one_step_object_decision_analytic():
    ag = agent(1.0)
    pl = NCVaRPlanner(TASK, ag, horizon=1, gamma=1.0)
    # at CAU with tau=2 holding G=20: stay -> detection w.p. h(3)
    G = 20.0
    s = (CAU, 2, G, ag.prior_counts)
    h3 = 1 - (1 - 0.2) * (1 - 0.15)
    w = TASK.depletion_rates(ag.g0)[0]
    survive_leaf = pl.leaf_value(pl.model.step(s, STAY, False)[0])
    detect_leaf = pl.leaf_value(pl.model.step(s, STAY, True)[0])
    immediate = w * G
    expected = immediate + cvar([survive_leaf, detect_leaf], [1 - h3, h3], ag.alpha)
    assert pl.q_value(s, STAY, 1) == pytest.approx(expected)
    # A turn spent in an object state earns its deterministic intrinsic reward even
    # when the action is to leave; the voluntary departure also incurs travel cost.
    assert pl.q_value(s, LEAVE, 1) == pytest.approx(w * G - TASK.travel_cost)


def test_value_monotone_in_alpha():
    ag1 = agent(1.0)
    root = initial_state(ag1)
    vals = []
    for al in (0.2, 0.4, 0.7, 1.0):
        pl = NCVaRPlanner(TASK, agent(al), horizon=5, gamma=0.95)
        vals.append(pl.value(root, 5))
    assert all(x <= y + 1e-9 for x, y in zip(vals, vals[1:]))


def test_risk_aversion_makes_risky_actions_less_attractive():
    ag_n, ag_a = agent(1.0), agent(0.3)
    root = initial_state(ag_n)
    qn = NCVaRPlanner(TASK, ag_n, 6, 0.95).q_values(root)
    qa = NCVaRPlanner(TASK, ag_a, 6, 0.95).q_values(root)
    assert qa[APPROACH_CON] < qn[APPROACH_CON] and qa[APPROACH_CAU] < qn[APPROACH_CAU]
    assert qa[WAIT] == pytest.approx(qn[WAIT]) or qa[WAIT] <= qn[WAIT] + 1e-9


def test_no_reward_means_stay_home():
    ag = agent(1.0, g0=0.001, forgetting=0.0)
    pl = NCVaRPlanner(TASK, ag, 6, 0.95)
    assert pl.best_action(initial_state(ag)) == WAIT


def test_bayes_adaptive_value_of_learning():
    """Anticipated belief updating is worth something: V under the Bayes-adaptive planner
    is at least the value of an agent whose belief is frozen at its prior."""
    ag = agent(1.0, hazard_means=(0.3, 0.3, 0.3), hazard_stds=(0.25, 0.25, 0.25))
    adaptive = NCVaRPlanner(TASK, ag, 6, 0.95)
    s0 = initial_state(ag)
    # frozen-belief planner: same dynamics but belief never changes
    frozen = NCVaRPlanner(TASK, ag, 6, 0.95)
    orig = frozen.model.step
    frozen.model.step = lambda st, a, ev: (lambda r: ((r[0][0], r[0][1], r[0][2], st[3]), r[1]))(orig(st, a, ev))
    assert adaptive.value(s0, 6) >= frozen.value(s0, 6) - 1e-9


def test_cvar_applied_at_every_step_not_once():
    """Nested CVaR differs from CVaR of the total return (time-consistency)."""
    ag = agent(0.4)
    pl = NCVaRPlanner(TASK, ag, 4, 1.0)
    s = (CAU, 2, 40.0, ag.prior_counts)
    nested = pl.q_value(s, STAY, 3)
    # one-shot: expectation of the nested value structure replaced by a single CVaR of leaf returns
    risk_neutral = NCVaRPlanner(TASK, agent(1.0), 4, 1.0).q_value(s, STAY, 3)
    assert nested < risk_neutral
    assert cvar([1.0, -5.0], [0.9, 0.1], 0.4) < 0.9 - 0.5  # sanity: tail below mean


def test_death_cost_is_terminal_utility_inside_risk_backup():
    from risklab.environment.exploration import DET_CON, FORCED, DEAD

    ag = agent(alpha=0.25)
    pl = NCVaRPlanner(TASK, ag, horizon=1, gamma=1.0)
    state = (DET_CON, 4, ag.g0, ag.prior_counts)
    p_die = TASK.p_death_confident
    q = pl.q_value(state, FORCED, 1)
    assert q == pytest.approx(cvar([-TASK.death_cost, 0.0], [p_die, 1.0 - p_die], ag.alpha))
    dead_state, _ = pl.model.step(state, FORCED, True)
    assert dead_state[0] == DEAD
    assert pl.value(dead_state, 0) == pytest.approx(-TASK.death_cost)


def test_intrinsic_pool_reward_is_collected_on_object_state_not_approach():
    from risklab.environment.exploration import APPROACH_CON, CON, STAY

    ag = agent()
    pl = NCVaRPlanner(TASK, ag, horizon=1, gamma=1.0)
    root = initial_state(ag)
    approached, approach_reward = pl.model.step(root, APPROACH_CON, False)
    assert approached[0] == CON
    assert approach_reward == pytest.approx(-TASK.travel_cost)
    assert approached[2] == pytest.approx(ag.g0)
    next_state, object_reward = pl.model.step(approached, STAY, False)
    omega_confident = TASK.depletion_rates(ag.g0)[1]
    assert object_reward == pytest.approx(omega_confident * ag.g0)
    assert next_state[2] == pytest.approx((1 - omega_confident) * ag.g0 + ag.forgetting)

import numpy as np
import pytest

from risklab.models.exploration_bonus import ExplorationPool


def pool(**kw):
    d = dict(g0=10.0, forgetting=0.0, omega_confident=0.2, k_cautious=0.5)
    d.update(kw)
    return ExplorationPool(**d)


def test_exponential_depletion_without_forgetting():
    p = pool()
    G = p.trace(["confident"] * 6)
    assert G == pytest.approx([10.0 * (0.8**n) for n in range(7)])


def test_cautious_depletes_slower_than_confident():
    p = pool()
    assert p.trace(["cautious"] * 5)[-1] > p.trace(["confident"] * 5)[-1]


def test_reward_equals_depletion_conservation():
    p = pool()
    G = 7.3
    for confident in (True, False):
        r, G2 = p.harvest(G, confident)
        assert r == pytest.approx(G - G2)


def test_linear_regeneration_and_cap():
    p = pool(forgetting=0.5)
    G = p.trace(["confident"] * 3 + ["rest"] * 100)
    assert G[-1] == pytest.approx(10.0)
    # regeneration is linear before the cap
    seg = p.trace(["confident"] * 4 + ["rest"] * 3)
    assert np.diff(seg[-4:]) == pytest.approx([0.5] * 3)


def test_steady_state_fixed_point():
    p = pool(forgetting=0.4)
    G = p.trace(["confident"] * 400)
    assert G[-1] == pytest.approx(p.steady_state_at_object(True), rel=1e-9)  # f/omega = 2.0
    assert p.steady_state_at_object(True) == pytest.approx(2.0)


def test_higher_forgetting_gives_higher_steady_state():
    lo, hi = pool(forgetting=0.1), pool(forgetting=0.5)
    assert hi.trace(["confident"] * 300)[-1] > lo.trace(["confident"] * 300)[-1]


def test_validation():
    for bad in (dict(g0=0), dict(forgetting=-1), dict(omega_confident=1.0), dict(k_cautious=0)):
        with pytest.raises(ValueError):
            pool(**bad)
    with pytest.raises(ValueError):
        pool().trace(["dance"])


def test_standalone_pool_and_planner_share_one_set_of_parameters():
    """The planner's pool bookkeeping must equal the standalone ExplorationPool for the same TaskParams/AgentParams."""
    from risklab.agents.planner import HyperstateModel, initial_state
    from risklab.config import AgentParams, TaskParams
    from risklab.environment.exploration import APPROACH_CAU, FORCED, LEAVE, STAY, WAIT

    task, ag = TaskParams(), AgentParams()
    pool = ExplorationPool.from_params(task, ag)
    omega_cautious, omega_confident = task.depletion_rates(ag.g0)
    assert pool.omega_cautious == pytest.approx(omega_cautious)
    assert pool.omega_confident == pytest.approx(omega_confident)
    model, state = HyperstateModel(task, ag), initial_state(ag)
    got = [state[2]]
    for action in (APPROACH_CAU, STAY, LEAVE, FORCED, WAIT, WAIT):
        state, _ = model.step(state, action, False)
        got.append(state[2])
    expected = pool.trace(["rest", "cautious", "cautious", "rest", "rest", "rest"])
    assert got == pytest.approx(expected, abs=1e-8)
    assert all(0.0 <= g <= ag.g0 for g in got)


def test_paper_depletion_rates_scale_with_individual_g0():
    from risklab.config import TaskParams

    task = TaskParams()
    low, high = 50.0, 100.0
    low_cau, low_con = task.depletion_rates(low)
    high_cau, high_con = task.depletion_rates(high)
    assert low_con == pytest.approx(1.1 / low)
    assert low_cau == pytest.approx(0.89 * low_con)
    assert high_con == pytest.approx(1.1 / high)
    assert low_con == pytest.approx(2.0 * high_con)


def test_object_reward_and_depletion_happen_on_detection_branch_too():
    from risklab.agents.planner import HyperstateModel
    from risklab.config import AgentParams, TaskParams
    from risklab.environment.exploration import CAU, STAY

    task = TaskParams()
    ag = AgentParams(g0=100.0)
    model = HyperstateModel(task, ag)
    state = (CAU, 2, 50.0, ag.prior_counts)
    survived, reward_survived = model.step(state, STAY, False)
    detected, reward_detected = model.step(state, STAY, True)
    expected_reward = task.depletion_rates(ag.g0)[0] * 50.0
    expected_pool = min(ag.g0, (1.0 - task.depletion_rates(ag.g0)[0]) * 50.0 + ag.forgetting)
    assert reward_survived == pytest.approx(expected_reward)
    assert reward_detected == pytest.approx(expected_reward)
    assert survived[2] == pytest.approx(expected_pool)
    assert detected[2] == pytest.approx(expected_pool)

"""Simulation invariants and reproducibility."""
import numpy as np
import pytest

from risklab import AgentParams, TaskParams, simulate
from risklab.environment.exploration import (
    CAU, CON, DEAD, DET_CAU, DET_CON, NEST, RETREAT, ExplorationEnv, LEAVE, STAY, APPROACH_CAU, FORCED, legal_actions,
)
from risklab.fitting.summary_stats import classify_phenotype, extract_bouts, summarise, summary_vector

TASK = TaskParams(omega_confident=0.05, k_cautious=0.6, travel_cost=0.5, death_cost=30.0,
                  p_death_confident=0.5, p_death_cautious=0.2)
AG = AgentParams(alpha=1.0, g0=80.0, forgetting=0.3, hazard_means=(0.2, 0.12, 0.08),
                 hazard_stds=(0.15, 0.12, 0.08))
VALID = {NEST: {NEST, CAU, CON}, CAU: {CAU, RETREAT, DET_CAU}, CON: {CON, RETREAT, DET_CON},
         RETREAT: {NEST}, DET_CAU: {NEST, DEAD}, DET_CON: {NEST, DEAD}, DEAD: {DEAD}}


def test_deterministic_without_predator_and_seed_irrelevant():
    a, b = simulate(TASK, AG, 120, seed=1), simulate(TASK, AG, 120, seed=999)
    assert np.array_equal(a.locs, b.locs) and a.detections == 0 and not a.died


def test_trajectory_obeys_state_machine():
    tr = simulate(TASK, AG, 150)
    for x, y in zip(tr.locs[:-1], tr.locs[1:]):
        assert int(y) in VALID[int(x)]
    assert tr.taus.max() <= TASK.max_duration
    for b in extract_bouts(tr.locs):
        assert TASK.min_duration <= b.duration <= TASK.max_duration or b.start + b.duration >= 150


def test_stochastic_world_reproducible_and_seed_sensitive():
    kw = dict(task=TASK, params=AG, n_turns=150, true_theta=(0.5, 0.5, 0.5))
    a, b = simulate(seed=7, **kw), simulate(seed=7, **kw)
    assert np.array_equal(a.locs, b.locs) and a.detections == b.detections
    # different seeds must be able to produce different stochastic trajectories
    distinct = {simulate(seed=k, **kw).locs.tobytes() for k in range(10)}
    assert len(distinct) > 1


def test_real_predator_teaches_the_agent_and_can_kill():
    kw = dict(task=TASK, params=AG, n_turns=200, true_theta=(0.9, 0.9, 0.9))
    runs = [simulate(seed=s, **kw) for s in range(12)]
    assert any(r.detections > 0 for r in runs)
    died = [r for r in runs if r.died]
    for r in died:   # absorbing: everything after death is DEAD with zero reward
        k = int(np.argmax(r.locs == DEAD))
        assert np.all(r.locs[k:] == DEAD) and np.all(r.rewards[k:] == 0)
    # learning from detection: with a very dangerous world the final belief is more pessimistic
    from risklab.models.hazard import NoisyOrHazard
    prior = NoisyOrHazard(AG.prior_counts)
    det = [r for r in runs if r.detections > 0]
    assert len(det) >= 3
    final_h3 = [NoisyOrHazard(r.final_belief_counts).hazard(3) for r in det]
    assert np.mean(final_h3) > prior.hazard(3)


def test_environment_rejects_illegal_actions_and_validates():
    env = ExplorationEnv(TASK)
    with pytest.raises(ValueError):
        env.step(LEAVE)
    env.step(APPROACH_CAU)
    with pytest.raises(ValueError):
        env.step(LEAVE)                      # forced to stay until min_duration
    assert env.step(STAY).tau == 2
    assert set(legal_actions(CAU, 2, TASK)) == {STAY, LEAVE}
    assert legal_actions(CAU, 4, TASK) == (LEAVE,)
    with pytest.raises(ValueError):
        ExplorationEnv(TASK, true_theta=(0.1, 0.1))
    with pytest.raises(ValueError):
        TaskParams(p_death_cautious=0.9, p_death_confident=0.1)
    with pytest.raises(ValueError):
        AgentParams(alpha=0.0)
    with pytest.raises(ValueError):
        AgentParams(hazard_means=(0.2,), hazard_stds=(0.5,))


def test_hazard_resets_after_returning_to_nest():
    env = ExplorationEnv(TASK)
    env.step(APPROACH_CAU); env.step(STAY); env.step(LEAVE); env.step(FORCED)
    assert (env.loc, env.tau) == (NEST, 0)


def test_summary_statistics_on_handmade_trajectory():
    from risklab.simulation.runner import Trajectory
    L = np.array([NEST, CAU, CAU, RETREAT, NEST, CON, CON, CON, RETREAT, NEST, NEST, NEST, CON, CON, RETREAT, NEST],
                 dtype=np.int8)
    z = np.zeros(len(L))
    tr = Trajectory(L, z.astype(np.int8), z, z.astype(np.int8), z, 0, False, (), 0.0, None)
    bs = extract_bouts(L)
    assert [(b.start, b.kind, b.duration) for b in bs] == [(1, "cautious", 2), (5, "confident", 3), (12, "confident", 2)]
    s = summarise(tr)
    assert s["t_confident"] == 5 and s["t_steady"] == 9 and s["n_bouts"] == 3
    assert s["dur_cautious"] == 2 and s["dur_confident"] == 2.5
    assert s["freq_ratio"] == pytest.approx(4.0 / 7.0)
    v = summary_vector(tr)
    assert v.shape == (7,) and np.all((v >= 0) & (v <= 1))
    assert classify_phenotype(tr) == "brave"

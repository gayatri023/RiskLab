"""Slow recovery test: a known parameter is recovered from simulated behaviour (PRD Sec. 12).

Run with ``pytest -m slow``.  Only the forgetting rate is free; it is the parameter that
the full nine-parameter experiment found identifiable (see README), so this test checks
the *pipeline* (simulate -> statistics -> ABC-SMC -> posterior), not identifiability.
"""
import numpy as np
import pytest

from risklab import simulate
from risklab.config import AgentParams
from risklab.fitting.abc_smc import abc_smc, normalised_l1
from risklab.fitting.summary_stats import summary_vector
from risklab.presets import DEFAULT_TASK

BASE = AgentParams()


def stats_for(f):
    ag = AgentParams(alpha=BASE.alpha, g0=BASE.g0, forgetting=float(f), hazard_means=BASE.hazard_means,
                     hazard_stds=BASE.hazard_stds)
    return summary_vector(simulate(DEFAULT_TASK, ag, n_turns=200))


@pytest.mark.slow
def test_recovers_forgetting_rate_from_synthetic_behaviour():
    true_f = 0.15
    obs = stats_for(true_f)
    res = abc_smc(lambda th, rng: stats_for(th[0]), obs, np.array([0.02]), np.array([0.8]),
                  normalised_l1(), n_particles=30, n_populations=3, max_sim_per_population=150, seed=0)
    post = res.posterior
    assert abs(post.mean()[0] - true_f) < 0.12
    # the posterior must be tighter than the prior (sd of U(0.02, 0.8) is 0.225)
    assert np.sqrt(post.cov()[0, 0]) < 0.2

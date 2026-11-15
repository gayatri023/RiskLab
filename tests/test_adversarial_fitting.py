"""Adversarial tests for metrics, parameter encoding, ABC-SMC callbacks/settings, planner config and seeding."""

import os
import subprocess
import sys

import numpy as np
import pytest

from risklab.agents.planner import NCVaRPlanner
from risklab.config import AgentParams, TaskParams
from risklab.evaluation.metrics import (
    credible_interval_coverage,
    mean_ci,
    posterior_correlation,
    recovery_metrics,
    weighted_quantile,
)
from risklab.fitting.abc_smc import abc_smc, normalised_l1
from risklab.fitting.parameters import (
    DEFAULT_LOWER,
    DEFAULT_UPPER,
    PARAM_NAMES,
    agent_to_vector,
    check_theta,
    vector_to_agent,
)
from risklab.seeding import stable_seed

NAN, INF = float("nan"), float("inf")
THETA = np.array([0.5, 100.0, 0.2, 0.1, 0.1, 0.1, 0.5, 0.5, 0.5])


# ------------------------------------------------------------------ metrics
@pytest.mark.parametrize("call", [
    lambda: mean_ci([1.0, NAN, 3.0]), lambda: mean_ci([1.0, INF]), lambda: mean_ci([]),
    lambda: mean_ci([[1.0, 2.0]]), lambda: mean_ci([1.0, 2.0], level=2.0), lambda: mean_ci([1.0, 2.0], level=NAN),
    lambda: mean_ci([1.0, 2.0], n_boot=0), lambda: mean_ci([1.0, 2.0], n_boot=2.5),
    lambda: recovery_metrics([1, 2, 3], [1, 2], 0, 1), lambda: recovery_metrics([1, 2, 3], [1], 0, 1),
    lambda: recovery_metrics([1, 2, 3], [1, NAN, 3], 0, 1), lambda: recovery_metrics([1, 2, 3], [1, 2, 3], 1, 0),
    lambda: recovery_metrics([1, 2, 3], [1, 2, 3], 0, NAN), lambda: recovery_metrics([1, 2, 3], [1, 2, 3], 1, 1),
    lambda: credible_interval_coverage([1, 2], [3, 3], [0, 0]), lambda: credible_interval_coverage([1, 2], [NAN, 0], [2, 3]),
    lambda: credible_interval_coverage([1, 2], [0], [3]), lambda: credible_interval_coverage([1, 2], [0, 0], [3, INF]),
    lambda: weighted_quantile([1.0, 2.0, 3.0], [1.0, 1.0, 1.0], 2.0), lambda: weighted_quantile([1.0, 2.0, 3.0], [1.0, 1.0, 1.0], NAN),
    lambda: weighted_quantile([1.0, 2.0, 3.0], [1.0, -5.0, 1.0], 0.5), lambda: weighted_quantile([1.0, 2.0, 3.0], [0.0, 0.0, 0.0], 0.5),
    lambda: weighted_quantile([1.0, NAN, 3.0], [1.0, 1.0, 1.0], 0.5), lambda: weighted_quantile([1.0, 2.0], [1.0], 0.5),
    lambda: posterior_correlation(np.ones((5, 2)), np.ones(4)), lambda: posterior_correlation(np.ones(5), np.ones(5)),
    lambda: posterior_correlation(np.array([[1.0, NAN], [2.0, 3.0]]), np.ones(2)), lambda: posterior_correlation(np.ones((2, 2)), [1.0, NAN]),
    lambda: posterior_correlation(np.ones((2, 2)), [-1.0, 2.0]),
])
def test_metrics_reject_invalid(call):
    with pytest.raises(ValueError):
        call()


def test_metrics_hand_values():
    m = recovery_metrics([0.0, 1.0, 2.0], [0.5, 1.5, 2.5], 0.0, 2.0)
    assert m["mae"] == pytest.approx(0.5) and m["bias"] == pytest.approx(0.5) and m["nrmse"] == pytest.approx(0.25)
    assert credible_interval_coverage([1.0, 5.0], [0.0, 0.0], [2.0, 2.0]) == 0.5
    assert weighted_quantile([1.0, 2.0, 3.0], [1.0, 1.0, 2.0], 0.5) == 2.0
    assert weighted_quantile([1.0, 2.0, 3.0], [0.0, 1.0, 1.0], 0.0) == 2.0     # zero-weight atom never returned


def test_posterior_correlation_is_weight_scale_invariant():
    rng = np.random.default_rng(0)
    th = rng.normal(size=(200, 3)); th[:, 1] += 0.8 * th[:, 0]
    w = rng.random(200)
    a, b = posterior_correlation(th, w / w.sum()), posterior_correlation(th, w * 1000.0)
    assert np.allclose(a, b) and np.allclose(np.diag(a), 1.0) and a[0, 1] > 0.5


# ------------------------------------------------------------------ parameter encoding
def test_default_box_is_well_formed():
    assert DEFAULT_LOWER.shape == DEFAULT_UPPER.shape == (len(PARAM_NAMES),)
    assert np.all(DEFAULT_LOWER < DEFAULT_UPPER)


@pytest.mark.parametrize("theta", [
    [0.5, 100.0], np.append(THETA, 1.0), np.ones((3, 3)), np.where(np.arange(9) == 3, NAN, THETA),
    np.where(np.arange(9) == 3, INF, THETA), ["a"] * 9,
    np.where(np.arange(9) == 3, 1.5, THETA), np.where(np.arange(9) == 3, 0.0, THETA),   # mu outside (0, 1)
    np.where(np.arange(9) == 6, -1.0, THETA), np.where(np.arange(9) == 6, 5.0, THETA),  # flex outside (0, 1]
    np.where(np.arange(9) == 0, 0.0, THETA), np.where(np.arange(9) == 1, -3.0, THETA),   # alpha, g0
])
def test_vector_to_agent_rejects_invalid(theta):
    with pytest.raises(ValueError):
        vector_to_agent(theta)


def test_check_theta_bounds_name_the_offending_parameter():
    th = THETA.copy(); th[1] = 500.0
    with pytest.raises(ValueError, match="g0"):
        check_theta(th, DEFAULT_LOWER, DEFAULT_UPPER)
    assert check_theta(THETA, DEFAULT_LOWER, DEFAULT_UPPER).shape == (9,)


def test_theta_round_trip():
    assert np.allclose(agent_to_vector(vector_to_agent(THETA)), THETA)


def test_agent_to_vector_rejects_unencodable_agent():
    with pytest.raises(ValueError):
        agent_to_vector(AgentParams(hazard_means=(0.2, 0.1, 0.1, 0.1), hazard_stds=(0.05, 0.05, 0.05, 0.05)))


# ------------------------------------------------------------------ ABC-SMC settings and callbacks
def _sim(theta, rng):
    return np.array([theta[0], theta[0] ** 2])


def _run(**kw):
    args = dict(simulate=_sim, observed=np.array([0.3, 0.1]), lower=np.zeros(2), upper=np.ones(2),
                distance=normalised_l1(), n_particles=20, n_populations=2, seed=0)
    args.update(kw)
    return abc_smc(**args)


def test_abc_valid_run_still_works():
    assert _run().is_complete


@pytest.mark.parametrize("kw", [
    dict(n_particles=5.5), dict(n_particles=True), dict(n_particles=4), dict(n_populations=2.5), dict(n_populations=0),
    dict(n_populations=NAN), dict(quantile=NAN), dict(quantile=0.0), dict(quantile=1.0),
    dict(min_epsilon=NAN), dict(min_epsilon=-1.0), dict(min_epsilon=INF),
    dict(max_sim_per_population=0), dict(max_sim_per_population=-5), dict(max_sim_per_population=2.5),
    dict(seed=2.5), dict(seed=-1), dict(simulate=5), dict(distance="l1"),
    dict(observed=np.ones((2, 1))), dict(observed=np.array([])), dict(observed=np.array([0.3, NAN])),
    dict(lower=np.zeros(2), upper=np.zeros(2)),
])
def test_abc_rejects_invalid_settings(kw):
    with pytest.raises(ValueError):
        _run(**kw)


@pytest.mark.parametrize("kw", [
    dict(simulate=lambda th, rng: np.array([0.5])),                      # wrong statistics shape
    dict(simulate=lambda th, rng: np.array([0.5, NAN])),                 # non-finite statistics
    dict(distance=lambda a, b: np.array([0.1, 0.2])),                    # non-scalar distance
    dict(distance=lambda a, b: NAN), dict(distance=lambda a, b: -1.0),   # invalid distances
])
def test_abc_rejects_malformed_callback_outputs(kw):
    with pytest.raises(ValueError):
        _run(**kw)


# ------------------------------------------------------------------ planner configuration
@pytest.mark.parametrize("kw", [dict(horizon=2.5), dict(horizon=NAN), dict(horizon=True), dict(horizon=0),
                                dict(gamma=NAN), dict(gamma=0.0), dict(gamma=1.5)])
def test_planner_rejects_invalid_config(kw):
    with pytest.raises(ValueError):
        NCVaRPlanner(TaskParams(), AgentParams(), **kw)


# ------------------------------------------------------------------ seeding
def test_stable_seed_is_deterministic_distinct_and_pinned():
    assert stable_seed(7, "full") == 8598515128303828706          # golden values: change = broken reproducibility
    assert stable_seed(7, "risk-neutral") == 46685073743841006
    assert stable_seed(7, "full") != stable_seed(8, "full") != stable_seed(7, "risk-neutral")


def test_stable_seed_does_not_depend_on_pythonhashseed():
    code = "from risklab.seeding import stable_seed; print(stable_seed(7, 'full'))"
    outs = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                           env={**os.environ, "PYTHONHASHSEED": h}).stdout.strip() for h in ("1", "2", "random")}
    assert outs == {"8598515128303828706"}


@pytest.mark.parametrize("args", [(-1, "x"), (2.5, "x"), (True, "x"), (7, ""), (7, None), (7, 3)])
def test_stable_seed_rejects_invalid(args):
    with pytest.raises(ValueError):
        stable_seed(*args)
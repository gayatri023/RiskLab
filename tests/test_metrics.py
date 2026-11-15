import json

import numpy as np
import pytest

from risklab.config import TaskParams
from risklab.evaluation.metrics import (credible_interval_coverage, mean_ci, posterior_correlation,
                                        recovery_metrics, weighted_quantile)
from risklab.fitting.parameters import (DEFAULT_LOWER, DEFAULT_UPPER, agent_to_vector,
                                        vector_to_agent)
from risklab.simulation.runner import write_manifest


def test_recovery_metrics_perfect_and_biased():
    t = np.linspace(0, 1, 11)
    m = recovery_metrics(t, t, 0.0, 1.0)
    assert m["rmse"] == 0 and m["mae"] == 0 and m["r2"] == pytest.approx(1.0) and m["pearson_r"] == pytest.approx(1.0)
    m = recovery_metrics(t, t + 0.1, 0.0, 1.0)
    assert m["bias"] == pytest.approx(0.1) and m["rmse"] == pytest.approx(0.1) and m["nrmse"] == pytest.approx(0.1)
    # predicting the mean has R^2 = 0
    assert recovery_metrics(t, np.full_like(t, t.mean()), 0, 1)["r2"] == pytest.approx(0.0)


def test_coverage_and_quantiles():
    assert credible_interval_coverage([1, 2, 3], [0, 3, 2], [2, 4, 4]) == pytest.approx(2 / 3)
    v, w = np.array([1.0, 2.0, 3.0, 4.0]), np.full(4, 0.25)
    assert weighted_quantile(v, w, 0.5) == 2.0 and weighted_quantile(v, w, 1.0) == 4.0


def test_posterior_correlation_detects_dependence():
    rng = np.random.default_rng(0)
    x = rng.normal(size=500)
    theta = np.column_stack([x, -x + 0.05 * rng.normal(size=500), rng.normal(size=500)])
    c = posterior_correlation(theta, np.full(500, 1 / 500))
    assert c[0, 1] < -0.95 and abs(c[0, 2]) < 0.2


def test_bootstrap_ci_contains_mean():
    m, lo, hi = mean_ci(np.random.default_rng(1).normal(5, 1, 200))
    assert lo < m < hi and 4.7 < m < 5.3
    assert mean_ci([3.0]) == (3.0, 3.0, 3.0)
    with pytest.raises(ValueError):
        mean_ci([])


def test_parameter_vector_roundtrip_and_prior_box_valid():
    rng = np.random.default_rng(0)
    for _ in range(200):          # every point of the prior box maps to a feasible agent
        th = rng.uniform(DEFAULT_LOWER, DEFAULT_UPPER)
        ag = vector_to_agent(th)
        assert agent_to_vector(ag) == pytest.approx(th)


def test_manifest_records_reproducibility_fields(tmp_path):
    p = write_manifest(tmp_path / "m.json", experiment="t", task=TaskParams(), seed=3, config={"n": 1})
    d = json.loads(p.read_text())
    for key in ("seed", "task_params", "config", "software", "risklab_version", "command"):
        assert key in d
    assert d["seed"] == 3 and "numpy" in d["software"]

"""Noisy-or hazard: analytic and numerical validation (PRD Module B)."""
import numpy as np
import pytest
from scipy import integrate, stats

from risklab.models.hazard import (
    NoisyOrHazard,
    beta_from_mean_std,
    cumulative_hazard,
    mean_std_from_beta,
    update_counts,
)


def make(means=(0.25, 0.20, 0.15), stds=(0.15, 0.12, 0.10)):
    return NoisyOrHazard.from_mean_std(means, stds)


def test_mean_std_roundtrip():
    for m, s in [(0.2, 0.1), (0.5, 0.2), (0.05, 0.03)]:
        a, b = beta_from_mean_std(m, s)
        m2, s2 = mean_std_from_beta(a, b)
        assert (m2, s2) == pytest.approx((m, s))


@pytest.mark.parametrize("bad", [(0.0, 0.1), (1.0, 0.1), (0.3, 0.0), (0.3, 0.5), (0.2, 0.4)])
def test_infeasible_moments_rejected(bad):
    with pytest.raises(ValueError):
        beta_from_mean_std(*bad)


def test_hazard_bounds_and_monotone():
    h = make().hazard_curve()
    assert h[0] == 0.0 and np.all(np.diff(h) >= 0) and np.all((h >= 0) & (h <= 1))


def test_recursion_eq9():
    hz = make()
    for tau in range(2, hz.max_duration + 1):
        h_prev = hz.hazard(tau - 1)
        assert hz.hazard(tau) == pytest.approx(h_prev + (1 - h_prev) * hz.mean(tau))


def test_predictive_matches_monte_carlo():
    """h(tau) = P(X_tau = 1) by direct sampling of theta ~ prior, Z ~ Bernoulli(theta)."""
    hz = make()
    rng = np.random.default_rng(0)
    n = 400_000
    thetas = np.column_stack([rng.beta(*hz.pseudocounts(j), size=n) for j in (2, 3, 4)])
    z = rng.random((n, 3)) < thetas
    for tau in (2, 3, 4):
        emp = z[:, : tau - 1].any(axis=1).mean()
        assert emp == pytest.approx(hz.hazard(tau), abs=4e-3)


def test_negative_update_is_exact_posterior():
    """Observe X_3 = 0, then X_2 = 0 : compare to importance-sampling of the true posterior."""
    prior = make()
    post = prior.update(3, False).update(2, False)
    # b_2 += 2 (both observations), b_3 += 1
    a2, b2 = prior.pseudocounts(2)
    a3, b3 = prior.pseudocounts(3)
    assert post.pseudocounts(2) == (a2, b2 + 2) and post.pseudocounts(3) == (a3, b3 + 1)
    rng = np.random.default_rng(1)
    n = 600_000
    th = np.column_stack([rng.beta(*prior.pseudocounts(j), size=n) for j in (2, 3, 4)])
    w = (1 - th[:, 0]) * (1 - th[:, 0]) * (1 - th[:, 1])        # likelihood of both x=0 obs
    for k, j in enumerate((2, 3, 4)):
        assert np.average(th[:, k], weights=w) == pytest.approx(post.mean(j), abs=3e-3)
    h4 = 1 - np.average((1 - th[:, 0]) * (1 - th[:, 1]) * (1 - th[:, 2]), weights=w)
    assert h4 == pytest.approx(post.hazard(4), abs=3e-3)


def test_repeated_negative_observations_drive_hazard_down():
    hz = make()
    prev = hz.hazard_curve()
    for _ in range(25):
        hz = hz.update_bout(4)
        cur = hz.hazard_curve()
        assert np.all(cur <= prev + 1e-15)
        prev = cur
    # exact: each length-4 bout adds 3 to b_2, 2 to b_3 and 1 to b_4 (paper Eq. 7)
    prior = make()
    for j, n in ((2, 75), (3, 50), (4, 25)):
        a, b = prior.pseudocounts(j)
        assert hz.pseudocounts(j) == pytest.approx((a, b + n))
    assert hz.hazard(4) < 0.25 * prior.hazard(4)


def test_generalisation_short_bouts_lower_long_hazard():
    base = make()
    after = base
    for _ in range(10):
        after = after.update(2, False)              # only ever observe duration-2 survival
    assert after.hazard(2) < base.hazard(2)
    assert after.hazard(3) < base.hazard(3) and after.hazard(4) < base.hazard(4)
    assert after.mean(3) == base.mean(3)           # theta_3 itself untouched; effect is via h


def test_sequential_equals_batch_bout():
    hz = make()
    seq = hz.update(2, False).update(3, False).update(4, False)
    assert hz.update_bout(4).counts == seq.counts


def test_boundary_cases():
    tiny = NoisyOrHazard.from_pseudocounts([1e-6] * 3, [1e6] * 3)
    assert tiny.hazard(4) < 1e-9
    certain = NoisyOrHazard.from_pseudocounts([1e6] * 3, [1e-6] * 3)
    assert certain.hazard(2) == pytest.approx(1.0, abs=1e-6)
    assert make().hazard(1) == 0.0
    with pytest.raises(ValueError):
        make().hazard(5)
    with pytest.raises(ValueError):
        NoisyOrHazard((1.0, -1.0))


@pytest.mark.parametrize("tau", [2, 3, 4])
def test_positive_update_marginal_mean_exact(tau):
    """ADF detection update: posterior *mean* of each theta_j is exact (1-D quadrature)."""
    prior = make()
    post = NoisyOrHazard(update_counts(prior.counts, tau, True))
    h = prior.hazard(tau)
    for j in range(2, tau + 1):
        s_other = np.prod([1 - prior.mean(k) for k in range(2, tau + 1) if k != j])
        a, b = prior.pseudocounts(j)
        num, _ = integrate.quad(lambda x: x * stats.beta.pdf(x, a, b) * (1 - (1 - x) * s_other), 0, 1)
        assert post.mean(j) == pytest.approx(num / h, rel=1e-6)
        # a detection can only make the agent more pessimistic
        assert post.mean(j) > prior.mean(j)


def test_positive_update_increases_hazard_and_keeps_validity():
    prior = make()
    post = NoisyOrHazard(update_counts(prior.counts, 3, True))
    assert post.hazard(3) > prior.hazard(3)
    assert all(c > 0 and np.isfinite(c) for c in post.counts)
    assert cumulative_hazard(post.counts, 4) >= cumulative_hazard(post.counts, 3)


def test_summary_contains_uncertainty():
    s = make().summary()
    assert set(s) == {"tau", "mean", "std", "hazard"} and all(x > 0 for x in s["std"])

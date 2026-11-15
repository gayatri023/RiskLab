"""ABC-SMC correctness: completion invariants, exact weights, numerical stability, known posteriors."""
import numpy as np
import pytest
from scipy import stats
from scipy.special import expit

from risklab.fitting.abc_smc import (
    ABCBudgetExhausted,
    Population,
    PopulationInvariantError,
    abc_smc,
    from_logit,
    importance_log_weights,
    log_uniform_prior_in_logit_space,
    normalised_l1,
    silverman_factor,
    to_logit,
)


def gaussian_problem(seed=0, n=400, pops=7, y0=1.0, **kw):
    # min_epsilon keeps acceptance workable; with epsilon -> 0 the 1-D problem needs ~1e6 simulations
    # per population, which the (honest) implementation reports as "incomplete".
    kw.setdefault("min_epsilon", 0.1)
    def sim(theta, rng):
        return np.array([theta[0] + rng.standard_normal()])

    return abc_smc(sim, np.array([y0]), np.array([-6.0]), np.array([6.0]), normalised_l1(),
                   n_particles=n, n_populations=pops, seed=seed, **kw)


# ----------------------------------------------------------------- completion invariants
def test_every_completed_population_satisfies_the_four_invariants():
    res = gaussian_problem()
    assert res.is_complete and res.termination_reason == "completed"
    for t, p in enumerate(res.populations):
        assert p.n_accepted == p.n_requested == 400                         # exactly N particles
        assert np.all(p.distances <= p.epsilon + 1e-12)                     # every one genuinely accepted
        assert np.isclose(p.weights.sum(), 1.0) and np.all(p.weights >= 0)  # valid weights
        assert np.all(np.isfinite(p.log_weights))
        p.validate()
        if t >= 1:
            assert np.isfinite(p.epsilon)


def test_budget_exhaustion_never_relabels_rejected_particles():
    """Regression for the v0.1.0 'top-up' defect: closest rejects were promoted to accepted."""
    def sim(theta, rng):
        return np.array(theta)

    kw = dict(simulate=sim, observed=np.array([0.0]), lower=np.array([-1.0]), upper=np.array([1.0]),
              distance=lambda a, b: float(abs(a[0] - b[0])), n_particles=50, n_populations=5, seed=1)
    res = abc_smc(max_sim_per_population=3, **kw)        # 3 simulations cannot yield 50 acceptances
    assert not res.is_complete and res.termination_reason == "budget_exhausted"
    assert len(res.populations) == 1 and res.posterior is res.populations[0]
    inc = res.incomplete
    assert inc is not None and inc.n_accepted < 50 and inc.n_simulations == 3
    assert np.all(inc.distances <= inc.epsilon)          # even the partial set holds only true acceptances
    with pytest.raises(ABCBudgetExhausted):
        abc_smc(max_sim_per_population=3, raise_on_incomplete=True, **kw)


def test_validate_rejects_inconsistent_populations():
    good = gaussian_problem(n=40, pops=3).posterior
    good.validate()
    bad = Population(good.theta, good.log_weights, good.distances + 10.0, good.epsilon, 10, 40)
    with pytest.raises(PopulationInvariantError):
        bad.validate()                                    # distances exceed epsilon
    short = Population(good.theta[:30], good.log_weights[:30] - np.log(np.exp(good.log_weights[:30]).sum()),
                       good.distances[:30], good.epsilon, 10, 40)
    with pytest.raises(PopulationInvariantError):
        short.validate()                                  # fewer particles than requested
    unnormalised = Population(good.theta, good.log_weights + 1.0, good.distances, good.epsilon, 10, 40)
    with pytest.raises(PopulationInvariantError):
        unnormalised.validate()


def test_epsilon_schedule_is_non_increasing_and_bookkeeping_consistent():
    res = gaussian_problem(seed=3)
    eps = res.history["epsilon"][1:]
    assert all(b <= a + 1e-12 for a, b in zip(eps, eps[1:]))
    assert res.total_simulations == sum(p.n_simulations for p in res.populations)
    assert all(0 < a <= 1 for a in res.history["acceptance_rate"])


# ----------------------------------------------------------------- exactness of the weights
def test_logit_transform_roundtrip_and_prior_density_is_logistic():
    lo, hi = np.array([0.0, 20.0]), np.array([1.0, 200.0])
    rng = np.random.default_rng(0)
    th = rng.uniform(lo, hi, size=(5000, 2))
    assert from_logit(to_logit(th, lo, hi), lo, hi) == pytest.approx(th, rel=1e-9)
    z = to_logit(th, lo, hi)
    for k in range(2):                                    # uniform prior <=> logistic in z space
        assert stats.kstest(z[:, k], "logistic").pvalue > 0.01
    z0 = np.array([[0.3, -1.2], [2.0, 0.0]])
    assert log_uniform_prior_in_logit_space(z0) == pytest.approx(stats.logistic.logpdf(z0).sum(axis=1), abs=1e-12)
    sig = expit(z0)
    assert np.exp(log_uniform_prior_in_logit_space(z0)) == pytest.approx(np.prod(sig * (1 - sig), axis=1))


def test_importance_weights_match_independent_formula():
    rng = np.random.default_rng(4)
    z_prev = rng.normal(size=(30, 1)) * 1.5
    w_prev = rng.dirichlet(np.ones(30))
    z_new = rng.normal(size=(12, 1)) * 1.5
    sd = 0.7
    chol = np.array([[sd]])
    got = np.exp(importance_log_weights(z_new, z_prev, np.log(w_prev), chol))
    q = np.array([(w_prev * stats.norm.pdf(zn[0], loc=z_prev[:, 0], scale=sd)).sum() for zn in z_new])
    prior = (expit(z_new[:, 0]) * (1 - expit(z_new[:, 0])))
    expected = prior / q
    expected /= expected.sum()
    assert got == pytest.approx(expected, rel=1e-10)


def test_weights_remain_finite_when_the_naive_kernel_underflows():
    """Naive exp(-0.5 * mahalanobis) is exactly 0 here; log-space weights must stay finite."""
    z_prev = np.array([[0.0], [10.0]])
    z_new = np.array([[0.0005], [5.0], [10.0005]])      # 5.0 is ~5000 kernel sds from both parents
    chol = np.array([[1e-3]])
    maha = ((z_new[:, None, 0] - z_prev[None, :, 0]) / 1e-3) ** 2
    assert np.exp(-0.5 * maha[1]).max() == 0.0          # confirms the naive computation breaks
    lw = importance_log_weights(z_new, z_prev, np.log([0.5, 0.5]), chol)
    assert np.all(np.isfinite(lw)) and np.exp(lw).sum() == pytest.approx(1.0)


def test_proposals_stay_strictly_inside_the_prior_box_even_near_the_boundary():
    seen = []

    def sim(theta, rng):
        seen.append(float(theta[0]))
        return np.array([theta[0] + 0.1 * rng.standard_normal()])

    abc_smc(sim, np.array([1.0]), np.array([0.0]), np.array([1.0]), normalised_l1(), n_particles=200,
            n_populations=6, seed=0)
    arr = np.array(seen)
    assert arr.min() >= 0.0 and arr.max() <= 1.0


@pytest.mark.parametrize("y0", [1.0, 0.0])
def test_posterior_at_a_prior_boundary_matches_the_analytic_truncated_normal(y0):
    """Flat prior on [0, 1], y = theta + N(0, 0.25^2): posterior is a truncated normal."""
    sigma = 0.25

    def sim(theta, rng):
        return np.array([theta[0] + sigma * rng.standard_normal()])

    post = stats.truncnorm((0 - y0) / sigma, (1 - y0) / sigma, loc=y0, scale=sigma)
    res = abc_smc(sim, np.array([y0]), np.array([0.0]), np.array([1.0]), lambda a, b: float(abs(a[0] - b[0])),
                  n_particles=2000, n_populations=8, min_epsilon=0.04, max_sim_per_population=400_000, seed=11)
    assert res.is_complete
    P = res.posterior
    assert P.mean()[0] == pytest.approx(post.mean(), abs=0.012)
    assert np.sqrt(P.cov()[0, 0]) == pytest.approx(post.std(), abs=0.012)


def test_recovers_known_gaussian_posterior():
    res = gaussian_problem()
    assert res.posterior.mean()[0] == pytest.approx(1.0, abs=0.2)
    assert 0.8 < float(np.sqrt(res.posterior.cov()[0, 0])) < 1.35   # ABC with eps > 0 slightly over-disperses


# ----------------------------------------------------------------- plumbing
def test_reproducible_given_seed_and_differs_across_seeds():
    a, b, c = (gaussian_problem(seed=s, n=60, pops=3) for s in (5, 5, 6))
    assert np.array_equal(a.posterior.theta, b.posterior.theta)
    assert not np.array_equal(a.posterior.theta, c.posterior.theta)


def test_validation_of_inputs():
    f = lambda t, r: t  # noqa: E731
    with pytest.raises(ValueError):
        abc_smc(f, np.zeros(1), np.array([1.0]), np.array([0.0]), normalised_l1())
    with pytest.raises(ValueError):
        abc_smc(f, np.zeros(1), np.array([0.0]), np.array([1.0]), normalised_l1(), quantile=1.5)
    with pytest.raises(ValueError):
        abc_smc(f, np.zeros(1), np.array([0.0]), np.array([1.0]), normalised_l1(), n_particles=2)


def test_silverman_factor_decreases_with_effective_sample_size():
    assert silverman_factor(1000, 3) < silverman_factor(50, 3)


def test_importance_weights_match_independent_formula_in_three_dimensions_with_full_covariance():
    rng = np.random.default_rng(8)
    d = 3
    z_prev = rng.normal(size=(25, d))
    w_prev = rng.dirichlet(np.ones(25))
    z_new = rng.normal(size=(10, d))
    a = rng.normal(size=(d, d))
    cov = a @ a.T + 0.5 * np.eye(d)                        # non-diagonal covariance
    got = np.exp(importance_log_weights(z_new, z_prev, np.log(w_prev), np.linalg.cholesky(cov)))
    mvn = [stats.multivariate_normal(mean=zp, cov=cov) for zp in z_prev]
    q = np.array([sum(w * m.pdf(zn) for w, m in zip(w_prev, mvn)) for zn in z_new])
    prior = np.prod(expit(z_new) * (1 - expit(z_new)), axis=1)
    expected = prior / q
    expected /= expected.sum()
    assert got == pytest.approx(expected, rel=1e-9)


def test_three_dimensional_posterior_mean_and_sd_are_recovered():
    """Independent Gaussian likelihoods, flat prior far wider than the posterior: exact posterior known.

    Needs enough populations for epsilon to reach its floor (with too few, the ABC *tolerance*, not
    the sampler, inflates the posterior: epsilon 0.46 after 6 populations gives sd ~0.7 instead of 0.5).
    """
    d, sigma = 3, 0.5
    y0 = np.array([0.5, -0.3, 1.0])

    def sim(theta, rng):
        return theta + sigma * rng.standard_normal(d)

    res = abc_smc(sim, y0, -6 * np.ones(d), 6 * np.ones(d), normalised_l1(), n_particles=800, n_populations=12,
                  min_epsilon=0.2, max_sim_per_population=600_000, seed=3)
    assert res.is_complete and res.posterior.epsilon == pytest.approx(0.2)
    P = res.posterior
    assert P.mean() == pytest.approx(y0, abs=0.1)
    assert np.sqrt(np.diag(P.cov())) == pytest.approx(np.full(d, sigma), abs=0.08)

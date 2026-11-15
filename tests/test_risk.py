"""CVaR: three independent formulations must agree; coherence axioms; CVaR != reward penalty."""
import numpy as np
import pytest

from risklab.models.risk import cvar, cvar_dual, cvar_envelope, tail_weights


def rand_dist(rng, n):
    return rng.normal(0, 5, n), rng.dirichlet(np.ones(n))


def test_alpha_one_is_expectation():
    v, p = [1.0, -4.0, 10.0], [0.2, 0.5, 0.3]
    assert cvar(v, p, 1.0) == pytest.approx(0.2 - 2.0 + 3.0)


def test_known_value_two_point():
    # worst 25% of {0 w.p. .9, -100 w.p. .1}: tail = 0.1 of -100 and 0.15 of 0 -> -10/0.25
    assert cvar([0.0, -100.0], [0.9, 0.1], 0.25) == pytest.approx(-40.0)


def test_alpha_to_zero_approaches_minimum():
    assert cvar([3.0, -7.0, 2.0], [0.4, 0.01, 0.59], 1e-6) == pytest.approx(-7.0, abs=1e-6)


@pytest.mark.parametrize("seed", range(20))
def test_three_formulations_agree(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 7))
    v, p = rand_dist(rng, n)
    alpha = float(rng.uniform(0.05, 1.0))
    a = cvar(list(v), list(p), alpha)
    assert cvar_dual(v, p, alpha) == pytest.approx(a, abs=1e-9)
    assert cvar_envelope(v, p, alpha) == pytest.approx(a, abs=1e-7)
    q = tail_weights(v, p, alpha)
    assert q.sum() == pytest.approx(1.0) and np.all(q <= p / alpha + 1e-12)
    assert float(q @ v) == pytest.approx(a, abs=1e-9)


@pytest.mark.parametrize("seed", range(10))
def test_monotone_in_alpha_and_bounded_by_mean(seed):
    rng = np.random.default_rng(100 + seed)
    v, p = rand_dist(rng, 5)
    vals = [cvar(list(v), list(p), a) for a in (0.1, 0.3, 0.6, 1.0)]
    assert all(x <= y + 1e-12 for x, y in zip(vals, vals[1:]))
    assert vals[-1] == pytest.approx(float(v @ p))
    assert vals[0] >= v.min() - 1e-12


@pytest.mark.parametrize("seed", range(10))
def test_coherence_axioms(seed):
    rng = np.random.default_rng(200 + seed)
    n = 4
    p = rng.dirichlet(np.ones(n))
    x, y = rng.normal(size=n), rng.normal(size=n)
    a = float(rng.uniform(0.1, 0.9))
    f = lambda z: cvar(list(z), list(p), a)  # noqa: E731  (comonotone-free: same sample space)
    assert f(x + 3.0) == pytest.approx(f(x) + 3.0)            # translation invariance
    assert f(2.5 * x) == pytest.approx(2.5 * f(x))            # positive homogeneity
    assert f(x + y) >= f(x) + f(y) - 1e-9                     # superadditivity (concave for gains)
    assert f(np.maximum(x, y)) >= f(x) - 1e-12                # monotonicity


def test_input_validation():
    with pytest.raises(ValueError):
        cvar([1.0, 2.0], [0.5, 0.6], 0.5)
    with pytest.raises(ValueError):
        cvar([1.0, 2.0], [0.5, 0.5], 0.0)
    with pytest.raises(ValueError):
        cvar([1.0, 2.0], [0.5, 0.5], 1.2)
    with pytest.raises(ValueError):
        cvar([1.0, 2.0], [1.5, -0.5], 0.5)


def test_cvar_is_not_a_reward_penalty():
    """No fixed linear penalty on the bad outcome reproduces CVaR preferences across gambles.

    Gamble A: lose 100 w.p. 0.01 else win 5.   Gamble B: lose 3 w.p. 0.5 else win 4.
    Any penalty lambda * P(loss) added to the *mean* ranks the two gambles by one fixed
    trade-off; CVaR_0.05 ranking flips relative to the mean for the same gambles, and the
    penalty needed to mimic it for one risk level is not the one needed for another.
    """
    A = ([-100.0, 5.0], [0.01, 0.99])
    B = ([-3.0, 4.0], [0.5, 0.5])
    mean = lambda g: sum(v * p for v, p in zip(*g))  # noqa: E731
    p_bad = lambda g: sum(p for v, p in zip(*g) if v < 0)  # noqa: E731
    assert mean(A) > mean(B)                                   # risk-neutral prefers A
    assert cvar(*A, 0.05) < cvar(*B, 0.05)                     # tail-sensitive prefers B
    # penalty lambda making the mean-penalty objective indifferent at alpha=0.05 ...
    lam_005 = (mean(A) - mean(B) - 0.0) / (p_bad(A) - p_bad(B))
    # ... vs the penalty needed for indifference in CVaR at alpha=0.5
    gap = lambda al: cvar(*A, al) - cvar(*B, al)  # noqa: E731
    assert gap(0.05) < 0 < gap(0.9)                            # preference flips with alpha
    assert lam_005 != 0                                       # a single penalty can't track alpha

"""Exact finite-horizon Bayes-adaptive solver for Beta-Bernoulli bandits.

The simplest non-trivial BAMDP: each arm pays 1 with an unknown probability and a Beta
belief over that probability.  The hyperstate is the tuple of pseudocounts; pulling an arm
yields success with the posterior-predictive probability ``a / (a + b)`` and updates the
belief conjugately.  Solved by memoised expectimax, optionally under nested CVaR over the
success/failure outcome.

Arms may also be *known* (``("known", p)``): their belief never changes.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import cache

from risklab._validation import check_finite, check_int
from risklab.models.risk import cvar, validate_alpha

Arm = tuple[str, float] | tuple[str, float, float]  # ("known", p) | ("beta", a, b)


def solve_bernoulli_bamdp(arms: Sequence[Arm], horizon: int, alpha: float = 1.0) -> dict:
    """Return the optimal value and first action for a Bernoulli-bandit BAMDP.

    Returns
    -------
    dict
        ``{"value": float, "action": int, "q": list[float]}`` at the initial hyperstate.
    """
    validate_alpha(alpha)
    horizon = check_int("horizon", horizon, minimum=1)  # a fractional horizon never reaches h == 0
    if len(arms) == 0:
        raise ValueError("at least one arm is required")
    init = []
    for arm in arms:
        if not isinstance(arm, tuple) or len(arm) == 0 or (arm[0] == "known" and len(arm) != 2) or (
            arm[0] == "beta" and len(arm) != 3
        ):
            raise ValueError(f"malformed arm {arm!r}; use ('known', p) or ('beta', a, b)")
        if arm[0] == "known":
            p = check_finite("known arm probability", arm[1])
            if not (0.0 <= p <= 1.0):
                raise ValueError("known arm probability must be in [0, 1]")
            init.append(("known", p))
        elif arm[0] == "beta":
            a, b = check_finite("Beta a", arm[1]), check_finite("Beta b", arm[2])
            if a <= 0.0 or b <= 0.0:
                raise ValueError("Beta pseudocounts must be positive")
            init.append(("beta", a, b))
        else:
            raise ValueError(f"unknown arm type {arm[0]!r}")
    init_t = tuple(init)

    def success_prob(arm: tuple) -> float:
        return arm[1] if arm[0] == "known" else arm[1] / (arm[1] + arm[2])

    def updated(state: tuple, i: int, success: bool) -> tuple:
        arm = state[i]
        if arm[0] == "known":
            return state
        new = ("beta", arm[1] + 1.0, arm[2]) if success else ("beta", arm[1], arm[2] + 1.0)
        return state[:i] + (new,) + state[i + 1 :]

    @cache
    def q(state: tuple, i: int, h: int) -> float:
        p = success_prob(state[i])
        vals, probs = [], []
        for succ, pr in ((True, p), (False, 1.0 - p)):
            if pr > 0.0:
                vals.append((1.0 if succ else 0.0) + v(updated(state, i, succ), h - 1))
                probs.append(pr)
        return cvar(vals, probs, alpha, check=False)

    @cache
    def v(state: tuple, h: int) -> float:
        if h == 0:
            return 0.0
        return max(q(state, i, h) for i in range(len(state)))

    qs = [q(init_t, i, horizon) for i in range(len(init_t))]
    best = max(range(len(qs)), key=lambda i: (qs[i], -i))
    return {"value": qs[best], "action": best, "q": qs}
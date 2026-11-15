"""A 60-second tour of the generic tabular toolkit (no mouse model involved).

Run:  python examples/library_tour.py

Every number printed here is asserted in the test suite (tests/test_core.py, tests/test_risk.py,
tests/test_hazard.py), so the output is a checked fact, not an illustration.
"""
from __future__ import annotations

import numpy as np

from risklab.core.bamdp_bandit import solve_bernoulli_bamdp
from risklab.core.pomdp import belief_update, belief_value, tiger
from risklab.core.tabular_mdp import FiniteHorizonMDP, solve_ncvar
from risklab.models.hazard import NoisyOrHazard
from risklab.models.risk import cvar


def main() -> dict:
    out: dict = {}

    # 1. Conjugate Bayesian updating -------------------------------------------------------------
    # Each survived turn is a Bernoulli "no detection" observation: b_j += 1 for every duration
    # j <= tau it covers (exact posterior, noisy-or likelihood).  Surviving only *short* bouts
    # still lowers the predicted danger of *longer* ones: the hazard generalises.
    belief = NoisyOrHazard.from_mean_std(means=(0.2, 0.1, 0.05), stds=(0.18, 0.14, 0.10))
    out["hazard_prior"] = belief.hazard_curve().round(3).tolist()
    for _ in range(10):
        belief = belief.update_bout(duration=2)
    out["hazard_after_10_short_bouts"] = belief.hazard_curve().round(3).tolist()
    print("1. noisy-or hazard h(tau), prior:                   ", out["hazard_prior"])
    print("   after surviving ten length-2 bouts only:         ", out["hazard_after_10_short_bouts"])

    # 2. Bayes-adaptive MDP: the value of information --------------------------------------------
    # One arm pays with unknown probability (Beta(1,1) belief); the other pays 0.5 for sure.
    # Over two pulls, exploring first is worth 0.5 + 1/3 + 1/4 = 1.0833 > 1.0 (analytic).
    r = solve_bernoulli_bamdp([("beta", 1, 1), ("known", 0.5)], horizon=2)
    out["bamdp_value_h2"], out["bamdp_first_action"] = round(r["value"], 4), r["action"]
    print(f"\n2. BAMDP value over 2 pulls: {out['bamdp_value_h2']} (explore first: action {r['action']}), "
          "vs 1.0 for the known arm twice")

    # 3. POMDP: belief filtering and belief-space planning (the Tiger benchmark) ------------------
    m = tiger()
    b = belief_update(m, np.array([0.5, 0.5]), 0, 0)          # listen, hear "left"
    b2 = belief_update(m, b, 0, 0)                            # hear "left" again
    out["tiger_belief_after_1_and_2_hears"] = [round(float(b[0]), 4), round(float(b2[0]), 4)]
    out["tiger_values"] = [round(belief_value(m, np.array([0.5, 0.5]), h)[0], 2) for h in (1, 2, 3)]
    print("\n3. Tiger: P(tiger left) after one / two 'left' sounds:", out["tiger_belief_after_1_and_2_hears"])
    print("   optimal values over 1, 2, 3 steps at b=0.5:", out["tiger_values"],
          "(hand-derived: -1, -2, 2.72)")

    # 4. Risk sensitivity: nested CVaR changes the optimal policy ---------------------------------
    # Gamble: +30 w.p. 0.1, -2 w.p. 0.9 (mean 1.2).  Safe option: +1.
    P = np.zeros((3, 2, 3))
    R = np.zeros((3, 2, 3))
    P[0, 0, 2], R[0, 0, 2] = 1.0, 1.0
    P[0, 1, 1], R[0, 1, 1] = 0.1, 30.0
    P[0, 1, 2], R[0, 1, 2] = 0.9, -2.0
    P[1, :, 1] = P[2, :, 2] = 1.0
    mdp = FiniteHorizonMDP(P, R, horizon=1)
    out["policy_by_alpha"] = {a: ("gamble" if solve_ncvar(mdp, a).policy[0, 0] == 1 else "safe")
                              for a in (1.0, 0.3)}
    print(f"\n4. nCVaR policy by risk level alpha: {out['policy_by_alpha']}")
    out["cvar_of_gamble"] = {a: round(cvar([30.0, -2.0], [0.1, 0.9], a), 2) for a in (1.0, 0.3)}
    print(f"   CVaR_alpha of the gamble: {out['cvar_of_gamble']} (alpha = 1 is the expectation)")
    return out


if __name__ == "__main__":
    main()

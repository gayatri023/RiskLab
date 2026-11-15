# RiskLab model specification

This document is the mathematical contract that the code implements and the tests verify.
Section numbers in brackets point to Shen & Dayan (2025, eLife 100366) where a statement
is taken from the paper; **[ext]** marks something added by RiskLab and **[cal]** a
calibrated choice that the paper does not specify.

> Section and figure numbers in brackets refer to the eLife reviewed-preprint v1 as read during
> development; they were not re-verified against the final PDF and may be off by one.

> **Status (2026-11-09).** Sections 3-5 describe RiskLab v0.1 and are **known to deviate from the final
> paper** (pool parameterisation and reward-count term, reward placement inside vs outside the CVaR
> backup). See `RESEARCH_NOTES.md` for the verified list and the work order. Sections 1, 2 and 4's CVaR
> definition agree with the paper text I verified.

## 1. Decision problem

**Locations.** `NEST`, `CAU` (cautious object), `CON` (confident object), `RETREAT`
(real, [Sec. 2.2.1, Fig. 3]); `DET_CAU`, `DET_CON` (detected) and `DEAD` (imagined,
[Fig. 3]).  The physical state is `(loc, tau)`, `tau` = consecutive turns at the object
in the current bout (`tau = 0` elsewhere).

**Actions.**

| location | legal actions |
|---|---|
| `NEST` | `WAIT`, `APPROACH_CAU`, `APPROACH_CON` |
| `CAU`/`CON`, `tau < min_duration` | `STAY` (forced; default `min_duration = 2`) |
| `CAU`/`CON`, `min_duration <= tau < max_duration` | `STAY`, `LEAVE` |
| `CAU`/`CON`, `tau = max_duration` (default 4) | `LEAVE` (forced) |
| `RETREAT`, `DET_*` | forced transition |

The approach *type* is chosen at the nest and cannot change mid-bout [Sec. 3]. Hazard
resets on return to the nest because each bout starts at `tau = 1` [Sec. 2.2.2].

**Transitions.**
`NEST --WAIT--> NEST`; `NEST --APPROACH_x--> x(tau=1)`; `x(tau) --STAY--> x(tau+1)` with
probability `1 - h(tau+1)` or `DET_x` with probability `h(tau+1)`; `x --LEAVE--> RETREAT -> NEST`;
`DET_x -> DEAD` with probability `p_x` (`p_con > p_cau`, [Fig. 3]) else `-> NEST`.

**Rewards.** Reaching or surviving a turn at the object pays the intrinsic reward
`omega_x * G` (Sec. 3); every approach and every `LEAVE` costs `travel_cost`; entering `DEAD`
costs `death_cost` [Fig. 3: "travel and dying costs"]. **[cal]** numerical values.

## 2. Hazard belief (Module B) [Sec. 2.2.2, 4.3]

`theta_1 = 0`, `theta_j ~ Beta(a_j, b_j)` independent for `j = 2..T` (`T = 4`).
On reaching duration `tau` the detection event is
`X_tau = Z_1 ∨ ... ∨ Z_tau`, `Z_j ~ Bernoulli(theta_j)` (fresh draws each step).

* Posterior-predictive hazard (Eq. 8): `h(tau) = 1 - Π_{j=2..tau}(1 - mu_j)`, `mu_j = a_j/(a_j+b_j)`.
* Recursion (Eq. 9): `h(tau) = h(tau-1) + (1 - h(tau-1)) mu_tau` ⇒ monotone and generalising.
* Negative observation `X_tau = 0` (Eq. 7): likelihood `Π_{j<=tau}(1-theta_j)` ⇒ exact
  conjugate update `b_j += 1` for all `j = 2..tau`.
* **[ext]** Positive observation: exact posterior is a signed Beta mixture; RiskLab projects
  the exact marginal mean/variance of each `theta_j` onto a Beta (assumed-density
  filtering). Marginal posterior **means** are exact (tested by quadrature).
* `(mean, std) -> (a, b)`: `kappa = m(1-m)/s^2 - 1` (Sec. 4.3.1), requires `s^2 < m(1-m)`.

## 3. Exploration pool (Module C) [Sec. 2.2.3, 4.4]

`G(0) = G0`. At the object with rate `omega` (`omega_cau = K omega_con`, `K < 1`):
`reward = omega G`, `G' = min(G0, (1-omega) G + f)`. Elsewhere: `G' = min(G0, G + f)`.
Consequences (all tested): exponential decay `G0 (1-omega)^n` when `f = 0`; reward equals
depletion; fixed point `f/omega` under continuous harvesting. **Caveat:** this
is a reconstruction from prose and is known to differ from the paper's Eq. 14-19 (see RESEARCH_NOTES).

## 4. nCVaR Bellman equation (Module D) [Sec. 2.2.4, 4.2]

Hyperstate `h = (loc, tau, G, counts)`. For `0 < alpha <= 1`:

```
Q(h, a) = CVaR_alpha over e ~ p̄(. | h, a)  of  [ r(h, a, e) + gamma V(h'(e)) ]
V(h)    = max_a Q(h, a)
CVaR_alpha(X) = (1/alpha) ∫_0^alpha VaR_u(X) du  (mean of the worst alpha-fraction)
```

* `p̄` is the *expected* transition probability under the current belief; `h'` carries the
  posterior belief after the realised event ("Bayes-adaptive").
* CVaR is applied at every step (nested), `alpha = 1` is risk-neutral.
* CVaR is implemented three independent ways (sort, Rockafellar–Uryasev dual, risk-envelope
  LP) which agree to 1e-9 in tests. It is **not** a reward penalty (counter-example in
  `tests/test_risk.py`).

## 5. Planner [Sec. 2.2.5]

Receding-horizon tree search of depth `horizon = 6` (first action executed, then re-plan),
memoised on `(h, depth)`. Deviations: **[cal]** discount `gamma = 0.95` (a finite-horizon
planner without time preference procrastinates); **[cal]** leaf value = value of finishing the
current bout as quickly as legally possible (removes a truncation artefact). Both are
documented in `agents/planner.py` and covered by the cross-validation test against an
independent tabular solver.

## 6. Behavioural statistics and fitting (Modules E–G) [Sec. 4.5]

Seven normalised statistics: turn of first confident bout, turn of peak→steady transition
(first dwell ≥ 2 consecutive nest turns), mean cautious and confident bout duration,
peak/steady frequency ratio, fraction of time at the object, fraction of confident bouts.
Distance = mean absolute difference. ABC-SMC: uniform prior on nine parameters
`[alpha, G0, f, mu_2..4, flex_2..4]`, adaptive threshold = 30 % quantile of the previous
population's distances, Gaussian kernel with Silverman bandwidth, importance weights
`prior / Σ_j w_j K`. **[cal]** the prior spread is parameterised by flexibility
`flex ∈ (0,1)` (`std = 0.95·flex·sqrt(mu(1-mu))`) instead of a raw `std`.

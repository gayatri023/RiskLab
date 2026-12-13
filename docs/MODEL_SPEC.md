# RiskLab model specification

This document is the mathematical contract implemented by the current core-correction
batch. The motivating publication is Shen & Dayan (2025), *Individual differences in tail
risk sensitive exploration using Bayes-adaptive Markov decision processes*, eLife 100366,
DOI: 10.7554/eLife.100366.

## 1. Decision problem

The physical state is `(loc, tau)`, where `loc` is one of `NEST`, `CAU`, `CON`, `RETREAT`,
`DET_CAU`, `DET_CON`, or `DEAD`, and `tau` is the number of consecutive turns in the
current object bout. The approach type (cautious/confident) is selected at the nest and
cannot change during a bout. Hazard resets on return to the nest.

The action set is defined by `environment/exploration.py`: wait or approach at the nest;
stay or leave at an object, subject to the minimum and maximum durations; forced
transitions in retreat and detection states.

## 2. Noisy-or hazard belief

For `theta_1=0` and independent `theta_j ~ Beta(a_j,b_j)`, `j=2..T`,

```text
h(tau) = 1 - product(j=2..tau) (1 - mu_j)
mu_j   = a_j / (a_j + b_j)
```

A negative observation at duration `tau` increments `b_j` by one for every `j=2..tau`.
The positive-observation path uses an assumed-density projection; it is a RiskLab extension,
not required by the motivating experiment, in which there was no real predator.

## 3. Heuristic exploration pool (paper Eqs. 14–18)

The paper's rates are:

```text
omega_confident = R / G0       R = 1.1
omega_cautious  = K * omega_confident   K = 0.89
r_hat_x         = omega_x * G
```

The pool update after a turn in object state `x` is:

```text
G_next = min((1 - omega_x) * G + f, G0)
```

The pool regenerates by `f` in every non-object state, capped at `G0`. Since `G0` is
agent-specific, `TaskParams.depletion_rates(g0)` derives rates for each agent. An explicit
`TaskParams.omega_confident` is a retained legacy/calibration override and should not be
used for paper-parameterised runs.

RiskLab pays intrinsic reward while the agent occupies the object state, before the
stochastic transition. The pool is harvested on both stay and leave actions, and on both
survival and detection outcomes. Approach/leave costs are deterministic action costs.

## 4. Optional binary reward belief (paper Eq. 19)

When an environment supplies observed binary rewards, the expected external reward can be
represented by a Beta-Bernoulli belief with pseudocounts `(n1,n0)`:

```text
E[reward] = n1 / (n1 + n0)
n1(0) = n0(0) = 1
```

The published mouse task has no actual reward; this term is therefore not activated by the
default RiskLab exploration simulator. The standalone implementation is in
`models/reward_belief.py`.

## 5. Nested-CVaR Bellman backup (paper Eq. 4)

For deterministic immediate reward `r(h,a)` and posterior-predictive successor states:

```text
Q(h,a) = r(h,a) + gamma * CVaR_alpha({ V(h') }, p_bar(. | h,a))
V(h)   = max_a Q(h,a)
```

CVaR is applied at every backup. `alpha=1` is risk-neutral; smaller values focus on the
lower tail. Travel costs are deterministic action costs. Death is represented by the
terminal utility `-death_cost`, so it remains part of the risk-sensitive successor value.

## 6. Remaining research deviations

The current implementation is **not a full reproduction** of the published fits. Remaining
work includes:

- paper-compatible phenotype-specific summary statistics and phase-boundary extraction;
- paper-compatible uniform prior over hazard `(mean, standard deviation)` rather than the
  current flexibility parameterisation;
- the published ABC-SMC budget/settings and stronger calibration/recovery diagnostics;
- original animal data preparation and empirical fitting;
- a direct audit of planning depth, discounting, terminal/leaf convention, and all calibrated
  task costs against the authors' implementation;
- rerunning all experiments and regenerating results/figures after the model corrections.

The stored experiment outputs from the earlier code version must be treated as historical
until regenerated under a recorded commit and configuration.

# State, reward and update specification (paper-equation correction batch)

This table describes the current RiskLab implementation after the core correction batch.
The motivating model is Shen & Dayan (2025), eLife 100366, Methods, Eqs. 4 and 14–19.

Notation: `G` is the exploration pool, `G0` its fitted initial value, `f` its forgetting
rate, and `omega_x` the approach-specific depletion rate. `h(tau)` is the agent's
posterior-predictive detection probability. The hazard belief is the flat tuple of Beta
pseudocounts stored in the hyperstate.

## Pool equations

The paper specifies:

```text
omega_confident = R / G0,             R = 1.1
omega_cautious  = K * omega_confident, K = 0.89
r_hat_x         = omega_x * G
G_next          = min((1 - omega_x) * G + f, G0)   when in an object state
G_next          = min(G + f, G0)                   in every other state
```

The rates are resolved per agent because `G0` is an individual parameter. An explicitly
provided `TaskParams.omega_confident` is retained only as a legacy/calibration override;
normal paper-parameterised use leaves it as `None`.

## State/action table

| Current state | Action | Chance outcome | Next state | Immediate reward/cost | Pool update | Hazard belief update |
|---|---|---|---|---|---|---|
| Nest | wait | deterministic | Nest | `0` | regenerate by `f` | none |
| Nest | approach cautious | deterministic | CAU, `tau=1` | `-travel_cost` | regenerate by `f` | none (`theta_1=0`) |
| Nest | approach confident | deterministic | CON, `tau=1` | `-travel_cost` | regenerate by `f` | none (`theta_1=0`) |
| CAU/CON, `tau` | stay | survive, `1-h(tau+1)` | same object, `tau+1` | `omega_x * G` | harvest/update using `omega_x` and `f` | exact negative update: `b_j += 1`, `j=2..tau+1` |
| CAU/CON, `tau` | stay | detected, `h(tau+1)` | DET_x | `omega_x * G` | harvest/update using `omega_x` and `f` | positive-observation ADF extension |
| CAU/CON, `tau` | leave | deterministic | Retreat | `omega_x * G - travel_cost` | harvest/update using `omega_x` and `f` | none |
| Retreat | forced | deterministic | Nest | `0` | regenerate by `f` | none |
| DET_x | forced | escape, `1-p_x` | Nest | `0` | regenerate by `f` | none |
| DET_x | forced | die, `p_x` | Dead | `0` now; terminal utility `-death_cost` | regenerate by `f` | none |
| Dead | terminal | deterministic | Dead | terminal utility `-death_cost` | not relevant | not relevant |

The intrinsic object-state reward is earned while occupying the object state, before the
chance transition. Thus the reward is common to the survive and detected branches for a
fixed state/action. Voluntary approach and departure costs are deterministic action costs.
The death penalty is represented as terminal utility in the planner; the episode runner
records the same cost on the realised transition into `DEAD`.

## Bellman backup

For the current deterministic immediate reward `r(h,a)` and posterior-predictive transition
probabilities `p_bar`, the planner uses:

```text
Q(h,a) = r(h,a) + gamma * CVaR_alpha({ V(h') }, p_bar)
V(h)   = max_a Q(h,a)
```

This places deterministic immediate reward outside the nested-CVaR backup, following the
structure of Eq. 4. Travel costs are action costs and death is represented by the terminal
utility, which are explicit RiskLab modelling conventions.

## Reward-count extension

The article's Eq. 19 adds `n1 / (n1+n0)` to the intrinsic reward when binary external reward
observations exist, with initial pseudocounts `n1=n0=1`. The motivating mouse experiment
has no actual reward, so this term is **not active in the default exploration simulation**.
`risklab.models.reward_belief.BernoulliRewardBelief` implements the optional conjugate
Beta-Bernoulli component for other environments; it is intentionally not silently added to
the mouse-task reward.

## Scope still not replicated

This correction does not yet reproduce the full published data-fitting pipeline. The fixed
seven-statistic vector, flexibility-parameterised hazard prior, lower ABC-SMC budget,
calibrated travel/death constants, positive-hazard ADF extension, and configurable
finite-horizon/discount/leaf settings remain documented deviations or extensions. See
`RESEARCH_NOTES.md` and `MODEL_SPEC.md`.

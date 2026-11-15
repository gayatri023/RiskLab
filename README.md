# RiskLab

**A small, tested Python toolkit for tabular Bayesian decision-making under uncertainty: conjugate belief
updating, Bayes-adaptive (BAMDP) planning, POMDP belief planning and nested-CVaR risk sensitivity, with a
worked research application (risk-sensitive exploration, after Shen & Dayan 2025).**

```bash
pip install -e ".[dev]" && pytest            # 184 fast tests, about 10 s
python examples/library_tour.py              # 60-second tour of the generic toolkit
python examples/quickstart.py                # the exploration model end to end
```

## What is in it

| Module | What it provides | How it is checked |
|---|---|---|
| `models/hazard.py` | Beta-prior noisy-or hazard with **exact conjugate updates** | vs Monte Carlo, importance sampling and quadrature |
| `models/risk.py` | CVaR three independent ways (sorting, dual, risk-envelope LP) | agree to 1e-9 on random distributions; coherence axioms |
| `core/tabular_mdp.py` | finite-horizon MDP, backward induction with **nested CVaR** | hand-computed cases; cross-check of the planner below |
| `core/bamdp_bandit.py` | exact Beta-Bernoulli **BAMDP** | analytic two-step value `0.5 + 1/3 + 1/4` |
| `core/pomdp.py` | Bayes filter, belief-tree planner, Tiger benchmark | hand-derived values `-1, -2, 2.72` |
| `agents/q_learning.py` | tabular **Q-learning** (epsilon-greedy, terminal-safe, seeded) | converges to value-iteration optimum; terminal targets do not bootstrap |
| `fitting/abc_smc.py` | ABC-SMC with validated, explicitly-completed populations | analytic posteriors, including at prior boundaries |
| `agents/`, `environment/` | risk-sensitive exploration **BAMDP** (the application) | Q-values vs an independent tabular solver |

Public functions validate their inputs and raise `ValueError` on invalid mathematical input (negative
probabilities, NaN, non-distribution beliefs); 47 adversarial tests enforce this. Open work is tracked in
[`docs/REVIEW_STATUS.md`](docs/REVIEW_STATUS.md).

Not implemented: **IPOMDP** and a general Dirichlet-transition BAMDP (see [`docs/ROADMAP.md`](docs/ROADMAP.md)).

## Status and limitations (read before relying on any result)

This is a *research-inspired implementation*, not a replication of the paper. It does not use the
published animal data and does not reproduce the published fits. An audit against the final eLife paper
(see [`RESEARCH_NOTES.md`](RESEARCH_NOTES.md)) found three places where the exploration model **deviates
from the paper** (pool parameterisation, missing reward-count term, reward placement in the Bellman
backup); behavioural results below describe *this* implementation and will be re-derived after those
corrections. Parameter-recovery results are exploratory (effective sample size about 5 of 40). An earlier
ABC-SMC defect (rejected samples promoted into populations) is fixed, regression-tested and documented in
[`docs/audits/ABC_SMC_AUDIT.md`](docs/audits/ABC_SMC_AUDIT.md).

![mechanisms](figures/fig_mechanisms.png)

## What it does

* **Adaptive noisy-or hazard model** with exact conjugate Beta updates (`models/hazard.py`).
  Surviving short bouts lowers the predicted danger of *longer* bouts (hazard generalisation).
* **Exploration-bonus pool** that depletes at the object and regenerates linearly
  (`models/exploration_bonus.py`).
* **Nested CVaR** (`models/risk.py`) implemented three independent ways (sorting, Rockafellar-Uryasev
  dual, risk-envelope linear programme) that agree to 1e-9; not a reward penalty (see the
  counter-example in `tests/test_risk.py`).
* **Bayes-adaptive nCVaR planner** (`agents/planner.py`): receding-horizon tree search over
  hyperstates (position, pool, hazard belief) that anticipates its own learning.
* **ABC-SMC** with an adaptive threshold, Gaussian kernel and Silverman bandwidth
  (`fitting/abc_smc.py`), validated against a conjugate problem with a known posterior.
* **Generic tabular core** (`core/`): finite-horizon MDP with nCVaR backups, exact Beta-Bernoulli
  BAMDP, POMDP belief filter and belief-tree planner (Tiger benchmark, hand-derived values).

```python
from risklab import simulate
from risklab.presets import DEFAULT_TASK, REFERENCE_AGENTS
from risklab.fitting.summary_stats import summarise, classify_phenotype

traj = simulate(DEFAULT_TASK, REFERENCE_AGENTS["brave"], n_turns=200)
print(classify_phenotype(traj), summarise(traj)["t_confident"])   # brave 13.0
```

## Results

> Every result below describes the **v0.1 model**, which deviates from the paper (see the scope
> statement and *Limitations*). Experiments 1-4 and 6 have not yet been re-run after the planned corrections.

All numbers below are produced by the scripts in `experiments/` (manifests with configuration,
seeds and software versions are in `results/*/manifest.json`).

### Qualitative behaviour (Exp. 1-4)

![reference phenotypes](figures/fig_reference_phenotypes.png)

| Experiment | Finding |
|---|---|
| **1 Hazard prior** | Prior *flexibility* (variance) governs whether an agent ever becomes confident: with the same mean, 0/6, 3/6, 6/6 and 6/6 prior means gave a brave phenotype at flexibility 0.2, 0.4, 0.6, 0.8. |
| **2 Risk level** | Lower `alpha` shortens bouts (mean 3.7 turns at `alpha=1` vs 2.0 at `alpha=0.3`, base prior); with a pessimistic prior the agent stops approaching at `alpha <= 0.35`. |
| **3 Exploration incentive** | Larger initial pool `G0` delays the peak-to-steady transition (Spearman rho = +0.88, n = 54). Higher forgetting rate shortens steady-state time at the nest (rho = -0.99). Both agree in direction with the relationships the paper reports for fitted animals in its Fig. 8 (this experiment is a simulation sweep, not a fit). |
| **4 Combined** | 14 of 56 `(alpha, prior)` settings, spanning `alpha` 0.5-1.0 and prior hazard scale 0.6-2.2, give behaviour within 0.03 of one reference agent: risk aversion and pessimism trade off along a ridge. |

![combined](figures/exp4_combined_mechanisms.png)

### Parameter recovery and identifiability (Exp. 5)

**Withdrawn and being regenerated.** The recovery numbers previously shown here came from a first
ABC-SMC implementation that filled under-sized populations with rejected samples. That defect is
fixed (see [`docs/audits/ABC_SMC_AUDIT.md`](docs/audits/ABC_SMC_AUDIT.md)); the old outputs are
quarantined in `results/_invalidated_abc_smc_v0/`.

**Regenerated with the corrected sampler.** Ten synthetic agents drawn from the prior, fitted with
ABC-SMC over all nine parameters (40 particles x 4 populations). All 10 fits completed within budget
(none incomplete); about 530 simulations per agent; mean final epsilon 0.10. **The effective sample
size of the final populations is 1.5-9.6 of 40 particles (mean 5.0)**, so each posterior summary rests on
a handful of particles, and the nominal 90% intervals contain the truth in only 50-70% of cases
(over-confident). The same weight degeneracy appears on a clean 9-D toy problem with a known posterior
(ESS 35 -> 8.5 of 40 from 1-D to 9-D), so it is a property of this budget, not a weights bug.
**Treat everything below as exploratory.**

| Parameter | r (true vs estimate) | R^2 | NRMSE | 90% interval coverage |
|---|---|---|---|---|
| forgetting `f` | 0.90 | 0.66 | 0.21 | 0.5 |
| `mu_2` | 0.74 | 0.50 | 0.19 | 0.7 |
| `mu_3` | 0.45 | 0.06 | 0.25 | 0.6 |
| `mu_4` | 0.32 | -0.73 | 0.23 | 0.7 |
| `G0` | 0.18 | -0.14 | 0.27 | 0.6 |
| `flex_2` / `flex_3` / `flex_4` | 0.40 / 0.40 / 0.18 | -0.29 / -0.49 / -0.07 | 0.27 / 0.22 / 0.27 | 0.5 / 0.6 / 0.5 |
| `alpha` | -0.16 | -1.02 | 0.31 | 0.5 |

NRMSE is RMSE divided by the prior range; guessing the prior mean gives about 0.29.

![recovery](figures/exp5_parameter_recovery.png)

Only the forgetting rate and `mu_2` clearly beat that guess. `alpha` is not recovered (worse than
guessing), and its posterior is correlated with `mu_2` (+0.50 on average) and `mu_3` (+0.36), the
compensation ridge also seen in Exp. 4. `G0` is not recovered; the paper reports `G0` as recoverable,
but its pool parameterisation differs from this implementation's, so the comparison is not like-for-like.
A noisy-observation condition (5 agents, sd 0.05) is too small to interpret: the forgetting-rate
correlation fell to 0.28 while the `G0` correlation rose to 0.78, which is the size of fluctuation
expected from five agents with ESS of about 4, not an effect. Larger budgets need a faster simulator
(see the roadmap).

The one-parameter **profile diagnostic** (Exp. 5c) does not use ABC-SMC and is unaffected:

![profile](figures/exp5c_profile_identifiability.png)

`mu_4` and `flex_4` have a flat profile (perturbing them changes no behaviour at 200 turns: they are
structurally unidentifiable from these statistics), and `mu_3`, `flex_3` are nearly flat. `alpha` and
`G0` are locally sensitive (mean distance 0.10 and 0.04 for a perturbation of 10% of the prior range);
`G0` is identifiable only from below, because behaviour saturates once the pool is large.

### Model variants (Exp. 6)

Fit quality at equal simulation budget (400 simulations per variant, 8 synthetic targets):

| Variant | mean smallest distance (95% bootstrap CI) |
|---|---|
| full model | 0.029 (0.013-0.048) |
| risk-neutral (`alpha = 1`) | 0.033 (0.014-0.056) |
| fixed hazard belief (no learning) | 0.053 (0.029-0.082) |
| no replenishment (`f = 0`) | 0.117 (0.096-0.137) |

Removing learning or replenishment clearly hurts. The risk-neutral variant is **not detectably
worse** than the full model here, consistent with the paper's identifiability caveat about
`alpha`; with 8 targets this is absence of evidence, not evidence of equivalence.

## Validation

184 fast tests (plus 1 slow recovery test, `pytest -m slow`) check the maths against
**independent** calculations:

* CVaR: sort-based vs LP vs dual formula on random distributions; coherence axioms.
* Hazard: posterior-predictive vs Monte Carlo of the generative model; conjugate updates vs
  importance sampling; exact sequential-vs-batch equivalence; marginal posterior means after a
  detection vs numerical quadrature; boundary cases.
* Planner: Q-values vs an **independent** tabular backward-induction solver on the explicitly
  enumerated hyperstate graph (three risk levels, two depths); analytic one-step case;
  monotonicity in `alpha`; Bayes-adaptive value of learning.
* Core solvers: Beta-Bernoulli BAMDP against a hand-derived two-step value
  (`0.5 + 1/3 + 1/4`); Tiger POMDP values `-1`, `-2`, `2.72`.
* ABC-SMC: every completed population has exactly N particles with `distance <= epsilon` and valid
  weights; budget exhaustion never relabels rejected samples; weights match an independent formula and
  stay finite where naive kernels underflow; posteriors at prior boundaries match analytic truncated
  normals; known Gaussian posterior; reproducibility.
* Simulation: state-machine invariants, determinism, absorbing death, seed behaviour.

## Reproduction status

| Level (PRD) | Status |
|---|---|
| 1 Mathematical reproduction | Hazard model and CVaR verified against the paper text and independent calculations. **Pool/reward mechanism and Bellman reward placement deviate from the paper and are being corrected.** |
| 2 Simulation reproduction | **Partial**, qualitative only: cautious-to-confident transition, frequency drop, self-censoring timid agents, `G0`/`f` effects. Bout lengthening is weaker than in the paper. |
| 3 Parameter recovery | Pipeline validated; results being regenerated after the ABC-SMC fix. |
| 4 Published-data comparison | **Not attempted** (data not accessed). |
| 5 Full reproduction | **Not attempted.** |

## Limitations

* **Known deviations from the paper** (details and verification status in `RESEARCH_NOTES.md`):
  1. the planner places outcome-dependent rewards *inside* the CVaR backup, whereas the paper's Eq. 4 has
     the state reward outside it;
  2. the hyperstate lacks the paper's reward counts `n^1, n^0`;
  3. the pool uses a fixed depletion rate and `K = 0.78` instead of the paper's `omega = R/G0`, `K = 0.89`
     (reported by the maintainer; to be verified against Eq. 14-19);
  4. one fixed 7-statistic vector instead of phenotype-specific statistics;
  5. `flex`-parameterised priors instead of uniform priors on hazard `(mean, sd)`.
* Task constants (costs, death probabilities) come from a random search for the qualitative phenotype and
  are **not** the paper's values; the discount factor and leaf value are my choices (`agents/planner.py`).
* The authors' repository and the original mouse data have not been inspected.
* ABC-SMC budgets are far below the paper's; recovery uses few synthetic agents, so metrics are noisy.
* IPOMDP is not implemented; see [`docs/ROADMAP.md`](docs/ROADMAP.md).

## Layout

```
src/risklab/  models/ (hazard, exploration_bonus, risk)   core/ (tabular MDP, BAMDP bandit, POMDP)
              environment/  agents/ (planner, explorer)   simulation/  fitting/  evaluation/
tests/  experiments/  results/  figures/  docs/MODEL_SPEC.md  RESEARCH_NOTES.md
```

## Install and reproduce

```bash
pip install -e ".[dev]"
pytest                          # fast suite, ~10 s
cd experiments && python run_sensitivity.py   # Exp. 1-4, ~1 min
./run_all.sh                    # everything, ~45 min on one core
```

## Reference

Shen, T. & Dayan, P. (2025). Individual differences in tail risk sensitive exploration using
Bayes-adaptive Markov decision processes. *eLife*. Also: Gagne & Dayan (2022) on nCVaR;
Toni et al. (2009) on ABC-SMC; Kaelbling, Littman & Cassandra (1998) for the Tiger problem.

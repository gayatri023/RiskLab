# RiskLab roadmap

RiskLab's current priority is a scientifically defensible implementation of the paper-specific
Bayesian exploration model. Generic algorithm breadth is deliberately secondary.

## Implemented foundation

- Tabular finite-horizon MDP with nested CVaR (`core/tabular_mdp.py`).
- Exact Beta-Bernoulli bandit BAMDP (`core/bamdp_bandit.py`).
- POMDP belief filter and Tiger belief-tree planner (`core/pomdp.py`).
- Noisy-or hazard model with Beta beliefs (`models/hazard.py`).
- Exploration pool using the paper's `R/G0` and `K` relationships (`models/exploration_bonus.py`).
- Risk-sensitive Bayes-adaptive planner with deterministic current reward outside the CVaR backup (`agents/planner.py`).
- Optional Beta-Bernoulli reward belief (`models/reward_belief.py`); not activated in the mouse task.
- ABC-SMC pipeline with explicit population invariants and a documented earlier sampler defect.

## Prioritised remaining work

1. **Paper-specification audit:** compare task constants, transition probabilities, planning horizon,
   discounting, leaf policy and time conventions against the authors' implementation.
2. **Phenotype-specific behavioural features:** implement brave/intermediate/timid summary statistics,
   phase-boundary extraction, animal-time conversion and censored-observation handling.
3. **Paper-compatible fitting:** reconcile priors with the published mean/standard-deviation
   parameterisation; reproduce ABC-SMC particle count, population limit, threshold and distance
   conventions; report ESS, acceptance, ancestry and posterior predictive diagnostics.
4. **Simulation-based calibration:** repeated synthetic recovery with coverage, bias, rank and
   identifiability diagnostics across seeds and sample sizes.
5. **Empirical data adapter:** ingest the publicly available animal dataset, validate preprocessing,
   reproduce published summaries and conduct animal-level posterior fitting. Document provenance
   and keep raw data out of Git unless redistribution terms explicitly permit it.
6. **Regenerate experiments:** rerun sensitivity, mechanism, recovery and model-comparison studies
   under the corrected implementation. Store outputs in a new versioned results directory with
   commit/configuration manifests. Treat existing outputs as historical.
7. **Software release quality:** run Ruff on all source/tests/experiments, test Python 3.10 and 3.12,
   build and install wheel/sdist in a clean environment, document the public API and benchmark the
   planner and fitter before optimising them.

## Explicit non-goals for the current research objective

- A deep-RL or neural-network rewrite.
- A GUI or dashboard before scientific results are validated.
- A general IPOMDP library in this repository.
- A generic Dirichlet-transition BAMDP before the paper-specific model and empirical analysis are
  complete.
- PyPI publication before the model API and replication specification stabilise.

## Compute considerations

ABC-SMC at the paper's settings can require substantially more simulations than the current
40-particle/four-population exploratory recovery. Profile the planner first, then optimise measured
bottlenecks, maintain deterministic random streams, and benchmark parallel simulation. Do not
increase particle counts merely to obscure low effective sample size; first diagnose the source of
weight degeneracy and parameter non-identifiability.

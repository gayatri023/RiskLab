# RiskLab

**A Python research implementation of Bayesian hazard learning and risk-sensitive exploration.**
RiskLab combines a noisy-or hazard belief, an exploration-bonus pool, tabular Bayes-adaptive
planning with nested Conditional Value at Risk (CVaR), simulation, and an ABC-SMC fitting
pipeline.

The project is inspired by Shen & Dayan (2025), *Individual differences in tail risk sensitive
exploration using Bayes-adaptive Markov decision processes*. It is **not yet a full replication**
of the paper or its published animal-data analysis. The current model equations, implemented
assumptions, and remaining deviations are documented below and in `docs/`.

## Quick start

```bash
python -m venv .venv
# Activate the environment for your platform, then:
pip install -e ".[dev]"
pytest
pytest -m slow
ruff check src tests experiments
```

Run a small example:

```bash
python examples/quickstart.py
python examples/library_tour.py
```

## What is implemented

| Component | Implementation | Main validation |
|---|---|---|
| Noisy-or hazard | Independent Beta beliefs, posterior-predictive hazard, exact negative-evidence updates | Analytic, Monte Carlo, importance-sampling and quadrature checks |
| Exploration pool | `omega_confident = R/G0`, `omega_cautious = K * omega_confident`; depletion at object states and regeneration in non-object states | Hand-calculated pool updates and planner/pool consistency tests |
| Risk measure | Lower-tail CVaR via sorting, Rockafellar–Uryasev dual and risk-envelope LP | Agreement between independent formulations and coherence checks |
| Planner | Finite-horizon Bayes-adaptive hyperstate search with nested CVaR | Analytic cases and cross-check against an independently enumerated tabular solver |
| Optional reward belief | Beta-Bernoulli binary reward posterior with unit pseudocounts | Conjugate update and validation tests; not activated in the mouse-task simulation |
| Generic tabular core | Finite-horizon MDP, Beta-Bernoulli bandit BAMDP, POMDP belief filtering and Tiger example | Hand-computed and independent solver comparisons |
| Fitting | ABC-SMC with validated completed populations, adaptive thresholds and importance weights | Invariant, analytic-posterior and synthetic-recovery tests |
| Simulation | Seeded episodes, trajectory records, manifests and experiment scripts | State-machine, determinism and absorbing-state tests |

## Current validation

The core-correction source snapshot was checked in an isolated workspace:

- **464 fast tests passed** (`python -m pytest`; the one slow test is deselected by project configuration).
- **1 slow synthetic recovery test passed** separately (`pytest -m slow`).
- Source, tests and experiment scripts passed Python bytecode compilation.
- Ruff should be run in the target development environment before committing this patch.

These counts were reproduced against the reconstructed review copy in CPython 3.13. The uploaded
ZIP had directory paths stripped, so they are not a substitute for rerunning the commands in the
original working tree (and on the supported Python 3.10/3.12 environments) before release.

## Mathematical contract and scope

The pool and Bellman implementation now follows the paper's specified structure for the
corresponding core equations:

- Intrinsic object-state reward is `r_hat = omega * G`.
- `omega_confident = R/G0` with `R = 1.1` and `omega_cautious = K * omega_confident` with
  `K = 0.89`.
- After a turn in an object state, `G_next = min((1 - omega) * G + f, G0)`.
- In non-object states, the pool regenerates by `f`, capped at `G0`.
- Deterministic immediate reward is outside the nested-CVaR successor backup.

The optional Eq. 19 Beta-Bernoulli external-reward term is implemented as
`risklab.models.reward_belief.BernoulliRewardBelief`. It is not activated in the default
mouse-task simulation because the motivating experiment has no actual external reward.

The project still differs from a complete reproduction in important ways:

1. It uses a fixed seven-statistic behavioural summary rather than the paper's phenotype-specific
   summary features and phase-boundary extraction.
2. Its hazard-prior parameterisation and ABC-SMC settings are not yet paper-compatible; earlier
   recovery diagnostics showed low effective sample sizes and imperfect interval coverage.
3. Travel/death costs and detection/escape probabilities retain RiskLab calibration defaults.
4. The horizon, discount factor and finite-horizon leaf policy need a direct comparison against the
   authors' reference implementation.
5. The published animal dataset has not yet been ingested or fitted by RiskLab.
6. The positive-hazard assumed-density update is an extension of the default no-predator
   behavioural experiment.

See `docs/MODEL_SPEC.md`, `docs/PAPER_REPLICATION_MATRIX.md`,
`docs/STATE_REWARD_TABLE.md` and `RESEARCH_NOTES.md` for the exact scope and outstanding work.

## Results and provenance

The existing files in `results/` and `figures/` were produced by earlier model versions. They are
retained as historical development outputs and **must not be cited as results from the corrected
core**. Rerun Experiments 1–6 with the corrected code, save new manifests with the code revision
and configuration, and write new results into a separate versioned directory before drawing
scientific conclusions.

The ABC-SMC population-acceptance defect found in an earlier audit is documented in
`docs/ABC_SMC_AUDIT.md`; the corrected sampler enforces complete populations and valid
weights. Its statistical calibration is still an open research task.

## Project structure

```text
src/risklab/
    agents/          risk-sensitive explorer and planner
    config.py        validated task and agent parameters
    core/            tabular MDP, bandit BAMDP and POMDP
    environment/     physical exploration task
    fitting/         ABC-SMC, parameters and behavioural summaries
    models/          hazard, pool, CVaR and optional reward belief
    simulation/      episode runner and manifests

tests/               mathematical, unit, integration and adversarial tests
experiments/          simulation and analysis scripts
results/              historical experiment outputs; not regenerated after this patch
figures/              historical figures; not regenerated after this patch
docs/                 model specification, audits and replication plan
```

## Research reference

Shen, T. & Dayan, P. (2025). *Individual differences in tail risk sensitive exploration using
Bayes-adaptive Markov decision processes*. eLife 13:RP100366. DOI: `10.7554/eLife.100366`.

See `RESEARCH_NOTES.md` for the authors' public implementation and the underlying dataset
reference.

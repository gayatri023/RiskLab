# Phase-coverage experiment

## Purpose

`experiments/run_phase_coverage.py` performs an exploratory coverage audit of the
current RiskLab model. It asks whether a reproducible sample of the current nine-
parameter model box generates trajectories that can be represented by the strict
brave, intermediate, or timid summary-statistic definitions.

This is a **diagnostic experiment**, not an ABC-SMC prior, posterior, parameter fit,
or reproduction of observed animal data.

## Design

- Sampling: scrambled Latin hypercube (`scipy.stats.qmc.LatinHypercube`).
- Default sample count: 128.
- Default sampling seed: 20261214.
- Default duration: 300 model turns (150 minutes under the project's two-turns-per-minute convention).
- Default planning horizon: 6; discount: 0.95.
- World: deterministic model rollout (`true_theta=None`); no predator observations.
- Parameter bounds: current `DEFAULT_LOWER` / `DEFAULT_UPPER` nine-dimensional box.

The last three coordinates are the project's `flex_2`, `flex_3`, and `flex_4`
reparameterisation. They are not the paper's uniform prior over hazard means and
standard deviations. Results must not be described as posterior estimates or paper-prior
sampling.

## Outcome labels

- `brave`, `intermediate`, `timid`: all statistics required by the corresponding strict
  phenotype summary were extracted.
- `avoidant`: no cautious or confident object bouts were observed.
- `phase_incomplete`: a trajectory had object visits but could not supply the complete
  phase structure, completed-bout durations, or inter-bout periods needed by the strict
  summary extractor.

A cautious-only trajectory is **not** automatically classified as timid. A timid label
requires a valid cautious-peak to cautious-steady phase transition and its complete
summary statistics.

## Run

From the repository root:

```powershell
.\.venv\Scripts\python.exe experiments\run_phase_coverage.py --samples 128 --turns 300 --seed 20261214
```

A small smoke test can be run first:

```powershell
.\.venv\Scripts\python.exe experiments\run_phase_coverage.py --samples 8 --turns 300 --seed 20261214 --output-dir results\phase_coverage_smoke
```

## Outputs

- `phase_coverage.csv`: one row per parameter combination, including all nine sampled
  coordinates, realised hazard standard deviations, outcome label, failure reason,
  trajectory counts, rewards and any extractable phenotype statistics.
- `outcome_summary.csv`: counts and proportions for each outcome label.
- `manifest.json`: sampling design, parameter bounds, task configuration, simulation
  settings and software versions.

## Interpretation limits

Coverage is conditional on the current model equations, task constants, planning
horizon, discount, 300-turn observation window and sampled parameter box. Failure to
find a phenotype in 128 samples does not prove that the phenotype is impossible. A hit
does not establish agreement with the published animal data. Follow-up work must inspect
parameter boundaries, perform targeted sensitivity analysis, compare against the authors'
reference implementation, and eventually fit the published behavioural observations.


## Reproducibility follow-up

Use `experiments/run_seed_invariance.py` to rerun selected phenotype-producing
configurations under multiple RNG seeds. Because the paper-style environment uses
`true_theta=None`, this is a deterministic invariance check: the complete trajectory
should be identical for each seed. The script reports trajectory signatures and exact
identity checks; it does not calculate stochastic rates or confidence intervals.

The former `experiments/run_phase_robustness.py` analysis was retired because it treated
these repeated deterministic trajectories as independent Bernoulli trials. Its Wilson
intervals are invalid and the old output is documented in
`docs/INVALIDATED_PHASE_ROBUSTNESS.md`. A stochastic predator-world experiment must be
designed and reported separately, with an explicit `true_theta` and a clear statement
that it is a RiskLab extension rather than the paper's no-predator baseline.

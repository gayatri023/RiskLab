# Phenotype-specific behavioural statistics

This module implements the phase-level statistics described in Shen & Dayan (2025),
 eLife 13:RP100366, Section 4.6.1-4.6.3, Equations 20-23.

Reference: https://doi.org/10.7554/eLife.100366

## Supported phase summaries

| Phenotype | Phase sequence | Statistic count |
|---|---|---:|
| Brave | cautious -> confident-peak -> confident-steady | 5 |
| Intermediate | cautious -> confident | 4 |
| Timid | cautious-peak -> cautious-steady | 4 |

The module provides three explicit constructors:

- `summarise_brave(...)`
- `summarise_intermediate(...)`
- `summarise_timid(...)`

Each returns an immutable `PhenotypeSummary` with a canonical statistic order and a
NumPy-vector conversion method. The intermediate frequency ratio is clipped as
`max(f_cautious / f_confident, 1.0)`, matching the paper's stated model limitation.

## Input contract

`PhaseMetrics` stores the mean bout duration in seconds and mean bout frequency per
minute for one phase. `PhaseMetrics.from_observations` takes:

- one duration in seconds for each bout assigned to the phase;
- one bout count for every minute in the phase, including zero-bout minutes.

The mean duration is computed across bouts; the mean frequency is computed across all
minutes in the phase. Empty phases are rejected rather than silently assigned zero.

Phase boundary fitting, animal classification, raw frame parsing, and phase assignment
are intentionally outside this module. Those operations must be implemented against the
reference preprocessing data and validated before fitting the published animals.

## Model-to-animal mappings

The helpers implement the paper's mappings:

- transition time: 2 model turns = 1 animal minute;
- bout duration: `d_animal = 0.75 + 1.5 * (d_agent - 2)` seconds;
- when a model phase's frequency is derived from periods, `f_early / f_late` equals
  `mean_period_late / mean_period_early`.

## ABC distance normalisation

`normalised_l1_distance(candidate, observed)` implements Equation 21. The normalising
constant is evaluated using the candidate/model value, as in `C^i(x^i)`:

- durations: `C = 4.0` seconds;
- transition times: `C = min(30, 10 + 0.8 * max(x - 5, 0))`;
- frequency ratios: `C = min(20, 2 + (18/19) * max(x - 1, 0))`.

Different phenotypes cannot be compared by this function. The observed and candidate
vectors must have the same phenotype and canonical statistic ordering.

## Deliberate limitations of this first implementation

This is the phase-summary and distance layer, not the complete animal-data pipeline. It
does not yet:

1. parse the authors' frame-level mouse data;
2. fit the box-car phase boundaries;
3. reproduce the authors' `phase_params.json` / `gt_abc_stats.json` outputs;
4. classify the 26 animals or construct their observed targets;
5. extract equivalent phenotype-specific statistics from RiskLab trajectories;
6. connect the new summary vector to ABC-SMC.

Those are the next implementation tasks. Do not describe this module alone as a reproduction
of the published fitting pipeline.

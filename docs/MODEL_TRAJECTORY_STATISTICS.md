# Model trajectory to phenotype-specific statistics

This module adapts RiskLab's discrete model trajectories to the phenotype-specific
summary contract in `risklab.fitting.phenotype_stats`.

## Model phase rules

- A bout is a contiguous sequence of `CAU` or `CON` states.
- A bout is complete if the trajectory subsequently returns to `NEST` before `DEAD`
  or the executed trajectory ends. Incomplete terminal bouts are retained for identifying
  observed transitions and start-to-start periods, but not phase-average duration.
- The cautious-to-confident boundary is the first observed `CON` turn.
- The peak-to-steady boundary is the first run of at least two consecutive `NEST` turns
  after the first object bout.
- Brave: both boundaries exist, and confident begins before steady-state.
- Intermediate: the confident boundary exists but the steady-state boundary does not.
- Timid: the steady-state boundary exists but no confident turn is observed.
- Avoidant or otherwise unrepresentable trajectories are rejected explicitly.

## Statistics

- Transition turns are converted using 2 model turns per animal minute.
- Bout durations are converted using `d_animal = 0.75 + 1.5 * (d_agent - 2)` seconds.
- The inter-bout period is the difference between consecutive bout-start turns.
- A period is assigned to the phase containing its next bout start; an interval ending
  exactly at a phase boundary is assigned to the preceding phase, following the existing
  RiskLab summary convention. This convention still needs direct comparison with the
  authors' `extract_groundtruth.ipynb` before claiming exact reference reproduction.
- For model phases, frequency per minute is `2 / mean(period_turns)`. The unit factor
  cancels in the frequency ratios, which are ratios of phase-average periods as described
  in the paper.

## Deliberate scope boundary

This module does not fit animal phase boundaries, ingest frame-level mouse data, classify
real animals, or connect the results to ABC-SMC. Those steps require the authors' phase
parameter and processed-ground-truth files and their exact preprocessing conventions.

The trajectory-to-model-statistic mapping is tested on synthetic trajectories with
hand-calculated expected values. It is an implementation of the published model-side
abstraction, not a reproduction of the animal preprocessing pipeline.

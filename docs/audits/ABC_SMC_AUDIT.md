# ABC-SMC audit (v0.1.0 implementation)

Reproduce with `python scripts/audit_abc_smc.py` (raw numbers: `abc_smc_audit_v0.json`).
The audited implementation is frozen in `legacy_abc_smc_v0.py.txt`.

## Findings

### A. Rejected particles were relabelled as accepted  (confirmed, serious)

When a population could not reach the target size within the simulation budget, the old code
filled it with the *closest rejected* candidates and returned it as a normal population.

| Evidence | Result |
|---|---|
| Saved noisy-condition recovery fits | 1 of 5 agents: 8 of 40 final particles have distance above the recorded epsilon (max excess 0.0031) |
| Saved clean-condition recovery fits | 0 of 10 agents violate the final-population check |
| Intermediate populations | **Not auditable**: only the final population's distances were stored, so absence of violations there does not clear the run |
| The old "recovers a known posterior" unit test (1-D Gaussian, 7 populations, 400 particles) | passed with **166 of 400** final particles being relabelled rejects (it hit the 80,000-simulation cap; per-population simulations 400, 1184, 1617, 3887, 11481, 37085, 80000) |

Consequence: every posterior produced by v0.1.0 is untrustworthy, including the recovery table
that was in the README. Those results are quarantined in `results/_invalidated_abc_smc_v0/`.

### B. Truncated proposal weighted with an untruncated kernel  (real, small measured effect)

Candidates outside the prior box were discarded (a truncated proposal) but the importance
weights used the untruncated Gaussian density. The weights are therefore not the correct
`prior / proposal` ratio. Measured effect on toy problems with a known or shared target:

| Test | Result |
|---|---|
| 1-D flat prior on [0,1], posterior at the upper boundary, analytic truncated normal (mean 0.8006, sd 0.1506); 6 seeds, 1500 particles | legacy mean 0.8022 (seed sd 0.006): no detectable bias; legacy posterior sd 0.143, about 5% below the analytic value |
| 4-D corner problem, legacy vs corrected sampler with identical settings (4 seeds, 800 particles) | mean absolute difference of posterior means 0.0024 (Monte Carlo noise level) |

Conclusion: the weighting was wrong in principle but, in these tests, did not measurably
move posterior means. It is corrected for validity, **not** because it explains earlier results.

### C. Numerical stability and status reporting

Weights were computed by direct exponentiation (underflows to zero for distant particles)
and an incomplete population carried no flag. Both are corrected.

## Changes

* `Population.validate()` enforces: exactly `n_particles` accepted, `distance <= epsilon`,
  finite non-negative weights summing to 1. Called on every population.
* A population can only be filled by candidates that pass `distance <= epsilon`. Budget
  exhaustion stops the run, stores the partial set as `result.incomplete` and leaves
  `result.posterior` at the last completed population (`result.is_complete` is false).
* Kernel acts in logit space; weights are `p_z(z) / sum_j w_j N(z | z_j, Sigma)` in log space.
* Recorded per population: epsilon, simulations, acceptance rate, effective sample size.

## Tests (`tests/test_abc_smc.py`)

invariants on every completed population; budget exhaustion never relabels rejects; `validate()`
rejects inconsistent populations; weights equal an independent scipy computation; weights stay
finite where the naive kernel underflows to exactly 0; proposals stay inside the box; posterior at
each prior boundary matches the analytic truncated normal (mean and sd within 0.012); known
Gaussian posterior; reproducibility; input validation.

## Not addressed by this fix

* The paper's fitting design differs from ours in ways unrelated to this audit: uniform priors on
  hazard `(mean, std)` instead of our `flex` parameterisation, phenotype-specific summary statistics
  with the paper's normalisation, and larger budgets. See `RESEARCH_NOTES.md`.
* Quantitative claims about recovery must wait for the regenerated runs.

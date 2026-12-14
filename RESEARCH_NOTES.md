# RiskLab research notes and replication audit

## Reference publication and resources

- Shen, T. & Dayan, P. (2025). *Individual differences in tail risk sensitive exploration
  using Bayes-adaptive Markov decision processes*. eLife 13:RP100366.
  DOI: https://doi.org/10.7554/eLife.100366
- Authors' implementation: https://github.com/shenkev/Risking-your-Tail-Modeling-Individual-Differences-in-Risk-sensitive-Exploration
- Underlying mouse dataset: Watabe-Uchida et al. (2023), Dryad Digital Repository,
  DOI: https://doi.org/10.5061/dryad.41ns1rnh2

## Verified paper details relevant to this code

| Topic | Published specification | RiskLab status after core correction |
|---|---|---|
| Hazard | Noisy-or over independent Beta variables; `theta_1=0`; posterior-predictive hazard and exact negative-observation update (Eqs. 1–9) | Implemented; positive evidence uses an ADF extension |
| nCVaR | Deterministic current-state reward outside the risk-envelope successor backup (Eq. 4) | Deterministic immediate reward is now outside CVaR; movement costs and terminal death utility are explicit implementation conventions |
| Intrinsic pool reward | `r_hat_x = omega_x * G` (Eqs. 14–15) | Implemented at the occupied object state |
| Pool depletion | `G_next=min((1-omega_x)G+f,G0)` after object-state turn (Eq. 18) | Implemented on object turns for stay/leave and survive/detected branches |
| Pool regeneration | `G` regenerates by `f` in all states, capped at `G0` | Implemented in non-object states |
| Depletion parameters | `omega_confident=R/G0`, `R=1.1`; `omega_cautious=K*omega_confident`, `K=0.89` | Default `TaskParams` now derives rates per agent; explicit legacy override remains for exploratory experiments |
| Binary reward belief | Eq. 19 adds `n1/(n1+n0)` to intrinsic reward in environments with observed binary reward; initial counts are 1,1 | Optional `BernoulliRewardBelief` is implemented separately; it is not active in the mouse task because the paper states there is no actual reward |
| Animal data | 26 animals; brave/intermediate/timid phenotype-specific summary features | Not yet ingested or fitted in RiskLab |
| ABC-SMC | Up to 30 populations, 100 particles, adaptive 30th-percentile threshold, Gaussian kernel, uniform priors, normalised L1 distance | Current fitter/settings differ; paper-compatible inference remains open |

## Corrections made in this code batch

1. `TaskParams` now represents the shared paper constants `R=1.1` and `K=0.89`. The confident
   depletion rate is resolved as `R/G0` for each individual agent. An explicit
   `omega_confident` override is retained for legacy/calibration experiments only.
2. The planner now receives intrinsic reward while occupying the object state. The reward is
   common to survive/detected branches for a fixed state/action and is added outside the
   nested-CVaR successor backup.
3. The pool update is applied on both stay and leave actions while at an object, including
   the imagined detection branch. The pool regenerates in all non-object states.
4. Death cost is represented as terminal utility `V(DEAD)=-death_cost`; the episode runner
   records the same cost on the realised transition into `DEAD`.
5. `BernoulliRewardBelief` implements the optional Eq. 19 extension. It is deliberately not
   switched on in the motivating mouse task, because the paper says the experiment supplied
   no actual reward.
6. Added regression tests for the G0-derived rates, object-state reward timing, identical
   immediate reward across hazard outcomes, death terminal utility, and the optional
   Beta-Bernoulli reward extension.

## Important remaining deviations and limitations

- The current fixed seven-statistic vector is not the paper's phenotype-specific feature set.
- The fitted hazard spread is represented through `flex`, not a uniform prior directly over
  `(mean, standard deviation)` as in the paper.
- The current ABC-SMC defaults (particle count and number of populations) are below the
  published settings. Existing recovery diagnostics showed weight degeneracy and poor
  nominal interval coverage; those results were exploratory and do not establish reliable
  nine-parameter recovery.
- Travel costs, death costs and detection/escape probabilities retain RiskLab calibration
  defaults; their exact mapping to the authors' implementation has not yet been audited.
- Planning horizon, discount factor and leaf completion policy remain explicit RiskLab
  settings. The article reports depth 5; a direct reference-code comparison is still required
  before describing the full planner as paper-faithful.
- The positive-hazard assumed-density update is a RiskLab simulation extension; the actual
  animal experiment has no predator and therefore only supplies negative hazard evidence.
- The original animal dataset has not yet been ingested by RiskLab. No claims of a fit to the
  26 animals are justified at this stage.

## Interpretation of existing outputs

The existing figures and result files were generated by the earlier implementation before
this core correction. They are historical outputs, not evidence for the corrected model.
Do not use them to claim that the corrected model reproduces the published results. Rerun
Experiments 1–6 under the corrected code, record the commit/configuration in each manifest,
and store new outputs under a new results namespace before drawing conclusions.

## Verified local validation for this delivery workspace

- Fast suite: 464 passed, 1 deselected in the reconstructed review copy.
- Slow synthetic recovery test: 1 passed when run separately.
- Python bytecode compilation: source, tests and experiment scripts compiled successfully.
- Ruff was not available in this isolated delivery environment; run the repository's Ruff
  command in the user's Windows virtual environment before committing the patch.

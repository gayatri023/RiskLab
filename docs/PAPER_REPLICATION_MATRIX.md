# Paper-to-code replication matrix

Reference: Shen & Dayan (2025), *Individual differences in tail risk sensitive exploration using
Bayes-adaptive Markov decision processes*, eLife 13:RP100366, DOI `10.7554/eLife.100366`.

This matrix distinguishes implemented equations from a full reproduction of the experiment and
its fitting pipeline.

| Paper component | Paper specification | RiskLab implementation | Verification | Status / remaining work |
|---|---|---|---|---|
| Noisy-or hazard | Independent Beta latent hazards; `theta_1=0`; posterior-predictive hazard | `models/hazard.py` | Analytic, simulation and quadrature tests | Core model implemented; positive evidence uses an ADF extension |
| Nested CVaR | Deterministic current reward outside risk-envelope successor backup | `agents/planner.py`, `models/risk.py` | Three CVaR formulations and independent finite-horizon reference solver | Core structure implemented; task transition/cost conventions still need code-level audit |
| Intrinsic reward | `r_hat_x = omega_x * G` | `HyperstateModel.immediate_reward` | Analytic object-state reward tests | Implemented for current RiskLab state/action convention |
| Pool depletion | `G_next = min((1-omega_x)G + f, G0)` on object turn | `models/exploration_bonus.py`, `agents/planner.py` | Hand-calculated update and branch-consistency tests | Implemented on stay/leave and survive/detection branches |
| Pool regeneration | Add `f` in every state, capped at `G0` | `rest` and planner state update | Pool trace and planner synchronization tests | Implemented outside object states |
| Pool rates | `omega_confident=R/G0`, `R=1.1`; `omega_cautious=K*omega_confident`, `K=0.89` | `TaskParams.depletion_rates` | G0-scaling tests | Default implemented; explicit override retained for legacy experiments |
| Optional external reward | Eq. 19 adds `n1/(n1+n0)` with initial counts 1,1 | `models/reward_belief.py` | Conjugate update and validation tests | Standalone option; not wired into the mouse-task model because that task has no actual reward |
| Planning convention | Paper reports five-step planning | `NCVaRPlanner` defaults to horizon six | Planner regression tests | Must compare turn convention, depth and leaf handling against authors' code |
| Discount / terminal conventions | Requires precise convention from paper and reference implementation | `gamma=0.95`, calibrated travel/death costs, quick-completion leaf | Unit tests for internal consistency | RiskLab choices; not yet demonstrated to match the authors |
| Phenotype summaries | Different summary statistics for brave, intermediate and timid animals | Current `fitting/summary_stats.py` uses a common seven-statistic vector | Existing synthetic summary tests | Not paper-compatible; implement separate phenotype feature extractors |
| Prior | Uniform prior over hazard means and standard deviations | Existing `flex` parameterisation | Existing prior/parameter tests | Not paper-compatible; reconcile parameterisation |
| ABC-SMC | Up to 30 populations, 100 particles, adaptive 30th-percentile threshold, Gaussian kernel, normalised L1 | `fitting/abc_smc.py` with smaller exploratory defaults | Invariant, analytic and recovery tests | Pipeline exists; settings and statistical calibration need work |
| Animal data | 26 mice, phenotype-level and animal-level fitting/summary comparisons | No data adapter yet | None | Not attempted; implement provenance-aware adapter and reference-summary checks |
| Published figures/results | Reproduce reported behavioural statistics and comparisons | Existing experiments are from earlier model versions | Historical manifests only | Re-run after corrected model; do not interpret old outputs as corrected-model results |

# Research notes

> **Correction (2026-11-09).** An earlier version of this file said the paper's equations could not be
> read and that the authors' code could not be found. That described the limits of my first reading
> (the reviewed-preprint HTML, where equations were images), not the state of the literature. The
> final eLife version (2025-12-01, DOI 10.7554/eLife.100366; PMC12668671) renders its equations as text,
> and the authors' repository exists. Several implementation choices made on the earlier reading
> are therefore **known to deviate from the paper** (listed below) and are being corrected.

## Verification status

"Verified" = I read it in the final paper text this session. "Reported" = stated by the project
maintainer after checking the paper/repository; not yet independently re-read by me.

| Item | Status |
|---|---|
| Four real + three imagined states, `p1 > p2`, `r2 < r1`, stay or return via retreat (forced after four steps) | verified (Fig. 3 text, Results) |
| Hazard: `h_tau = 1 - prod_{j<=tau}(1 - theta_j)`, `theta_1 = 0`, stick-breaking recursion `h_tau = h_{tau-1} + (1 - h_{tau-1}) theta_tau` (Eq. 1-2), Beta in `(mean, sd)` form, bouts of 2-4 turns | verified |
| Hazard resets on return to the nest | verified |
| Hyperstate = physical state `(location, tau)` + belief `b(T)` + nCVaR level + **exploration-bonus parameters `G, n_0^1, n_0^0`** | verified (Methods, "BAMDP hyperstate") |
| nCVaR Bellman equation (Eq. 4): `V*(b,s,alpha) = max_a [ r(s) + gamma min_{xi in U(alpha)} sum_s' xi * T_bar(s,a,s') V*(b',s',alpha) ]`, i.e. a **state-dependent reward outside** the risk-distorted backup | verified |
| Receding-horizon tree search, maximum depth 5 | verified |
| Fitting uses ABC-SMC to phase-level statistics (transition times, phase-averaged durations, relative frequencies); three groups (brave 12, intermediate 5, timid 9) | verified |
| Paper's discussion: bout duration can only increase in the model; probability of detection is the same for cautious and confident approach | verified |
| Fitted `alpha` and hazard priors are not identifiable from these data; `G0` and `f` are recoverable (recovery appendix) | verified for the claim about `alpha`/priors; recoverability of `G0`, `f` stated in the v1 recovery figure caption |
| `omega_confident = R / G0` with `R = 1.1`; `omega_cautious = K omega_confident`, `K = 0.89` | **reported, not yet verified** (the fetch was cut off before Eq. 14-19) |
| Reward includes a count term `n^1 / (n^1 + n^0)` (Eq. 19), counts initialised to 1 | **reported, not yet verified** |
| ABC-SMC: up to 30 populations, 100 particles, 30th-percentile adaptive threshold, uniform priors, Gaussian kernel with Silverman bandwidth | **reported, not yet verified** |
| Phenotype-specific feature sets, time conversion (2 turns = 1 min; `d = 0.75 + 1.5 (d_agent - 2)` s) and piecewise normalisers | **reported, not yet verified** |
| Authors' repository contents (raw/processed mouse data, fit results, Julia solver) | **reported; URL not yet provided to this session; not inspected** |

## Second verification pass (2026-11-09)

Read in the final article text (PMC12668671 and the eLife article page). The fetch is truncated at the start
of the Methods' Bellman proof and there is no way for me to get past it by this route, so **Eq. 14-19, the
ABC-SMC settings, the time conversion and the distance normalisers are still unread**.

Newly verified:

| Item | Finding |
|---|---|
| Eq. 1-2 as typed | `h_tau = 1 - prod_{j=1..tau}(1 - theta_j)`, `= h_{tau-1} + (1 - h_{tau-1}) theta_tau`; `theta_1 = 0`, `theta_tau ~ Beta(mu_tau, sigma_tau)` in mean/sd form. Matches `models/hazard.py`. |
| Per-step detection probability | "the probability of detection ... is modeled using the hazard function `h_tau`", `tau` = steps so far in the bout; resets at the nest. Matches the corrected implementation. |
| Why bouts lengthen | not being detected at `tau = 2` shows `theta_2` small and so lowers the hazard for `tau > 2` (the generalisation my v0 got wrong and v0.1 fixed). |
| Eq. 4 | "assumes a deterministic, state-dependent, reward" `r(s)`, outside the `min` over the CVaR risk envelope; the envelope acts on `xi(b', s') * T_bar(s,a,s') * V(b', s')`. |
| Hyperstate | `s` = physical location + turns at object; `b(T)`; static `alpha_bar`; and `G, n_0^1, n_0^0` of the exploration bonus. |
| Pool prose | "On every turn at the cautious or confident object states, the agent extracts reward `r_hat_cautious` or `r_hat_confident` from its budget `G`, depleting `G` at rates `omega_cautious` or `omega_confident`"; Eq. 16 `r_hat_cautious < r_hat_confident`. |
| Fitted statistics | brave: five (cautious-to-confident time, peak-to-steady time, cautious and confident-peak durations, confident peak/steady frequency ratio); intermediate: four. A model limitation stated in the text: frequency can only decrease. |
| Time/frequency | transition times from model steps mapped to wall-clock time; frequency "the inverse of the number of steps the model spends at the object and the nest"; cautious-to-confident = first confident approach; peak-to-steady = when the frequency of bouts decreases. |
| Prior means for `t = 2` | timid 0.28 +- 0.02, intermediate 0.26 +- 0.04, brave 0.22 +- 0.08 (Fig. 7 caption). |
| Brave animals' first bouts | cautious length 2 or 3, depending on the `t = 3` prior ("if `E[h_3]` is high, cautious length 2, otherwise length 3"). **RiskLab's default brave agent starts with length 4: mismatch.** |
| Fig. 8 | brave and timid animals: `G0` vs peak-to-steady change point, forgetting rate vs steady-state turns at the nest; all `p < 0.002`. RiskLab's Exp. 3 agrees in *direction* (it is not a fit to animals). |
| Risk-neutral ablation | the paper states (results "not shown") that a risk-neutral `nCVaR_1.0` objective with varying hazard priors fits the full range equally well. RiskLab's Exp. 6 is directionally consistent but is not the same test. |
| Search depth | five steps, "which covers the longest allowable bout ... from the nest to the object and back to the nest". RiskLab needs depth 6 under its own turn counting: the step conventions differ and must be reconciled. |

**New discrepancy found:** the final text says the pool is "replenished at a steady rate `f` when the animal is at the
nest". RiskLab regenerates the pool in every state, including while harvesting at the object
(`G' = min(G0, (1 - omega) G + f)`). Whether the paper's object-state update (the "full update ... for spending
one turn at the cautious object state") also contains `+ f` is exactly what Eq. 14-19 settle. The maintainer's
quoted form `G_{t+1} = min{(1 - omega) G_t + f, G0}` at the object would agree with RiskLab, but this is unverified.

**Analysis of deviation 1 (reward placement), not yet tested.** Every outcome-dependent reward in RiskLab's
transitions (arrival reward, travel cost, death cost) is a function of the *destination* state. With rewards
attached to the destination, `CVaR[r(s') + gamma V_mine(s')]` equals `CVaR[V_paper(s')]` where
`V_paper(s) = r(s) + gamma max_a CVaR[V_paper(s')]`; the two Bellman recursions then yield the same action
ordering (the action values differ by the positive factor `gamma`). So the textual difference from Eq. 4 may be
immaterial *if* rewards are truly destination-determined. Two things can break the equivalence and must be
checked before concluding anything: (i) the pool cap `G' = min(G0, .)` makes the arrival reward a function of
the *pre-transition* pool, not of the destination hyperstate; (ii) the paper's timeline puts reward extraction
in the object state itself (depleting afterwards), RiskLab's one step earlier. Plan: implement Eq. 4 literally
(reward as a function of the occupied hyperstate, outside the CVaR), keep the current form selectable, and test
both numerically before deciding which is "the" model.

## Known deviations of RiskLab v0.1 from the paper

| # | RiskLab v0.1 | Paper | Severity | Status |
|---|---|---|---|---|
| 1 | Planner puts outcome-dependent rewards **inside** the CVaR of each branch | Reward `r(s)` outside the risk-distorted backup (Eq. 4, verified) | textual; may be equivalent (see analysis above) | implement literal Eq. 4 and test equivalence |
| 2 | Hyperstate has no reward counts `n^1, n^0` | Hyperstate includes them (verified) | model incomplete | to implement after reading Eq. 14-19 |
| 3 | `omega_confident = 0.05` fixed, `K = 0.78`, pool reward `omega G` only; pool regenerates in every state | `omega = R/G0`, `K = 0.89`, plus count term (reported); prose says regeneration at the nest | changes pool-depletion/`G0` relationship | to fix after Eq. 14-19 are read |
| 4 | Task constants (costs, `p1`, `p2`) found by random search for the qualitative phenotype | fitted/specified in the paper | calibration only | unchanged until Eq. 14-19 and the repository are read |
| 5 | Search depth 6, discount 0.95, leaf = quick bout completion | depth 5; discount and leaf value not stated in the text I read | implementation choices | label until reconciled with the original code |
| 6 | One fixed 7-statistic vector for all animals | phenotype-specific statistics (reported) | affects every fit | to implement |
| 7 | Prior spread via `flex` parameterisation | uniform priors on `(mean, sd)` (reported) | changes prior measure | add paper-compatible option; keep `flex` as exploratory |
| 8 | ABC budgets 40 particles x 4 populations | 100 particles, up to 30 populations (reported) | convergence | exploratory only |
| 9 | Positive-evidence update via assumed-density projection | not needed (no real predator) | extension | keep, label as extension |
| 10 | Minimum bout length 2 | durations 2, 3, 4 | consistent | - |

**Consequence for existing results.** Experiments 1-4 and 6 characterise RiskLab v0.1, not the paper's
model. Their qualitative patterns may or may not survive corrections 1-3. They must be re-run after those
corrections before any claim of agreement with the paper is made. The earlier recovery results were
invalid for an independent reason (see `docs/audits/ABC_SMC_AUDIT.md`) and have been withdrawn.

## Known qualitative mismatches with the paper

* The paper says brave animals begin with cautious bouts of length 2 or 3; the default brave
  reference agent here begins with cautious-4 bouts.
* Bout durations can shrink here when the pool is low; the paper's model cannot do this (a
  limitation the authors state).
* No comparison with the 26 animals' data has been attempted.

## Work order (agreed)

1. ABC-SMC correctness — **done** (this revision).
2. Read Eq. 14-19 and the ABC/feature methods in the final paper; correct pool parameterisation and
   reward counts; correct Bellman reward semantics (or clearly label the current planner as an
   alternative).
3. Obtain the repository URL; study the authors' implementation (do not copy); settle reward-count
   behaviour for the no-actual-reward setting, depth/discount/leaf choices.
4. Phenotype-specific features and distances; paper-compatible prior option.
5. Re-run Experiments 1-6 and regenerate all reported numbers.
6. Data layer and empirical fitting (after the application deadline).

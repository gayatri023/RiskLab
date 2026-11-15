# Roadmap

Implemented: tabular finite-horizon MDP with nested CVaR (`core/tabular_mdp.py`), exact
Beta-Bernoulli BAMDP (`core/bamdp_bandit.py`), POMDP belief filter and belief-tree planner with
the Tiger benchmark (`core/pomdp.py`), and the full RiskLab BAMDP (`agents/`, `models/`).

Not implemented (explicit non-goals of this release):

1. **IPOMDP** (interactive POMDP, Gmytrasiewicz & Doshi 2005). The paper's Discussion suggests
   modelling the predator–prey interaction this way; a minimal level-1 IPOMDP with a
   nested belief over a level-0 opponent is the natural next module.
2. **Generic BAMDP over Dirichlet transition beliefs** (the RiskLab hazard belief is a special
   case with a closed-form noisy-or update).
3. **Level 4–5 reproduction** (published data, full fits): requires the Dryad dataset and the
   authors' preprocessing; see `RESEARCH_NOTES.md`.
4. Convergence-tight ABC-SMC (30 populations) and a likelihood-free comparison of model
   variants with proper evidence estimates.
5. PyPI packaging and tutorial notebooks.

## Compute bottleneck (added 2026-11-09)

One simulation costs about 0.2 s (the tree search dominates). A recovery fit with 40 particles and 4
populations takes 1.5-3 minutes; a paper-scale budget (reported: 100 particles, up to 30 populations,
acceptance falling toward 1%) would need on the order of 10^5 simulations per animal, i.e. hours per
fit on one core. Before attempting empirical fitting: (1) profile and speed up the planner (cache
per-task transition tables, avoid tuple churn, consider a compiled core), (2) add a population
resampling or larger-N option to counter the ESS collapse measured in Exp. 5, (3) parallelise across
agents.

# Status of the code-review issues (14 items)

| # | Issue | Status | Where |
|---|---|---|---|
| 1 | POMDP accepts negative probabilities / invalid beliefs | **done** | `core/pomdp.py`, `_validation.py`, `tests/test_validation.py` |
| 2 | MDP: unavailable actions, no terminal states, NaN data | **done** (explicit `terminal_states`) | `core/tabular_mdp.py` |
| 3 | Config accepts NaN/inf/non-integers | **done** | `config.py` |
| 4 | ABC `Population.validate` accepts NaN distances | **done** (also bounds, shapes, epsilon, simulator/distance outputs, scale) | `fitting/abc_smc.py` |
| 5 | Inconsistent pool parameters | **partly**: single constructor `ExplorationPool.from_params`, no hidden default K, test that planner and pool agree. Paper parameterisation `omega = R/G0` **not done** (needs Eq. 14-19) | `models/exploration_bonus.py` |
| 6 | Reward-count mechanism | **not done** (needs Eq. 14-19 / authors' code) | - |
| 7 | Bellman reward timing | **not done**; analysis in `RESEARCH_NOTES.md`; implement literal Eq. 4 and test equivalence | - |
| 8 | State/reward table | **done** (documents 3 open inconsistencies) | `docs/STATE_REWARD_TABLE.md` |
| 9 | Low ABC effective sample size | **not done** (documented, exploratory) | README, `docs/ROADMAP.md` |
| 10 | Summaries ignore early death | **partly**: executed length + `censored` flag. Phenotype-specific features **not done** | `simulation/runner.py`, `fitting/summary_stats.py` |
| 11 | General Dirichlet-transition BAMDP | **not done** | - |
| 12 | Q-learning | **done** (with value-iteration reference) | `agents/q_learning.py`, `core/tabular_mdp.py` |
| 13 | IPOMDP | **not done** | - |
| 14 | POMDP scalability | **partly**: memoisation + `max_nodes` guard; benchmark **not done** | `core/pomdp.py` |

Software items: read-only validated arrays (POMDP, MDP) **done**; `clear_cache` clears both caches **done**;
bandit arm validation **done**; `normalised_l1` scale validation **done**. **Not done:** typed `Hyperstate`
dataclass, commit hash in manifests, optional matplotlib/pandas extras, wheel build in CI, linting
`experiments/`.

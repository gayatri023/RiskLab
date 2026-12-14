# Status of code-review and research-fidelity issues

Statuses below refer to the core-correction batch in this patch. They do not mean the entire
published paper has been reproduced.

| # | Issue | Status after this patch | Where / next evidence |
|---|---|---|---|
| 1 | POMDP accepts invalid probabilities / beliefs | **Done** | `core/pomdp.py`, `_validation.py`, `tests/test_validation.py` |
| 2 | MDP unavailable actions, terminal states, invalid data | **Done** | `core/tabular_mdp.py`, explicit terminal-state tests |
| 3 | Configuration accepts NaN/inf/non-integers | **Done** | `config.py`, `tests/test_adversarial.py` |
| 4 | ABC population validation and incomplete populations | **Done for invariants** | `fitting/abc_smc.py`, `tests/test_abc_smc.py`; statistical calibration remains open |
| 5 | Inconsistent exploration-pool parameters | **Core paper parameterisation implemented** | `config.py`, `models/exploration_bonus.py`; explicit legacy override remains |
| 6 | Optional reward-count mechanism | **Standalone optional component implemented** | `models/reward_belief.py`, `tests/test_reward_belief.py`; not active in the mouse task |
| 7 | Bellman reward timing | **Core correction implemented** | `agents/planner.py`, `tests/test_planner.py`; task-cost conventions still require source-code comparison |
| 8 | State/reward table | **Done for current implementation** | `docs/STATE_REWARD_TABLE.md` |
| 9 | Low ABC effective sample size / coverage | **Open** | Calibration, SBC, prior/proposal and summary-statistic work required |
| 10 | Early death and phenotype-specific summaries | **Partly done** | Executed length/censoring handled; phenotype-specific paper statistics remain open |
| 11 | General Dirichlet-transition BAMDP | **Not implemented** | Explicitly outside this paper-specific correction batch |
| 12 | Tabular Q-learning correctness | **Done** | `agents/q_learning.py`, independent value-iteration checks |
| 13 | IPOMDP | **Not implemented** | Not required for the current RiskLab paper-reproduction goal |
| 14 | POMDP scalability | **Partly done** | Memoisation and node guard exist; benchmark remains open |

## Additional engineering work

| Item | Status | Next action |
|---|---|---|
| Fast unit/integration suite | **464 pass in reconstructed review copy** | Rerun after applying patch on Windows |
| Slow synthetic recovery test | **1 pass separately in correction workspace** | Rerun in target environment |
| Ruff | Previously passed before this patch; not run in isolated patch workspace | Run `ruff check src tests experiments` after applying |
| Python 3.10 / 3.12 CI | Earlier Python 3.12 I001 issue was fixed and pushed; latest CI after this patch is unknown | Push patch and inspect both jobs |
| Package build / wheel install | Not verified in this batch | Add wheel/sdist build and clean install to CI |
| Commit hash in manifests | Not implemented | Add provenance field to experiment manifests |
| Typed `Hyperstate` dataclass | Not implemented | Consider after model semantics stabilise |
| Paper-compatible empirical summaries | Not implemented | Add phenotype-specific extraction and phase boundaries |
| Empirical animal-data fit | Not attempted | Implement data adapter and validate against reference summaries |

# State / reward / update table (RiskLab v0.1 as implemented)

Transcribed from `HyperstateModel._step` (`src/risklab/agents/planner.py`). `G` = exploration pool,
`omega_x` = depletion rate of approach type `x`, `h(tau)` = predicted per-step detection probability,
`rest(G) = min(G0, G + f)`, `harvest = min(G0, (1 - omega) G + f)`.

| Current state | Action | Outcome (probability) | Next state | Reward | Pool update | Belief update | Basis |
|---|---|---|---|---|---|---|---|
| Nest | wait | - | Nest | 0 | `rest` | none | choice |
| Nest | approach x | - | x, tau = 1 | `omega_x G - travel_cost` | `harvest` | none (`theta_1 = 0`) | pool equations **unverified**; travel cost is a choice |
| x, tau | stay | survive (`1 - h(tau+1)`) | x, tau + 1 | `omega_x G` | `harvest` | `b_j += 1`, `j = 2..tau+1` | belief rule verified (paper Eq. 1-2, 7) |
| x, tau | stay | detected (`h(tau+1)`) | Detect_x | 0 | `rest` | assumed-density update | extension (paper does not need it) |
| x, tau | leave | - | Retreat | `-travel_cost` | `rest` | none | choice |
| Retreat | forced | - | Nest | 0 | `rest` | none | choice |
| Detect_x | forced | escape (`1 - p_x`) | Nest | **0 (no travel cost)** | `rest` | none | choice |
| Detect_x | forced | die (`p_x`) | Dead | `-death_cost` | `rest` | none | `p_cau < p_con` verified |
| Dead | - | - | terminal | 0 | - | - | - |

Constraints: `tau` must reach `min_duration = 2` before `leave` is legal and is forced to leave at
`max_duration = 4`. Hazard resets at the nest (each bout starts at `tau = 1`).

## Inconsistencies to resolve (tracked in `RESEARCH_NOTES.md`)

1. `TaskParams` says travel cost applies to "every approach and every departure"; the detect-then-escape
   path charges **no** travel cost. Either charge it or document the omission as a modelling choice.
2. Pool regeneration also happens while harvesting at the object (`+ f`); the final paper's prose
   describes replenishment at the nest. Eq. 14-19 are needed to settle this.
3. Arrival at the object pays `omega_x * G` using the pool *before* that turn's depletion; whether the
   paper extracts reward in the object state itself (one step later) is part of the Bellman-timing
   question.

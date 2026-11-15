"""Minimal end-to-end example: simulate agents, read out behaviour, inspect the belief."""
from risklab import AgentParams, TaskParams, simulate
from risklab.fitting.summary_stats import classify_phenotype, summarise
from risklab.models.hazard import NoisyOrHazard
from risklab.models.risk import cvar

task = TaskParams()  # shared task constants (hand-calibrated, see RESEARCH_NOTES.md)

# 1. Same environment, same prior; only the nCVaR level alpha differs.
for alpha in (1.0, 0.8, 0.5):
    agent = AgentParams(alpha=alpha)
    traj = simulate(task, agent, n_turns=200)
    s = summarise(traj)
    print(f"alpha={alpha:.1f}  phenotype={classify_phenotype(traj):8s} bouts={s['n_bouts']:.0f} "
          f"mean cautious bout={s['dur_cautious']:.1f} turns, confident={s['dur_confident']:.1f} turns")

# 2. Hazard belief after experience: the agent has only ever survived length-3 bouts.
belief = NoisyOrHazard.from_mean_std(means=(0.2, 0.1, 0.05), stds=(0.18, 0.14, 0.10))
print("\nprior hazard h(tau):    ", belief.hazard_curve().round(3))
for _ in range(10):
    belief = belief.update_bout(duration=3)
print("after 10 length-3 bouts:", belief.hazard_curve().round(3))

# 3. CVaR of a gamble: -20 w.p. 0.12 else +2.
print("\nE[X] =", round(cvar([-20, 2], [0.12, 0.88], 1.0), 2),
      "  CVaR_0.3 =", round(cvar([-20, 2], [0.12, 0.88], 0.3), 2))

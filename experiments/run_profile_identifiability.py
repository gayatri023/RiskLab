"""Experiment 5c: profile identifiability diagnostic (separates 'uninformative statistics'
from 'insufficient ABC budget').

For every synthetic agent from the recovery experiment and every parameter, move that single
parameter away from its true value (all others fixed at truth) and record the behavioural
distance to the true agent's statistics.  A parameter is *locally identifiable from these
statistics* if the distance rises as soon as it is perturbed; a flat profile means no search
procedure could recover it from this data, however large the budget.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from common import manifest, plt, results_dir, save_fig
from run_recovery import sim_stats

from risklab.fitting.parameters import DEFAULT_LOWER, DEFAULT_UPPER, PARAM_NAMES

OFFSETS = np.array([-0.5, -0.35, -0.2, -0.1, -0.05, 0.05, 0.1, 0.2, 0.35, 0.5])  # fractions of prior range
LABELS = ["α", "G₀", "f", "μ₂", "μ₃", "μ₄", "flex₂", "flex₃", "flex₄"]


def main():
    out = results_dir("parameter_recovery_profile")
    true = np.load(results_dir("parameter_recovery_clean") / "true_theta.npy")
    rng_range = DEFAULT_UPPER - DEFAULT_LOWER
    rows = []
    for i, th in enumerate(true):
        ref = sim_stats(th)
        for d, name in enumerate(PARAM_NAMES):
            for off in OFFSETS:
                v = th[d] + off * rng_range[d]
                if not (DEFAULT_LOWER[d] <= v <= DEFAULT_UPPER[d]):
                    continue
                t2 = th.copy(); t2[d] = v
                rows.append(dict(agent=i, parameter=name, offset=off, distance=float(np.abs(sim_stats(t2) - ref).mean())))
        print("agent", i, flush=True)
    df = pd.DataFrame(rows); df.to_csv(out / "profile_identifiability.csv", index=False)
    # sensitivity: mean distance at |offset| = 0.1 and 0.2 relative to the 0.05 noise-free tolerance
    summ = []
    for name in PARAM_NAMES:
        d = df[df.parameter == name]
        summ.append(dict(parameter=name, mean_dist_offset_0p1=d[d.offset.abs().round(2) == 0.1].distance.mean(),
                         mean_dist_offset_0p2=d[d.offset.abs().round(2) == 0.2].distance.mean(),
                         frac_perturbations_with_dist_gt_0p03=float((d.distance > 0.03).mean())))
    pd.DataFrame(summ).to_csv(out / "profile_summary.csv", index=False)
    fig, axs = plt.subplots(3, 3, figsize=(9, 7.4), layout="constrained", sharey=True)
    for ax, name, lab in zip(axs.ravel(), PARAM_NAMES, LABELS):
        d = df[df.parameter == name]
        for _, g in d.groupby("agent"):
            g = pd.concat([g, pd.DataFrame([dict(agent=g.agent.iloc[0], parameter=name, offset=0.0, distance=0.0)])]).sort_values("offset")
            ax.plot(g.offset, g.distance, color="0.8", lw=0.7)
        m = d.groupby("offset").distance.mean(); m.loc[0.0] = 0.0; m = m.sort_index()
        ax.plot(m.index, m.values, color="#d95f02", lw=2); ax.set_title(lab); ax.set_xlabel("offset from true value (× prior range)")
    for ax in axs[:, 0]:
        ax.set_ylabel("behavioural distance")
    fig.suptitle("Exp. 5c - one-parameter profiles around the truth (grey: agents, orange: mean)")
    save_fig(fig, "exp5c_profile_identifiability")
    manifest("parameter_recovery_profile", dict(offsets=OFFSETS.tolist(), n_agents=len(true)))
    print(pd.DataFrame(summ).round(3).to_string(index=False))


if __name__ == "__main__":
    main()

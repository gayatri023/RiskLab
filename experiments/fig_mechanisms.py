"""Figure: the three mechanisms in isolation (hazard learning, exploration pool, CVaR)."""
from __future__ import annotations

import numpy as np
from common import DEFAULT_TASK, plt, save_fig

from risklab.models.exploration_bonus import ExplorationPool
from risklab.models.hazard import NoisyOrHazard
from risklab.models.risk import cvar


def main():
    fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.5), layout="constrained")
    # (a) hazard learning + generalisation: only duration-2 survival is ever observed
    hz = NoisyOrHazard.from_mean_std((0.22, 0.20, 0.12), (0.17, 0.16, 0.12))
    for n, c in zip((0, 2, 5, 10, 25), plt.cm.viridis_r(np.linspace(0.05, 0.9, 5))):
        h = hz
        for _ in range(n):
            h = h.update(2, False)
        axs[0].plot([1, 2, 3, 4], h.hazard_curve(), marker="o", color=c, label=f"{n} survived length-2 bouts")
    axs[0].set_xticks([1, 2, 3, 4]); axs[0].set_xlabel("turns at object, τ"); axs[0].set_ylabel("predicted detection probability h(τ)")
    axs[0].set_title("(a) hazard learning generalises to longer bouts"); axs[0].legend(frameon=False, fontsize=7)
    # (b) pool dynamics
    p = ExplorationPool(g0=125, forgetting=0.22, omega_confident=DEFAULT_TASK.omega_confident, k_cautious=DEFAULT_TASK.k_cautious)
    sched = (["confident"] * 4 + ["rest"] * 2) * 8 + ["rest"] * 40
    axs[1].plot(p.trace(sched), label="confident bouts then rest")
    axs[1].plot(p.trace((["cautious"] * 4 + ["rest"] * 2) * 8 + ["rest"] * 40), label="cautious bouts then rest")
    axs[1].set_xlabel("turn"); axs[1].set_ylabel("exploration pool G"); axs[1].set_title("(b) depletion and linear regeneration")
    axs[1].legend(frameon=False, fontsize=7)
    # (c) CVaR vs mean: tail weighting
    outcomes, probs = [-20.0, 2.0], [0.12, 0.88]
    alphas = np.linspace(0.05, 1, 60)
    axs[2].plot(alphas, [cvar(outcomes, probs, a) for a in alphas], label="CVaR_α of a gamble")
    axs[2].axhline(np.dot(outcomes, probs), color="k", ls="--", lw=0.8, label="expected value (α = 1)")
    axs[2].set_xlabel("α"); axs[2].set_ylabel("value"); axs[2].set_title("(c) CVaR weights the worst α-fraction of outcomes")
    axs[2].legend(frameon=False, fontsize=7)
    save_fig(fig, "fig_mechanisms")


if __name__ == "__main__":
    main()

"""Recovery metrics and figures from the saved ABC-SMC posteriors (Experiment 5)."""
from __future__ import annotations

import glob

import numpy as np
import pandas as pd
from common import manifest, plt, results_dir, save_fig

from risklab.evaluation.metrics import (
    credible_interval_coverage,
    posterior_correlation,
    recovery_metrics,
    weighted_quantile,
)
from risklab.fitting.parameters import DEFAULT_LOWER, DEFAULT_UPPER, PARAM_NAMES

LABELS = ["α", "G₀", "f", "μ₂", "μ₃", "μ₄", "flex₂", "flex₃", "flex₄"]


def load(tag):
    files = sorted(
        glob.glob(str(results_dir(f"parameter_recovery_{tag}") / "agent_*.npz"))
    )
    return [np.load(f) for f in files]


def analyse(tag):
    runs_all = load(tag)
    if not runs_all:
        return None

    for r in runs_all:
        if "complete" not in r.files:
            raise RuntimeError(
                "result file predates the ABC-SMC correctness fix; regenerate it"
            )

    runs = [r for r in runs_all if bool(r["complete"])]
    n_incomplete = len(runs_all) - len(runs)

    if not runs:
        return None

    true = np.array([r["true"] for r in runs])
    est = np.array([r["weights"] @ r["theta"] for r in runs])

    lo = np.array([
        [
            weighted_quantile(r["theta"][:, d], r["weights"], 0.05)
            for d in range(9)
        ]
        for r in runs
    ])

    hi = np.array([
        [
            weighted_quantile(r["theta"][:, d], r["weights"], 0.95)
            for d in range(9)
        ]
        for r in runs
    ])

    rows = []

    for d, name in enumerate(PARAM_NAMES):
        metrics = recovery_metrics(
            true[:, d],
            est[:, d],
            DEFAULT_LOWER[d],
            DEFAULT_UPPER[d],
        )

        metrics.update(
            parameter=name,
            coverage90=credible_interval_coverage(
                true[:, d], lo[:, d], hi[:, d]
            ),
            mean_posterior_sd=float(
                np.mean([
                    np.sqrt(
                        np.cov(
                            r["theta"][:, d],
                            aweights=r["weights"],
                        )
                    )
                    for r in runs
                ])
            ),
            n_agents=len(runs),
            condition=tag,
        )

        rows.append(metrics)

    df = pd.DataFrame(rows)[
        [
            "condition",
            "parameter",
            "n_agents",
            "mae",
            "rmse",
            "nrmse",
            "bias",
            "pearson_r",
            "r2",
            "coverage90",
            "mean_posterior_sd",
        ]
    ]

    corr = np.nanmean(
        [
            posterior_correlation(r["theta"], r["weights"])
            for r in runs
        ],
        axis=0,
    )

    stats = dict(
        mean_sims=float(
            np.mean([r["n_sims"] for r in runs])
        ),
        mean_runtime_s=float(
            np.mean([r["runtime"] for r in runs])
        ),
        final_eps=float(
            np.mean([r["epsilons"][-1] for r in runs])
        ),
        best_particle_distance_median=float(
            np.median([r["distances"].min() for r in runs])
        ),
        best_particle_distance_max=float(
            np.max([r["distances"].min() for r in runs])
        ),
        first_epsilon=float(
            np.mean([r["epsilons"][1] for r in runs])
        ),
        n_agents=len(runs),
        n_agents_total=len(runs_all),
        n_incomplete=n_incomplete,
        mean_final_ess=float(
            np.mean([r["ess_final"] for r in runs])
        ),
        mean_final_acceptance=float(
            np.mean([r["acceptance_final"] for r in runs])
        ),
    )

    return df, true, est, lo, hi, corr, stats, runs


def main():
    out = results_dir("parameter_recovery")
    frames = []
    extra = {}

    for tag in ("clean", "noisy"):
        result = analyse(tag)

        if result is None:
            continue

        df, true, est, lo, hi, corr, stats, runs = result

        frames.append(df)
        extra[tag] = stats

        np.save(
            out / f"posterior_correlation_{tag}.npy",
            corr,
        )

        if tag == "clean":
            fig, axs = plt.subplots(
                3,
                3,
                figsize=(9.5, 8.6),
                layout="constrained",
            )

            for d, ax in enumerate(axs.ravel()):
                ax.errorbar(
                    true[:, d],
                    est[:, d],
                    yerr=[
                        est[:, d] - lo[:, d],
                        hi[:, d] - est[:, d],
                    ],
                    fmt="o",
                    ms=3.5,
                    lw=0.8,
                    color="#1f78b4",
                    alpha=0.85,
                )

                lim = [
                    DEFAULT_LOWER[d],
                    DEFAULT_UPPER[d],
                ]

                ax.plot(lim, lim, "k--", lw=0.7)
                ax.set_xlim(lim)
                ax.set_ylim(lim)

                row = df.iloc[d]

                ax.set_title(
                    f"{LABELS[d]}   "
                    f"R²={row.r2:.2f}  "
                    f"cov90={row.coverage90:.1f}",
                    fontsize=9,
                )

                ax.set_xlabel("true")
                ax.set_ylabel("posterior mean (5-95%)")

            fig.suptitle(
                f"Exp. 5 - parameter recovery, "
                f"{len(runs)} synthetic agents (ABC-SMC)"
            )

            save_fig(fig, "exp5_parameter_recovery")

            fig, axs = plt.subplots(
                1,
                2,
                figsize=(10.5, 4.2),
                layout="constrained",
            )

            im = axs[0].imshow(
                corr,
                cmap="RdBu_r",
                vmin=-1,
                vmax=1,
            )

            axs[0].set_xticks(
                range(9),
                LABELS,
                rotation=45,
            )
            axs[0].set_yticks(range(9), LABELS)

            axs[0].set_title(
                "mean posterior correlation across agents"
            )

            for i in range(9):
                for j in range(9):
                    if not np.isnan(corr[i, j]):
                        axs[0].text(
                            j,
                            i,
                            f"{corr[i, j]:.1f}",
                            ha="center",
                            va="center",
                            fontsize=6.5,
                        )

            fig.colorbar(im, ax=axs[0], fraction=0.046)

            indexed = df.set_index("parameter")
            nr = indexed.nrmse.values
            r2 = indexed.r2.values

            axs[1].bar(
                range(9),
                nr,
                color=[
                    "#1b9e77" if value > 0.3 else "#d95f02"
                    for value in r2
                ],
            )

            for k in range(9):
                axs[1].text(
                    k,
                    nr[k] + 0.006,
                    f"R²={r2[k]:.2f}",
                    ha="center",
                    fontsize=6.5,
                )

            axs[1].scatter(
                [],
                [],
                marker="s",
                color="#1b9e77",
                label="R² > 0.3",
            )

            axs[1].scatter(
                [],
                [],
                marker="s",
                color="#d95f02",
                label="R² ≤ 0.3",
            )

            axs[1].legend(
                frameon=False,
                fontsize=7,
                loc="upper left",
            )

            axs[1].axhline(
                1 / np.sqrt(12),
                color="k",
                ls="--",
                lw=0.8,
            )

            axs[1].text(
                8.4,
                1 / np.sqrt(12) + 0.01,
                "prior-mean guess",
                ha="right",
                fontsize=7,
            )

            axs[1].set_xticks(range(9), LABELS)
            axs[1].set_ylabel(
                "RMSE / prior range (lower = better)"
            )
            axs[1].set_title("recoverability by parameter")

            save_fig(fig, "exp5_identifiability")

    if frames:
        full = pd.concat(frames)

        full.to_csv(
            out / "recovery_metrics.csv",
            index=False,
        )

        manifest(
            "parameter_recovery",
            dict(conditions=list(extra)),
            extra=extra,
        )

        print(full.round(3).to_string(index=False))
        print(extra)

        correlation_path = out / "posterior_correlation_clean.npy"

        if correlation_path.exists():
            corr = np.load(correlation_path)

            print(
                f"mean posterior corr: "
                f"alpha-mu2={corr[0, 3]:.2f} "
                f"alpha-mu3={corr[0, 4]:.2f} "
                f"alpha-mu4={corr[0, 5]:.2f}"
            )


if __name__ == "__main__":
    main()
"""Experiments 1-4: hazard prior, risk level, exploration incentive, combined mechanisms.

All simulations contain no real predator, so each is a deterministic function of the
parameters (no seeds involved). Outputs: results/<experiment>/*.csv, figures/*.png.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from common import (
    BASE_THETA,
    N_TURNS,
    PHENO_COLORS,
    REFERENCE_AGENTS,
    manifest,
    plt,
    results_dir,
    run_agent,
    run_theta,
    save_fig,
    summary_vector,
)
from scipy import stats

from risklab.environment.exploration import CAU, CON
from risklab.fitting.summary_stats import classify_phenotype, nest_dwell_runs


def heat(
    ax,
    Z,
    xs,
    ys,
    title,
    xlabel,
    ylabel,
    cmap="viridis",
    fmt="{:.0f}",
    vmin=None,
    vmax=None,
):
    im = ax.imshow(
        Z,
        origin="lower",
        aspect="auto",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )

    ax.set_xticks(
        range(len(xs)),
        [f"{x:g}" for x in xs],
    )
    ax.set_yticks(
        range(len(ys)),
        [f"{y:g}" for y in ys],
    )

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    for i in range(len(ys)):
        for j in range(len(xs)):
            r, g, b, _ = im.cmap(im.norm(Z[i, j]))
            lum = 0.299 * r + 0.587 * g + 0.114 * b

            ax.text(
                j,
                i,
                fmt.format(Z[i, j]),
                ha="center",
                va="center",
                fontsize=6.5,
                color="k" if lum > 0.55 else "w",
            )

    return im


def mean_bout_duration(s):
    n = s["n_cautious_bouts"] + s["n_confident_bouts"]

    if n == 0:
        return 0.0

    return (
        s["dur_cautious"] * s["n_cautious_bouts"]
        + s["dur_confident"] * s["n_confident_bouts"]
    ) / n


# ------------------------------------------------------------------
# Experiment 1: Hazard prior sensitivity
# ------------------------------------------------------------------

def exp1():
    mu2s = [0.10, 0.15, 0.20, 0.25, 0.30, 0.40]
    flexes = [0.2, 0.4, 0.6, 0.8]

    rows = []

    for fl in flexes:
        for m2 in mu2s:
            th = BASE_THETA.copy()
            th[3] = m2
            th[6:9] = fl

            tr, s = run_theta(th)

            rows.append(
                dict(
                    mu2=m2,
                    flex=fl,
                    pheno=classify_phenotype(tr),
                    mean_bout=mean_bout_duration(s),
                    t_confident=s["t_confident"],
                    frac_time_object=s["frac_time_object"],
                    n_bouts=s["n_bouts"],
                )
            )

    df = pd.DataFrame(rows)

    df.to_csv(
        results_dir("hazard_sensitivity") / "grid.csv",
        index=False,
    )

    fig, axs = plt.subplots(
        1,
        3,
        figsize=(11.5, 3.4),
        layout="constrained",
    )

    plots = [
        (
            "t_confident",
            "turn of first confident bout\n(200 = never)",
            "{:.0f}",
        ),
        (
            "mean_bout",
            "mean bout duration (turns)",
            "{:.1f}",
        ),
        (
            "frac_time_object",
            "fraction of time at object",
            "{:.2f}",
        ),
    ]

    for ax, (col, title, fmt) in zip(axs, plots):
        Z = df.pivot(
            index="flex",
            columns="mu2",
            values=col,
        ).values

        im = heat(
            ax,
            Z,
            mu2s,
            flexes,
            title,
            "prior mean of θ₂",
            "prior flexibility",
            fmt=fmt,
        )

        fig.colorbar(im, ax=ax, fraction=0.046)

    fig.suptitle(
        "Exp. 1 - hazard prior sensitivity "
        "(risk-neutral agent, α = 1)"
    )

    save_fig(fig, "exp1_hazard_prior_sensitivity")

    manifest(
        "hazard_sensitivity",
        dict(
            mu2=mu2s,
            flex=flexes,
            base_theta=BASE_THETA.tolist(),
            n_turns=N_TURNS,
        ),
    )

    return df


# ------------------------------------------------------------------
# Experiment 2: Risk sensitivity
# ------------------------------------------------------------------

def exp2():
    alphas = np.round(
        np.linspace(0.3, 1.0, 15),
        3,
    )

    priors = {
        "optimistic": (0.12, 0.08, 0.04),
        "base": (0.20, 0.10, 0.05),
        "pessimistic": (0.28, 0.20, 0.12),
    }

    rows = []
    rasters = {}

    for name, mus in priors.items():
        for alpha in alphas:
            th = BASE_THETA.copy()
            th[0] = alpha
            th[3:6] = mus

            tr, s = run_theta(th)

            rows.append(
                dict(
                    prior=name,
                    alpha=alpha,
                    pheno=classify_phenotype(tr),
                    mean_bout=mean_bout_duration(s),
                    n_bouts=s["n_bouts"],
                    t_confident=s["t_confident"],
                    frac_time_object=s["frac_time_object"],
                    root_value=tr.root_value,
                )
            )

            if name == "base" and alpha in (0.3, 0.5, 0.7, 0.85, 1.0):
                rasters[alpha] = tr

    df = pd.DataFrame(rows)

    df.to_csv(
        results_dir("risk_sensitivity") / "alpha_sweep.csv",
        index=False,
    )

    fig = plt.figure(
        figsize=(12, 4.4),
        layout="constrained",
    )

    gs = fig.add_gridspec(
        1,
        3,
        width_ratios=[1.35, 1, 1],
    )

    ax = fig.add_subplot(gs[0])
    cmap = {
        CAU: "#66a61e",
        CON: "#1f78b4",
    }

    for k, (_alpha, tr) in enumerate(sorted(rasters.items())):
        for loc, color in cmap.items():
            xs = np.flatnonzero(tr.locs == loc)

            ax.scatter(
                xs,
                np.full(xs.size, k),
                marker="|",
                s=90,
                color=color,
            )

    ax.set_yticks(
        range(len(rasters)),
        [f"α = {alpha}" for alpha in sorted(rasters)],
    )

    ax.set_xlabel("turn")
    ax.set_xlim(0, N_TURNS)
    ax.set_title(
        "time at object: cautious (green) / confident (blue)"
    )

    metric_plots = [
        (
            "mean_bout",
            "mean bout duration (turns)",
        ),
        (
            "n_bouts",
            "number of bouts in 200 turns",
        ),
    ]

    for ax, (col, title) in zip(
        [fig.add_subplot(gs[1]), fig.add_subplot(gs[2])],
        metric_plots,
    ):
        for name in priors:
            subset = df[df.prior == name]

            ax.plot(
                subset.alpha,
                subset[col],
                marker="o",
                ms=3,
                label=f"{name} prior",
            )

        ax.set_xlabel(
            "α (nCVaR level; 1 = risk neutral)"
        )
        ax.set_title(title)

    ax.legend(frameon=False, fontsize=7)

    fig.suptitle("Exp. 2 - risk sensitivity")

    save_fig(fig, "exp2_risk_sensitivity")

    manifest(
        "risk_sensitivity",
        dict(
            alphas=alphas.tolist(),
            priors=priors,
            n_turns=N_TURNS,
        ),
    )

    return df


# ------------------------------------------------------------------
# Experiment 3: Exploration incentive
# ------------------------------------------------------------------

def exp3():
    g0s = np.round(
        np.linspace(40, 200, 9),
        1,
    )

    forgetting_rates = [
        0.05,
        0.1,
        0.2,
        0.3,
        0.45,
        0.6,
    ]

    rows = []

    for forgetting in forgetting_rates:
        for g0 in g0s:
            th = BASE_THETA.copy()
            th[1] = g0
            th[2] = forgetting

            tr, s = run_theta(th)

            runs = (
                [
                    length
                    for start, length in nest_dwell_runs(tr.locs)
                    if start > s["t_steady"]
                    and start + length < N_TURNS
                ]
                if s["t_steady"] < N_TURNS
                else []
            )

            rows.append(
                dict(
                    g0=g0,
                    f=forgetting,
                    t_steady=s["t_steady"],
                    frac_time_object=s["frac_time_object"],
                    steady_nest_dwell=(
                        np.mean(runs) if runs else np.nan
                    ),
                    n_bouts=s["n_bouts"],
                    pheno=classify_phenotype(tr),
                )
            )

    df = pd.DataFrame(rows)

    df.to_csv(
        results_dir("exploration_incentive") / "grid.csv",
        index=False,
    )

    subset = df[df.t_steady < N_TURNS]

    rho_g = stats.spearmanr(
        subset.g0,
        subset.t_steady,
    )

    dwell_data = df.dropna(
        subset=["steady_nest_dwell"]
    )

    rho_f = stats.spearmanr(
        dwell_data.f,
        dwell_data.steady_nest_dwell,
    )

    pd.DataFrame(
        [
            dict(
                test="G0 vs peak->steady change point",
                spearman_rho=rho_g.statistic,
                p=rho_g.pvalue,
                n=len(subset),
            ),
            dict(
                test="forgetting rate vs steady-state nest dwell",
                spearman_rho=rho_f.statistic,
                p=rho_f.pvalue,
                n=len(dwell_data),
            ),
        ]
    ).to_csv(
        results_dir("exploration_incentive") / "correlations.csv",
        index=False,
    )

    fig, axs = plt.subplots(
        1,
        3,
        figsize=(12.5, 3.5),
        layout="constrained",
    )

    Z = df.pivot(
        index="f",
        columns="g0",
        values="t_steady",
    ).values

    im = heat(
        axs[0],
        Z,
        g0s,
        forgetting_rates,
        "turn of peak→steady transition (200 = none)",
        "initial pool G₀",
        "forgetting rate f",
    )

    fig.colorbar(im, ax=axs[0], fraction=0.046)

    Z = df.pivot(
        index="f",
        columns="g0",
        values="steady_nest_dwell",
    ).values

    im = heat(
        axs[1],
        np.nan_to_num(Z),
        g0s,
        forgetting_rates,
        "mean steady-state nest dwell (turns)",
        "initial pool G₀",
        "forgetting rate f",
        fmt="{:.0f}",
    )

    fig.colorbar(im, ax=axs[1], fraction=0.046)

    for forgetting, subset_group in subset.groupby("f"):
        axs[2].plot(
            subset_group.g0,
            subset_group.t_steady,
            marker="o",
            ms=3,
            label=f"f={forgetting:g}",
        )

    axs[2].set_xlabel("initial pool G₀")
    axs[2].set_ylabel("change-point turn")

    axs[2].legend(
        frameon=False,
        fontsize=6,
        ncol=2,
    )

    axs[2].set_title(
        f"G₀ vs change point "
        f"(Spearman ρ={rho_g.statistic:.2f})"
    )

    fig.suptitle(
        "Exp. 3 - exploration incentive "
        "(cf. the paper's G₀ / forgetting-rate analysis)"
    )

    save_fig(fig, "exp3_exploration_incentive")

    manifest(
        "exploration_incentive",
        dict(
            g0s=g0s.tolist(),
            fs=forgetting_rates,
            n_turns=N_TURNS,
        ),
    )

    return df, rho_g, rho_f


# ------------------------------------------------------------------
# Experiment 4: Combined mechanisms
# ------------------------------------------------------------------

def exp4():
    alphas = [
        0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0
    ]

    scales = [
        0.4, 0.6, 0.8, 1.0, 1.25, 1.5, 1.8, 2.2
    ]

    base_mu = BASE_THETA[3:6]

    ref_alpha = 0.8
    ref_scale = 1.25

    th = BASE_THETA.copy()
    th[0] = ref_alpha
    th[3:6] = np.clip(
        base_mu * ref_scale,
        0.02,
        0.6,
    )

    ref_tr, _ = run_theta(th)
    ref_vec = summary_vector(ref_tr)

    rows = []

    for alpha in alphas:
        for scale in scales:
            th = BASE_THETA.copy()
            th[0] = alpha
            th[3:6] = np.clip(
                base_mu * scale,
                0.02,
                0.6,
            )

            tr, s = run_theta(th)

            rows.append(
                dict(
                    alpha=alpha,
                    mu_scale=scale,
                    pheno=classify_phenotype(tr),
                    n_bouts=s["n_bouts"],
                    dist_to_ref=float(
                        np.abs(
                            summary_vector(tr) - ref_vec
                        ).mean()
                    ),
                    t_confident=s["t_confident"],
                )
            )

    df = pd.DataFrame(rows)

    df.to_csv(
        results_dir("combined_mechanisms") / "alpha_x_prior.csv",
        index=False,
    )

    codes = {
        "avoidant": 0,
        "timid": 1,
        "intermediate": 2,
        "brave": 3,
    }

    phenotype_values = (
        df.assign(c=df.pheno.map(codes))
        .pivot(
            index="alpha",
            columns="mu_scale",
            values="c",
        )
        .values
    )

    distances = (
        df.pivot(
            index="alpha",
            columns="mu_scale",
            values="dist_to_ref",
        )
        .values
    )

    fig, axs = plt.subplots(
        1,
        2,
        figsize=(11, 4.0),
        layout="constrained",
    )

    from matplotlib.colors import ListedColormap

    axs[0].imshow(
        phenotype_values,
        origin="lower",
        aspect="auto",
        cmap=ListedColormap(
            [PHENO_COLORS[k] for k in codes]
        ),
        vmin=-0.5,
        vmax=3.5,
    )

    axs[0].set_xticks(
        range(len(scales)),
        [f"{scale:g}" for scale in scales],
    )

    axs[0].set_yticks(
        range(len(alphas)),
        [f"{alpha:g}" for alpha in alphas],
    )

    axs[0].set_xlabel(
        "prior hazard scale (× base means)"
    )

    axs[0].set_ylabel("α")
    axs[0].set_title("phenotype")

    for name, color in PHENO_COLORS.items():
        axs[0].scatter(
            [],
            [],
            marker="s",
            color=color,
            label=name,
        )

    axs[0].legend(
        frameon=False,
        fontsize=7,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=4,
    )

    im = heat(
        axs[1],
        distances,
        scales,
        alphas,
        "behavioural distance to reference (★)",
        "prior hazard scale (× base means)",
        "α",
        cmap="magma_r",
        fmt="{:.2f}",
    )

    axs[1].scatter(
        [scales.index(ref_scale)],
        [alphas.index(ref_alpha)],
        marker="*",
        s=160,
        color="cyan",
        edgecolor="k",
    )

    fig.colorbar(im, ax=axs[1], fraction=0.046)

    fig.suptitle(
        "Exp. 4 - risk level × hazard-prior pessimism: "
        "different settings, similar behaviour"
    )

    save_fig(fig, "exp4_combined_mechanisms")

    manifest(
        "combined_mechanisms",
        dict(
            alphas=alphas,
            scales=scales,
            reference=dict(
                alpha=ref_alpha,
                scale=ref_scale,
            ),
        ),
    )

    return df


# ------------------------------------------------------------------
# Reference phenotype figure
# ------------------------------------------------------------------

def phenotype_figure():
    fig, axs = plt.subplots(
        len(REFERENCE_AGENTS),
        1,
        figsize=(10, 1.1 * len(REFERENCE_AGENTS) + 1.2),
        sharex=True,
        layout="constrained",
    )

    for ax, (name, agent) in zip(
        axs,
        REFERENCE_AGENTS.items(),
    ):
        tr, stats_summary = run_agent(agent)

        for loc, color in (
            (CAU, "#66a61e"),
            (CON, "#1f78b4"),
        ):
            xs = np.flatnonzero(tr.locs == loc)

            ax.scatter(
                xs,
                np.zeros(xs.size),
                marker="|",
                s=420,
                color=color,
            )

        ax2 = ax.twinx()

        ax2.plot(
            tr.pools,
            color="k",
            lw=0.8,
            alpha=0.6,
        )

        ax2.set_yticks([])
        ax2.spines["right"].set_visible(False)

        ax.set_yticks([])
        ax.set_ylabel(
            name,
            rotation=0,
            ha="right",
            va="center",
            fontsize=8,
        )

        ax.set_title(
            f"{classify_phenotype(tr)}: "
            f"{int(stats_summary['n_bouts'])} bouts",
            fontsize=7,
            loc="right",
            pad=1,
        )

    axs[-1].set_xlabel(
        "turn (black line: exploration pool G)"
    )

    fig.suptitle(
        "Reference agents: cautious (green) and "
        "confident (blue) time at the object"
    )

    save_fig(fig, "fig_reference_phenotypes")


if __name__ == "__main__":
    phenotype_figure()

    d1 = exp1()
    d2 = exp2()
    d3, rg, rf = exp3()
    d4 = exp4()

    print(
        f"exp3 G0 vs change point: rho={rg.statistic:.2f} "
        f"p={rg.pvalue:.3g} | "
        f"f vs nest dwell: rho={rf.statistic:.2f} "
        f"p={rf.pvalue:.3g}"
    )

    print(
        d1.pheno.value_counts().to_dict(),
        d2.pheno.value_counts().to_dict(),
        d4.pheno.value_counts().to_dict(),
    )
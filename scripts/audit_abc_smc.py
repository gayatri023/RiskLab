# ruff: noqa: E501, E702
"""Audit of the v0.1.0 ABC-SMC implementation (frozen in docs/audits/legacy_abc_smc_v0.py.txt).

Two defects are measured:
  A. Rejected particles relabelled as accepted ("top-up") -> populations violating
     distance <= epsilon, found by checking the saved recovery posteriors.
  B. Truncated proposal weighted with an untruncated kernel -> biased posterior near a prior
     boundary, found on a 1-D problem with a known analytic posterior.
"""
from __future__ import annotations

import glob
import json
import sys
import types
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]


def load_legacy():
    mod = types.ModuleType("legacy_abc")
    sys.modules["legacy_abc"] = mod
    exec(compile((ROOT / "docs/audits/legacy_abc_smc_v0.py.txt").read_text(), "legacy", "exec"), mod.__dict__)
    return mod


def audit_saved_results():
    out = {}
    for tag in ("clean", "noisy"):
        files = sorted(glob.glob(str(ROOT / "results" / f"parameter_recovery_{tag}" / "agent_*.npz")))
        n_agents = len(files); bad_agents = 0; bad_particles = 0; total = 0; worst = 0.0
        for f in files:
            d = np.load(f)
            eps = float(d["epsilons"][-1])
            viol = int((d["distances"] > eps + 1e-12).sum())
            bad_particles += viol; total += len(d["distances"]); bad_agents += int(viol > 0)
            worst = max(worst, float(d["distances"].max() - eps))
        out[tag] = dict(agents=n_agents, agents_with_invalid_final_population=bad_agents,
                        invalid_particles=bad_particles, particles=total, worst_excess=worst)
    return out


def audit_boundary_bias(seeds=range(6), n=1500, pops=8, sigma=0.25, y0=1.0, eps=0.04):
    leg = load_legacy()
    post = stats.truncnorm((0 - y0) / sigma, (1 - y0) / sigma, loc=y0, scale=sigma)
    truth = dict(mean=float(post.mean()), sd=float(post.std()))

    def sim(theta, rng):
        return np.array([theta[0] + sigma * rng.standard_normal()])

    dist = lambda a, b: float(abs(a[0] - b[0]))  # noqa: E731
    means, sds = [], []
    for s in seeds:
        res = leg.abc_smc(sim, np.array([y0]), np.array([0.0]), np.array([1.0]), dist, n_particles=n,
                          n_populations=pops, min_epsilon=eps, max_sim_per_population=400 * n, seed=s)
        P = res.posterior
        means.append(float(P.mean()[0])); sds.append(float(np.sqrt(P.cov()[0, 0])))
    return dict(analytic=truth, legacy_mean_over_seeds=float(np.mean(means)), legacy_mean_sd_over_seeds=float(np.std(means)),
                legacy_posterior_sd=float(np.mean(sds)), n_particles=n, populations=pops, min_epsilon=eps)


def audit_corner_4d(seeds=range(4), n=800, pops=5, sigma=0.25, eps=0.14):
    """4-D flat prior on [0,1]^4, posterior piled in the corner (y0 = 1).  Both samplers target the
    same ABC posterior (same statistics, distance, epsilon floor), so their difference isolates the
    weighting/truncation handling."""
    from risklab.fitting import abc_smc as new
    leg = load_legacy()
    d = 4
    lo, hi, y0 = np.zeros(d), np.ones(d), np.ones(d)

    def sim(theta, rng):
        return theta + sigma * rng.standard_normal(d)

    dist = lambda a, b: float(np.abs(a - b).mean())  # noqa: E731
    rows = {"legacy": [], "new": []}
    for s in seeds:
        r = leg.abc_smc(sim, y0, lo, hi, dist, n_particles=n, n_populations=pops, min_epsilon=eps,
                        max_sim_per_population=300 * n, seed=s)
        rows["legacy"].append(r.posterior.mean())
        r2 = new.abc_smc(sim, y0, lo, hi, dist, n_particles=n, n_populations=pops, min_epsilon=eps,
                         max_sim_per_population=300 * n, seed=s)
        assert r2.is_complete
        rows["new"].append(r2.posterior.mean())
    out = {k: np.mean(v, axis=0).round(4).tolist() for k, v in rows.items()}
    out["analytic_marginal_mean_exact_posterior"] = float(stats.truncnorm((0 - 1) / sigma, 0, loc=1, scale=sigma).mean())
    out["mean_abs_difference_legacy_vs_new"] = float(np.abs(np.mean(rows["legacy"], 0) - np.mean(rows["new"], 0)).mean())
    return out


if __name__ == "__main__":
    report = dict(saved_results=audit_saved_results(), boundary_bias=audit_boundary_bias(), corner_4d=audit_corner_4d())
    (ROOT / "docs/audits/abc_smc_audit_v0.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

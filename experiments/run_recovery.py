"""Experiment 5: parameter recovery with ABC-SMC on synthetic agents (resumable).

For each of K synthetic agents drawn from the prior (rejecting agents that never approach
the object, which carry no information about hazard/risk parameters):
  1. simulate the agent -> 7 behavioural summary statistics (optionally + Gaussian noise);
  2. run ABC-SMC from the uniform prior over all nine parameters;
  3. store posterior particles; later scripts compute recovery metrics.

Usage:  python run_recovery.py --k 10 --noise 0.0 --tag clean
"""
from __future__ import annotations

import argparse
import time

import numpy as np
from common import DEFAULT_TASK, N_TURNS, manifest, results_dir

from risklab import simulate
from risklab.fitting.abc_smc import abc_smc, normalised_l1
from risklab.fitting.parameters import DEFAULT_LOWER, DEFAULT_UPPER, PARAM_NAMES, vector_to_agent
from risklab.fitting.summary_stats import summarise, summary_vector


def sim_stats(theta, rng=None):
    return summary_vector(simulate(DEFAULT_TASK, vector_to_agent(theta), n_turns=N_TURNS))


def draw_targets(k, seed):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < k:
        th = rng.uniform(DEFAULT_LOWER, DEFAULT_UPPER)
        tr = simulate(DEFAULT_TASK, vector_to_agent(th), n_turns=N_TURNS)
        if summarise(tr)["n_bouts"] >= 4:
            out.append(th)
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--tag", default="clean")
    ap.add_argument("--particles", type=int, default=60)
    ap.add_argument("--pops", type=int, default=5)
    ap.add_argument("--cap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    out = results_dir(f"parameter_recovery_{a.tag}")
    targets = draw_targets(a.k, a.seed)
    np.save(out / "true_theta.npy", targets)
    manifest(f"parameter_recovery_{a.tag}", dict(vars(a), param_names=PARAM_NAMES, lower=DEFAULT_LOWER.tolist(),
                                                  upper=DEFAULT_UPPER.tolist(), distance="mean abs diff of 7 normalised stats"), seed=a.seed)
    for i, th in enumerate(targets):
        f = out / f"agent_{i:02d}.npz"
        if f.exists():
            continue
        obs = sim_stats(th)
        if a.noise > 0:
            obs = np.clip(obs + np.random.default_rng(a.seed + 100 + i).normal(0, a.noise, obs.size), 0, 1)
        t0 = time.time()
        res = abc_smc(sim_stats, obs, DEFAULT_LOWER, DEFAULT_UPPER, normalised_l1(), n_particles=a.particles,
                      n_populations=a.pops, max_sim_per_population=a.cap, seed=a.seed + i)
        P = res.posterior  # last COMPLETED population; only a posterior if res.is_complete
        inc = res.incomplete
        np.savez(f, true=th, theta=P.theta, weights=P.weights, distances=P.distances, observed=obs,
                 epsilons=np.array(res.history["epsilon"]), n_sims=res.total_simulations, runtime=time.time() - t0,
                 complete=res.is_complete, termination_reason=res.termination_reason,
                 n_populations_completed=len(res.populations), n_populations_requested=a.pops,
                 incomplete_accepted=(inc.n_accepted if inc else -1),
                 acceptance_rates=np.array(res.history["acceptance_rate"]), ess_history=np.array(res.history["ess"]),
                 ess_final=P.ess, acceptance_final=P.acceptance_rate,
                 all_theta=np.array([p.theta for p in res.populations]), all_w=np.array([p.weights for p in res.populations]))
        print(f"[{a.tag}] agent {i}: complete={res.is_complete} ({res.termination_reason}) "
              f"pops={len(res.populations)}/{a.pops} sims={res.total_simulations} {time.time() - t0:.0f}s "
              f"final eps={P.epsilon:.4f} ESS={P.ess:.1f}", flush=True)


if __name__ == "__main__":
    main()

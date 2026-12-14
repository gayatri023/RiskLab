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
import platform
import time
from pathlib import Path

import numpy as np
import scipy
from common import DEFAULT_TASK, N_TURNS, manifest, results_dir
from recovery_cache import (
    CACHE_SCHEMA_VERSION,
    canonical_metadata,
    inspect_cache,
    quarantine_file,
    save_npy_atomic,
    save_npz_atomic,
    source_fingerprint,
)

from risklab import __version__, simulate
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
    if (
        a.k < 1
        or not np.isfinite(a.noise)
        or a.noise < 0
        or a.particles < 5
        or a.pops < 1
        or a.cap < 1
        or a.seed < 0
    ):
        ap.error("k, particles, pops and cap must be positive; seed/noise must be finite and non-negative")
    if not a.tag or Path(a.tag).name != a.tag or a.tag in {".", ".."}:
        ap.error("tag must be a simple folder name without path separators")

    out = results_dir(f"parameter_recovery_{a.tag}")
    targets = draw_targets(a.k, a.seed)
    source_hash = source_fingerprint(Path(__file__).resolve().parents[1])

    run_config = {
        **vars(a),
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "n_turns": N_TURNS,
        "task": DEFAULT_TASK.to_dict(),
        "param_names": list(PARAM_NAMES),
        "lower": DEFAULT_LOWER.tolist(),
        "upper": DEFAULT_UPPER.tolist(),
        "distance": "normalised_l1",
        "risklab_version": __version__,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "source_fingerprint": source_hash,
    }
    manifest(
        f"parameter_recovery_{a.tag}",
        run_config,
        seed=a.seed,
        extra={"cache_schema_version": CACHE_SCHEMA_VERSION, "source_fingerprint": source_hash},
    )

    target_path = out / "true_theta.npy"
    if target_path.exists():
        try:
            old_targets = np.load(target_path, allow_pickle=False)
        except (OSError, EOFError, ValueError):
            old_targets = None
        if old_targets is None or not np.array_equal(old_targets, targets):
            archived = quarantine_file(target_path, out)
            print(f"Archived previous target array: {archived}", flush=True)
    save_npy_atomic(target_path, targets)

    # The analysis script scans agent_*.npz. Move files outside the requested K out of
    # that top-level glob so an older, larger run cannot silently add extra agents.
    expected_names = {f"agent_{index:02d}.npz" for index in range(a.k)}
    for existing in sorted(out.glob("agent_*.npz")):
        if existing.name not in expected_names:
            archived = quarantine_file(existing, out)
            print(f"Archived out-of-range recovery result: {archived}", flush=True)

    for i, th in enumerate(targets):
        f = out / f"agent_{i:02d}.npz"
        obs = sim_stats(th)
        if a.noise > 0:
            obs = np.clip(obs + np.random.default_rng(a.seed + 100 + i).normal(0, a.noise, obs.size), 0, 1)

        cache_metadata = {
            "cache_schema_version": CACHE_SCHEMA_VERSION,
            "agent_index": i,
            "run": run_config,
            "target_theta": th.tolist(),
            "observed": obs.tolist(),
        }
        is_valid, reason = inspect_cache(f, cache_metadata)
        if is_valid:
            print(f"[{a.tag}] agent {i}: cache hit — {reason}", flush=True)
            continue
        if f.exists():
            archived = quarantine_file(f, out)
            print(f"[{a.tag}] agent {i}: cache miss — {reason}; archived {archived.name}", flush=True)

        t0 = time.time()
        res = abc_smc(
            sim_stats,
            obs,
            DEFAULT_LOWER,
            DEFAULT_UPPER,
            normalised_l1(),
            n_particles=a.particles,
            n_populations=a.pops,
            max_sim_per_population=a.cap,
            seed=a.seed + i,
        )
        posterior = res.posterior  # last COMPLETED population; only a posterior if res.is_complete
        incomplete = res.incomplete
        save_npz_atomic(
            f,
            true=th,
            theta=posterior.theta,
            weights=posterior.weights,
            distances=posterior.distances,
            observed=obs,
            epsilons=np.array(res.history["epsilon"]),
            n_sims=res.total_simulations,
            runtime=time.time() - t0,
            complete=res.is_complete,
            termination_reason=res.termination_reason,
            n_populations_completed=len(res.populations),
            n_populations_requested=a.pops,
            incomplete_accepted=(incomplete.n_accepted if incomplete else -1),
            acceptance_rates=np.array(res.history["acceptance_rate"]),
            ess_history=np.array(res.history["ess"]),
            ess_final=posterior.ess,
            acceptance_final=posterior.acceptance_rate,
            all_theta=np.array([population.theta for population in res.populations]),
            all_w=np.array([population.weights for population in res.populations]),
            cache_metadata=np.asarray(canonical_metadata(cache_metadata)),
        )
        print(
            f"[{a.tag}] agent {i}: complete={res.is_complete} ({res.termination_reason}) "
            f"pops={len(res.populations)}/{a.pops} sims={res.total_simulations} "
            f"{time.time() - t0:.0f}s final eps={posterior.epsilon:.4f} ESS={posterior.ess:.1f}",
            flush=True,
        )


if __name__ == "__main__":
    main()

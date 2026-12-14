"""Explore which strict behavioural phenotypes the current model can generate.

Example (from the repository root):
    python experiments/run_phase_coverage.py --samples 128 --turns 300

This is a deterministic synthetic model-coverage experiment (no predator / no true_theta).
It is NOT an ABC-SMC prior, posterior, parameter fit, or reproduction of animal data.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

import risklab
from risklab.config import TaskParams
from risklab.environment.exploration import CAU, CON, NEST
from risklab.fitting.parameters import (
    DEFAULT_LOWER,
    DEFAULT_UPPER,
    PARAM_NAMES,
    vector_to_agent,
)
from risklab.fitting.phase_coverage import (
    classify_model_trajectory,
    latin_hypercube_parameter_design,
)
from risklab.simulation.runner import simulate

OUTCOME_ORDER = (
    "brave",
    "intermediate",
    "timid",
    "avoidant",
    "phase_incomplete",
)


def run_phase_coverage(
    *,
    n_samples: int = 128,
    n_turns: int = 300,
    seed: int = 20261214,
    horizon: int = 6,
    gamma: float = 0.95,
    output_dir: str | Path = "results/phase_coverage",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run and save a reproducible parameter-space coverage experiment."""
    if isinstance(n_turns, bool) or not isinstance(n_turns, int) or n_turns <= 0:
        raise ValueError("n_turns must be a positive integer")
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon <= 0:
        raise ValueError("horizon must be a positive integer")
    if not np.isfinite(gamma) or not (0.0 < gamma <= 1.0):
        raise ValueError("gamma must be finite and in (0, 1]")

    design = latin_hypercube_parameter_design(n_samples, seed=seed)
    task = TaskParams()
    rows: list[dict[str, object]] = []

    for sample_id, theta in enumerate(design):
        # vector_to_agent validates the parameter vector and maps flexibility to Beta std.
        agent = vector_to_agent(theta)
        trajectory = simulate(
            task,
            agent,
            n_turns=n_turns,
            horizon=horizon,
            gamma=gamma,
            true_theta=None,
            seed=None,
        )
        classification = classify_model_trajectory(trajectory)
        executed_locs = trajectory.locs[: trajectory.n_steps_executed]

        row: dict[str, object] = {
            "sample_id": sample_id,
            "outcome": classification.outcome,
            "representable": classification.representable,
            "failure_reason": classification.reason,
            "n_steps_executed": trajectory.n_steps_executed,
            "cautious_turns": int(np.count_nonzero(executed_locs == CAU)),
            "confident_turns": int(np.count_nonzero(executed_locs == CON)),
            "nest_turns": int(np.count_nonzero(executed_locs == NEST)),
            "detections": trajectory.detections,
            "died": trajectory.died,
            "root_value": float(trajectory.root_value),
            "cumulative_reward": float(trajectory.cumulative_reward),
            "hazard_std_2": agent.hazard_stds[0],
            "hazard_std_3": agent.hazard_stds[1],
            "hazard_std_4": agent.hazard_stds[2],
        }
        row.update(
            {name: float(value) for name, value in zip(PARAM_NAMES, theta, strict=True)}
        )
        if classification.summary is not None:
            row.update(
                {
                    name: float(value)
                    for name, value in zip(
                        classification.summary.statistic_names,
                        classification.summary.to_numpy(),
                        strict=True,
                    )
                }
            )
        rows.append(row)

        if (sample_id + 1) % 16 == 0 or sample_id + 1 == n_samples:
            print(f"Completed {sample_id + 1}/{n_samples} parameter combinations")

    results = pd.DataFrame(rows)
    counts = results["outcome"].value_counts().reindex(OUTCOME_ORDER, fill_value=0)
    summary = pd.DataFrame(
        {
            "outcome": OUTCOME_ORDER,
            "count": [int(counts[name]) for name in OUTCOME_ORDER],
            "proportion": [float(counts[name] / n_samples) for name in OUTCOME_ORDER],
        }
    )

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    results.to_csv(destination / "phase_coverage.csv", index=False)
    summary.to_csv(destination / "outcome_summary.csv", index=False)

    manifest = {
        "experiment": "phase_coverage",
        "purpose": "exploratory synthetic phenotype coverage; not ABC-SMC inference",
        "sampling": "scrambled Latin hypercube over current RiskLab DEFAULT_LOWER/DEFAULT_UPPER",
        "parameter_names": list(PARAM_NAMES),
        "lower_bounds": DEFAULT_LOWER.tolist(),
        "upper_bounds": DEFAULT_UPPER.tolist(),
        "sampling_seed": int(seed),
        "n_samples": int(n_samples),
        "n_turns": int(n_turns),
        "planning_horizon": int(horizon),
        "gamma": float(gamma),
        "task_params": task.to_dict(),
        "world": "deterministic model rollout with true_theta=None; no predator observations",
        "software": {
            "risklab": risklab.__version__,
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "platform": platform.platform(),
        },
    }
    (destination / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    print("\nOutcome counts:")
    print(summary.to_string(index=False))
    print(f"\nSaved results to: {destination.resolve()}")
    return results, summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--turns", type=int, default=300)
    parser.add_argument("--seed", type=int, default=20261214)
    parser.add_argument("--horizon", type=int, default=6)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--output-dir", default="results/phase_coverage")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_phase_coverage(
        n_samples=args.samples,
        n_turns=args.turns,
        seed=args.seed,
        horizon=args.horizon,
        gamma=args.gamma,
        output_dir=args.output_dir,
    )

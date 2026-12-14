"""Verify that no-predator RiskLab rollouts are invariant to the RNG seed.

The default paper-style environment has ``true_theta=None``: there is no real
predator, so the trajectory should be deterministic for fixed task, agent and
planner settings. This script checks that contract. It does not estimate
stochastic phenotype probabilities and therefore does not calculate confidence
intervals.

Run from the repository root:
    python experiments/run_seed_invariance.py --seed-checks 3
"""
from __future__ import annotations

import argparse
import hashlib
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
from risklab.fitting.parameters import PARAM_NAMES, vector_to_agent
from risklab.fitting.phase_coverage import classify_model_trajectory
from risklab.simulation.runner import Trajectory, simulate

ROOT = Path(__file__).resolve().parents[1]
PHENOTYPE_ORDER = ("brave", "intermediate", "timid")


def load_selected_configurations(source_csv: str | Path) -> pd.DataFrame:
    """Load complete parameter vectors that had a strict phenotype label."""
    source_path = Path(source_csv)
    if not source_path.is_absolute():
        source_path = ROOT / source_path
    if not source_path.is_file():
        raise FileNotFoundError(
            f"Source phase-coverage CSV not found: {source_path}. "
            "Run experiments/run_phase_coverage.py first."
        )

    source = pd.read_csv(source_path)
    required = {"sample_id", "outcome", *PARAM_NAMES}
    missing = required.difference(source.columns)
    if missing:
        raise ValueError("Source CSV is missing columns: " + ", ".join(sorted(missing)))

    selected = source.loc[source["outcome"].isin(PHENOTYPE_ORDER)].copy()
    if selected.empty:
        raise ValueError("Source CSV has no brave, intermediate or timid configurations")
    if selected["sample_id"].duplicated().any():
        raise ValueError("Source CSV contains duplicate sample_id values")

    selected["sample_id"] = pd.to_numeric(selected["sample_id"], errors="raise").astype(int)
    for name in PARAM_NAMES:
        selected[name] = pd.to_numeric(selected[name], errors="raise")
    matrix = selected.loc[:, PARAM_NAMES].to_numpy(dtype=float)
    if not np.all(np.isfinite(matrix)):
        raise ValueError("Source CSV contains non-finite parameter values")
    return selected.sort_values("sample_id").reset_index(drop=True)


def make_seed(base_seed: int, sample_id: int, check_index: int) -> int:
    """Generate stable, independent-looking seeds for reproducibility checks."""
    seq = np.random.SeedSequence([int(base_seed), int(sample_id), int(check_index)])
    return int(seq.generate_state(1, dtype=np.uint32)[0])


def trajectory_signature(trajectory: Trajectory) -> str:
    """Hash every trajectory field that should be seed-invariant in a no-predator run."""
    digest = hashlib.sha256()
    for array in (
        trajectory.locs,
        trajectory.taus,
        trajectory.pools,
        trajectory.actions,
        trajectory.rewards,
    ):
        contiguous = np.ascontiguousarray(array)
        digest.update(str(contiguous.dtype).encode("utf-8"))
        digest.update(np.asarray(contiguous.shape, dtype=np.int64).tobytes())
        digest.update(contiguous.tobytes())

    scalars = {
        "detections": trajectory.detections,
        "died": trajectory.died,
        "final_belief_counts": trajectory.final_belief_counts,
        "root_value": trajectory.root_value,
        "planner_nodes": trajectory.planner_nodes,
        "n_steps_executed": trajectory.n_steps_executed,
        "termination_reason": trajectory.termination_reason,
    }
    digest.update(json.dumps(scalars, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    return digest.hexdigest()


def run_seed_invariance(
    *,
    source_csv: str | Path = "results/phase_coverage/phase_coverage.csv",
    seed_checks: int = 3,
    n_turns: int = 300,
    seed: int = 20261214,
    horizon: int = 6,
    gamma: float = 0.95,
    output_dir: str | Path = "results/seed_invariance",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Repeat chosen configurations and assert identical no-predator trajectories."""
    for name, value in (("seed_checks", seed_checks), ("n_turns", n_turns), ("horizon", horizon)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if seed_checks < 2:
        raise ValueError("seed_checks must be at least 2 to compare distinct seeds")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if not np.isfinite(gamma) or not (0.0 < gamma <= 1.0):
        raise ValueError("gamma must be finite and in (0, 1]")

    source_path = Path(source_csv)
    if not source_path.is_absolute():
        source_path = ROOT / source_path
    source_path = source_path.resolve()
    selected = load_selected_configurations(source_path)
    task = TaskParams()
    rows: list[dict[str, object]] = []
    summaries: list[dict[str, object]] = []

    total = len(selected) * seed_checks
    completed = 0
    for _, source_row in selected.iterrows():
        sample_id = int(source_row["sample_id"])
        target_phenotype = str(source_row["outcome"])
        theta = source_row.loc[list(PARAM_NAMES)].to_numpy(dtype=float)
        agent = vector_to_agent(theta)
        reference_signature: str | None = None
        signatures: set[str] = set()
        outcomes: set[str] = set()
        matching_target = True

        for check_index in range(seed_checks):
            rollout_seed = make_seed(int(seed), sample_id, check_index)
            trajectory = simulate(
                task,
                agent,
                n_turns=n_turns,
                horizon=horizon,
                gamma=gamma,
                true_theta=None,
                seed=rollout_seed,
            )
            signature = trajectory_signature(trajectory)
            classification = classify_model_trajectory(trajectory)
            same_as_reference = (
                True if reference_signature is None else signature == reference_signature
            )
            if reference_signature is None:
                reference_signature = signature
            signatures.add(signature)
            outcomes.add(classification.outcome)
            matches_target = classification.outcome == target_phenotype
            matching_target = matching_target and matches_target

            executed_locs = trajectory.locs[: trajectory.n_steps_executed]
            row: dict[str, object] = {
                "sample_id": sample_id,
                "target_phenotype": target_phenotype,
                "check_index": check_index,
                "rollout_seed": rollout_seed,
                "outcome": classification.outcome,
                "matches_source_phenotype": matches_target,
                "same_trajectory_as_first_seed": same_as_reference,
                "trajectory_signature": signature,
                "n_steps_executed": trajectory.n_steps_executed,
                "cautious_turns": int(np.count_nonzero(executed_locs == CAU)),
                "confident_turns": int(np.count_nonzero(executed_locs == CON)),
                "nest_turns": int(np.count_nonzero(executed_locs == NEST)),
                "detections": trajectory.detections,
                "died": trajectory.died,
                "root_value": float(trajectory.root_value),
                "cumulative_reward": float(trajectory.cumulative_reward),
            }
            row.update({name: float(value) for name, value in zip(PARAM_NAMES, theta, strict=True)})
            rows.append(row)
            completed += 1
            if completed % 10 == 0 or completed == total:
                print(f"Completed {completed}/{total} deterministic checks")

        summaries.append(
            {
                "sample_id": sample_id,
                "target_phenotype": target_phenotype,
                "n_seed_checks": seed_checks,
                "n_unique_trajectory_signatures": len(signatures),
                "n_unique_outcomes": len(outcomes),
                "all_trajectories_identical": len(signatures) == 1,
                "all_classifications_identical": len(outcomes) == 1,
                "source_phenotype_reproduced": matching_target,
                **{name: float(value) for name, value in zip(PARAM_NAMES, theta, strict=True)},
            }
        )

    results = pd.DataFrame(rows)
    summary = pd.DataFrame(summaries)
    destination = Path(output_dir)
    if not destination.is_absolute():
        destination = ROOT / destination
    destination.mkdir(parents=True, exist_ok=True)
    results.to_csv(destination / "seed_checks.csv", index=False)
    summary.to_csv(destination / "configuration_summary.csv", index=False)

    manifest = {
        "experiment": "seed_invariance",
        "purpose": "verify deterministic trajectory invariance in the no-predator environment",
        "world": "true_theta=None; no real predator; RNG seed is expected to be irrelevant",
        "interpretation_limit": (
            "These are reproducibility checks, not independent stochastic trials, phenotype rates, "
            "confidence intervals, animal data or empirical estimates."
        ),
        "source_csv": str(source_path),
        "selected_sample_ids": [int(value) for value in selected["sample_id"].tolist()],
        "parameter_names": list(PARAM_NAMES),
        "base_seed": int(seed),
        "seed_generation": "NumPy SeedSequence(base_seed, sample_id, check_index)",
        "n_configurations": int(len(selected)),
        "seed_checks_per_configuration": int(seed_checks),
        "n_turns": int(n_turns),
        "planning_horizon": int(horizon),
        "gamma": float(gamma),
        "task_params": task.to_dict(),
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
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )

    print("\nSeed-invariance summary:")
    print(
        summary[[
            "sample_id",
            "target_phenotype",
            "n_seed_checks",
            "n_unique_trajectory_signatures",
            "all_trajectories_identical",
            "source_phenotype_reproduced",
        ]].to_string(index=False)
    )
    print(f"\nSaved reproducibility checks to: {destination.resolve()}")
    return results, summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-csv", default="results/phase_coverage/phase_coverage.csv")
    parser.add_argument("--seed-checks", type=int, default=3)
    parser.add_argument("--turns", type=int, default=300)
    parser.add_argument("--seed", type=int, default=20261214)
    parser.add_argument("--horizon", type=int, default=6)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--output-dir", default="results/seed_invariance")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_seed_invariance(
        source_csv=args.source_csv,
        seed_checks=args.seed_checks,
        n_turns=args.turns,
        seed=args.seed,
        horizon=args.horizon,
        gamma=args.gamma,
        output_dir=args.output_dir,
    )

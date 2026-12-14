"""Deprecated: the former seed-robustness analysis was statistically invalid.

The former script ran ``simulate(..., true_theta=None)`` repeatedly. In that
world the trajectory is deterministic and the RNG seed is irrelevant, so its
Wilson intervals did not estimate stochastic uncertainty. Use
``experiments/run_seed_invariance.py`` to verify the deterministic contract.
For a stochastic stress test, add an explicitly specified ``true_theta`` world
as a separate experiment and label it as a RiskLab extension, not the paper's
no-predator experiment.
"""
from __future__ import annotations


def main() -> None:
    raise SystemExit(
        "This analysis has been retired: true_theta=None produces deterministic "
        "trajectories, so its seed-based Wilson intervals were invalid. Run "
        "'python experiments/run_seed_invariance.py' for the correct check. "
        "The old CSVs must not be interpreted as stochastic robustness evidence."
    )


if __name__ == "__main__":
    main()

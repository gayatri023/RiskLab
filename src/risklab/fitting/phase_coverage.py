
"""Strict phenotype classification and reproducible parameter-space designs.

This module supports an exploratory *coverage audit*. It does not define a prior for
ABC-SMC and does not estimate animal parameters. Samples are drawn from the current
RiskLab nine-dimensional parameter box using a scrambled Latin-hypercube design.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.stats import qmc

from risklab.fitting.parameters import DEFAULT_LOWER, DEFAULT_UPPER, PARAM_NAMES
from risklab.fitting.phenotype_stats import PhenotypeSummary
from risklab.fitting.trajectory_stats import (
    UnrepresentableTrajectorySummary,
    summarise_model_trajectory,
)

N_PARAMS = len(PARAM_NAMES)

CoverageLabel = Literal[
    "brave",
    "intermediate",
    "timid",
    "avoidant",
    "phase_incomplete",
]


@dataclass(frozen=True)
class PhaseCoverageClassification:
    """Strict summary-extraction result for one simulated model trajectory."""

    outcome: CoverageLabel
    representable: bool
    reason: str = ""
    summary: PhenotypeSummary | None = None


def latin_hypercube_parameter_design(
    n_samples: int,
    *,
    seed: int = 20261214,
    lower: np.ndarray | None = None,
    upper: np.ndarray | None = None,
) -> np.ndarray:
    """Create a reproducible Latin-hypercube design over the current parameter box.

    The nine coordinates follow ``PARAM_NAMES`` in ``fitting.parameters``. In
    particular, the last three coordinates are the project's flexibility
    re-parameterisation, not standard deviations and not the paper's published prior.
    This design is for model-coverage diagnosis only.
    """
    if isinstance(n_samples, bool) or not isinstance(n_samples, (int, np.integer)):
        raise TypeError("n_samples must be an integer")

    if n_samples <= 0:
        raise ValueError("n_samples must be positive")

    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError("seed must be an integer")

    if seed < 0:
        raise ValueError("seed must be non-negative")

    lo = np.asarray(
        DEFAULT_LOWER if lower is None else lower,
        dtype=float,
    )
    hi = np.asarray(
        DEFAULT_UPPER if upper is None else upper,
        dtype=float,
    )

    if lo.shape != (N_PARAMS,) or hi.shape != (N_PARAMS,):
        raise ValueError(
            f"lower and upper must both have shape ({N_PARAMS},)"
        )

    if not np.all(np.isfinite(lo)) or not np.all(np.isfinite(hi)):
        raise ValueError("parameter bounds must be finite")

    if np.any(lo >= hi):
        raise ValueError(
            "each lower bound must be smaller than its upper bound"
        )

    sampler = qmc.LatinHypercube(
        d=N_PARAMS,
        seed=int(seed),
        scramble=True,
    )

    unit_design = sampler.random(n=int(n_samples))

    return qmc.scale(unit_design, lo, hi)


def classify_model_trajectory(
    trajectory: object,
) -> PhaseCoverageClassification:
    """Classify a trajectory only when strict phenotype statistics are available.

    Avoidant runs are separated from other unrepresentable trajectories. A trajectory
    missing a required transition, completed bout, or phase frequency is labelled
    ``phase_incomplete``; it is never relabelled timid merely because it lacks confident
    bouts.
    """
    try:
        summary = summarise_model_trajectory(trajectory)

    except UnrepresentableTrajectorySummary as exc:
        reason = str(exc)

        if reason.startswith("trajectory is avoidant:"):
            return PhaseCoverageClassification(
                outcome="avoidant",
                representable=False,
                reason=reason,
            )

        return PhaseCoverageClassification(
            outcome="phase_incomplete",
            representable=False,
            reason=reason,
        )

    if summary.phenotype not in (
        "brave",
        "intermediate",
        "timid",
    ):
        raise RuntimeError(
            f"unexpected phenotype label: {summary.phenotype!r}"
        )

    return PhaseCoverageClassification(
        outcome=summary.phenotype,  # type: ignore[arg-type]
        representable=True,
        summary=summary,
    )

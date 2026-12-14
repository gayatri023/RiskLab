"""Phenotype-specific behavioural summaries for the Shen & Dayan (2025) model.

This module implements the *phase-summary contract* used by the paper's ABC fitting:

* brave: cautious -> confident-peak -> confident-steady (5 statistics)
* intermediate: cautious -> confident (4 statistics)
* timid: cautious-peak -> cautious-steady (4 statistics)

It deliberately does not fit box-car phase boundaries or classify an animal from raw
video/tracking data. Those are upstream data-processing tasks. The caller must supply
phase boundaries and phase-level bout duration/frequency observations obtained from a
validated preprocessing pipeline.

Paper reference: Shen & Dayan (2025), eLife 13:RP100366, Sec. 4.6.1-4.6.3,
Eqs. 20-23, https://doi.org/10.7554/eLife.100366.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np

Phenotype = Literal["brave", "intermediate", "timid"]

BRAVE_STAT_NAMES = (
    "t_cautious_to_confident_min",
    "t_peak_to_steady_min",
    "d_cautious_seconds",
    "d_confident_peak_seconds",
    "frequency_ratio_confident_peak_over_steady",
)

INTERMEDIATE_STAT_NAMES = (
    "t_cautious_to_confident_min",
    "d_cautious_seconds",
    "d_confident_seconds",
    "frequency_ratio_cautious_over_confident_clipped",
)

TIMID_STAT_NAMES = (
    "t_peak_to_steady_min",
    "d_cautious_peak_seconds",
    "d_cautious_steady_seconds",
    "frequency_ratio_cautious_peak_over_steady",
)

STAT_NAMES_BY_PHENOTYPE: Mapping[str, tuple[str, ...]] = {
    "brave": BRAVE_STAT_NAMES,
    "intermediate": INTERMEDIATE_STAT_NAMES,
    "timid": TIMID_STAT_NAMES,
}


@dataclass(frozen=True)
class PhaseMetrics:
    """Mean bout duration and mean bout frequency for one behavioural phase.

    ``mean_bout_duration_seconds`` is averaged over bouts observed in the phase.
    ``mean_frequency_per_minute`` is averaged over every minute in the phase, including
    minutes with zero bouts. Use :meth:`from_observations` to calculate these values
    from per-bout durations and a per-minute count series.
    """

    mean_bout_duration_seconds: float
    mean_frequency_per_minute: float

    def __post_init__(self) -> None:
        duration = float(self.mean_bout_duration_seconds)
        frequency = float(self.mean_frequency_per_minute)
        if not np.isfinite(duration) or duration <= 0.0:
            raise ValueError("mean_bout_duration_seconds must be finite and positive")
        if not np.isfinite(frequency) or frequency <= 0.0:
            raise ValueError("mean_frequency_per_minute must be finite and positive")
        object.__setattr__(self, "mean_bout_duration_seconds", duration)
        object.__setattr__(self, "mean_frequency_per_minute", frequency)

    @classmethod
    def from_observations(
        cls,
        bout_durations_seconds: object,
        bouts_per_minute: object,
    ) -> PhaseMetrics:
        """Build phase metrics from bout-level durations and minute-level counts.

        Parameters
        ----------
        bout_durations_seconds:
            One positive duration (seconds) per bout whose start belongs to this phase.
        bouts_per_minute:
            One non-negative bout count for every minute in this phase. Include zeros;
            omitting zero-bout minutes would inflate the estimated visit frequency.
        """
        durations = np.asarray(bout_durations_seconds, dtype=float)
        counts = np.asarray(bouts_per_minute, dtype=float)
        if durations.ndim != 1 or durations.size == 0:
            raise ValueError("bout_durations_seconds must be a non-empty 1-D array")
        if counts.ndim != 1 or counts.size == 0:
            raise ValueError("bouts_per_minute must be a non-empty 1-D array")
        if not np.all(np.isfinite(durations)) or np.any(durations <= 0.0):
            raise ValueError("bout durations must be finite and positive")
        if not np.all(np.isfinite(counts)) or np.any(counts < 0.0):
            raise ValueError("bouts_per_minute must contain finite non-negative counts")
        mean_frequency = float(np.mean(counts))
        if mean_frequency <= 0.0:
            raise ValueError("phase must contain at least one observed bout")
        return cls(
            mean_bout_duration_seconds=float(np.mean(durations)),
            mean_frequency_per_minute=mean_frequency,
        )


@dataclass(frozen=True)
class PhenotypeSummary:
    """Ordered, phenotype-specific statistics used by the ABC distance."""

    phenotype: Phenotype
    statistic_names: tuple[str, ...]
    values: tuple[float, ...]

    def __post_init__(self) -> None:
        if self.phenotype not in STAT_NAMES_BY_PHENOTYPE:
            raise ValueError(f"unsupported phenotype: {self.phenotype!r}")
        expected = STAT_NAMES_BY_PHENOTYPE[self.phenotype]
        if tuple(self.statistic_names) != expected:
            raise ValueError(
                f"{self.phenotype} statistics must use the canonical order {expected}"
            )
        values = tuple(float(value) for value in self.values)
        if len(values) != len(expected):
            raise ValueError(
                f"{self.phenotype} summary requires {len(expected)} values, got {len(values)}"
            )
        if not np.all(np.isfinite(values)):
            raise ValueError("summary values must all be finite")
        if any(value < 0.0 for value in values):
            raise ValueError("summary values must be non-negative")
        object.__setattr__(self, "statistic_names", expected)
        object.__setattr__(self, "values", values)

    def as_dict(self) -> dict[str, float]:
        """Return the named statistics in their canonical order."""
        return dict(zip(self.statistic_names, self.values, strict=True))

    def to_numpy(self) -> np.ndarray:
        """Return a fresh float vector in the canonical ABC statistic order."""
        return np.asarray(self.values, dtype=float)


def _check_transition(name: str, value: float) -> float:
    result = float(value)
    if not np.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be finite and non-negative")
    return result


def _frequency_ratio(numerator: PhaseMetrics, denominator: PhaseMetrics) -> float:
    """Ratio of phase-averaged animal bout frequencies."""
    ratio = numerator.mean_frequency_per_minute / denominator.mean_frequency_per_minute
    if not np.isfinite(ratio) or ratio <= 0.0:
        raise ValueError("frequency ratio must be finite and positive")
    return float(ratio)


def summarise_brave(
    *,
    t_cautious_to_confident_min: float,
    t_peak_to_steady_min: float,
    cautious: PhaseMetrics,
    confident_peak: PhaseMetrics,
    confident_steady: PhaseMetrics,
) -> PhenotypeSummary:
    """Extract the five paper statistics for a brave animal."""
    values = (
        _check_transition("t_cautious_to_confident_min", t_cautious_to_confident_min),
        _check_transition("t_peak_to_steady_min", t_peak_to_steady_min),
        cautious.mean_bout_duration_seconds,
        confident_peak.mean_bout_duration_seconds,
        _frequency_ratio(confident_peak, confident_steady),
    )
    return PhenotypeSummary("brave", BRAVE_STAT_NAMES, values)


def summarise_intermediate(
    *,
    t_cautious_to_confident_min: float,
    cautious: PhaseMetrics,
    confident: PhaseMetrics,
) -> PhenotypeSummary:
    """Extract the four paper statistics for an intermediate animal.

    The paper constrains the fitted frequency ratio to
    ``max(f_cautious / f_confident, 1.0)`` because the model cannot represent an
    increase in visit frequency after the transition.
    """
    ratio = max(_frequency_ratio(cautious, confident), 1.0)
    values = (
        _check_transition("t_cautious_to_confident_min", t_cautious_to_confident_min),
        cautious.mean_bout_duration_seconds,
        confident.mean_bout_duration_seconds,
        ratio,
    )
    return PhenotypeSummary("intermediate", INTERMEDIATE_STAT_NAMES, values)


def summarise_timid(
    *,
    t_peak_to_steady_min: float,
    cautious_peak: PhaseMetrics,
    cautious_steady: PhaseMetrics,
) -> PhenotypeSummary:
    """Extract the four paper statistics for a timid animal."""
    values = (
        _check_transition("t_peak_to_steady_min", t_peak_to_steady_min),
        cautious_peak.mean_bout_duration_seconds,
        cautious_steady.mean_bout_duration_seconds,
        _frequency_ratio(cautious_peak, cautious_steady),
    )
    return PhenotypeSummary("timid", TIMID_STAT_NAMES, values)


def agent_transition_turns_to_minutes(turns: float) -> float:
    """Map model transition times to animal minutes (2 model turns = 1 minute)."""
    value = _check_transition("transition turns", turns)
    return value / 2.0


def agent_duration_turns_to_seconds(turns: float) -> float:
    """Map model bout duration to animal seconds using paper Eq. 20."""
    value = float(turns)
    if not np.isfinite(value) or value < 2.0:
        raise ValueError("agent bout duration must be finite and at least 2 turns")
    return 0.75 + 1.5 * (value - 2.0)


def agent_frequency_ratio_from_periods(
    mean_period_early_turns: float,
    mean_period_late_turns: float,
) -> float:
    """Compute ``f_early / f_late`` from mean model periods.

    Model visit frequency is the inverse of the inter-bout period. Therefore the ratio
    of early to late frequencies is ``mean_period_late / mean_period_early``.
    """
    early = float(mean_period_early_turns)
    late = float(mean_period_late_turns)
    if not np.isfinite(early) or early <= 0.0:
        raise ValueError("early mean period must be finite and positive")
    if not np.isfinite(late) or late <= 0.0:
        raise ValueError("late mean period must be finite and positive")
    return late / early


def normalisation_constant(statistic_name: str, candidate_value: float) -> float:
    """Return the paper's Eq. 22/23 normaliser for one candidate statistic.

    Durations use 4 seconds; transition times use Eq. 22; frequency ratios use Eq. 23.
    ``candidate_value`` is the model statistic x_i in the paper's Eq. 21.
    """
    value = float(candidate_value)
    if not np.isfinite(value) or value < 0.0:
        raise ValueError("candidate statistic must be finite and non-negative")

    if statistic_name.startswith("t_"):
        return min(30.0, 10.0 + 0.8 * max(value - 5.0, 0.0))
    if statistic_name.startswith("d_"):
        return 4.0
    if statistic_name.startswith("frequency_ratio_"):
        return min(20.0, 2.0 + (18.0 / 19.0) * max(value - 1.0, 0.0))
    raise ValueError(f"no paper normaliser defined for statistic {statistic_name!r}")


def normalised_l1_distance(
    candidate: PhenotypeSummary,
    observed: PhenotypeSummary,
) -> float:
    """Calculate the paper's normalised L1 distance (Eq. 21) for one phenotype.

    As in the paper, normalisers are evaluated at the candidate/model statistic values.
    Candidate and observed summaries must have the same phenotype and exact statistic
    ordering. This function deliberately refuses to compare different phenotypes.
    """
    if candidate.phenotype != observed.phenotype:
        raise ValueError(
            "candidate and observed summaries must have the same phenotype"
        )
    if candidate.statistic_names != observed.statistic_names:
        raise ValueError("candidate and observed statistic names/order must match")

    candidate_values = candidate.to_numpy()
    observed_values = observed.to_numpy()
    scales = np.asarray(
        [
            normalisation_constant(name, value)
            for name, value in zip(candidate.statistic_names, candidate_values, strict=True)
        ],
        dtype=float,
    )
    return float(np.mean(np.abs(candidate_values - observed_values) / scales))

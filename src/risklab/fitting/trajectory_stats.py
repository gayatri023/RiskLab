"""Extract paper-style phenotype summaries from RiskLab model trajectories.

This module implements the *model-side* phase extraction described by Shen & Dayan
(2025), Sec. 4.6.2. It is deliberately separate from animal-data phase fitting:
observed mouse phases are obtained from the authors' box-car preprocessing, whereas
model phases are identified from discrete state trajectories.

Important conventions:
- A bout is a contiguous run at CAU or CON.
- A completed bout must be followed by a return to NEST before DEAD/end-of-recording.
- The cautious-to-confident transition is the first observed CON turn.
- The peak-to-steady transition is the first run of >=2 NEST turns after the first bout.
- A period is the difference between consecutive bout-start turns. It is assigned to
  the phase containing the *next* bout start; a period ending exactly at a transition
  belongs to the preceding phase, consistent with the project's legacy convention.
- Model frequency per minute is 2 / mean_period_turns because 2 model turns = 1 minute.
  Only ratios enter the ABC summary, so the time-unit factor cancels.

Trajectories that cannot support all statistics required by their inferred phenotype
raise UnrepresentableTrajectorySummary. The ABC integration layer must handle that
case explicitly; it must not silently invent zero-valued statistics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from risklab.environment.exploration import CON, DEAD, NEST, OBJECT_LOCS
from risklab.fitting.phenotype_stats import (
    PhaseMetrics,
    PhenotypeSummary,
    agent_duration_turns_to_seconds,
    agent_transition_turns_to_minutes,
    summarise_brave,
    summarise_intermediate,
    summarise_timid,
)


class TrajectoryLike(Protocol):
    """Minimal trajectory interface required by this module."""

    locs: np.ndarray
    n_steps_executed: int


@dataclass(frozen=True)
class ModelBout:
    """One contiguous object visit in model-turn coordinates."""

    start_turn: int
    kind: str  # "cautious" or "confident"
    duration_turns: int
    completed: bool


class UnrepresentableTrajectorySummary(ValueError):
    """Raised when a trajectory cannot yield the complete paper statistic vector."""


def extract_model_bouts(locs: object) -> tuple[ModelBout, ...]:
    """Extract contiguous CAU/CON visits and mark whether each returned to NEST.

    A visit ending at the end of the executed trajectory or at DEAD is retained as an
    observed (incomplete) bout for transition/period detection, but is not used to
    estimate phase-averaged bout duration.
    """
    states = np.asarray(locs)
    if states.ndim != 1 or states.size == 0:
        raise ValueError("locs must be a non-empty one-dimensional state sequence")
    if not np.issubdtype(states.dtype, np.integer):
        raise ValueError("locs must contain integer environment-state identifiers")

    bouts: list[ModelBout] = []
    i = 0
    n = int(states.size)

    while i < n:
        loc = int(states[i])
        if loc not in OBJECT_LOCS:
            i += 1
            continue

        j = i + 1
        while j < n and int(states[j]) == loc:
            j += 1

        completed = False
        for following in states[j:]:
            next_loc = int(following)
            if next_loc == NEST:
                completed = True
                break
            if next_loc == DEAD:
                break
            if next_loc in OBJECT_LOCS:
                raise ValueError(
                    "trajectory entered a new object state before returning to NEST"
                )

        bouts.append(
            ModelBout(
                start_turn=i,
                kind="confident" if loc == CON else "cautious",
                duration_turns=j - i,
                completed=completed,
            )
        )
        i = j

    return tuple(bouts)


def _first_steady_nest_turn(locs: np.ndarray, first_bout_turn: int) -> int | None:
    """Return the first >=2-turn NEST run after the first object bout."""
    i = 0
    n = int(locs.size)
    while i < n:
        if int(locs[i]) != NEST:
            i += 1
            continue
        j = i + 1
        while j < n and int(locs[j]) == NEST:
            j += 1
        if i > first_bout_turn and (j - i) >= 2:
            return i
        i = j
    return None


def _phase_metrics(
    *,
    bouts: tuple[ModelBout, ...],
    periods: tuple[tuple[int, int], ...],
    phase_start: int,
    phase_end: int | None,
    phase_name: str,
) -> PhaseMetrics:
    """Calculate mapped duration and frequency summaries for one model phase.

    ``periods`` contains ``(next_bout_start, period_turns)`` pairs. Periods ending at a
    phase boundary are assigned to the phase before that boundary.
    """
    completed_durations = [
        agent_duration_turns_to_seconds(b.duration_turns)
        for b in bouts
        if b.completed
        and b.start_turn >= phase_start
        and (phase_end is None or b.start_turn < phase_end)
    ]

    phase_periods = [
        float(period)
        for next_start, period in periods
        if next_start > phase_start
        and (phase_end is None or next_start <= phase_end)
    ]

    if not completed_durations:
        raise UnrepresentableTrajectorySummary(
            f"{phase_name} phase has no completed object bouts"
        )
    if not phase_periods:
        raise UnrepresentableTrajectorySummary(
            f"{phase_name} phase has no inter-bout period; frequency is undefined"
        )

    mean_period_turns = float(np.mean(phase_periods))
    if not np.isfinite(mean_period_turns) or mean_period_turns <= 0.0:
        raise UnrepresentableTrajectorySummary(
            f"{phase_name} phase has an invalid mean inter-bout period"
        )

    return PhaseMetrics(
        mean_bout_duration_seconds=float(np.mean(completed_durations)),
        mean_frequency_per_minute=2.0 / mean_period_turns,
    )


def summarise_model_trajectory(trajectory: TrajectoryLike) -> PhenotypeSummary:
    """Extract the paper's 5- or 4-statistic vector from one RiskLab trajectory.

    The function infers one of the paper's three model phenotypes from the two phase
    transitions. Avoidant trajectories and phases without enough completed bouts or
    inter-bout intervals are explicitly rejected.
    """
    raw_locs = np.asarray(trajectory.locs)
    if raw_locs.ndim != 1 or raw_locs.size == 0:
        raise ValueError("trajectory.locs must be a non-empty one-dimensional array")

    n_executed = int(getattr(trajectory, "n_steps_executed", raw_locs.size))
    if n_executed <= 0 or n_executed > raw_locs.size:
        raise ValueError("n_steps_executed must be within trajectory.locs bounds")

    locs = raw_locs[:n_executed]
    bouts = extract_model_bouts(locs)
    if not bouts:
        raise UnrepresentableTrajectorySummary(
            "trajectory is avoidant: no cautious or confident object bouts were observed"
        )

    first_bout_turn = bouts[0].start_turn
    first_confident = next(
        (bout.start_turn for bout in bouts if bout.kind == "confident"),
        None,
    )
    steady_turn = _first_steady_nest_turn(locs, first_bout_turn)

    # Inter-bout period is the start-to-start interval. Its endpoint determines phase.
    periods = tuple(
        (bouts[index + 1].start_turn,
         bouts[index + 1].start_turn - bouts[index].start_turn)
        for index in range(len(bouts) - 1)
    )

    if first_confident is not None and steady_turn is not None:
        if steady_turn <= first_confident:
            raise UnrepresentableTrajectorySummary(
                "steady-state transition occurs before the first confident bout; "
                "the trajectory does not match the brave phase ordering"
            )
        cautious = _phase_metrics(
            bouts=bouts,
            periods=periods,
            phase_start=0,
            phase_end=first_confident,
            phase_name="cautious",
        )
        confident_peak = _phase_metrics(
            bouts=bouts,
            periods=periods,
            phase_start=first_confident,
            phase_end=steady_turn,
            phase_name="confident-peak",
        )
        confident_steady = _phase_metrics(
            bouts=bouts,
            periods=periods,
            phase_start=steady_turn,
            phase_end=None,
            phase_name="confident-steady",
        )
        return summarise_brave(
            t_cautious_to_confident_min=agent_transition_turns_to_minutes(
                first_confident
            ),
            t_peak_to_steady_min=agent_transition_turns_to_minutes(steady_turn),
            cautious=cautious,
            confident_peak=confident_peak,
            confident_steady=confident_steady,
        )

    if first_confident is not None:
        cautious = _phase_metrics(
            bouts=bouts,
            periods=periods,
            phase_start=0,
            phase_end=first_confident,
            phase_name="cautious",
        )
        confident = _phase_metrics(
            bouts=bouts,
            periods=periods,
            phase_start=first_confident,
            phase_end=None,
            phase_name="confident",
        )
        return summarise_intermediate(
            t_cautious_to_confident_min=agent_transition_turns_to_minutes(
                first_confident
            ),
            cautious=cautious,
            confident=confident,
        )

    if steady_turn is not None:
        cautious_peak = _phase_metrics(
            bouts=bouts,
            periods=periods,
            phase_start=0,
            phase_end=steady_turn,
            phase_name="cautious-peak",
        )
        cautious_steady = _phase_metrics(
            bouts=bouts,
            periods=periods,
            phase_start=steady_turn,
            phase_end=None,
            phase_name="cautious-steady",
        )
        return summarise_timid(
            t_peak_to_steady_min=agent_transition_turns_to_minutes(steady_turn),
            cautious_peak=cautious_peak,
            cautious_steady=cautious_steady,
        )

    raise UnrepresentableTrajectorySummary(
        "trajectory has cautious bouts but no confident transition or steady-state "
        "transition; it cannot be represented by the paper's three fitted phenotypes"
    )

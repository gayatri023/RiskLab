"""Tests for extracting paper-style summaries from model trajectories."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from risklab.environment.exploration import CAU, CON, DEAD, NEST, RETREAT
from risklab.fitting.phenotype_stats import (
    BRAVE_STAT_NAMES,
    INTERMEDIATE_STAT_NAMES,
    TIMID_STAT_NAMES,
)
from risklab.fitting.trajectory_stats import (
    UnrepresentableTrajectorySummary,
    extract_model_bouts,
    summarise_model_trajectory,
)


@dataclass
class FakeTrajectory:
    locs: np.ndarray
    n_steps_executed: int


def _trajectory(states: list[int]) -> FakeTrajectory:
    locs = np.asarray(states, dtype=np.int8)
    return FakeTrajectory(locs=locs, n_steps_executed=len(locs))


def _brave_states() -> list[int]:
    return [
        NEST,
        CAU, CAU, RETREAT, NEST,
        CON, CON, RETREAT, NEST,
        CON, CON, RETREAT, NEST, NEST, NEST,
        CON, CON, RETREAT, NEST, NEST,
    ]


def _intermediate_states() -> list[int]:
    return [
        NEST,
        CAU, CAU, RETREAT, NEST,
        CON, CON, RETREAT, NEST,
        CON, CON, RETREAT, NEST,
        CON, CON, RETREAT, NEST,
    ]


def _timid_states() -> list[int]:
    return [
        NEST,
        CAU, CAU, RETREAT, NEST,
        CAU, CAU, RETREAT, NEST,
        CAU, CAU, RETREAT, NEST, NEST, NEST,
        CAU, CAU, RETREAT, NEST, NEST,
    ]


def test_extract_model_bouts_records_type_duration_and_completion():
    bouts = extract_model_bouts(_brave_states())
    assert [(b.start_turn, b.kind, b.duration_turns, b.completed) for b in bouts] == [
        (1, "cautious", 2, True),
        (5, "confident", 2, True),
        (9, "confident", 2, True),
        (15, "confident", 2, True),
    ]


def test_extract_model_bouts_marks_terminal_visit_incomplete():
    bouts = extract_model_bouts([NEST, CAU, CAU, RETREAT, NEST, CON, CON, DEAD])
    assert len(bouts) == 2
    assert bouts[0].completed is True
    assert bouts[1].completed is False


def test_brave_model_summary_has_five_canonical_statistics():
    summary = summarise_model_trajectory(_trajectory(_brave_states()))
    assert summary.phenotype == "brave"
    assert summary.statistic_names == BRAVE_STAT_NAMES
    assert summary.to_numpy() == pytest.approx([2.5, 6.0, 0.75, 0.75, 1.5])


def test_intermediate_model_summary_has_four_canonical_statistics():
    summary = summarise_model_trajectory(_trajectory(_intermediate_states()))
    assert summary.phenotype == "intermediate"
    assert summary.statistic_names == INTERMEDIATE_STAT_NAMES
    assert summary.to_numpy() == pytest.approx([2.5, 0.75, 0.75, 1.0])


def test_timid_model_summary_has_four_canonical_statistics():
    summary = summarise_model_trajectory(_trajectory(_timid_states()))
    assert summary.phenotype == "timid"
    assert summary.statistic_names == TIMID_STAT_NAMES
    assert summary.to_numpy() == pytest.approx([6.0, 0.75, 0.75, 1.5])


def test_summary_uses_only_executed_trajectory_prefix():
    states = _brave_states() + [DEAD, DEAD, DEAD]
    trajectory = FakeTrajectory(np.asarray(states, dtype=np.int8), len(_brave_states()))
    summary = summarise_model_trajectory(trajectory)
    assert summary.phenotype == "brave"


def test_avoidant_trajectory_is_explicitly_unrepresentable():
    trajectory = _trajectory([NEST] * 12)
    with pytest.raises(UnrepresentableTrajectorySummary, match="avoidant"):
        summarise_model_trajectory(trajectory)


def test_trajectory_with_no_phase_transition_is_unrepresentable():
    states = [NEST, CAU, CAU, RETREAT, NEST, CAU, CAU, RETREAT, NEST]
    with pytest.raises(UnrepresentableTrajectorySummary, match="no confident"):
        summarise_model_trajectory(_trajectory(states))


def test_trajectory_with_incomplete_only_phase_bouts_is_unrepresentable():
    states = [NEST, CAU, CAU, RETREAT, NEST, CON, CON, DEAD]
    with pytest.raises(UnrepresentableTrajectorySummary):
        summarise_model_trajectory(_trajectory(states))


def test_invalid_trajectory_shape_is_rejected():
    trajectory = FakeTrajectory(np.asarray([[NEST, CAU]]), 1)
    with pytest.raises(ValueError, match="one-dimensional"):
        summarise_model_trajectory(trajectory)


def test_invalid_executed_length_is_rejected():
    trajectory = FakeTrajectory(np.asarray([NEST, CAU]), 3)
    with pytest.raises(ValueError, match="n_steps_executed"):
        summarise_model_trajectory(trajectory)

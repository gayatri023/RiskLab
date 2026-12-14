"""Tests for phenotype-specific statistics and paper normalisation."""

import numpy as np
import pytest

from risklab.fitting.phenotype_stats import (
    BRAVE_STAT_NAMES,
    INTERMEDIATE_STAT_NAMES,
    TIMID_STAT_NAMES,
    PhaseMetrics,
    agent_duration_turns_to_seconds,
    agent_frequency_ratio_from_periods,
    agent_transition_turns_to_minutes,
    normalised_l1_distance,
    normalisation_constant,
    summarise_brave,
    summarise_intermediate,
    summarise_timid,
)


@pytest.fixture
def cautious():
    return PhaseMetrics(2.4, 3.0)


@pytest.fixture
def confident_peak():
    return PhaseMetrics(3.0, 4.0)


@pytest.fixture
def confident_steady():
    return PhaseMetrics(2.6, 2.0)


def test_phase_metrics_from_bout_and_minute_observations():
    metrics = PhaseMetrics.from_observations(
        bout_durations_seconds=[2.0, 4.0, 3.0],
        bouts_per_minute=[0, 2, 1, 1],
    )
    assert metrics.mean_bout_duration_seconds == pytest.approx(3.0)
    assert metrics.mean_frequency_per_minute == pytest.approx(1.0)


def test_phase_metrics_include_zero_bout_minutes_in_frequency():
    metrics = PhaseMetrics.from_observations(
        bout_durations_seconds=[2.0, 4.0],
        bouts_per_minute=[0, 2, 0, 0],
    )
    assert metrics.mean_frequency_per_minute == pytest.approx(0.5)


def test_brave_has_five_statistics(cautious, confident_peak, confident_steady):
    summary = summarise_brave(
        t_cautious_to_confident_min=12,
        t_peak_to_steady_min=46,
        cautious=cautious,
        confident_peak=confident_peak,
        confident_steady=confident_steady,
    )
    assert summary.statistic_names == BRAVE_STAT_NAMES
    assert summary.to_numpy() == pytest.approx([12, 46, 2.4, 3.0, 2.0])


def test_intermediate_has_four_statistics_and_clips_frequency_ratio(
    cautious, confident_peak
):
    # 3 / 4 < 1; paper uses max(f_cautious / f_confident, 1.0).
    summary = summarise_intermediate(
        t_cautious_to_confident_min=8,
        cautious=cautious,
        confident=confident_peak,
    )
    assert summary.statistic_names == INTERMEDIATE_STAT_NAMES
    assert summary.to_numpy() == pytest.approx([8, 2.4, 3.0, 1.0])


def test_intermediate_preserves_frequency_ratio_above_one():
    cautious = PhaseMetrics(2.0, 4.0)
    confident = PhaseMetrics(3.0, 2.0)
    summary = summarise_intermediate(
        t_cautious_to_confident_min=8,
        cautious=cautious,
        confident=confident,
    )
    assert summary.to_numpy()[-1] == pytest.approx(2.0)


def test_timid_has_four_statistics():
    peak = PhaseMetrics(2.8, 3.0)
    steady = PhaseMetrics(2.2, 1.5)
    summary = summarise_timid(
        t_peak_to_steady_min=35,
        cautious_peak=peak,
        cautious_steady=steady,
    )
    assert summary.statistic_names == TIMID_STAT_NAMES
    assert summary.to_numpy() == pytest.approx([35, 2.8, 2.2, 2.0])


def test_agent_time_and_duration_mappings_match_paper():
    assert agent_transition_turns_to_minutes(20) == pytest.approx(10)
    assert agent_duration_turns_to_seconds(2) == pytest.approx(0.75)
    assert agent_duration_turns_to_seconds(3) == pytest.approx(2.25)
    assert agent_duration_turns_to_seconds(4) == pytest.approx(3.75)


def test_agent_frequency_ratio_uses_inverse_period_relationship():
    # f_early / f_late = (1 / P_early) / (1 / P_late) = P_late / P_early.
    assert agent_frequency_ratio_from_periods(4, 8) == pytest.approx(2.0)
    assert agent_frequency_ratio_from_periods(8, 4) == pytest.approx(0.5)


def test_paper_normalisation_constants():
    assert normalisation_constant("d_cautious_seconds", 3.2) == pytest.approx(4.0)
    assert normalisation_constant("t_transition_min", 5.0) == pytest.approx(10.0)
    assert normalisation_constant("t_transition_min", 20.0) == pytest.approx(22.0)
    assert normalisation_constant("t_transition_min", 100.0) == pytest.approx(30.0)
    assert normalisation_constant("frequency_ratio_brave", 1.0) == pytest.approx(2.0)
    assert normalisation_constant("frequency_ratio_brave", 20.0) == pytest.approx(20.0)


def test_normalised_l1_distance_uses_candidate_side_normalisers():
    candidate = summarise_brave(
        t_cautious_to_confident_min=10,
        t_peak_to_steady_min=20,
        cautious=PhaseMetrics(2.0, 2.0),
        confident_peak=PhaseMetrics(3.0, 4.0),
        confident_steady=PhaseMetrics(2.0, 2.0),
    )
    observed = summarise_brave(
        t_cautious_to_confident_min=12,
        t_peak_to_steady_min=24,
        cautious=PhaseMetrics(3.0, 2.0),
        confident_peak=PhaseMetrics(4.0, 4.0),
        confident_steady=PhaseMetrics(2.0, 2.0),
    )
    expected = np.mean([2 / 14.0, 4 / 22.0, 1 / 4.0, 1 / 4.0, 0.0 / 2.0])
    assert normalised_l1_distance(candidate, observed) == pytest.approx(expected)


def test_distance_rejects_mismatched_phenotypes():
    brave = summarise_brave(
        t_cautious_to_confident_min=10,
        t_peak_to_steady_min=20,
        cautious=PhaseMetrics(2.0, 2.0),
        confident_peak=PhaseMetrics(3.0, 4.0),
        confident_steady=PhaseMetrics(2.0, 2.0),
    )
    timid = summarise_timid(
        t_peak_to_steady_min=20,
        cautious_peak=PhaseMetrics(2.0, 2.0),
        cautious_steady=PhaseMetrics(2.5, 1.0),
    )
    with pytest.raises(ValueError, match="same phenotype"):
        normalised_l1_distance(brave, timid)


@pytest.mark.parametrize(
    "durations,counts",
    [
        ([], [1]),
        ([1, np.nan], [1, 1]),
        ([1, 0], [1, 1]),
        ([1], []),
        ([1], [0, 0]),
        ([1], [-1, 2]),
    ],
)
def test_phase_metrics_reject_invalid_observations(durations, counts):
    with pytest.raises(ValueError):
        PhaseMetrics.from_observations(durations, counts)


@pytest.mark.parametrize(
    "args",
    [
        {"t_cautious_to_confident_min": -1},
        {"t_cautious_to_confident_min": np.nan},
    ],
)
def test_intermediate_rejects_invalid_transition_time(args, cautious, confident_peak):
    with pytest.raises(ValueError):
        summarise_intermediate(
            **args,
            cautious=cautious,
            confident=confident_peak,
        )


def test_agent_duration_mapping_rejects_unrepresentable_duration():
    with pytest.raises(ValueError):
        agent_duration_turns_to_seconds(1)


def test_normaliser_rejects_unknown_statistic():
    with pytest.raises(ValueError, match="no paper normaliser"):
        normalisation_constant("unknown_stat", 2.0)

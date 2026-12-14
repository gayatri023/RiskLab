"""Tests for reproducible parameter-space coverage and strict classification."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from risklab.environment.exploration import CAU, CON, DEAD, NEST, RETREAT
from risklab.fitting.phase_coverage import (
    classify_model_trajectory,
    latin_hypercube_parameter_design,
)
from risklab.fitting.parameters import DEFAULT_LOWER, DEFAULT_UPPER, PARAM_NAMES

N_PARAMS = len(PARAM_NAMES)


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


def test_latin_hypercube_design_has_expected_shape_and_bounds():
    design = latin_hypercube_parameter_design(32, seed=42)
    assert design.shape == (32, N_PARAMS)
    assert np.all(design >= DEFAULT_LOWER)
    assert np.all(design <= DEFAULT_UPPER)


def test_latin_hypercube_design_is_reproducible_for_same_seed():
    first = latin_hypercube_parameter_design(24, seed=20261214)
    second = latin_hypercube_parameter_design(24, seed=20261214)
    np.testing.assert_array_equal(first, second)


def test_latin_hypercube_design_changes_with_seed():
    first = latin_hypercube_parameter_design(24, seed=1)
    second = latin_hypercube_parameter_design(24, seed=2)
    assert not np.array_equal(first, second)


@pytest.mark.parametrize("n_samples", [0, -1])
def test_latin_hypercube_rejects_non_positive_sample_count(n_samples):
    with pytest.raises(ValueError, match="positive"):
        latin_hypercube_parameter_design(n_samples)


def test_latin_hypercube_rejects_non_integer_sample_count():
    with pytest.raises(TypeError, match="integer"):
        latin_hypercube_parameter_design(2.5)


def test_latin_hypercube_rejects_incompatible_bounds():
    with pytest.raises(ValueError, match="shape"):
        latin_hypercube_parameter_design(4, lower=np.zeros(8), upper=np.ones(8))


def test_latin_hypercube_rejects_reversed_bounds():
    lower = DEFAULT_LOWER.copy()
    upper = DEFAULT_UPPER.copy()
    upper[0] = lower[0]
    with pytest.raises(ValueError, match="smaller"):
        latin_hypercube_parameter_design(4, lower=lower, upper=upper)


def test_strict_classifier_recognises_brave_phenotype():
    result = classify_model_trajectory(_trajectory(_brave_states()))
    assert result.outcome == "brave"
    assert result.representable is True
    assert result.reason == ""
    assert result.summary is not None
    assert len(result.summary.to_numpy()) == 5


def test_strict_classifier_recognises_intermediate_phenotype():
    result = classify_model_trajectory(_trajectory(_intermediate_states()))
    assert result.outcome == "intermediate"
    assert result.representable is True
    assert result.summary is not None
    assert len(result.summary.to_numpy()) == 4


def test_strict_classifier_recognises_timid_phenotype():
    result = classify_model_trajectory(_trajectory(_timid_states()))
    assert result.outcome == "timid"
    assert result.representable is True
    assert result.summary is not None
    assert len(result.summary.to_numpy()) == 4


def test_strict_classifier_separates_avoidant_from_timidity():
    result = classify_model_trajectory(_trajectory([NEST] * 12))
    assert result.outcome == "avoidant"
    assert result.representable is False
    assert "avoidant" in result.reason
    assert result.summary is None


def test_strict_classifier_does_not_call_cautious_only_run_timid():
    states = [NEST, CAU, CAU, RETREAT, NEST, CAU, CAU, RETREAT, NEST]
    result = classify_model_trajectory(_trajectory(states))
    assert result.outcome == "phase_incomplete"
    assert result.representable is False
    assert "no confident" in result.reason


def test_strict_classifier_marks_wrong_phase_order_incomplete():
    states = [
        NEST,
        CAU, CAU, RETREAT, NEST,
        NEST, NEST,
        CON, CON, RETREAT, NEST,
    ]
    result = classify_model_trajectory(_trajectory(states))
    assert result.outcome == "phase_incomplete"
    assert result.representable is False
    assert "before the first confident" in result.reason


def test_strict_classifier_does_not_hide_incomplete_terminal_bout():
    states = [NEST, CAU, CAU, RETREAT, NEST, CON, CON, DEAD]
    result = classify_model_trajectory(_trajectory(states))
    assert result.outcome == "phase_incomplete"
    assert result.representable is False
    assert result.reason

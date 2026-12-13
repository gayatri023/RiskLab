"""Tests for the optional Beta-Bernoulli reward extension (paper Eq. 19)."""

import pytest

from risklab.models.reward_belief import BernoulliRewardBelief


def test_reward_prior_has_uniform_predictive_mean():
    belief = BernoulliRewardBelief()
    assert belief.predictive_mean == pytest.approx(0.5)
    assert belief.expected_total_reward(0.75) == pytest.approx(1.25)


def test_reward_observations_update_conjugate_counts():
    belief = BernoulliRewardBelief().update(1).update(0).update(1)
    assert belief.n_success == pytest.approx(3.0)
    assert belief.n_failure == pytest.approx(2.0)
    assert belief.predictive_mean == pytest.approx(0.6)


def test_reward_update_does_not_mutate_prior():
    prior = BernoulliRewardBelief()
    posterior = prior.update(1)
    assert (prior.n_success, prior.n_failure) == (1.0, 1.0)
    assert (posterior.n_success, posterior.n_failure) == (2.0, 1.0)


@pytest.mark.parametrize("success,failure", [(0, 1), (1, 0), (-1, 1), (1, float("nan")), (1, float("inf"))])
def test_reward_belief_rejects_invalid_pseudocounts(success, failure):
    with pytest.raises(ValueError):
        BernoulliRewardBelief(success, failure)


@pytest.mark.parametrize("outcome", [-1, 2, 0.5, None, "yes"])
def test_reward_update_rejects_non_binary_outcomes(outcome):
    with pytest.raises(ValueError):
        BernoulliRewardBelief().update(outcome)

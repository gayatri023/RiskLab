"""Optional Beta-Bernoulli reward belief from Shen & Dayan (2025), Eq. 19.

The motivating mouse experiment has no actual reward, so this module is deliberately
not wired into RiskLab's default exploration task. It is provided for environments in
which an object can produce observed binary reward outcomes. The predictive mean is
``n_success / (n_success + n_failure)`` and is added to the intrinsic pool reward in
Eq. 19.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BernoulliRewardBelief:
    """Immutable Beta posterior represented by positive success/failure counts."""

    n_success: float = 1.0
    n_failure: float = 1.0

    def __post_init__(self) -> None:
        values = (self.n_success, self.n_failure)
        if any(not np.isfinite(value) or value <= 0.0 for value in values):
            raise ValueError("reward pseudocounts must be finite and positive")

    @property
    def predictive_mean(self) -> float:
        """Posterior predictive probability of a binary reward."""
        return self.n_success / (self.n_success + self.n_failure)

    def update(self, reward: bool | int) -> BernoulliRewardBelief:
        """Return the posterior after a binary reward observation (0 or 1)."""
        if reward not in (False, True, 0, 1):
            raise ValueError("reward observation must be binary (0 or 1)")
        if bool(reward):
            return BernoulliRewardBelief(self.n_success + 1.0, self.n_failure)
        return BernoulliRewardBelief(self.n_success, self.n_failure + 1.0)

    def expected_total_reward(self, intrinsic_pool_reward: float) -> float:
        """Eq. 19: intrinsic pool reward plus expected binary external reward."""
        if not np.isfinite(intrinsic_pool_reward):
            raise ValueError("intrinsic_pool_reward must be finite")
        return float(intrinsic_pool_reward + self.predictive_mean)

"""Named reference agents used throughout the experiments and the README."""

from __future__ import annotations

from risklab.config import AgentParams, TaskParams

DEFAULT_TASK = TaskParams()

REFERENCE_AGENTS: dict[str, AgentParams] = {
    # risk neutral, flexible optimistic prior: cautious -> confident, then frequency drops
    "brave": AgentParams(alpha=1.0),
    # mildly risk averse: stays cautious but with long bouts
    "cautious-long": AgentParams(alpha=0.8, hazard_means=(0.20, 0.20, 0.10), hazard_stds=(0.18, 0.18, 0.12)),
    # strongly risk averse: short cautious bouts only (self-censoring)
    "timid": AgentParams(alpha=0.5, hazard_means=(0.22, 0.20, 0.10), hazard_stds=(0.18, 0.18, 0.12)),
    # pessimistic, inflexible prior with no risk aversion
    "pessimistic-prior": AgentParams(
        alpha=1.0, hazard_means=(0.25, 0.35, 0.40), hazard_stds=(0.06, 0.06, 0.06)
    ),
}

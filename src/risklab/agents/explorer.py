"""Risk-sensitive Bayes-adaptive explorer: belief + exploration pool + nCVaR planner."""

from __future__ import annotations

from risklab.agents.planner import NCVaRPlanner, State, initial_state
from risklab.config import AgentParams, TaskParams
from risklab.environment.exploration import legal_actions
from risklab.models.hazard import NoisyOrHazard


class ExplorerAgent:
    """Agent that maintains a hazard belief and an exploration pool and plans with nCVaR.

    The agent owns its *internal* hyperstate ``(loc, tau, G, beliefs)``.  It observes
    the environment only through the realised chance event of each step, which is
    enough to keep its copy of the physical state in sync (the physical state is fully
    observable in this task).
    """

    def __init__(
        self,
        task: TaskParams,
        params: AgentParams,
        horizon: int = 6,
        gamma: float = 0.95,
        learn: bool = True,
    ) -> None:
        self.task = task
        self.params = params
        self.planner = NCVaRPlanner(task, params, horizon=horizon, gamma=gamma, learn=learn)
        self.state: State = initial_state(params)

    def reset(self) -> None:
        self.state = initial_state(self.params)

    # -- acting ---------------------------------------------------------------------------
    def act(self) -> int:
        actions = legal_actions(self.state[0], self.state[1], self.task)
        if not actions:
            raise ValueError("agent is in a terminal state")
        if len(actions) == 1:
            return actions[0]
        return self.planner.best_action(self.state)

    def observe(self, action: int, event: bool) -> float:
        """Update the internal hyperstate with the realised ``event``; return the reward."""
        self.state, reward = self.planner.model.step(self.state, action, event)
        return reward

    # -- introspection ----------------------------------------------------------------------
    @property
    def pool(self) -> float:
        return self.state[2]

    @property
    def belief(self) -> NoisyOrHazard:
        return NoisyOrHazard(self.state[3])

    def root_value(self) -> float:
        """nCVaR value of the current hyperstate under the planning horizon."""
        return self.planner.value(self.state, self.planner.horizon)

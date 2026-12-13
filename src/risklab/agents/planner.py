"""Bayes-adaptive nested-CVaR planner for the RiskLab exploration task.

Hyperstate
----------
``(loc, tau, G, beliefs)`` contains the physical location and bout duration, the
exploration pool, and the flat Beta pseudocount tuple for the noisy-or hazard belief.
The latter makes this a Bayes-adaptive MDP: transition observations update the state
used by subsequent planning.

Bellman backup
--------------
For deterministic immediate state/action reward ``r(h, a)`` and posterior-predictive
successor distribution ``p_bar`` the planner uses

``Q(h,a) = r(h,a) + gamma * CVaR_alpha({V(h')}, p_bar)``

``V(h) = max_a Q(h,a)``.

CVaR is applied recursively at every decision step. The deterministic current-step
reward is outside the risk-sensitive successor backup. This is the structure used in
the paper's Bellman equation; RiskLab's travel costs and terminal death utility are
explicit task conventions rather than claims that all task constants reproduce the
published experiment.

Scope and implementation choices
--------------------------------
* The pool equations and deterministic-reward placement were corrected against the
  publication. See ``docs/STATE_REWARD_TABLE.md`` for the state/action contract.
* The planner currently defaults to horizon six, ``gamma=0.95`` and a quick-bout
  completion leaf policy. These are configurable RiskLab choices; a direct audit of
  the authors' reference implementation is still needed before claiming full planner
  replication.
* The motivating mouse experiment has no actual external reward. The optional
  Beta-Bernoulli reward-count component is therefore not activated in this task.
* Positive-hazard assumed-density updates, calibrated task costs, and the simplified
  behavioural fitting pipeline remain documented extensions/deviations.
"""
from __future__ import annotations

from risklab._validation import check_discount, check_int
from risklab.config import AgentParams, TaskParams
from risklab.environment.exploration import (
    APPROACH_CAU,
    APPROACH_CON,
    CAU,
    CON,
    DEAD,
    DET_CAU,
    DET_CON,
    LEAVE,
    NEST,
    RETREAT,
    STAY,
    legal_actions,
    next_physical,
)
from risklab.models.exploration_bonus import _harvest_unchecked as harvest
from risklab.models.exploration_bonus import _rest_unchecked as rest
from risklab.models.hazard import cumulative_hazard, update_counts
from risklab.models.risk import cvar, validate_alpha

State = tuple  # (loc, tau, G, beliefs)

_G_DECIMALS = 10


def initial_state(agent: AgentParams) -> State:
    """Hyperstate at turn 0: at the nest with a full pool and the prior belief."""
    return (NEST, 0, float(agent.g0), agent.prior_counts)


class HyperstateModel:
    """The agent's internal model: probabilities and deterministic hyperstate updates."""

    def __init__(self, task: TaskParams, agent: AgentParams, learn: bool = True) -> None:
        agent.check_compatible(task)
        self.task = task
        self.agent = agent
        self.learn = learn  # False -> hazard belief frozen at the prior (ablation)
        omega_cautious, omega_confident = task.depletion_rates(agent.g0)
        self._omega = {CAU: omega_cautious, CON: omega_confident}
        self._p_death = {DET_CAU: task.p_death_cautious, DET_CON: task.p_death_confident}
        self._step_cache: dict[tuple[State, int, bool], tuple[State, float]] = {}

    # -- probabilities of the chance event under the agent's belief ----------------------
    def event_probability(self, state: State, action: int) -> float | None:
        """``P(event)`` under the belief, or ``None`` if the transition is deterministic."""
        loc, tau, _, beliefs = state
        if loc in (CAU, CON) and action == STAY:
            return cumulative_hazard(beliefs, tau + 1)
        if loc in (DET_CAU, DET_CON):
            return self._p_death[loc]
        return None

    def immediate_reward(self, state: State, action: int) -> float:
        """Deterministic reward/cost for the current hyperstate and chosen action.

        The intrinsic reward is earned while occupying an object state, before the
        stochastic transition.  Consequently a detection branch does not erase reward
        already earned on that turn.  Approach and voluntary departure costs are
        deterministic action costs.  The death cost is represented by the terminal
        value of ``DEAD`` so it remains inside the risk-sensitive future-outcome backup.
        """
        loc, _tau, G, _beliefs = state
        reward = 0.0
        if loc in (CAU, CON):
            reward += self._omega[loc] * G
            if action == LEAVE:
                reward -= self.task.travel_cost
        elif loc == NEST and action in (APPROACH_CAU, APPROACH_CON):
            reward -= self.task.travel_cost
        return float(reward)

    def step(self, state: State, action: int, event: bool) -> tuple[State, float]:
        """Return the next hyperstate and deterministic current-step reward.

        ``event`` means detected on an object ``STAY`` transition or died from an
        imagined detection state. The immediate reward is the same across chance
        outcomes for a fixed ``(state, action)``.
        """
        key = (state, action, event)
        hit = self._step_cache.get(key)
        if hit is None:
            hit = self._step_cache[key] = self._step(state, action, event)
        return hit

    def _step(self, state: State, action: int, event: bool) -> tuple[State, float]:
        loc, tau, G, beliefs = state
        ag = self.agent
        g0, f = ag.g0, ag.forgetting
        reward = self.immediate_reward(state, action)
        nloc, ntau = next_physical(loc, tau, action, event)
        nbel = beliefs

        if loc == NEST:
            # Equation 18 says the pool regenerates in every state. Approaching does
            # not harvest the pool; the intrinsic reward is earned in the object state.
            nG = rest(G, g0, f)
        elif loc in (CAU, CON):
            # One turn is spent in the current object state for either STAY or LEAVE.
            # Harvest/depletion therefore occurs on both actions and on either hazard
            # outcome. The current-state reward is paid before this transition.
            _, nG = harvest(G, self._omega[loc], g0, f)
            if action == STAY:
                nbel = update_counts(beliefs, ntau, bool(event))
        elif loc in (DET_CAU, DET_CON, RETREAT):
            nG = rest(G, g0, f)
        else:  # DEAD is terminal and should not be stepped.
            raise ValueError("cannot step a terminal DEAD state")

        if not self.learn:
            nbel = beliefs
        return (nloc, ntau, round(nG, _G_DECIMALS), nbel), reward


class NCVaRPlanner:
    """Depth-limited expectimax over hyperstates with nested-CVaR backups.

    Results are memoised on ``(hyperstate, depth)``; the cache is valid for a fixed
    ``(task, agent, gamma)`` and is shared across the decisions of one rollout.
    """

    def __init__(
        self,
        task: TaskParams,
        agent: AgentParams,
        horizon: int = 6,
        gamma: float = 0.95,
        learn: bool = True,
    ) -> None:
        validate_alpha(agent.alpha)
        horizon = check_int("horizon", horizon, minimum=1)
        gamma = check_discount("gamma", gamma)
        self.task = task
        self.agent = agent
        self.alpha = agent.alpha
        self.horizon = horizon
        self.gamma = gamma
        self.model = HyperstateModel(task, agent, learn=learn)
        self._cache: dict[tuple[State, int], float] = {}
        self.nodes_expanded = 0

    # -- core recursion ----------------------------------------------------------------------
    def q_value(self, state: State, action: int, depth: int) -> float:
        """Nested-CVaR action value with deterministic reward outside the risk backup."""
        p_event = self.model.event_probability(state, action)
        reward = self.model.immediate_reward(state, action)
        gamma = self.gamma
        if p_event is None:
            s2, _ = self.model.step(state, action, False)
            return reward + gamma * self.value(s2, depth - 1)

        values: list[float] = []
        probs: list[float] = []
        if p_event < 1.0:
            s2, _ = self.model.step(state, action, False)
            values.append(self.value(s2, depth - 1))
            probs.append(1.0 - p_event)
        if p_event > 0.0:
            s2, _ = self.model.step(state, action, True)
            values.append(self.value(s2, depth - 1))
            probs.append(p_event)
        return reward + gamma * cvar(values, probs, self.alpha, check=False)

    def leaf_value(self, state: State) -> float:
        """Value of completing the current bout with the documented quick-completion policy.

        This is a RiskLab finite-horizon boundary approximation, not a value function
        specified by the paper. State/action reward remains deterministic and outside
        the nested-CVaR backup.
        """
        loc = state[0]
        if loc == NEST:
            return 0.0
        if loc == DEAD:
            return -self.task.death_cost
        key = (state, -1)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        actions = legal_actions(loc, state[1], self.task)
        action = actions[0] if len(actions) == 1 else (STAY if state[1] < self.task.min_duration else LEAVE)
        p_event = self.model.event_probability(state, action)
        reward = self.model.immediate_reward(state, action)
        gamma = self.gamma
        if p_event is None:
            s2, _ = self.model.step(state, action, False)
            val = reward + gamma * self.leaf_value(s2)
        else:
            values: list[float] = []
            probs: list[float] = []
            if p_event < 1.0:
                s2, _ = self.model.step(state, action, False)
                values.append(self.leaf_value(s2))
                probs.append(1.0 - p_event)
            if p_event > 0.0:
                s2, _ = self.model.step(state, action, True)
                values.append(self.leaf_value(s2))
                probs.append(p_event)
            val = reward + gamma * cvar(values, probs, self.alpha, check=False)
        self._cache[key] = val
        return val

    def value(self, state: State, depth: int) -> float:
        """Optimal nCVaR value ``V(state)`` with ``depth`` steps of lookahead."""
        loc = state[0]
        if loc == DEAD:
            return -self.task.death_cost
        if depth <= 0:
            return self.leaf_value(state)
        key = (state, depth)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        self.nodes_expanded += 1
        best = -float("inf")
        for a in legal_actions(loc, state[1], self.task):
            q = self.q_value(state, a, depth)
            if q > best:
                best = q
        self._cache[key] = best
        return best

    # -- decision interface ----------------------------------------------------------------------
    def q_values(self, state: State, depth: int | None = None) -> dict[int, float]:
        depth = self.horizon if depth is None else depth
        return {a: self.q_value(state, a, depth) for a in legal_actions(state[0], state[1], self.task)}

    def best_action(self, state: State) -> int:
        """Greedy action; exact ties are broken towards the lowest action id (deterministic)."""
        qs = self.q_values(state)
        if not qs:
            raise ValueError("no legal actions in a terminal state")
        best_a = min(qs)
        best_q = qs[best_a]
        for a in sorted(qs):
            if qs[a] > best_q + 1e-12:
                best_a, best_q = a, qs[a]
        return best_a

    def clear_cache(self) -> None:
        self._cache.clear()
        self.model._step_cache.clear()
        self.nodes_expanded = 0


__all__ = ["HyperstateModel", "NCVaRPlanner", "State", "initial_state"]

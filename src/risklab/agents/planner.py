"""Bayes-adaptive nCVaR planner (Shen & Dayan 2025, Sec. 2.2.5 and 4.1-4.2).

Hyperstate
----------
``(loc, tau, G, beliefs)`` where ``(loc, tau)`` is the physical state, ``G`` the
exploration pool and ``beliefs`` the flat Beta pseudocount tuple of the hazard model.
This is the BAMDP *hyperstate*: the MDP state augmented with the belief over the
unknown transition dynamics.

Bellman equation (paper Eq. 4, adapted to transition-dependent rewards)
-----------------------------------------------------------------------
::

    Q(h, a) = CVaR_alpha  over  s' ~ p_bar(.|h, a)  of  [ r(h, a, s') + gamma * V(h') ]
    V(h)    = max_a Q(h, a)

* ``p_bar`` is the *expected* transition probability under the belief (posterior
  predictive); e.g. detection on reaching duration ``tau`` has probability
  ``h(tau) = 1 - prod_{j<=tau}(1 - mu_j)`` (see :mod:`risklab.models.hazard`).
* ``h'`` contains the belief updated by the transition ``(h, a, s')`` (so the agent
  anticipates that surviving will make it more optimistic -- the "Bayes-adaptive"
  part).
* CVaR is applied at **every** step (nested), i.e. ``alpha`` is a static trait.
* Following the paper, the agent plans by *receding-horizon tree search*: it expands
  the tree to ``horizon`` steps, takes the first action, then re-plans.  Leaf value is
  zero.

Deviations from the paper
-------------------------
* The paper uses depth 5 under its own turn-counting; here ``horizon = 6`` covers the
  longest bout (approach + 3 more turns + leave + retreat) under the turn-counting
  defined in :mod:`risklab.environment.exploration`.
* **Leaf completion.**  The paper does not state its leaf value.  A plain zero leaf
  creates a horizon artifact: plans truncated mid-bout look better than completed ones
  because they never pay the unavoidable cost of leaving.  Leaves therefore carry the
  value of finishing the current bout in the quickest legal way (see
  :meth:`NCVaRPlanner.leaf_value`); the value at the nest is zero (no further bouts).
* **Discounting.**  The paper does not report a discount factor.  Without time preference a
  receding-horizon planner *procrastinates*: waiting at the nest always buys a slightly
  fuller pool, so it would approach only when the pool is at its cap.  A discount
  ``gamma < 1`` (default 0.95 in :func:`risklab.simulation.runner.simulate`) restores
  the economic trade-off between acting now and waiting for regeneration.
* A detection that the agent *imagines* also updates its belief (assumed-density
  projection, see :func:`risklab.models.hazard.update_counts`).  The paper does not
  need this because only negative evidence is ever experienced.
"""

from __future__ import annotations

from risklab._validation import check_discount, check_int
from risklab.config import AgentParams, TaskParams
from risklab.environment.exploration import (
    CAU,
    CON,
    DEAD,
    DET_CAU,
    DET_CON,
    LEAVE,
    NEST,
    STAY,
    WAIT,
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
        self._omega = {CAU: task.omega_cautious, CON: task.omega_confident}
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

    # -- deterministic update given the realised event -----------------------------------------
    def step(self, state: State, action: int, event: bool) -> tuple[State, float]:
        """Next hyperstate and reward given the realised chance ``event`` (memoised)."""
        key = (state, action, event)
        hit = self._step_cache.get(key)
        if hit is None:
            hit = self._step_cache[key] = self._step(state, action, event)
        return hit

    def _step(self, state: State, action: int, event: bool) -> tuple[State, float]:
        loc, tau, G, beliefs = state
        task, ag = self.task, self.agent
        g0, f = ag.g0, ag.forgetting
        nloc, ntau = next_physical(loc, tau, action, event)
        reward = 0.0
        nbel = beliefs
        if loc == NEST:
            if action == WAIT:
                nG = rest(G, g0, f)
            else:
                r, nG = harvest(G, self._omega[nloc], g0, f)
                reward = r - task.travel_cost
        elif loc in (CAU, CON):
            if action == LEAVE:
                nG = rest(G, g0, f)
                reward = -task.travel_cost
            elif event:  # detected on reaching duration tau + 1
                nG = rest(G, g0, f)
                nbel = update_counts(beliefs, ntau, True)
            else:  # survived
                r, nG = harvest(G, self._omega[loc], g0, f)
                reward = r
                nbel = update_counts(beliefs, ntau, False)
        elif loc in (DET_CAU, DET_CON):
            nG = rest(G, g0, f)
            if event:
                reward = -task.death_cost
        else:  # RETREAT
            nG = rest(G, g0, f)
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
        """nCVaR action value of ``action`` at ``state`` with ``depth`` steps left."""
        p_event = self.model.event_probability(state, action)
        gamma = self.gamma
        if p_event is None:
            s2, r = self.model.step(state, action, False)
            return r + gamma * self.value(s2, depth - 1)
        vals: list[float] = []
        probs: list[float] = []
        if p_event < 1.0:
            s2, r = self.model.step(state, action, False)
            vals.append(r + gamma * self.value(s2, depth - 1))
            probs.append(1.0 - p_event)
        if p_event > 0.0:
            s2, r = self.model.step(state, action, True)
            vals.append(r + gamma * self.value(s2, depth - 1))
            probs.append(p_event)
        return cvar(vals, probs, self.alpha, check=False)

    def leaf_value(self, state: State) -> float:
        """Value of *completing the current bout in the quickest way* (no further bouts).

        Follows the fixed completion policy "stay while forced (``tau < min_duration``),
        otherwise leave" and evaluates it with the same nCVaR backup, so truncated plans
        pay the forced hazard / travel cost of finishing a bout that they started.
        """
        loc = state[0]
        if loc in (NEST, DEAD):
            return 0.0
        key = (state, -1)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        actions = legal_actions(loc, state[1], self.task)
        action = actions[0] if len(actions) == 1 else (STAY if state[1] < self.task.min_duration else LEAVE)
        p_event = self.model.event_probability(state, action)
        gamma = self.gamma
        if p_event is None:
            s2, r = self.model.step(state, action, False)
            val = r + gamma * self.leaf_value(s2)
        else:
            vals: list[float] = []
            probs: list[float] = []
            if p_event < 1.0:
                s2, r = self.model.step(state, action, False)
                vals.append(r + gamma * self.leaf_value(s2))
                probs.append(1.0 - p_event)
            if p_event > 0.0:
                s2, r = self.model.step(state, action, True)
                vals.append(r + gamma * self.leaf_value(s2))
                probs.append(p_event)
            val = cvar(vals, probs, self.alpha, check=False)
        self._cache[key] = val
        return val

    def value(self, state: State, depth: int) -> float:
        """Optimal nCVaR value ``V(state)`` with ``depth`` steps of lookahead."""
        loc = state[0]
        if loc == DEAD:
            return 0.0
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
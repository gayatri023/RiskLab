"""Heuristic exploration-bonus pool ``G`` (Shen & Dayan 2025, Sec. 2.2.3 and 4.4).

Mechanism described in the paper
--------------------------------
* The agent has an initial intrinsic "pool" ``G(0) = G0`` of exploration bonus.
* Each turn spent at the object *extracts* reward from the pool and depletes it
  exponentially.  Confident approach harvests faster (``omega_con``) than cautious
  approach (``omega_cau = K * omega_con``, ``K = 0.89 < 1``).
* The pool *regenerates linearly* back towards ``G0`` at the forgetting rate ``f``,
  in **every** state (not only at the nest), up to the cap ``G0``.

Paper equations implemented here (Shen & Dayan, 2025, Eqs. 14-18)
-------------------------------------------------------------------
At an object state with depletion rate ``omega``::

    imagined_intrinsic_reward = omega * G
    G_next = min(G0, (1 - omega) * G + forgetting)

In every state, including the nest, retreat and imagined detection states, the pool
regenerates by ``forgetting`` and is capped at ``G0``.  Away from an object state the
pool update is therefore ``min(G0, G + forgetting)``.  The rates are
``omega_confident = R / G0`` and ``omega_cautious = K * omega_confident`` with
``R=1.1`` and ``K=0.89`` in the paper.  ``TaskParams.depletion_rates`` resolves these
rates for each agent because ``G0`` is an individual parameter.

Reward extraction equals depletion before regeneration; consequently the pool update
is *not* simply ``G - reward`` when forgetting is nonzero.  With forgetting, the
fixed point under uninterrupted harvesting is ``min(G0, forgetting / omega)``.
"""

from __future__ import annotations

from dataclasses import dataclass

from risklab._validation import check_finite, check_nonneg, check_positive

_RTOL = 1e-9  # slack for G marginally above G0 from floating-point rounding


def _harvest_unchecked(G: float, omega: float, g0: float, forgetting: float) -> tuple[float, float]:
    """Hot-path version (used by the planner after its config was validated once)."""
    reward = omega * G
    g_next = (1.0 - omega) * G + forgetting
    return reward, (g_next if g_next < g0 else g0)


def _rest_unchecked(G: float, g0: float, forgetting: float) -> float:
    g_next = G + forgetting
    return g_next if g_next < g0 else g0


def _check_pool_state(G: float, g0: float, forgetting: float) -> tuple[float, float, float]:
    """State invariants: ``G0 > 0``, ``f >= 0``, ``0 <= G <= G0`` (all finite)."""
    g0 = check_positive("g0", g0)
    forgetting = check_nonneg("forgetting", forgetting)
    G = check_nonneg("G", G)
    if G > g0 + _RTOL * max(1.0, g0):
        raise ValueError(f"G must not exceed g0 (pool is capped at G0), got G={G}, g0={g0}")
    return min(G, g0), g0, forgetting


def harvest(G: float, omega: float, g0: float, forgetting: float) -> tuple[float, float]:
    """One turn at the object.  Returns ``(reward, G_next)``; ``reward >= 0`` and ``0 <= G_next <= G0``."""
    G, g0, forgetting = _check_pool_state(G, g0, forgetting)
    omega = check_finite("omega", omega)
    if not (0.0 <= omega <= 1.0):
        raise ValueError(f"omega must be in [0, 1], got {omega}")
    return _harvest_unchecked(G, omega, g0, forgetting)


def rest(G: float, g0: float, forgetting: float) -> float:
    """One turn away from the object: pure linear regeneration capped at ``G0``."""
    G, g0, forgetting = _check_pool_state(G, g0, forgetting)
    return _rest_unchecked(G, g0, forgetting)


@dataclass(frozen=True)
class ExplorationPool:
    """Object-oriented view of the pool dynamics for analysis and tests."""

    g0: float
    forgetting: float
    omega_confident: float
    k_cautious: float  # required: there is no 'default' K, to avoid silent disagreement with TaskParams

    def __post_init__(self) -> None:
        check_positive("g0", self.g0)
        check_nonneg("forgetting", self.forgetting)
        if not (0.0 < check_finite("omega_confident", self.omega_confident) < 1.0):
            raise ValueError("omega_confident must be in (0, 1)")
        if not (0.0 < check_finite("k_cautious", self.k_cautious) <= 1.0):
            raise ValueError("k_cautious must be in (0, 1]")

    @classmethod
    def from_params(cls, task, agent) -> ExplorationPool:
        """Build the pool using the agent-specific ``G0``-dependent paper rates."""
        _, omega_confident = task.depletion_rates(agent.g0)
        return cls(
            g0=agent.g0,
            forgetting=agent.forgetting,
            omega_confident=omega_confident,
            k_cautious=task.k_cautious,
        )

    @property
    def omega_cautious(self) -> float:
        return self.k_cautious * self.omega_confident

    def omega(self, confident: bool) -> float:
        return self.omega_confident if confident else self.omega_cautious

    def harvest(self, G: float, confident: bool) -> tuple[float, float]:
        return harvest(G, self.omega(confident), self.g0, self.forgetting)

    def rest(self, G: float) -> float:
        return rest(G, self.g0, self.forgetting)

    def steady_state_at_object(self, confident: bool) -> float:
        """Fixed point of uninterrupted harvesting: ``min(G0, f / omega)``."""
        w = self.omega(confident)
        return min(self.g0, self.forgetting / w)

    def trace(self, schedule: list[str]) -> list[float]:
        """Pool trajectory for a schedule of ``'rest' | 'cautious' | 'confident'`` turns.

        Returns ``[G(0), G(1), ..., G(n)]``.
        """
        G = self.g0
        out = [G]
        for step in schedule:
            if step == "rest":
                G = self.rest(G)
            elif step in ("cautious", "confident"):
                _, G = self.harvest(G, step == "confident")
            else:
                raise ValueError(f"unknown schedule entry {step!r}")
            out.append(G)
        return out
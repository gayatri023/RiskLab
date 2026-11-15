"""Heuristic exploration-bonus pool ``G`` (Shen & Dayan 2025, Sec. 2.2.3 and 4.4).

Mechanism described in the paper
--------------------------------
* The agent has an initial intrinsic "pool" ``G(0) = G0`` of exploration bonus.
* Each turn spent at the object *extracts* reward from the pool and depletes it
  exponentially.  Confident approach harvests faster (``omega_con``) than cautious
  approach (``omega_cau = K * omega_con``, ``K = 0.89 < 1``).
* The pool *regenerates linearly* back towards ``G0`` at the forgetting rate ``f``,
  in **every** state (not only at the nest), up to the cap ``G0``.

Concrete update rules implemented here
--------------------------------------
The equations (paper Eq. 14-19) are rendered as images in the HTML version, so the
formulas below are a *reconstruction from the prose* and are flagged as such in
``RESEARCH_NOTES.md``::

    at the object (rate omega):   reward = omega * G
                                  G'     = min(G0, (1 - omega) * G + f)
    elsewhere:                    reward = 0
                                  G'     = min(G0, G + f)

Hence ``reward = G - (1 - omega) G``: reward extracted equals the amount depleted
(conservation, tested), and ``G`` decays like ``(1 - omega)^n`` while at the object
without forgetting (paper: "exponential decrease").  With forgetting, repeated
harvesting at rate ``omega`` has the fixed point ``G* = f / omega``.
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
        """Build the pool from the planner's own ``TaskParams`` / ``AgentParams`` (one source of truth)."""
        return cls(g0=agent.g0, forgetting=agent.forgetting, omega_confident=task.omega_confident,
                   k_cautious=task.k_cautious)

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
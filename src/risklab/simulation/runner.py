"""Episode runner: couples :class:`ExplorerAgent` with :class:`ExplorationEnv`."""

from __future__ import annotations

import json
import platform
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from risklab._validation import check_discount, check_int
from risklab.agents.explorer import ExplorerAgent
from risklab.config import AgentParams, TaskParams
from risklab.environment.exploration import DEAD, ExplorationEnv


@dataclass
class Trajectory:
    """Per-turn record of one episode.

    Arrays have length ``n_turns``; entry ``t`` describes the state *at the start* of turn
    ``t`` and the action/reward of that turn.  After death the remaining turns are
    filled with ``DEAD`` / zero reward.
    """

    locs: np.ndarray
    taus: np.ndarray
    pools: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    detections: int
    died: bool
    final_belief_counts: tuple[float, ...]
    root_value: float
    seed: int | None
    planner_nodes: int = 0
    extra: dict[str, Any] = field(default_factory=dict)
    n_steps_executed: int = -1  # turns actually simulated (< n_turns after early death)
    termination_reason: str = "horizon"  # "horizon" | "death"

    def __post_init__(self) -> None:
        if self.n_steps_executed < 0:
            self.n_steps_executed = int(self.locs.size)

    @property
    def n_turns(self) -> int:
        return int(self.locs.size)

    @property
    def cumulative_reward(self) -> float:
        return float(self.rewards.sum())


def simulate(
    task: TaskParams,
    params: AgentParams,
    n_turns: int = 200,
    horizon: int = 6,
    gamma: float = 0.95,
    true_theta: Sequence[float] | None = None,
    seed: int | None = None,
    learn: bool = True,
) -> Trajectory:
    """Simulate one episode.

    With ``true_theta=None`` (default, as in the paper) the world contains no predator,
    so the trajectory is a deterministic function of ``(task, params, horizon)`` and
    ``seed`` is irrelevant.  With a ``true_theta`` the episode is stochastic and
    reproducible given ``seed``.
    """
    n_turns = check_int("n_turns", n_turns, minimum=1)
    horizon = check_int("horizon", horizon, minimum=1)
    gamma = check_discount("gamma", gamma)
    env = ExplorationEnv(task, true_theta=true_theta, seed=seed)
    agent = ExplorerAgent(task, params, horizon=horizon, gamma=gamma, learn=learn)
    root_value = agent.root_value()

    locs = np.full(n_turns, DEAD, dtype=np.int8)
    taus = np.zeros(n_turns, dtype=np.int8)
    pools = np.zeros(n_turns, dtype=float)
    actions = np.full(n_turns, -1, dtype=np.int8)
    rewards = np.zeros(n_turns, dtype=float)
    detections = 0
    died = False

    for t in range(n_turns):
        if env.terminal:
            break
        loc, tau, G, _ = agent.state
        if (loc, tau) != (env.loc, env.tau):  # pragma: no cover - invariant check
            raise RuntimeError(f"agent/environment desynchronised at turn {t}")
        locs[t], taus[t], pools[t] = loc, tau, G
        a = agent.act()
        obs = env.step(a)
        rewards[t] = agent.observe(a, obs.event)
        # The planner represents death as the terminal utility V(DEAD)=-death_cost.
        # In a realised trajectory, record that same cost on the transition that dies.
        if obs.died:
            rewards[t] -= task.death_cost
        actions[t] = a
        detections += int(obs.detected)
        if obs.died:
            died = True

    return Trajectory(
        locs=locs,
        taus=taus,
        pools=pools,
        actions=actions,
        rewards=rewards,
        detections=detections,
        died=died,
        final_belief_counts=agent.state[3],
        root_value=root_value,
        seed=seed,
        planner_nodes=agent.planner.nodes_expanded,
        n_steps_executed=int(np.count_nonzero(actions >= 0)),
        termination_reason="death" if died else "horizon",
    )


def write_manifest(
    path: str | Path,
    *,
    experiment: str,
    task: TaskParams,
    seed: int | None,
    config: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> Path:
    """Record everything needed to reproduce a run (PRD Sec. 12, "Reproducibility")."""
    import scipy

    import risklab

    manifest = {
        "experiment": experiment,
        "risklab_version": risklab.__version__,
        "seed": seed,
        "task_params": task.to_dict(),
        "config": config,
        "software": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "platform": platform.platform(),
        },
        "command": " ".join(sys.argv),
    }
    if extra:
        manifest["extra"] = extra
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, default=str))
    return path

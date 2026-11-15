"""Shared helpers for the experiment scripts."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from risklab import simulate  # noqa: E402
from risklab.config import AgentParams  # noqa: E402
from risklab.fitting.parameters import vector_to_agent  # noqa: E402
from risklab.fitting.summary_stats import summarise, summary_vector  # noqa: E402
from risklab.presets import DEFAULT_TASK, REFERENCE_AGENTS  # noqa: E402
from risklab.simulation.runner import write_manifest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
N_TURNS = 200
BASE_THETA = np.array([1.0, 125.0, 0.22, 0.20, 0.10, 0.05, 0.18 / (0.95 * np.sqrt(0.2 * 0.8)),
                       0.14 / (0.95 * np.sqrt(0.1 * 0.9)), 0.10 / (0.95 * np.sqrt(0.05 * 0.95))])
PHENO_COLORS = {"avoidant": "#bbbbbb", "timid": "#d95f02", "intermediate": "#7570b3", "brave": "#1b9e77"}
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 9, "axes.titlesize": 10})


def results_dir(name: str) -> Path:
    d = ROOT / "results" / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_fig(fig, name: str) -> Path:
    out = ROOT / "figures" / f"{name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def run_theta(theta, n_turns: int = N_TURNS, task=DEFAULT_TASK, **kw):
    traj = simulate(task, vector_to_agent(theta), n_turns=n_turns, **kw)
    return traj, summarise(traj)


def run_agent(agent: AgentParams, n_turns: int = N_TURNS, task=DEFAULT_TASK, **kw):
    traj = simulate(task, agent, n_turns=n_turns, **kw)
    return traj, summarise(traj)


def manifest(name: str, config: dict, seed=None, extra=None):
    return write_manifest(results_dir(name) / "manifest.json", experiment=name, task=DEFAULT_TASK,
                          seed=seed, config=config, extra=extra)


__all__ = ["BASE_THETA", "DEFAULT_TASK", "N_TURNS", "PHENO_COLORS", "REFERENCE_AGENTS", "json",
           "manifest", "np", "plt", "results_dir", "run_agent", "run_theta", "save_fig",
           "summary_vector", "vector_to_agent"]

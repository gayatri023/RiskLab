"""Behavioural summary statistics (bouts, phases) extracted from trajectories.

Mirrors the *spirit* of the paper's abstraction (Sec. 2.1, 4.5): behaviour is reduced to
phase transition times, phase-averaged bout durations and a frequency ratio.  The paper
fits a group-specific subset of statistics with piecewise-linear normalisers; here a single
fixed-length vector is used so that one distance works for every phenotype.  This is a
documented simplification (see RESEARCH_NOTES.md).

Definitions (all in model turns)
--------------------------------
bout            maximal run of turns at the object (``CAU`` or ``CON``)
period          turns between the starts of consecutive bouts
t_confident     start turn of the first confident bout (``n_turns`` if none)
t_steady        first turn after which the agent waits >= 2 consecutive turns at the nest
                between bouts (``n_turns`` if it never does) -- the paper's peak->steady
                transition ("starts spending > 1 consecutive turns at the nest")
freq_ratio      mean period before ``t_steady`` / mean period after it  (in (0, 1]; 1 if no
                steady phase); a period counts as 'after' if the next bout starts later than
                ``t_steady``
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from risklab.environment.exploration import CAU, CON, NEST
from risklab.simulation.runner import Trajectory

STAT_NAMES = (
    "t_confident",
    "t_steady",
    "dur_cautious",
    "dur_confident",
    "freq_ratio",
    "frac_time_object",
    "frac_confident_bouts",
)


@dataclass(frozen=True)
class Bout:
    start: int
    kind: str  # "cautious" | "confident"
    duration: int


def extract_bouts(locs: np.ndarray) -> list[Bout]:
    out: list[Bout] = []
    i, n = 0, len(locs)
    while i < n:
        if locs[i] in (CAU, CON):
            kind_loc, j = locs[i], i
            while j < n and locs[j] == kind_loc:
                j += 1
            out.append(Bout(i, "confident" if kind_loc == CON else "cautious", j - i))
            i = j
        else:
            i += 1
    return out


def steady_state_turn(locs: np.ndarray, bouts: list[Bout]) -> int | None:
    """First turn at which the agent dwells >= 2 consecutive turns at the nest."""
    run, start = 0, 0
    for t, loc in enumerate(locs):
        if loc == NEST:
            if run == 0:
                start = t
            run += 1
            if run >= 2 and bouts and t > bouts[0].start:
                return start
        else:
            run = 0
    return None


def nest_dwell_runs(locs: np.ndarray) -> list[tuple[int, int]]:
    """``(start, length)`` of every maximal run of consecutive ``NEST`` turns."""
    runs, i, n = [], 0, len(locs)
    while i < n:
        if locs[i] == NEST:
            j = i
            while j < n and locs[j] == NEST:
                j += 1
            runs.append((i, j - i))
            i = j
        else:
            i += 1
    return runs


def summarise(traj: Trajectory) -> dict[str, float]:
    """Fixed-length behavioural summary (see module docstring).

    Only the turns that were actually executed are used.  If the agent died early the remaining
    turns were never observed: the summary is flagged ``censored = 1.0`` and "never happened"
    sentinels (``t_confident``, ``t_steady``) equal the executed length, which means *not observed
    yet*, not *did not occur*.
    """
    locs = traj.locs[: traj.n_steps_executed]
    n = len(locs)
    bouts = extract_bouts(locs)
    cau = [b.duration for b in bouts if b.kind == "cautious"]
    con = [b.duration for b in bouts if b.kind == "confident"]
    t_con = next((b.start for b in bouts if b.kind == "confident"), None)
    t_steady = steady_state_turn(locs, bouts)
    starts = np.array([b.start for b in bouts])
    if t_steady is not None and len(starts) >= 3:
        periods = np.diff(starts)
        # a period belongs to the steady phase if the *next* bout starts after steady-state onset
        before = periods[starts[1:] <= t_steady]
        after = periods[starts[1:] > t_steady]
        ratio = float(before.mean() / after.mean()) if len(before) and len(after) else 1.0
    else:
        ratio = 1.0
    obj_turns = int(np.isin(locs, (CAU, CON)).sum())
    return {
        "n_executed": float(n),
        "censored": float(traj.termination_reason != "horizon"),
        "n_bouts": float(len(bouts)),
        "t_confident": float(t_con if t_con is not None else n),
        "t_steady": float(t_steady if t_steady is not None else n),
        "dur_cautious": float(np.mean(cau)) if cau else 0.0,
        "dur_confident": float(np.mean(con)) if con else 0.0,
        "freq_ratio": min(ratio, 1.0),
        "frac_time_object": obj_turns / n,
        "frac_confident_bouts": (len(con) / len(bouts)) if bouts else 0.0,
        "n_cautious_bouts": float(len(cau)),
        "n_confident_bouts": float(len(con)),
        "mean_period": float(np.diff(starts).mean()) if len(starts) > 1 else float(n),
        "nest_turns": float((locs == NEST).sum()),
    }


def summary_vector(traj: Trajectory, max_duration: int = 4) -> np.ndarray:
    """Normalised statistic vector in ``[0, 1]^7`` used for the ABC distance."""
    s = summarise(traj)
    n = s["n_executed"]
    return np.array(
        [
            s["t_confident"] / n,
            s["t_steady"] / n,
            s["dur_cautious"] / max_duration,
            s["dur_confident"] / max_duration,
            s["freq_ratio"],
            s["frac_time_object"],
            s["frac_confident_bouts"],
        ]
    )


def classify_phenotype(traj: Trajectory) -> str:
    """Coarse paper-style group: ``timid`` / ``intermediate`` / ``brave`` / ``avoidant``."""
    s = summarise(traj)
    if s["n_bouts"] == 0:
        return "avoidant"
    if s["n_confident_bouts"] == 0:
        return "timid"
    return "brave" if s["t_steady"] < s["n_executed"] else "intermediate"

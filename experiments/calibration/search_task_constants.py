"""Random search for hand-calibrated task constants (see RESEARCH_NOTES.md).

Scores task constants by whether a "brave" reference agent shows the qualitative
phenotype described in the paper (cautious start -> confident approach -> longer
bouts -> lower steady-state frequency) while a "timid" reference agent stays cautious.
This is *calibration of an independent model*, not fitting to the animal data.
"""
from __future__ import annotations

import json
import sys

import numpy as np

from risklab import AgentParams, TaskParams, simulate
from risklab.environment.exploration import CAU, CON


def bouts(tr):
    out, i, L = [], 0, tr.locs
    while i < len(L):
        if L[i] in (CAU, CON):
            k, j = L[i], i
            while j < len(L) and L[j] == k:
                j += 1
            out.append((i, int(k == CON), j - i))
            i = j
        else:
            i += 1
    return out


def score_brave(tr):
    b = bouts(tr)
    if len(b) < 8:
        return 0.0, {}
    kinds = [x[1] for x in b]
    durs = [x[2] for x in b]
    starts = [x[0] for x in b]
    first_con = kinds.index(1) if 1 in kinds else None
    s = 0.0
    s += 1.0 if kinds[0] == 0 else 0.0                      # starts cautious
    s += 1.0 if first_con is not None else 0.0              # becomes confident
    if first_con is not None and first_con >= 2:
        s += 1.0                                            # not instantly
    s += 1.0 if np.mean(durs[-5:]) >= 3 else (0.5 if np.mean(durs[-5:]) > np.mean(durs[:3]) else 0.0)
    per = np.diff(starts)
    if len(per) >= 8:
        early, late = np.mean(per[:4]), np.mean(per[-4:])
        s += 1.0 if late / early >= 1.8 else 0.0            # frequency declines
    return s, dict(n=len(b), first_con=first_con, d0=durs[:3], d1=durs[-3:], per0=float(np.mean(per[:4])), per1=float(np.mean(per[-4:])))


def score_timid(tr):
    b = bouts(tr)
    kinds = [x[1] for x in b]
    return (1.0 if (len(b) >= 4 and sum(kinds) == 0) else 0.0), dict(n=len(b))


def main(n_samples, seed):
    rng = np.random.default_rng(seed)
    brave_prior = dict(hazard_means=(0.20, 0.10, 0.05), hazard_stds=(0.18, 0.14, 0.10))
    timid_prior = dict(hazard_means=(0.25, 0.35, 0.40), hazard_stds=(0.06, 0.06, 0.06))
    results = []
    for _ in range(n_samples):
        tc = dict(
            omega_confident=float(rng.uniform(0.015, 0.08)),
            k_cautious=float(rng.uniform(0.5, 0.9)),
            travel_cost=float(rng.uniform(0.2, 1.0)),
            death_cost=float(rng.uniform(15, 60)),
            p_death_confident=float(rng.uniform(0.4, 0.8)),
            p_death_cautious=float(rng.uniform(0.1, 0.3)),
        )
        g0 = float(rng.uniform(30, 200)); f = float(rng.uniform(0.05, 0.6))
        task = TaskParams(**tc)
        sb, info = score_brave(simulate(task, AgentParams(alpha=1.0, g0=g0, forgetting=f, **brave_prior), n_turns=200))
        if sb < 4:
            continue
        st, _ = score_timid(simulate(task, AgentParams(alpha=0.6, g0=g0, forgetting=f, **timid_prior), n_turns=200))
        results.append(dict(score=sb + st, task=tc, g0=g0, f=f, info=info))
    results.sort(key=lambda r: -r["score"])
    json.dump(results[:15], sys.stdout, indent=1, default=float)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))

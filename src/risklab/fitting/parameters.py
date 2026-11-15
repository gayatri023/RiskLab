"""Nine-dimensional fitted parameter vector and its uniform prior box.

``theta = [alpha, G0, f, mu_2, mu_3, mu_4, flex_2, flex_3, flex_4]``

The paper samples hazard-prior ``(mean, std)`` uniformly and discards infeasible pairs.
To keep a plain uniform box prior with no rejection, the spread is re-parameterised as a
*flexibility* ``flex in (0, 1)`` with ``std = flex * sqrt(mu (1 - mu)) * FLEX_MAX``;
``flex -> 1`` is a diffuse (high-variance, flexible) prior and ``flex -> 0`` a sharp
(inflexible) one.  This is a documented departure from the paper.
"""

from __future__ import annotations

import numpy as np

from risklab.config import AgentParams

PARAM_NAMES = ("alpha", "g0", "forgetting", "mu_2", "mu_3", "mu_4", "flex_2", "flex_3", "flex_4")
N_PARAMS = len(PARAM_NAMES)
FLEX_MAX = 0.95  # std <= 0.95 * sqrt(mu(1-mu)) keeps kappa > 0

DEFAULT_LOWER = np.array([0.1, 20.0, 0.02, 0.02, 0.02, 0.02, 0.10, 0.10, 0.10])
DEFAULT_UPPER = np.array([1.0, 200.0, 0.80, 0.60, 0.60, 0.60, 0.95, 0.95, 0.95])


def check_theta(theta, lower=None, upper=None) -> np.ndarray:
    """Finite float copy of ``theta`` (shape ``(9,)``), optionally required to lie in ``[lower, upper]``."""
    try:
        arr = np.array(theta, dtype=float)
    except (TypeError, ValueError) as err:
        raise ValueError("theta must be a numeric vector") from err
    if arr.shape != (N_PARAMS,):
        raise ValueError(f"theta must have shape ({N_PARAMS},), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("theta must contain only finite values")
    for bound, name, outside in ((lower, "lower", lambda a, b: a < b), (upper, "upper", lambda a, b: a > b)):
        if bound is not None:
            b = np.asarray(bound, dtype=float)
            if b.shape != (N_PARAMS,):
                raise ValueError(f"{name} must have shape ({N_PARAMS},), got {b.shape}")
            bad = np.flatnonzero(outside(arr, b))
            if bad.size:
                raise ValueError(f"theta outside the {name} bound for: {[PARAM_NAMES[i] for i in bad]}")
    return arr


def vector_to_agent(theta: np.ndarray) -> AgentParams:
    theta = check_theta(theta)
    mus, flex = theta[3:6], theta[6:9]
    if np.any(mus <= 0.0) or np.any(mus >= 1.0):
        raise ValueError(f"hazard means mu_k must lie in (0, 1), got {mus.tolist()}")
    if np.any(flex <= 0.0) or np.any(flex > 1.0):
        raise ValueError(f"flexibilities flex_k must lie in (0, 1], got {flex.tolist()}")
    stds = tuple(FLEX_MAX * theta[6 + k] * np.sqrt(mus[k] * (1 - mus[k])) for k in range(3))
    return AgentParams(
        alpha=float(theta[0]),
        g0=float(theta[1]),
        forgetting=float(theta[2]),
        hazard_means=tuple(float(m) for m in mus),
        hazard_stds=tuple(float(s) for s in stds),
    )


def agent_to_vector(p: AgentParams) -> np.ndarray:
    means = np.asarray(p.hazard_means, dtype=float)
    stds = np.asarray(p.hazard_stds, dtype=float)
    if means.shape != (3,) or stds.shape != (3,):
        raise ValueError("agent must have exactly three hazard (mean, std) pairs")
    if not np.all(np.isfinite(means)) or np.any(means <= 0.0) or np.any(means >= 1.0):
        raise ValueError(f"hazard means must lie in (0, 1) to be encoded, got {means.tolist()}")
    if not np.all(np.isfinite(stds)) or np.any(stds <= 0.0):
        raise ValueError(f"hazard stds must be finite and positive, got {stds.tolist()}")
    flex = stds / (FLEX_MAX * np.sqrt(means * (1 - means)))
    return np.array([p.alpha, p.g0, p.forgetting, *means, *flex])
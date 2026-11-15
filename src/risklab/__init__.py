"""RiskLab: risk-sensitive Bayes-adaptive exploration (research-inspired implementation).

Inspired by Shen & Dayan (2025), *Individual differences in tail risk sensitive
exploration using Bayes-adaptive Markov decision processes*, eLife.  This is an
independent, scoped re-implementation, **not** a replication of the published fits.
"""

__version__ = "0.1.0"

from risklab.config import AgentParams, TaskParams  # noqa: E402
from risklab.simulation.runner import Trajectory, simulate  # noqa: E402

__all__ = ["AgentParams", "TaskParams", "Trajectory", "simulate", "__version__"]

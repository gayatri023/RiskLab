# Invalidated phase-robustness output

The former `experiments/run_phase_robustness.py` reported seed-to-seed phenotype
stability and 95% Wilson confidence intervals while calling
`simulate(..., true_theta=None)`. The simulation contract explicitly states that
this world has no real predator and that its trajectories are deterministic for
fixed task, agent and planner settings; the random seed is irrelevant.

In the saved run, each of the five selected parameter configurations produced one
unique trajectory across all 30 nominal replicates. Those repeated rows are not
independent stochastic trials. The Wilson intervals and pooled replicate rates
must therefore **not** be used as uncertainty estimates or robustness evidence.

The original phase-coverage experiment remains a valid deterministic parameter-space
diagnostic for its stated box and settings. Its 120/128 avoidant, 3 phase-incomplete,
2 intermediate, 2 timid and 1 brave outcomes are not phenotype prevalence estimates.

Use `experiments/run_seed_invariance.py` for a deterministic seed-invariance check.
A future stochastic stress test must pass an explicit `true_theta` vector, report
that artificial predator environment in its manifest, and remain separate from the
paper's no-predator behavioural experiment.

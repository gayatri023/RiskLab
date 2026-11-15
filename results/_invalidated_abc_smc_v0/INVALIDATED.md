# Invalidated results (ABC-SMC v0.1.0)

Everything in this folder and in `figures/_invalidated_abc_smc_v0/` was produced by the first ABC-SMC
implementation, which (a) filled populations that missed the particle target with the closest
*rejected* candidates and (b) weighted a truncated Gaussian proposal as if it were untruncated.

Evidence: `docs/audits/ABC_SMC_AUDIT.md` (1 of 5 noisy-condition agents has 8/40 final particles with
distance above the recorded epsilon; intermediate populations were not stored and cannot be audited;
the old known-posterior unit test passed with 166/400 relabelled particles).

These files are kept only so the audit is reproducible. **Do not cite them.** Regenerated results are in
`results/parameter_recovery_*`.

Not affected (do not use ABC-SMC): Exp. 1-4 sensitivity results, the profile diagnostic
(`results/parameter_recovery/profile_*.csv`) and Exp. 6 model comparison.

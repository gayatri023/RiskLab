# RiskLab review patch notes

This patch bundle addresses confirmed issues found while reviewing the uploaded
RiskLab snapshot.

## Files

- `experiments/run_seed_invariance.py`: replacement deterministic reproducibility check.
- `experiments/run_phase_robustness.py`: fail-fast deprecation wrapper; prevents the old
  invalid Wilson-interval analysis from being rerun accidentally.
- `experiments/run_all.ps1`: Windows PowerShell equivalent of `run_all.sh`.
- `experiments/run_quick.ps1`: Windows PowerShell equivalent of `make quick`.
- `docs/INVALIDATED_PHASE_ROBUSTNESS.md`: provenance note for old robustness outputs.

## Apply

Copy the files into the matching directories of the working RiskLab repository,
replacing the old `experiments/run_phase_robustness.py`. Do not replace historical
result files with the new seed-invariance output; keep the old output quarantined
and label it invalidated.

## Windows commands

From the repository root, after installing the project in `.venv`:

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m pytest -m slow
.\.venv\Scripts\python.exe -m compileall -q src tests experiments examples
.\experiments\run_quick.ps1
# Full experiment batch (CPU-intensive; same sequence as run_all.sh):
.\experiments\run_all.ps1
# Deterministic seed-invariance check after phase coverage exists:
.\.venv\Scripts\python.exe experiments\run_seed_invariance.py --seed-checks 3
```

If PowerShell blocks local scripts under the current execution policy, invoke the
script for this process only with:

```powershell
powershell -ExecutionPolicy Bypass -File .\experiments\run_quick.ps1
```

## Validation performed on the reconstructed review copy

- `PYTHONPATH=src python -m pytest`: 464 passed, 1 deselected.
- `PYTHONPATH=src python -m pytest -m slow`: 1 passed, 464 deselected.
- `python -m compileall -q src tests experiments examples`: passed.
- Wheel build with `pip wheel --no-deps --no-build-isolation`: passed.
- Ruff was unavailable in this review environment; it has not been revalidated here.

The uploaded archive had directory paths stripped and duplicate basenames. The
review copy's layout was reconstructed from file order and imports, so this bundle
is a focused patch, not a claim that the archive preserves the original Git tree.
Rerun the commands in the actual working repository before committing.

Additional documentation corrections in this bundle:

- `README.md`, `docs/REVIEW_STATUS.md`, and `RESEARCH_NOTES.md` now reflect the 464-test
  reconstructed review run rather than the stale 417-test count.
- `README.md` and `results/_invalidated_abc_smc_v0/INVALIDATED.md` point to the actual
  `docs/ABC_SMC_AUDIT.md` location.
- `docs/README.md` now says the animal dataset was not ingested, rather than implying it was
  inaccessible. The authors' public repository documents the raw source files and preprocessing
  workflow.
- `experiments/run_model_comparison.py` has a stale comment corrected: the code uses the
  SHA-256-based `stable_seed`, not Python's process-randomised `hash()`.
- `Makefile` now includes `experiments/` in its Ruff target.

The PowerShell launchers were reviewed for paths and argument forwarding but could not be
executed in this Linux review container because PowerShell is not installed. Run them in the
actual Windows virtual environment before committing.

#!/usr/bin/env bash
# Reproduce every result and figure.  Total ~1 h 15 min on one CPU core (simulations are CPU-bound).
set -euo pipefail
cd "$(dirname "$0")"
python fig_mechanisms.py                                                                   # mechanism figure
python run_sensitivity.py                                                                  # Exp. 1-4   (~1 min)
python run_recovery.py --k 10 --noise 0.0  --tag clean --particles 40 --pops 4 --cap 1000   # Exp. 5     (~30 min)
python run_recovery.py --k 5  --noise 0.05 --tag noisy --particles 40 --pops 4 --cap 1000   # Exp. 5b    (~15 min)
python analyze_recovery.py                                                                 # metrics + figures
python run_profile_identifiability.py                                                      # Exp. 5c    (~7 min)
python run_model_comparison.py                                                             # Exp. 6     (~5 min)

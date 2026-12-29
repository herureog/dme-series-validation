#!/bin/sh
# Full reproduction, about 120 min on two cores. "sh run_all.sh 10" uses 10 bootstrap samples for a quick trial.
set -e; cd "$(dirname "$0")"; mkdir -p results
python3 01_fit.py; python3 verify_independent.py; python3 02_bootstrap.py ${1:-200}; python3 03_validation.py; python3 04_summary.py; python3 06_seed_test.py; python3 07_hydrogen_rich.py; python3 08_hydrogen_balance.py; python3 09_extrapolation.py; python3 10_parity.py; python3 11_synthetic.py; python3 12_sensitivity.py; python3 13_error_structure.py; python3 14_balanced_ann.py; python3 15_rate_estimation.py; python3 16_number_of_experiments.py; python3 05_figures.py

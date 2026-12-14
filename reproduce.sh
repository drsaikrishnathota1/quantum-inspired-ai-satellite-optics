#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/code"
export OPENBLAS_NUM_THREADS=1
for script in study baseline matched figures verify; do
    python "$script.py"
done
cd ../advanced
python stress.py
python audit.py
python plot.py
cd ../audit
python sensitivity.py
cd ../check
python paired.py
python grid.py
cd ../decision
for script in select_probe confirm verify_rule drift plot_rule; do
    python "$script.py"
done

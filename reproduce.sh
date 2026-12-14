#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/code"
export OPENBLAS_NUM_THREADS=1
for script in study baseline matched figures verify; do
    python "$script.py"
done

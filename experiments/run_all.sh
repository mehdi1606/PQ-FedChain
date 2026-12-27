#!/usr/bin/env sh
# Executes every preregistered run through the provenance wrapper (tools/run_experiment.py).
set -u
cd "$(dirname "$0")/.."
PY="$(pwd)/.venv/Scripts/python.exe"; [ -x "$PY" ] || PY="$(pwd)/.venv/bin/python"  # absolute: Windows CreateProcess ignores cwd for relative paths
run() { "$PY" tools/run_experiment.py --config "experiments/configs/$1.yaml" --seed "$2" -- "$PY" -m "experiments.$3" --config "experiments/configs/$1.yaml" --seed "$2"; }
for s in 0 1 2 3 4 5 6 7 8 9; do
  for st in classical pq hybrid; do run "E2_$st" $s e2_crypto; done
done
for s in 0 1 2 3 4 5 6 7 8 9; do run E2_primitives $s e2_primitives; done
for s in 0 1 2 3 4 5 6 7 8 9; do run E1_utility $s e1_utility; done
for s in 0 1 2 3 4 5 6 7 8 9; do run E3_gas $s e3_gas; done
echo ALL_RUNS_FINISHED

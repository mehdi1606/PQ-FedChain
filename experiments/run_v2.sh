#!/usr/bin/env sh
# Post-review exploratory runs (preregistration Addendum A). Stack order within each seed is a
# seeded random permutation; every run goes through the provenance wrapper.
set -u
cd "$(dirname "$0")/.."
PY="$(pwd)/.venv/Scripts/python.exe"; [ -x "$PY" ] || PY="$(pwd)/.venv/bin/python"
done_already() { "$PY" -c "import json,sys,pathlib; p=pathlib.Path('experiments/runs/index.jsonl'); rows=[json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []; sys.exit(0 if any(r['status']=='completed' and pathlib.Path(r['config_path']).stem==sys.argv[1] and r['seed']==int(sys.argv[2]) for r in rows) else 1)" "$1" "$2"; }
run() { if done_already "$1" "$2"; then echo "skip $1 seed $2 (completed)"; return; fi; "$PY" tools/run_experiment.py --config "experiments/configs/$1.yaml" --seed "$2" -- "$PY" -m "experiments.$3" --config "experiments/configs/$1.yaml" --seed "$2"; }
for s in 0 1 2 3 4 5 6 7 8 9; do
  for st in $("$PY" -c "import random,sys; r=random.Random(int(sys.argv[1])); x=['classical','pq','hybrid']; r.shuffle(x); print(' '.join(x))" "$s"); do
    run "E2v2_$st" $s e2_crypto
  done
done
for s in 0 1 2 3 4; do run E3v2_gas $s e3_gas_v2; done
run E0_dataset 0 e0_dataset
echo ALL_V2_RUNS_FINISHED

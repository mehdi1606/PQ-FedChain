#!/usr/bin/env sh
# Round-2 review exploratory runs (preregistration Addendum B): gas of the v3 registry.
# Every run goes through the provenance wrapper; (config, seed) pairs already completed are skipped.
set -u
cd "$(dirname "$0")/.."
PY="$(pwd)/.venv/Scripts/python.exe"; [ -x "$PY" ] || PY="$(pwd)/.venv/bin/python"
done_already() { "$PY" -c "import json,sys,pathlib; p=pathlib.Path('experiments/runs/index.jsonl'); rows=[json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []; sys.exit(0 if any(r['status']=='completed' and pathlib.Path(r['config_path']).stem==sys.argv[1] and r['seed']==int(sys.argv[2]) for r in rows) else 1)" "$1" "$2"; }
run() { if done_already "$1" "$2"; then echo "skip $1 seed $2 (completed)"; return; fi; "$PY" tools/run_experiment.py --config "experiments/configs/$1.yaml" --seed "$2" -- "$PY" -m "experiments.$3" --config "experiments/configs/$1.yaml" --seed "$2"; }
for s in 0 1 2 3 4; do run E3v3_gas $s e3_gas_v2; done
echo ALL_V3_RUNS_FINISHED

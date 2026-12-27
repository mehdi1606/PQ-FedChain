"""Python bridge to contracts/evm/gas.mjs (ethereumjs EVM)."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "contracts" / "evm" / "gas.mjs"


def run(txs: list[dict], n_hospitals: int, hardfork: str = "prague") -> dict:
    req = json.dumps({"hardfork": hardfork, "n_hospitals": n_hospitals, "txs": txs})
    p = subprocess.run(["node", "--no-warnings", str(SCRIPT)], input=req, capture_output=True, text=True,
                       cwd=SCRIPT.parent)
    if p.returncode != 0:
        raise RuntimeError(p.stderr[-2000:])
    return json.loads(p.stdout)

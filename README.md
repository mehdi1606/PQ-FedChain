# PQ-FedChain

Prototype code for *PQ-FedChain: A Prototype and Cost Study of Layer-by-Layer Post-Quantum
Protection for Ledger-Coordinated Federated Learning*.

The prototype combines ML-KEM-768 authenticated pairwise-masked secure aggregation,
ML-DSA-65 signed model updates, and an EVM registry contract that anchors one Merkle
commitment per training round. This repository holds the code only: the prototype, the
smart contract, the tests, and the experiment and analysis scripts.

This is research code. It has not been audited and is not meant for production use.

## Contents

| Path | What it is |
|---|---|
| `src/pqfc/` | Prototype: secure aggregation, signed updates, RFC 6962-style Merkle tree, federated logistic regression, bindings to liboqs |
| `contracts/PQFCRegistry.sol` | Registry and round-anchor contract (Solidity 0.8.28) |
| `contracts/evm/` | Runs the contract in a local EVM (ethereumjs) and reports gas from receipts |
| `tests/` | Tests for the post-quantum bindings, secure aggregation and the contract invariants |
| `experiments/` | Experiment drivers (`*.py`), their configurations (`configs/`) and launch scripts (`run_*.sh`) |
| `analysis/` | Scripts that build results, tables and figures from the run folders |
| `tools/` | Run wrapper (`run_experiment.py`) and statistics helpers |
| `data/open/heart_disease/` | UCI Heart Disease, four sites (see `SOURCE.md` in that folder) |
| `env/` | Pinned Python and Node dependencies, liboqs build script |

## Setup

Requirements: Python 3.10, Node.js (version in `env/node_version.txt`), git, CMake 3.18 or
later and a C compiler (for liboqs). The scripts were written and run on Windows 11 with
Git Bash and MinGW-w64; `env/build_liboqs.sh` uses the MinGW generator, so other platforms
need that script adapted.

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r env/requirements-lock.txt
sh env/build_liboqs.sh
cd contracts/evm && npm ci && cd ../..
```

## Tests

Run from the repository root (imports are `src.pqfc`):

```bash
.venv/Scripts/python -m pytest
```

## Experiments

Each experiment is started through the run wrapper, which creates one folder per run under
`experiments/runs/` with a manifest (command, configuration hash, seed, git commit,
platform) and the metrics. The wrapper records the git commit, so run it inside a git
checkout.

```bash
sh experiments/run_v2.sh    # latency and setup cost of the classical, PQ and hybrid stacks; gas of the ledger designs
sh experiments/run_v3.sh    # gas with the final registry contract
```

`experiments/run_all.sh` launches the first series of experiments; its gas driver
(`experiments/e3_gas.py`) was written for an earlier version of the contract.

Timing results depend on the host. Gas results are deterministic up to the zero bytes of
random signatures.

```bash
.venv/Scripts/python analysis/make_results.py    # run folders -> analysis/results.json
.venv/Scripts/python analysis/make_tables.py
.venv/Scripts/python analysis/make_figures.py
```

## Licences

Code: MIT (see `LICENSE`). Dataset: UCI Heart Disease, CC BY 4.0, by its original creators
(see `data/open/heart_disease/SOURCE.md`).

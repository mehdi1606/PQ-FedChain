# Pinned environment

- Python 3.10.10 virtualenv: `python -m venv .venv && .venv/Scripts/python -m pip install -r env/requirements-lock.txt`
- liboqs 0.14.0: `sh env/build_liboqs.sh` (needs git, CMake ≥ 3.18, a C compiler).
- Node.js (see node_version.txt): `cd contracts/evm && npm ci` (solc 0.8.28, @ethereumjs/vm 10.1.3).
- Hardware used for all recorded runs: Intel Core i7-9750H (6C/12T, 2.60 GHz), 32 GB RAM,
  Windows 11 Pro, CPU only, mains power; runs executed sequentially.

#!/usr/bin/env bash
# Run the full 5-seed experiment suite on the school server.
# Usage: bash deploy/run_server.sh [WORKERS]
set -euo pipefail

cd "$(dirname "$0")/.."
WORKERS="${1:-96}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

# Small MLPs run fastest with single-threaded BLAS per worker process.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1

mkdir -p results/logs
echo "[run_server] Starting full experiment suite with $WORKERS workers at $(date -u +%FT%TZ)"
$PYTHON_BIN main.py --config config.yaml --out results --workers "$WORKERS" "$@"
echo "[run_server] Completed at $(date -u +%FT%TZ)"

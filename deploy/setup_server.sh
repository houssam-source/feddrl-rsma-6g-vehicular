#!/usr/bin/env bash
# Setup script for the school Linux server (Ubuntu 22.04, Python 3.10+).
set -euo pipefail

cd "$(dirname "$0")/.."
PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "[setup] Using $PYTHON_BIN ($($PYTHON_BIN --version 2>&1))"
$PYTHON_BIN - <<'PY'
import importlib
missing = []
for mod in ["numpy", "scipy", "matplotlib", "yaml", "torch", "reportlab"]:
    try:
        m = importlib.import_module(mod)
        print(f"  [ok] {mod} {getattr(m, '__version__', '')}")
    except ImportError:
        missing.append(mod)
if missing:
    print("[setup] Installing missing packages:", missing)
    raise SystemExit(1)
PY
if [ $? -ne 0 ]; then
    $PYTHON_BIN -m pip install --user -r requirements.txt
fi

mkdir -p results/logs
echo "[setup] Ready. Launch with: bash deploy/run_server.sh"

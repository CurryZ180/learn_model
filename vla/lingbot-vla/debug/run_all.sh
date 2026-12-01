#!/usr/bin/env bash
# Run every CPU debug probe in order.
set -euo pipefail

cd "$(dirname "$0")/.."
PY="${PY:-python}"

echo "=== 00_env ==="
"$PY" debug/00_env.py

echo
echo "=== 04_config_check ==="
"$PY" debug/04_config_check.py

echo
echo "=== 01_data_probe ==="
"$PY" debug/01_data_probe.py

echo
echo "=== 02_teacher_probe ==="
"$PY" debug/02_teacher_probe.py

echo
echo "=== 03_flow_sandbox ==="
"$PY" debug/03_flow_sandbox.py

echo
echo "=== 05_real_shape_sandbox ==="
"$PY" debug/05_real_shape_sandbox.py --steps 3

echo
echo "ALL DEBUG PROBES OK"

#!/usr/bin/env bash
set -euo pipefail
: "${INDEPENDENT:?Set INDEPENDENT to the additional scroll replay root}"
: "${WORK:?Set WORK to a new scratch directory}"
HERE=$(cd "$(dirname "$0")" && pwd)
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 OMP_NUM_THREADS=4
PY="${PYTHON:-python}"
"$PY" -B "$HERE/external.py" "$INDEPENDENT" "$WORK"
"$PY" -I -B "$HERE/proof_verify.py" --external "$WORK/external.json"
cmp "$HERE/external.json" "$WORK/external.json"

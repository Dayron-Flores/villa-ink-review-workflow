#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${INDEPENDENT:?set INDEPENDENT to the PHerc0814 replay directory}"
: "${WORK:?set WORK to a new scratch directory}"
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if [ -n "${VILLA:-}" ]; then export PYTHONPATH="$VILLA/vesuvius/src${PYTHONPATH:+:$PYTHONPATH}"; fi
python external.py "$INDEPENDENT" "$WORK"
cmp external.json "$WORK/external.json"
python -I -B proof_verify.py

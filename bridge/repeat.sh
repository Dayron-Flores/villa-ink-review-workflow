#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${VILLA:?set VILLA to the pinned Villa checkout}"
: "${INPUTS:?set INPUTS to the prepared arrays directory}"
: "${MANIFEST:?set MANIFEST to replay/inputs/inputs.json}"
: "${WORK:?set WORK to a new scratch directory}"
export PYTHONPATH="$VILLA/vesuvius/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -p no:cacheprovider -q test_bridge.py
python demonstrate.py "$INPUTS" "$MANIFEST" "$WORK"
python -I -B verify.py "$WORK/bridge.json"
cmp bridge.json "$WORK/bridge.json"

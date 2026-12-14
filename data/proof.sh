#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${INPUTS:?set INPUTS to the three prepared crop folders}"
: "${EXTRA:?set EXTRA to the five-region replay}"
: "${ORIGINAL:?set ORIGINAL to the initial replay root}"
: "${WORK:?set WORK to a new scratch directory}"
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if [ -n "${VILLA:-}" ]; then export PYTHONPATH="$VILLA/vesuvius/src${PYTHONPATH:+:$PYTHONPATH}"; fi
python -m pytest -p no:cacheprovider -q test_adaptive.py test_examples.py test_revisions.py
opts=()
if [ -n "${CACHE:-}" ]; then opts+=(--cache "$CACHE"); fi
python proof.py "$INPUTS" "$EXTRA" "$ORIGINAL" "$WORK" "${opts[@]}"
python -I -B proof_verify.py "$WORK/proof.json"
cmp proof.json "$WORK/proof.json"

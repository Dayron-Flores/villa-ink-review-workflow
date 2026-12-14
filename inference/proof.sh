#!/usr/bin/env bash
# Offline seven-region replay on already generated tiles.
set -euo pipefail
: "${INPUTS:?Set INPUTS to the three original prepared crop directories}"
: "${ORIGINAL:?Set ORIGINAL to the existing original replay root}"
: "${EXTRA:?Set EXTRA to the replay root for the five extra crops}"
: "${WORK:?Set WORK to a new scratch folder}"
HERE=$(cd "$(dirname "$0")" && pwd)
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 OMP_NUM_THREADS=4
PY="${PYTHON:-python}"
"$PY" -B "$HERE/proof.py" "$INPUTS" "$ORIGINAL" "$EXTRA" "$WORK"
"$PY" -I -B "$HERE/proof_verify.py" "$WORK/proof.json"
cmp "$HERE/proof.json" "$WORK/proof.json"
(cd "$HERE" && "$PY" -B -m unittest -v test_ink test_production test_sensitivity)
if [[ "${RERUN_DEPTH:-0}" == 1 ]]; then
    : "${VILLA:?Set VILLA to a pristine source root for neural replay}"
    : "${READER:?Set READER to reader-v3.pth for neural replay}"
    export PYTHONPATH="$VILLA/vesuvius/src${PYTHONPATH:+:$PYTHONPATH}"
    export CUDA_VISIBLE_DEVICES="" TORCH_FORCE_WEIGHTS_ONLY_LOAD=1 HF_HUB_OFFLINE=1
    "$PY" -B "$HERE/recheck_depth.py" "$INPUTS" "$ORIGINAL" "$EXTRA" "$READER" "$WORK/forward"
    cmp "$HERE/depth_recheck.json" "$WORK/forward/depth_recheck.json"
fi

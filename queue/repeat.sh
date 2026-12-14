#!/usr/bin/env bash
# Requires the local original replay, the additional regions, and the published model.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=4 OMP_NUM_THREADS=4 TORCH_FORCE_WEIGHTS_ONLY_LOAD=1 HF_HUB_OFFLINE=1
: "${VILLA:?Set VILLA to the pinned source checkout}"
: "${INPUTS:?Set INPUTS to the three original prepared crops}"
: "${ORIGINAL:?Set ORIGINAL to the original replay root, containing training and inference}"
: "${EXTRA:?Set EXTRA to the replay of the five additional regions}"
: "${READER:?Set READER to reader-v3.pth}"
: "${QUEUE_WORK:?Set QUEUE_WORK to a new scratch directory}"
PY="${PYTHON:-python}"
HERE=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$HERE/..:$VILLA/vesuvius/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir "$QUEUE_WORK"
"$PY" -B - <<'PY'
from pathlib import Path
from os import environ
from inference.predict import run
run(Path(environ['INPUTS']),Path(environ['READER']),Path(environ['QUEUE_WORK'])/'source-tiles',
    cases=('PHerc0009B',))
PY
"$PY" -B "$HERE/replay.py" select "$INPUTS" "$ORIGINAL" "$EXTRA" \
    "$QUEUE_WORK/source-tiles" "$QUEUE_WORK/selection.json"
cmp "$HERE/selection.json" "$QUEUE_WORK/selection.json"
"$PY" -B "$HERE/replay.py" measure "$INPUTS" "$ORIGINAL" "$EXTRA" \
    "$QUEUE_WORK/selection.json" "$QUEUE_WORK/results.json"
cmp "$HERE/results.json" "$QUEUE_WORK/results.json"
"$PY" -I -B "$HERE/verify.py" "$QUEUE_WORK"
(cd "$HERE" && "$PY" -B -m unittest -v test_risk)
"$PY" -B "$HERE/check_cli.py" "$INPUTS" "$ORIGINAL" "$EXTRA" "$QUEUE_WORK/selection.json"

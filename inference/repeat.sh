#!/usr/bin/env bash
# Run offline with an installed Villa environment, clean source and prepared inputs.
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export TORCH_FORCE_WEIGHTS_ONLY_LOAD=1 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
: "${VILLA:?Set VILLA to a clean Villa source tree}"
: "${INPUTS:?Set INPUTS to the prepared crops}"
: "${READER:?Set READER to reader-v3.pth}"
: "${WORK:?Set WORK to a new scratch directory}"
export PYTHONPATH="$VILLA/vesuvius/src${PYTHONPATH:+:$PYTHONPATH}"
here=$(cd "$(dirname "$0")" && pwd)
mkdir "$WORK"
"${PYTHON:-python}" -B "$here/predict.py" "$INPUTS" "$READER" "$WORK/tiles"
"${PYTHON:-python}" -B "$here/replay.py" "$INPUTS" "$WORK/tiles" "$WORK/evidence.json"
"${PYTHON:-python}" -B "$here/production_replay.py" "$INPUTS" "$WORK/tiles" "$READER" "$WORK/production.json"
"${PYTHON:-python}" -I -B "$here/verify.py" "$WORK/evidence.json" --production "$WORK/production.json"
cmp "$here/production.json" "$WORK/production.json"
(cd "$here" && "${PYTHON:-python}" -B -m unittest -v test_production)

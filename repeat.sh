#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$(dirname "$0")"
: "${WORK:?Set WORK to a new absolute scratch directory}"
: "${VILLA:?Set VILLA to a local checkout}"
: "${KIT:?Set KIT to the v1.0.0 training reliability kit}"
: "${INPUTS:?Set INPUTS to the three prepared crops}"
: "${READER:?Set READER to reader-v3.pth}"
export MANIFEST="$KIT/replay/inputs/inputs.json"
export PYTHON="$(command -v python)"
mkdir "$WORK"
python -I -B verify.py
WORK="$WORK/data" bash data/repeat.sh
WORK="$WORK/training" bash training/repeat.sh
WORK="$WORK/inference" bash inference/repeat.sh
cmp inference/evidence.json "$WORK/inference/evidence.json"
python -B -m pytest -q -p no:cacheprovider inference/test_ink.py
python -B review.py "$INPUTS" "${SCORES:-$WORK/training/scores}" "$WORK/inference/tiles" "$WORK/review"
cmp review.json "$WORK/review/review.json"
echo "Matched all three replays and both review arms"

export AGENTS_AGENT_MODE=1 PYTHONPATH="$VILLA/vesuvius/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
WORK="$WORK/bridge" bash bridge/repeat.sh
python -B demo_desk.py "$INPUTS" "${SCORES:-$WORK/training/scores}" "$WORK/desk"
cmp job-check.json "$WORK/desk/job-check.json"
echo "Matched the two edit exercises in Villa"

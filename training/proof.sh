#!/usr/bin/env bash
# The local target data and both native replays must already exist.
set -euo pipefail
cd "$(dirname "$0")"
: "${ORIGINAL:?Set ORIGINAL to the initial replay}"
: "${INPUTS:?Set INPUTS to the initial three crops}"
: "${EXTRA:?Set EXTRA to the five additional prepared regions}"
: "${INDEPENDENT:?Set INDEPENDENT to the folder containing the PHerc0814 inputs}"
: "${READER:?Set READER to the Reader v3 checkpoint}"
: "${VILLA:?Set VILLA to the pinned source tree}"
: "${WORK:?Set WORK to a new scratch directory}"
export AGENTS_AGENT_MODE=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled TORCH_FORCE_WEIGHTS_ONLY_LOAD=1
export PYTHONPATH="$(cd .. && pwd):$VILLA/vesuvius/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir "$WORK"
sha256sum -c frozen.txt
python -B -m pytest -p no:cacheprovider -q test_extensions.py test_transfer.py test_locked.py
python -B views.py "$INPUTS" "$READER" "$WORK/views" PHerc0500P2 PHerc0841
python -B views.py "$EXTRA/inputs" "$READER" "$WORK/views" PHerc0500P2-A PHerc0500P2-B PHerc0500P2-C PHerc0841-A PHerc0841-B
python -B proof.py "$INPUTS" "$ORIGINAL" "$EXTRA" "$WORK/views" "$WORK/eval"
cmp proof.json "$WORK/eval/proof.json"
python -B views.py "$INDEPENDENT/inputs" "$READER" "$WORK/views" PHerc0814
python -B proof.py "$INPUTS" "$ORIGINAL" "$EXTRA" "$WORK/views" "$WORK/outside" --external "$INDEPENDENT/inputs"
cmp "$WORK/eval/calibration.json" "$WORK/outside/calibration.json"
cmp external.json "$WORK/outside/proof.json"
cmp reserved.json "$WORK/outside/reserved.json"
python -B incremental.py check "$INPUTS" "$EXTRA" "$INDEPENDENT" "$READER" "$WORK/inc"
cmp incremental.json "$WORK/inc/incremental.json"
echo "Verified 8 Reader targets, both simulated update schedules and source-only calibration"

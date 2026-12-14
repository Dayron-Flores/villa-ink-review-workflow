#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${VILLA:?set VILLA to a local Villa checkout}"
: "${KIT:?set KIT to the earlier v1.0.0 kit root}"
: "${WORK:?set WORK to an unused absolute directory}"
: "${INPUTS:?set INPUTS to the three prepared crops}"
export AGENTS_AGENT_MODE=1 PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled TORCH_FORCE_WEIGHTS_ONLY_LOAD=1
export PYTHONPATH="$VILLA/vesuvius/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir "$WORK"
python -m pytest -p no:cacheprovider -q test_transfer.py test_locked.py
if [[ -z "${SCORES:-}" ]];then
    : "${READER:?set READER to reader-v3.pth}"
    SCORES="$WORK/scores"
    python generate_scores.py "$INPUTS" "$READER" "$SCORES"
fi
python benchmark.py "$INPUTS" "$SCORES" "$KIT" "$WORK/replay"
python -I -B verify.py "$WORK/replay"
cmp results.csv "$WORK/replay/results.csv"
cmp summary.json "$WORK/replay/summary.json"
python transfer.py predict "$WORK/replay/model.json" "$WORK/map.npy" --head spatial --rows 128 --score "$SCORES/PHerc0841-native_state.npy"

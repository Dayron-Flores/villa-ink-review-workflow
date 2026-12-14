#!/usr/bin/env bash
# The optional extra experiment is offline by default. CACHE includes the label mirror.
set -euo pipefail
cd "$(dirname "$0")"
: "${EXTRA:?Set EXTRA to the extended replay folder, separate from WORK}"
: "${CACHE:?Set CACHE to the earlier mirror root}"
: "${WORK:?Set WORK to a finished original replay}"
: "${VILLA:?Set VILLA to the pinned checkout}"
export PYTHONDONTWRITEBYTECODE=1 AGENTS_AGENT_MODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$VILLA/vesuvius/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_FORCE_WEIGHTS_ONLY_LOAD=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled
extra_flags=()
if [[ "${FETCH_EXTRA:-0}" == 1 ]]; then extra_flags+=(--fetch); fi
python -B regions.py "$KIT" "$CACHE" "$EXTRA" "$READER" "${extra_flags[@]}"
cmp region-inputs.json "$EXTRA/hashes.json"
python -B replication.py "$EXTRA" "$WORK/training/replay/model.json" "$WORK/replication.json"
cmp replication.json "$WORK/replication.json"
python -B training/benchmark_locked.py "$INPUTS" "$WORK" "$EXTRA" "$WORK/locked.json"
cmp training/locked.json "$WORK/locked.json"
ORIGINAL="$WORK" QUEUE_WORK="$WORK/queue" bash queue/repeat.sh
python -B controls.py "$INPUTS" "$WORK" "$EXTRA" "$WORK/controls.json"
cmp controls.json "$WORK/controls.json"
echo "Matched spatial replication, seven score tables, review controls and CLI selections"

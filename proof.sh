#!/usr/bin/env bash
# Requires the original and extended replays. Use a fresh INDEPENDENT and RUN.
set -euo pipefail
cd "$(dirname "$0")"
: "${ORIGINAL:?Root of a completed original replay}"
: "${EXTRA:?Root of the five extra regions}"
: "${INDEPENDENT:?New scratch folder with the separate PHerc0814 raw mirror}"
: "${RUN:?New scratch location for version 2}"
: "${VILLA:?Pinned Villa source}"
: "${INPUTS:?Original inputs}"
: "${READER:?Reader v3 weights}"
: "${KIT:?Reference kit}"
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:$VILLA/vesuvius/src${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_FORCE_WEIGHTS_ONLY_LOAD=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled AGENTS_AGENT_MODE=1
export ORIGINAL EXTRA INDEPENDENT VILLA INPUTS READER KIT
mkdir "$RUN"
python -I -B verify.py
python -B independent/prepare.py "$INDEPENDENT"
python -B independent/verify_kit.py "$KIT/replay/inputs/prepare.py" "$INDEPENDENT"
if [[ -z "${TRAIN_PROOF:-}" ]];then
    TRAIN_PROOF="$RUN/training"
    WORK="$TRAIN_PROOF" bash training/proof.sh
else
    cmp training/proof.json "$TRAIN_PROOF/eval/proof.json"
    cmp training/external.json "$TRAIN_PROOF/outside/proof.json"
    cmp training/reserved.json "$TRAIN_PROOF/outside/reserved.json"
    cmp training/incremental.json "$TRAIN_PROOF/inc/incremental.json"
    (cd training && python -B -m pytest -p no:cacheprovider -q test_extensions.py test_transfer.py test_locked.py)
fi
export TRAIN_VIEWS="$TRAIN_PROOF/views"
python -B training/check_commands.py "$INPUTS" "$ORIGINAL" "$TRAIN_VIEWS" "$RUN/commands"
python -B - <<'PY'
import os,shutil
from pathlib import Path
from inference.predict import run
target=Path(os.environ["INDEPENDENT"])
(target/"scores").mkdir()
shutil.copyfile(Path(os.environ["TRAIN_VIEWS"])/"PHerc0814/raw.npy",target/"scores/PHerc0814.npy")
run(target/"inputs",Path(os.environ["READER"]),target/"tiles",cases=("PHerc0814",))
PY
python -B training/prevalence.py "$INPUTS" "$ORIGINAL" "$EXTRA" "$INDEPENDENT" --verify
WORK="$RUN/data" bash data/proof.sh
WORK="$RUN/data-external" bash data/external.sh
WORK="$RUN/inference" RERUN_DEPTH=1 bash inference/proof.sh
WORK="$RUN/inference-external" bash inference/external.sh
python -B external_queue.py "$INPUTS" "$ORIGINAL" "$INDEPENDENT" "$RUN/external_queue.json"
cmp external_queue.json "$RUN/external_queue.json"
(cd bridge && python -B -m pytest -p no:cacheprovider -q test_bridge.py)
(cd queue && python -B -m unittest test_risk)
echo "Version 2 replay completed"

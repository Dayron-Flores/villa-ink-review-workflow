#!/usr/bin/env bash
# Run from a clean Linux environment with the pinned Villa source and crop arrays.
set -euo pipefail
: "${VILLA:?set VILLA to the Villa checkout root}"
: "${INPUTS:?set INPUTS to the prepared arrays directory}"
: "${MANIFEST:?set MANIFEST to replay/inputs/inputs.json}"
: "${WORK:?set WORK to a new directory}"
cd "$(dirname "$0")"
mkdir "$WORK"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export PYTHONPATH="$VILLA/vesuvius/src${PYTHONPATH:+:$PYTHONPATH}"
python -m pytest -p no:cacheprovider -q test_examples.py test_revisions.py | tee "$WORK/tests.txt"
python replay.py "$INPUTS" "$MANIFEST" "$WORK/evidence.json"
python example_bank.py "$INPUTS/PHerc0009B" "$WORK/train.sqlite" --role train --pair > "$WORK/training-selection.json"
python train_example.py "$WORK/train.sqlite" "$INPUTS/PHerc0009B" > "$WORK/training.json"
python challenge.py "$INPUTS" "$MANIFEST" "$WORK"
python -I -B verify.py "$WORK" | tee "$WORK/totals.json"
for report in evidence training-selection training totals challenge; do
    cmp "$report.json" "$WORK/$report.json"
done

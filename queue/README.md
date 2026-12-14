# Prioritize review using a single existing Reader score map

With eight windows per crop, a small table of error frequencies found **112,963 annotated mistakes** across seven crops. Ranking by low confidence found 76,533. The table improved the count on five crops, tied on one and lost on one. Once fitted, it needs only the existing uint8 Reader raster to select windows. No new CT read or neural network inference is required for this route.

When a reliable mask of annotated positions is available, use it. The table then found 175,475 errors, versus 161,764 for confidence margin and 180,187 for three-depth spread. If all three depth predictions and a mask already exist, spread had the largest aggregate count here.

[Fixed analysis plan](PLAN.md) · [Frozen window indices](selection.json) · [All measured outcomes](results.json) · [Runnable tool](risk.py)

## What the comparison measures

The model being reviewed is the original Reader v3 CLI output. A score of 128 or above means predicted ink. Each annotated pixel with a different binary reference counts once. The endpoint is the number of such disagreements in eight of 64 disjoint 128 × 128 windows on each 1024 × 1024 crop. These counts describe the location of existing errors. The queue makes no changes to predictions. It has not been evaluated for human time savings or successful corrections.

We fitted on 838,677 supervised, non-validation positions from PHerc0009B, including 96,381 disagreements. For each of 32 consecutive groups of eight raw byte values, we count errors and add 64 pseudo-observations at the overall source error rate. The resulting estimated error probability for each pixel is summed within each window. A secondary table further conditions on 16 bins of the three-depth mean, shrinking toward the corresponding score-only estimate. Neither table was fitted on a target crop. This is a follow-up on previously studied data. The [plan](PLAN.md) was written before computing these new queue results. It is a local record, with no external timestamp or prospective registration.

The label-blind queues order by the sum of the signal over all pixels. The mask-aware versions give unannotated positions zero weight and keep the same denominator. Coverage ranks windows by annotation count alone. Margin uses 0.5 minus the absolute distance of the normalized score from 0.5. Spread is the standard deviation of three overlapping depth predictions. Ties follow row-major order. Uniform expectation is exactly one eighth of each crop's annotated errors.

### Results across 56 windows

| Ranking | Original two | Additional five | All errors located | Annotated pixels reviewed | Error fraction |
|---|---:|---:|---:|---:|---:|
| Uniform expectation | 21,859 | 22,863.875 | 44,722.875 | 414,905.75 | 10.78% |
| Margin | 44,955 | 31,578 | 76,533 | 342,358 | 22.35% |
| Depth spread | 53,543 | 41,117 | 94,660 | 360,349 | 26.27% |
| Score-only error table | 59,258 | 53,705 | 112,963 | 481,678 | 23.45% |
| Score and depth table | 47,036 | 52,517 | 99,553 | 493,052 | 20.19% |
| Coverage alone | 15,800 | 100,996 | 116,796 | 899,756 | 12.98% |
| Margin with mask | 48,111 | 113,653 | 161,764 | 898,248 | 18.01% |
| Depth spread with mask | 72,428 | 107,759 | 180,187 | 858,648 | 20.98% |
| Score-only error table with mask | 58,346 | 117,129 | 175,475 | 861,367 | 20.37% |
| Score and depth table with mask | 58,671 | 115,558 | 174,229 | 873,655 | 19.94% |

### Per-crop annotated errors with the same window budget

| Crop | Margin | Score table | Depth spread | Masked margin | Masked table | Masked spread |
|---|---:|---:|---:|---:|---:|---:|
| PHerc0500P2 | 25,509 | 28,050 | 21,633 | 23,577 | 28,050 | 33,139 |
| PHerc0841 | 19,446 | 31,208 | 31,910 | 24,534 | 30,296 | 39,289 |
| PHerc0500P2-A | 12,655 | 16,093 | 5,787 | 21,783 | 18,801 | 22,246 |
| PHerc0500P2-B | 9,380 | 1,352 | 9,380 | 25,108 | 25,108 | 17,829 |
| PHerc0500P2-C | 9,465 | 17,604 | 14,441 | 27,352 | 30,077 | 31,077 |
| PHerc0841-A | 78 | 18,656 | 11,509 | 27,730 | 32,162 | 25,337 |
| PHerc0841-B | 0 | 0 | 0 | 11,680 | 10,981 | 11,270 |

**Where it fails.** On PHerc0500P2-B the unmasked score table finds only 1,352 labeled errors, below the uniform expectation of 3,529.75. On PHerc0841-B all three unmasked rankings find zero. Annotation availability changes the outcome. The unmasked table reaches more annotated pixels than margin and this contributes to its higher count. Spread has a higher error fraction per annotated pixel. The joint table requires additional depth predictions and loses to the simpler table in aggregate. With masks the simple table beats margin on four crops, ties once and loses twice. There are only two target scrolls. Crop results can be correlated and overlap with Reader pretraining is unknown. The same source-derived table may fail under a different model or score encoding.

## Use the inexpensive queue

Use Python and NumPy for NPY files. TIFF input also needs tifffile and the required codecs. Fit once with a registered byte score, binary ink labels, supervision and validation arrays. Existing outputs are protected. The shell variables below refer to the prepared data and score maps from the [main reproduction](../README.md).

~~~bash
S="$ORIGINAL/training/scores"
A="$INPUTS/PHerc0009B"
python risk.py fit "$S/PHerc0009B-native_state.npy" "$A/inklabels.npy" "$A/supervision.npy" "$A/validation.npy" model.json
python risk.py rank model.json "$S/PHerc0841-native_state.npy" review.csv
python risk.py rank model.json "$S/PHerc0841-native_state.npy" supported.csv --support "$INPUTS/PHerc0841/supervision.npy"
~~~

The CSV uses half-open row and column coordinates. Its final column is a source-derived estimate. It is not a measured count. Use --side and --budget for different complete grids and budgets. The published experiment uses the defaults. For the conditional variant, additionally pass --depth with the corresponding fused probability.tif at both fit and rank time. All inputs must have the same registration as the respective score. Source labels and masks accept 0, 1 or 255. The target needs no ink labels. The optional target mask means positions where annotations are available.

## Reproduce the comparisons

From this directory the offline verifier uses only standard Python, including cross-checks against [the original controls](../review.json) and [the additional controls](../replication.json). The five small numerical tests require NumPy.

~~~bash
python -I -B verify.py
python -B -m unittest -v test_risk
~~~

For the complete replay export VILLA, INPUTS and READER as described in the [main guide](../README.md). Set ORIGINAL to the original replay root containing training/scores and inference/tiles. Set EXTRA to the completed additional-region folder containing inputs, scores and tiles. Set QUEUE_WORK to a new scratch directory. All paths should be absolute. Use the same Villa environment.

~~~bash
bash repeat.sh
~~~

The script runs the additional 27 CPU calls on PHerc0009B solely for the secondary comparison. It freezes all rankings and checks their bytes before opening any target ink labels. The second stage evaluates and verifies the recorded report. Finally it checks that using only the ordinary score-table commands reproduces all 14 unmasked and masked queue selections. For existing source tiles, use these two stages directly with SOURCE_TILES pointing to their parent.

~~~bash
python replay.py select "$INPUTS" "$ORIGINAL" "$EXTRA" "$SOURCE_TILES" selection-local.json
python replay.py measure "$INPUTS" "$ORIGINAL" "$EXTRA" selection-local.json results-local.json
~~~

The local hashes check consistency. They do not prove chronological priority. Different numerical stacks can alter ranks. The tool writes no files outside the selected outputs and temporary storage. The records contain aggregate statistics, hashes and window indices. Training data, labels, score maps, example banks and network weights are excluded.

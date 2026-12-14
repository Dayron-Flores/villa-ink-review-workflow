# Further targets and decision rules

The original 3-crop experiment on PHerc0009B, PHerc0500P2 and PHerc0841 is exploratory. For the new spatial replication, fix the exact original fitted models, depth choices, scores and review window budgets. Do not select by ink. Before running predictions on these areas, list all complete 8 × 8 grids of 128-pixel blocks with at least 15% full supervision, ordered by count of fully supervised pixels, then descending row and column. Greedily exclude overlap with previous areas including a one-block gap. For PHerc0841 the upper-left block indices (y,x) are (21,19) and (3,24). For PHerc0500P2 they are (34,9), (24,16), (34,0).

The test is spatial replication within two scrolls. It does not test five independent scrolls. Overlap with public Reader pretraining is unknown. All follow-up regions are evaluation only.

Primary endpoint: count of labeled errors of the unchanged Reader CLI output in 8 of 64 disjoint windows selected by mean depth spread, compared with both uniform expectation and 8 windows with the smallest mean absolute distance from 0.5 in the same CLI output. Report the hit rate on supervised pixels too. In sparse crops the blind queue may select unlabeled areas. Do not discard those runs. A separate annotation-aware variant may use supervision availability but never ink labels.

For the transfer heads, count crops with lower Brier than raw, shifts in AP and recall at 0.5. Evaluate the original selection, even where an alternative wins. Identify and disclose any head that consistently loses. Report both the original and new experiments. Treat any further improvement after reviewing these findings as exploratory.

## Results of the five-region replication

| Locations | Uniform expectation | Depth | Margin | Depth with support | Margin with support |
|---|---:|---:|---:|---:|---:|
| PHerc0841-A | 5,915.125 | 11,509 | 78 | 25,337 | 27,730 |
| PHerc0841-B | 1,692 | 0 | 0 | 11,270 | 11,680 |
| PHerc0500P2-A | 7,539.75 | 5,787 | 12,655 | 22,246 | 21,783 |
| PHerc0500P2-B | 3,529.75 | 9,380 | 9,380 | 17,829 | 25,108 |
| PHerc0500P2-C | 4,187.25 | 14,441 | 9,465 | 31,077 | 27,352 |
| Total | 22,863.875 | 41,117 | 31,578 | 107,759 | 113,653 |

Unmasked depth ranking beat margin twice, tied twice and lost once. It beat uniform expectation in three areas. On PHerc0841-B the depth selection had no supervised pixels and margin had 115. A zero here cannot establish the absence of mistakes. Total supervised disagreements divided by selected support and all other budgets are in the [complete report](replication.json). The original beta selection lowered mean Brier loss from 0.11680 to 0.09012 while reducing recall from 0.69393 to 0.60830 and F1 from 0.72865 to 0.70199. The spatial model improved average precision in only one area. The [constrained calibration](training/LOCKED.md), [score table](queue/README.md) and [extra controls](controls.json) were added afterwards.

## Reproduce

Run the [primary replay](README.md) in a new WORK directory with score generation enabled. Keep the KIT, VILLA, INPUTS, READER, WORK and CACHE settings. CACHE must contain the raw subdirectory with both public label mirrors from the earlier kit. Use a separate EXTRA directory for the new locations. All three masks and pooled CT are checked against [these hashes](region-inputs.json) before inference. A prepared EXTRA may be reused locally. To repeat the entire inference use a fresh directory, reusing only its chunks subtree. Without FETCH_EXTRA=1 a missing chunk stops processing. With it the script can fetch the 320 planned public CT chunks from the official S3 bucket, at most 640 MiB of planned response bodies. In the initial run it read 599,785,472 bytes. The local replay fetched zero. The public dataset and checkpoint have their own terms.

~~~bash
export CACHE=/path/to/external
export EXTRA=/path/to/additional/regions
bash extended.sh
~~~

If you need the fresh chunks and accept the additional transfer, use `FETCH_EXTRA=1 bash extended.sh` instead. Set EXTRA to the desired cache before running. The extended replay requires a completed primary run and writes new reports to WORK. Use a fresh WORK for each full run. Only the optional fetch step contacts the public mirror. As with the original three-crop comparison, exact output comparisons can vary with codecs and numerical libraries.

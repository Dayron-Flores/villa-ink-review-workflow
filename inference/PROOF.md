# When to use each inference tool

**Use one depth when inference calls are limited. Keep all three when you need to measure sensitivity to depth.** On six regions outside the original depth calibration, the selected 17-plane window cost 54 forward calls versus 162 for the three-depth mean. Its average squared error was slightly lower. On the separate PHerc0814 crop the selected depth was slightly worse. Check the effect of a change before applying it to an entire scroll.

The [seven-region report](proof.json) covers the original two regions and five additional locations on PHerc0500P2 and PHerc0841. [PHerc0814](external.json) is a separate follow-up on a different target scroll. It never entered model fitting, depth choice or threshold choice in this experiment. Prior pretraining exposure is unknown. All crops have 1024 × 1024 pixels. Supervision is partial. Pixel counts are correlated and do not measure newly deciphered text, human correction speed or general performance.

The [local analysis plan](PROOF_PLAN.md) records the settings before this follow-up. Earlier results on the seven locations were known. We later added two more comparators for the same unchanged migration queue, absolute probability change and the prior score-only risk ranking. These are exploratory checks. No independent registration is claimed. The [original replay](README.md) retains the unsuccessful threshold-transfer and hysteresis experiments.

## Engineering checks

Each comparison addresses a specific decision. The columns keep the new scroll separate. The seven-region column uses all seven unless it explicitly names a different denominator.

| ID | When to use it | Seven regions | Additional PHerc0814 |
|---|---|---|---|
| I01 | Import a full-range uint16 probability TIFF with an explicit scale | Mean absolute error against the unrounded plane fell from 0.000982 for a byte archive to 0.00000381 for uint16. All 7,340,032 decoded values matched. | 0.000981 → 0.00000381, no decoding differences |
| I02 | Preserve float32 when thresholds may change after fusion | Rounding each input before averaging changed 1,710 decisions at 0.5. Float export changed zero at all five cutoffs. | 141 → 0 at 0.5 |
| I03 | Resume work with missing source tiles while enforcing a two-source minimum | 458,752 unsupported positions were withheld. All 6,881,280 retained values matched an independent reconstruction. | 65,536 withheld, 983,040 retained with no differences |
| I04 | Run a frozen one-depth plan on the next crop | Six transfer regions, 27 → 9 calls per crop. All 54 new tile files matched the corresponding files in the full runs. | Brier loss rose from 0.078361 to 0.078955. The check used nine stored tiles. |
| I05 | Reduce jumps where independently predicted tiles meet | Mean jump 0.018002 for hard cuts, 0.005391 for Gaussian, 0.003193 for linear feathering | 0.012283, 0.005341 and 0.003556, respectively |
| I06 | Query which pixels can change class when the depth changes | All 35 threshold queries matched direct class comparisons. At 0.5 the interval found 403,168 unstable pixels. Equal-budget confidence margin missed 125,939 of them. | 30,689 unstable pixels, 8,230 missed by margin |
| I07 | Export reduced TIFF levels under irregular coverage | Equal weighting of finite child means biased 6,744 cells across five levels per crop. Native counts gave zero differences above 1e-7 across 2,431,758 cells. | 1,119 biased cells → 0 |
| I08 | Inspect changes before migrating to a one-depth map | With a supervision mask the change queue found 22,797 of 32,093 regressions in 55 windows. Native margin found 20,286 in 56. | 1,625 of 2,683 versus 1,600 by margin in eight windows |
| I09 | Label connected regions in bands before filtering area | At 32 rows per band, 684 independent fragments became 232 correct components. Filtering at 128 pixels omitted 2,776 pixels before joining and zero afterward. | 103 fragments → 19 components, 299 omissions → 0 |
| I10 | Export individually selectable regions for an SVG overlay | Direct contour vertices gave 21,129 incorrect alpha values. Pixel-edge paths gave zero. Every one of 232 separately rendered objects matched. | 4,190 differences → 0 across 19 objects |

### Precision and coverage

I01 deliberately re-encodes a real prediction to test external uint16 archives. It is not a defect observed on ordinary Villa byte maps. I02 compares against float64 averaging followed by one float32 conversion. Its controls reproduce byte rounding in NumPy. [The earlier two-crop tests](replay.py) also call Villa directly. Rounding only the final mean already preserves the 0.5 class on these samples. At 0.40, 0.45, 0.55 and 0.60 it still changed 14,925, 5,512, 2,975 and 5,824 decisions across seven crops. Use floats for later threshold changes.

I03 removes the center patch from two of three source grids. This is a controlled interruption. Exactly 256 × 256 positions per crop then have only one observation. The invalid positions become NaN. All unaffected pixels agree with full inference. In the retained overlap, 573,439 values differ from complete inference because a contributing tile is missing. Meeting quorum does not reconstruct missing information. I07 uses the annotation footprint as an example validity mask on a 1021 × 1019 slice. The direct reference averages available native values separately at each scale. Empty cells stay empty.

### Cost, score quality and seams

The start index 5 was chosen earlier on PHerc0500P2 by squared loss on labeled pixels. No choice was refitted. Each depth is a 17-plane slice of the pooled CT volume, with half-open ranges [3,20), [4,21) or [5,22). The table shows Brier loss, averaged over annotated pixels within each region. Lower is better.

| Region | Three-depth mean | Central start 4 | Frozen start 5 |
|---|---:|---:|---:|
| PHerc0500P2, calibration | 0.112598 | 0.111564 | 0.111233 |
| PHerc0841 | 0.120263 | 0.121884 | 0.115555 |
| PHerc0500P2-A | 0.098120 | 0.097981 | 0.095038 |
| PHerc0500P2-B | 0.109964 | 0.111139 | 0.106104 |
| PHerc0500P2-C | 0.158521 | 0.159024 | 0.161013 |
| PHerc0841-A | 0.120326 | 0.118211 | 0.115292 |
| PHerc0841-B | 0.091180 | 0.092182 | 0.091439 |
| Six-region mean, excluding calibration | 0.116396 | 0.116737 | 0.114073 |
| PHerc0814, separate follow-up | 0.078361 | 0.078372 | 0.078955 |

The frozen plan beat the equal mean on four of six transfer regions and the central depth on five. These are related spatial samples. [Direct CPU replay](depth_recheck.json) confirms the call counts and tile identity on the six transfer regions. The comparison excludes the original 27 calibration calls. It does not imply a threefold reduction in total elapsed time. The central-only baseline also costs nine calls.

I05 measures absolute adjacent-pixel differences at 320, 352, 384, 640, 672 and 704 along each axis. These are entries, midlines and exits. The 64-pixel linear fade beat a Gaussian with standard deviation 64 on mean jump in every region. Averaging the seven within-crop 95th percentiles gives 0.010453 versus 0.018509 for Gaussian. True local contrast contributes to both measurements. Hard cuts had a slightly better seven-region mean Brier score, 0.115595 versus 0.115853 for linear blending. Choose the fade for continuity, without claiming improved annotation accuracy.

### Why use an interval instead of a confidence score?

I06 keeps the smallest and largest available per-source float32 probabilities. A cutoff between the two indicates sensitivity to changing sources. The same two maps support many cutoffs without reopening the source tiles. They do not recover the mean, the number of sources on each side or the identity of the contributing source. At 0.5, the split pixels covered 73,747 annotation errors versus 77,504 for an equal number of low-margin pixels. On PHerc0814 these counts were 4,859 and 5,846. Choose the interval for exact sensitivity checks. Margin found more annotation errors in these comparisons.

### Which changes deserve review?

For I08 the previous prediction is the three-depth mean. The candidate is the frozen start-5 prediction. A regression changes an annotated pixel from correct to wrong at 0.5. A rescue does the opposite. The ranking sees the two prediction maps and optionally a mask of annotation availability. No target ink labels enter the rankings. Each queue may inspect up to eight disjoint 128 × 128 windows per crop. A window with no eligible changes is skipped by the migration tool. On PHerc0500P2-B it used seven windows with the mask. Other masked comparisons used eight.

| Regressions covered with annotation mask | Seven regions | Five additional locations only | PHerc0814 |
|---|---:|---:|---:|
| Total available | 32,093 | 14,213 | 2,683 |
| Coverage alone | 8,719 | 7,444 | 635 |
| Original score-only risk table | 12,915 | 8,042 | Unavailable |
| Mean probability change, absolute | 18,482 | 9,131 | 1,551 |
| Depth spread | 18,466 | 8,725 | 1,551 |
| Margin of native byte score | 20,286 | 8,731 | 1,600 |
| Margin of previous mean | 20,241 | 9,245 | 1,600 |
| Binary changes | 22,797 | 10,874 | 1,625 |

The masked migration queue also covered 30,228 of 44,201 rescues in the seven regions. The point is to inspect both beneficial and harmful changes. The queue performs no automatic correction. Without support it covered 14,338 regressions versus 13,545 for previous-map margin. Excluding calibration, that comparison reversed, 6,320 versus 6,868. On PHerc0814, spread and absolute change covered 788 each, beating the unmasked migration queue at 470. The separate follow-up had no archived risk rankings, so we omitted that supplemental comparator. No risk model was fitted for it.

## Use the two added commands

Run these examples from the inference directory. Use a recipe for at least two registered sources and new output directories. Both probability maps for the migration command must use the same grid and a 0–1 scale. The optional binary support mask specifies places eligible for review.

~~~bash
python sensitivity.py intervals recipe.json cache
python sensitivity.py classify cache flags --threshold 0.5
python sensitivity.py migration old/probability.tif single/probability.tif audit --support supervision.npy
~~~

The classification TIFF uses 0 for below cutoff, 255 for all at or above, 127 for a split, and 64 for insufficient observations. A split requires at least two observed sources and a satisfied recipe quorum. The CSV lists half-open row and column coordinates, added and removed positives and eligible counts. Its direction is from the first input to the second. See [the main instructions](README.md) for fusion, pyramid and geometry commands.

## Reproduce from the package root

The first command audits both reports with the Python standard library. The second runs the seven-crop comparisons and 20 tests. Set INPUTS to the original prepared crops, ORIGINAL to a completed run with training/scores and inference/tiles, and EXTRA to the five-region folder with inputs, tiles and scores. Set WORK to a new scratch path. The external replay uses an independent directory with those same three subdirectories for PHerc0814 and its own fresh output path.

~~~bash
python -I -B inference/proof_verify.py --external inference/external.json
WORK="$SCRATCH/seven" bash inference/proof.sh
INDEPENDENT="$FOURTH" WORK="$SCRATCH/external" bash inference/external.sh
~~~

For the separate neural replay also export VILLA and READER as described in the [original guide](README.md). Run with a fresh path.

~~~bash
RERUN_DEPTH=1 WORK="$SCRATCH/full" bash inference/proof.sh
~~~

The map-only runs use NumPy, SciPy, tifffile, OpenCV, Linux librsvg, GdkPixbuf and GObject. The optional neural run also needs the pinned Villa environment and Reader checkpoint. There are no downloads. Intermediate rasters are temporary. Strict comparisons assume matching CPU, numerical libraries and renderer versions. The offline checks verify arithmetic, cross-record agreement and reported invariants. They do not regenerate predictions. The separately rendered objects and complete overlay were verified at native resolution only. All data and model credits and terms in the main guide apply.

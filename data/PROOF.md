# Which examples should enter a training or review set?

[Eight-region measurements](proof.json) · [Local timings](proof_times.json) · [Additional scroll](external.json) · [Test run](proof_tests.txt) · [Code](adaptive.py)

The main experiment uses the original PHerc0009B, PHerc0500P2 and PHerc0841 crops and five additional non-overlapping regions from the latter two scrolls. Its eight observations are spatial regions on three scrolls. A separate PHerc0814 crop tests the same policies, with source hashes checked. No model was trained in these follow-ups. The earlier [measurements](README.md) and [stronger controls](UTILITY.md) remain available.

**Scope.** This module starts with annotations already available. D03 and D04 are useful for choosing examples from known labels. They cannot discover previously unknown writing. D02 uses the training split. The other comparisons use copies for retrospective review. D10 edits temporary banks only. All sizes below are on the prepared XY grid. Unless stated otherwise, the field is 128 × 128 with stride 32.

## Findings on eight regions

| ID | Practical test | Result and boundary |
|---|---|---|
| D01 | Filter fields to at least 80% supervision and 10% supervised ink. Compare Villa's documented bounding rectangle against exact counts. | 169 of 1,988 selections by rectangle fell short. All 1,819 exact selections met the threshold. This is a separate definition of coverage. |
| D02 | Exclude even the CT context within 16 pixels of reserved positions. Cross-check using a 33 × 33 maximum filter. | PHerc0009B retained 617 of 757 trainable fields with no contacts, at a cost of 821 of 183,331 marked pixels. No other region supplied training supervision. |
| D03 | Improve a fixed-budget subset by replacing individual fields. | With 88 fields across the eight regions, 760,068 → 767,379 distinct marked pixels against marginal selection. The improvement occurred on three regions. The other five tied. |
| D04 | Include each 8-connected ink component, prioritizing smaller regions. Give both methods as many slots as components. | Marginal coverage touched 20 of 25 components. Regional selection touched all 25 and reached each component's largest available intersection. Components need not be individual characters. |
| D05 | Match fully supervised negative controls to positive CT profiles, limiting geographic separation. | Mean distance on withheld planes fell from 49.06 to 30.94 against nearest assignment. Mean spatial distance increased from 148.72 to 208.06 pixels. |
| D06 | Score Reader v3 errors at byte threshold 128 in the 48 densest eligible fields. Weight by reciprocal visits before averaging. | Duplicate counting shifted the disagreement rate by as much as 10.15 percentage points in PHerc0500P2-B. Weighting recovered all eight direct-union rates within 10⁻¹². |
| D07 | Pool the native 96-plane depth range for the selected fields, reading each required XY block once. | 512 blocks for full pooling, 249 with independent field reads and 158 shared. All 34,603,008 output bytes matched the prepared arrays. |
| D08 | Schedule those same 48 dense fields in batches of eight with Villa's shared-chunk reader. | 361 block addresses by row, 316 by column, 316 by greedy scheduling, 264 after refinement. All 384 loaded images matched direct crops. Timing depends on how often the plan is reused. |
| D09 | Freeze read-only archives using the same lossless compressor for independent fields and shared blocks. | 384 dense fields shrank from 121,009,879 to 27,619,112 bytes. All 72 disjoint fields used independent records, preserving their combined size of 22,850,743 bytes. |
| D10 | Exercise stale edits after undo, a conflict in the final tile, then two simultaneous writers. | Value-only checks accepted the stale retry in all eight regions. Revision tokens rejected all eight. One writer committed per race, each late mismatch rolled back and all 384 views were checked after edit and undo. |

D06 assesses one fixed prediction per XY position. For a convolutional gradient, use the [separate context control](UTILITY.md) and trim the receptive-field halo before counting visits. D10 protects edits made through this API while the same database remains in place. Use the [Villa return path](../bridge/README.md) to reject changes in reserved positions when exporting.

### D03 · Equal budgets and stronger controls

The new policy compares two starting sets, sorted disjoint fields and marginal coverage. It retains the better union, fills useful remaining slots, then accepts up to twelve single-field exchanges with a strictly positive gain. Counts are exact over the partition induced by window edges. This is a heuristic. Large irregular candidate grids may exceed the 16-million-entry matrix cap. Recompute the set for each budget.

| Cap per region | Disjoint count / marked pixels | Marginal count / marked pixels | Refined count / marked pixels |
|---:|---:|---:|---:|
| 4 | 32 / 389,779 | 32 / 391,365 | 32 / 396,133 |
| 8 | 55 / 603,216 | 64 / 617,044 | 64 / 619,791 |
| 12 | 72 / 734,417 | 88 / 760,068 | 88 / 767,379 |
| 16 | 87 / 807,072 | 108 / 849,640 | 108 / 856,842 |

At cap 12 the disjoint method could not fill several budgets. The comparison with marginal selection holds the actual window count fixed in each crop. The refined sets included 178,746 marked pixels where Reader predicted background, compared with 175,369. Reader predictions were used only to score the result. A larger area of known errors is not a measured improvement to the detector.

### D05 · Matching with a spatial constraint

Some sparse regions lack any fully supervised 128 × 128 negative. We used 96 × 96 for **all** eight comparisons, eight dense positive anchors and eight distinct, fully supervised negatives per crop. Distinct windows can overlap. Fit on twelve even-numbered depth planes. Score using the remaining odd planes, which are correlated with their neighbors.

| Objective | Mean distance between withheld profiles | Mean XY separation |
|---|---:|---:|
| Minimum XY distance | 49.06 | 148.72 |
| Minimum difference of overall CT means | 41.00 | 365.62 |
| CT profiles without spatial limit | 28.16 | 329.52 |
| CT profiles with 1.5× spatial budget | 30.94 | 208.06 |

The constrained assignment searches penalties on aggregate XY distance, retaining only assignments within 1.5 times the minimum distance total in each region. Individual pairs can be farther apart. It beat nearest assignment on all eight withheld comparisons, but lost to scalar matching on PHerc0500P2-B. Unrestricted matching is preferable when only the CT profile matters. No gain in model accuracy is inferred. The general CLI uses all available CT planes and its D03-selected anchors. The even-plane restriction and fixed dense anchors isolate the D05 experiment.

### D07–D09 · When the extra work pays

D07 uses the original native arrays and the five supplementary crops' local source blocks. It pools four planes at a time with nearest-even rounding. Counts refer to requested native 128 × 128 blocks. They do not measure physical disk traffic.

D08 evaluates row, column, strip and greedy candidates, then swaps fields between batches to reduce distinct addresses per batch. Even choosing the best of row, column and greedy separately for each crop required 294 addresses. The control and proposal both use Villa's `read_bboxes_with_padding` on local Zarr copies with 24 × 128 × 128 chunks. The number of touched addresses is computed from geometry. Library caches may reduce actual reads.

After warmup, each arm ran six times in rotating order including volume opening and comparison with direct images. Summing the eight per-region medians gave 57.86 ms by row, 59.98 ms with planning every pass and 55.78 ms reusing a plan. The one-pass planning cost exceeded the benefit on this local setup. The repeat in [proof_tests.txt](proof_tests.txt) also shows that timings vary. Reuse plans when revisiting a fixed set. To keep deterministic sampling, restore the requested order using the original IDs returned by `read_villa`.

D09 writes both candidate ZIP layouts using DEFLATE level 1, including coordinates, role and revision. It chooses the smaller measured file. A 32-pixel block layout is tried only when all origins and sizes are aligned, avoiding unrelated CT in edge blocks. Freezing needs temporary space for both files and hard-link support in the destination directory. Dense builds took 328–429 ms per region here. The editable SQLite banks for those samples occupied 45,563,904 bytes. Each frozen sample's CT, label and weight was checked against direct arrays. Keep SQLite for editing and use the read-only export for compact storage. Read only trusted local archives and stop editing while freezing.

## Separate check on PHerc0814

The [external run](external.py) verifies the hashes of the existing methods before using the public crop at source level 2, origin YX (896, 256). It checks all five original arrays and the Reader score after execution. No fitting, changes to the method or writes to the original arrays occur. Follow-up data are kept separate from the eight-region totals. Prior exposure of Reader v3 to this material is unknown.

- D01 rejected 19 below-threshold selections out of 303. D02 excluded 98 of 498 training fields while retaining all 116,108 supervised training ink pixels.
- D03 tied at caps 4 and 8. At 12, disjoint, marginal and refined selection covered 123,441, 124,214 and 125,129 marked pixels, respectively. All used 12 fields. D04 touched all six components against five for marginal coverage.
- D05 reduced withheld profile distance from 62.62 to 50.49 against nearest assignment. Unrestricted matching reached 43.16 but used a mean XY distance of 444.77 pixels, compared with 205.27 under the cap.
- D06 recovered the unique 17,088 / 231,406 error rate instead of counting 47,059 errors in 785,023 repeated visits. D07 reduced 38 per-window requests to 26 shared blocks, with 4,718,592 identical output bytes.
- D08 required 34 chunk addresses against 53 by row and 36 with the previous greedy planner. D09 reduced 48 dense fields from 16,033,335 to 4,864,356 bytes. Twelve disjoint fields kept their original compressed size. D10 passed rollback, race, stale-revision and all 48 view checks on a disposable bank.

## Use and reproduce

From the repository root with the [shared dependencies](../README.md), choose fresh file names under a private OUT directory. A training bank rejects reserved windows and their 16-pixel margin. Review banks may contain reserved data. The commands below run on CPU.

~~~bash
python data/adaptive_cli.py build "$INPUTS/PHerc0009B" "$OUT/train.sqlite" --role train --size 96 --count 8 --pair-ratio 1.5
python data/adaptive_cli.py freeze "$OUT/train.sqlite" "$OUT/train.zip"
python -I -B data/proof_verify.py
~~~

For the offline check the only requirement is standard Python 3.10+ and the distributed files with LF line endings. In Python with `data` on the module search path, `FrozenBank(path)[i]` returns the same fields as an example bank. To schedule connected Villa reads, call `order = batches(bank.boxes)` once and iterate `read_villa(volume, bank.boxes, order)` on a registered ZYX volume.

For the full check, use absolute paths. INPUTS contains the three original prepared crop folders. ORIGINAL contains `training/scores` with the original Reader byte maps. EXTRA contains the [five-region inputs](../REPLICATION.md), scores and native level-2 files in `chunks`. If blocks are available only in the local mirror, set CACHE so they can be located under its `raw` subdirectory. INDEPENDENT contains `inputs/PHerc0814` and `scores/PHerc0814.npy`. Source metadata are read from the bundled [independent manifest](../independent/inputs.json). Set VILLA to the pinned checkout or use its vesuvius source on PYTHONPATH. Neither replay downloads data.

~~~bash
WORK="$OUT/eight" bash data/proof.sh
WORK="$OUT/fourth-scroll" bash data/external.sh
~~~

The first run executes 23 tests and compares all ten [measurement records](proof.json) byte for byte. The second compares the [additional crop](external.json). Timings are excluded from exact comparison. Numerical libraries, compression or SQLite versions may affect bytewise reproducibility. The original three-crop replay and measurements remain unchanged.

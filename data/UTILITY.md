# Which operations earn their cost?

[Reproduction](repeat.sh) · [Per-crop results and 300 seeded selections](challenge.json) · [Measured times](timings.json) · [Regression tests](challenge-tests.txt) · [Initial comparisons](README.md)

The strongest practical use of this package is preparing overlapping training examples with a known split and known loss weights. For review of a few widely separated areas, simple dense ranking with overlap rejection is competitive. A shared bank is useful when edits must propagate across copies. For sparse read-only examples, independent files were smaller and faster in this test.

## Selecting windows

### D01 and D02 — density and spatial isolation

D01 is useful when a user specifies a minimum number of supervised ink pixels. The fraction in Villa's bounding-rectangle filter answers a different question. At thresholds of 5%, 10% and 20%, respectively, the following numbers of selected windows fell short of the requested pixel count. The exact filter matched direct counting at every threshold.

| Crop | 5% | 10% | 20% |
|---|---:|---:|---:|
| PHerc0009B | 31 | 51 | 75 |
| PHerc0500P2 | 18 | 24 | 42 |
| PHerc0841 | 20 | 38 | 37 |

D02 kept 641, 620, 617 and 611 eligible training fields on PHerc0009B at margins 0, 8, 16 and 32. The corresponding unions retained 183,331, 182,674, 182,510 and 182,040 supervised ink pixels. The 16-pixel margin costs 821 marked pixels compared with zero margin. The independent square maximum filter agreed for each field. The other two crops yielded zero training fields at every margin. Use this extra exclusion only when the protocol reserves input context as well as loss pixels. No experiment here establishes a preferred margin.

### D03 — distinct ink pixels at the same budget

We compared 12 windows per crop, with all methods using the same eligible pool. Random samples use NumPy seeds 0 through 99 without replacement. The disjoint control visits windows in descending ink order and skips any window overlapping an earlier pick.

| Crop | Dense ranking | Random median | Highest random | Disjoint | Marginal gains |
|---|---:|---:|---:|---:|---:|
| PHerc0009B | 61,575 | 63,604.5 | 85,349 | 128,970 | 128,970 |
| PHerc0500P2 | 55,136 | 61,189.5 | 87,187 | 120,722 | 123,177 |
| PHerc0841 | 74,752 | 66,320 | 87,582 | 132,172 | 132,742 |

Against the stronger disjoint control, the gain was **3,025 of 381,864 pixels, or 0.79%**. At caps of four or eight per crop the two methods tied on every crop. At caps of 16 and 24, disjoint ranking filled only 47 of 48 and 60 of 72 slots. Marginal selection filled both budgets. Coverage rose from 436,082 to 451,553 and from 477,042 to 511,617 respectively. These last two comparisons include extra windows.

### D04 and D05 — different review objectives

At caps of six, six and four examples, ordinary marginal coverage touched 5/6, 4/6 and 3/4 connected ink regions. D04 found each region's highest-pixel-count candidate across the entire grid in all three crops, including one with only 244 marked pixels. This check uses the full grid, without minimum density. Use this policy when missing small annotated regions matters. Connected regions are annotation geometry and may include noise.

D05 chose negatives by matching positive CT profiles on even-indexed planes. The comparison below scores the odd-indexed planes omitted from matching. These adjacent planes are correlated. The spatial control minimizes total XY distance under the same uniqueness and supervision constraints.

| Crop | Mean profile distance, spatial → CT | Mean XY separation in pixels, spatial → CT |
|---|---:|---:|
| PHerc0009B | 33.85 → 17.03 | 160 → 483 |
| PHerc0500P2 | 29.45 → 14.96 | 142 → 420 |
| PHerc0841 | 45.77 → 20.09 | 155 → 376 |

CT matching also reduced distinct background area on each crop. Choose this control for profile similarity. Prefer the spatial control for local comparisons. No downstream accuracy benefit has been measured.

## D06 — when the model uses neighbors

The [pointwise control](training.json) cannot expose errors from artificial patch borders. We therefore compared a single 3 × 3 convolution with bias on CT planes 4, 12 and 19 from 24 training windows on PHerc0009B. Labels from reserved crops never entered the gradient calculation. The reference loss was binary cross-entropy over 309,188 distinct supervised centers in a full-frame forward pass. Every arm scored exactly that set. There were 381,024 interior visits.

| Seed and batch size | Ordinary interior mean | Weighted, patch zero padding | Weighted, complete context |
|---|---:|---:|---:|
| 7 and 4 | 0.073739 | 0.000391 | 5.83 × 10⁻¹⁶ |
| 19 and 7 | 0.073497 | 0.000428 | 1.04 × 10⁻¹⁵ |
| 43 and 12 | 0.073671 | 0.000360 | 9.99 × 10⁻¹⁶ |

Entries are the maximum absolute difference in a weight or bias gradient, in float64. Reciprocal weights alone leave border differences. Use `centers, w = interior_weights(boxes, valid, halo=1)` for a single valid 3 × 3 convolution. Use each input box for the image, its corresponding center box for targets and the matching slice of `w` for elementwise loss. Sum over the pass and divide by the number of unique supervised centers. Recompute the halo for other receptive fields. Global context, position-dependent operations and parameter updates within a pass can invalidate this equivalence. The additional runs compare gradients at fixed initial weights.

## D07 and D08 — time on local inputs

Medians in milliseconds from three measured passes after a warmup, alternating which arm ran first. D07 includes nearest-even pooling and hashing the same 12 outputs. D08 includes scheduling batches of eight, reading, decompressing, assembling and hashing 64 outputs. The independent local backend stores each 24 × 128 × 128 block as a separate level-1 zlib stream. It tests real compressed reads on these arrays. Networked stores, cold caches and other codecs may behave differently.

| Crop | D07 full → windowed | D08 row order → planned | D08 block calls |
|---|---:|---:|---:|
| PHerc0009B | 92.1 → 22.7 | 121.1 → 108.4 | 79 → 67 |
| PHerc0500P2 | 107.7 → 23.9 | 93.9 → 88.2 | 57 → 53 |
| PHerc0841 | 85.7 → 29.2 | 94.5 → 79.6 | 59 → 47 |

At capacities of 4, 8 and 16, row order requested 290, 195 and 133 blocks. Planning requested 238, 167 and 121. At capacity four on PHerc0841 the algorithms tied. Each returned the same pixels. D07 assumes only a few requested windows. Across many repeat queries, a previously pooled array avoids the repeated work.

## D09 — storage and access tradeoffs

Each comparison includes the same 24 planes and ternary label state. Independent compression sums level-1 zlib stream lengths per example before any index overhead. SQLite totals include metadata. All bank examples were checked against direct crops. `--tile-side 32` aligns the stored tiles to this candidate stride.

| Selection | Raw bytes | Compressed independent bytes | SQLite 64 | SQLite 32 |
|---|---:|---:|---:|---:|
| 192 dense examples | 78,643,200 | 62,655,987 | 26,681,344 | 20,836,352 |
| 36 sparse D03 examples | 14,745,600 | 11,785,376 | 21,307,392 | 14,987,264 |

We shuffled access order with seed 42. Each pass reads every example, assembles image, label and loss weights, and hashes all three. Raw files use a memory map and the same precomputed reciprocal map. SQLite opens a snapshot per example. Timings are warm medians over five passes, in milliseconds, using default 64-pixel tiles.

| Crop | Dense raw → SQLite | Sparse raw → SQLite |
|---|---:|---:|
| PHerc0009B | 17.33 → 30.90 | 3.30 → 6.40 |
| PHerc0500P2 | 17.16 → 32.24 | 3.14 → 6.07 |
| PHerc0841 | 18.31 → 31.80 | 3.08 → 5.63 |

A single observed bank build per condition took 67–86 ms including its index, against roughly 2–8 ms to write the raw records. These measurements do not equalize durability. Choose shared tiles for repeated content or coordinated edits, with a read penalty. For isolated examples, independent compression won on space.

## D10 — stale writers and rollback

Value-only checks accepted a stale edit after a second handle changed and then restored all values. The new optional revision check rejected all three such edits. On each real crop we also created a conflict in the final tile of a six-tile region. The previous five tile writes rolled back and the revision stayed unchanged. Two concurrent writers reading the same revision produced one commit and one conflict on every crop. We checked all 64 views per crop after the controlled edit and again after undo.

Use `old, token = bank.snapshot(box)` before editing, then `bank.revise(box, old, updated, revision=token)`. On a conflict, inspect a fresh snapshot. The counter belongs to one local bank. Any committed edit can invalidate another user's token even if regions are disjoint. This assumes writers use the API and the bank file stays in place. Direct SQL edits, replacing the file or reusing a token across banks are outside this guarantee. SQLite's user-version field is reserved for the counter. Value-only calls remain available for single-editor workflows.

## Repeat the audit

Follow the environment setup in the [main data guide](README.md) and run `bash repeat.sh`. This runs all 15 tests, repeats the original reports and then runs [challenge.py](challenge.py). To repeat only the new audit, use `python challenge.py "$INPUTS" "$MANIFEST" "$WORK"` with the pinned Villa source on PYTHONPATH and the same CPU settings as [repeat.sh](repeat.sh). The stored counts and numeric comparisons are checked by `python -I -B verify.py`. The timer samples are checked for structure and positive values. Durations vary with machine load and are excluded from bytewise comparisons.

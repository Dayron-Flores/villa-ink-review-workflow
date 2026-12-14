# Selecting and reusing ink examples on a fixed budget

**Original experiment.** See the [version 2 decision table](PROOF.md) for the current ten operations and their constraints.

The [eight-region follow-up and separate fourth-scroll check](PROOF.md) add fixed-budget window exchanges, spatially constrained CT matching, reusable Villa batch schedules and compact read-only archives. The original three-crop study follows below.

A reviewer can inspect 12 windows from each of three public papyrus crops. Sorting by ink density covers 191,463 distinct marked pixels, or 381,864 when also rejecting overlapping windows. Selecting by additional supervised ink covers **384,889 distinct marked pixels**, a gain of 0.79% over the stronger control. These are annotated pixels on three 1024 × 1024 crops. More coverage says nothing by itself about model accuracy or legibility.

Read the [utility audit](UTILITY.md) for all ten operations, including cases where a simpler alternative tied or won. The strongest evidence concerns training weights and coordinated edits. Sparse, read-only selections used less storage and read faster as independent raw examples than in the default SQLite bank.

This standalone CPU toolkit works on prepared flat CT arrays. It adds optional sampling and storage policies outside Villa. Only D01 calls a Villa selection function for comparison. The other controls are explicit alternatives defined in [replay.py](replay.py). No upstream defects, adoption or priority are claimed. Developed and tested with OpenAI Codex assistance.

[Measurements by crop](evidence.json) · [Paired totals](totals.json) · [Training control](training.json) · [Test run](tests.txt)

## Make an example bank

Use a prepared crop directory containing uint8 `pooled.npy` in ZYX order and three aligned YX masks named `inklabels.npy`, `supervision.npy` and `validation.npy`. Positive values indicate membership. The CLI needs Python 3.10+, NumPy and SciPy. Set INPUTS and a new output directory OUT to absolute paths.

~~~bash
mkdir "$OUT"
python example_bank.py "$INPUTS/PHerc0009B" "$OUT/train.sqlite" --role train --pair
python train_example.py "$OUT/train.sqlite" "$INPUTS/PHerc0009B"
python example_bank.py "$INPUTS/PHerc0841" "$OUT/review.sqlite" --role review --policy regions --min-ink 0 --min-support 0
~~~

`--role train` rejects any window touching validation within the requested margin, including matched negatives. This check is limited to the input crop. Training is possible on PHerc0009B. Both other crops are completely reserved. `--role review` includes supervised pixels from all splits. Keep those banks out of training. The example trainer checks the stored role and verifies the selected positions against the original crop before the optimizer step.

`--budget` is a cap on positive windows. `--pair` appends one distinct background window per positive in matching order. It fails if the pool is too small. The default `--policy coverage` stops when no eligible window adds supervised ink. Window size, stride, thresholds and training margin are configurable. The command prints zero-based [y, x, height, width] boxes in dataset order. The SQLite file contains CT and annotations. Store it privately under the applicable data terms. Existing files are never overwritten.

## What changed in each comparison

All comparisons use 128 × 128 windows at stride 32. The 841 full candidates per crop include the far edges. D01 and D03 use at least 80% supervision and 10% ink, both as fractions of the entire window. D02 uses the training split, while D01 and D03–D10 are review experiments. The comparisons reuse data and measure different quantities.

| ID | Operation and control | Result |
|---|---|---|
| D01 | [density](select_ink.py) counts supervised ink directly. Compare Villa's documented ink bounding rectangle under the same support filter. | 113 of 1,203 rectangle selections fell below actual density. All 1,090 exact selections met the threshold. |
| D02 | [isolate](select_ink.py) expands the field of view by a 16-pixel square margin. The control accepts any training supervision outside validation. | 116 windows directly touched validation and 24 more came within the margin. Strict mode kept 617 of 757, with zero such contacts. This is a more restrictive protocol than masking loss pixels. |
| D03 | [cover](select_ink.py) recomputes marginal gains. Compare a static descending ink count on the same eligible pool, with row-major tie breaks. | 191,463 → 384,889 unique supervised ink pixels, 12 windows per crop. |
| D04 | [represent](select_ink.py) visits the smallest 8-connected ink components first, selecting the window containing most of each component and skipping those already represented. Compare equal-budget ink ranking across the full grid. | 8 → 16 of 16 components touched with 16 windows. Components can be partial or joined annotations. |
| D05 | [controls](select_ink.py) assigns each D03 positive a fully supervised, ink-free control without replacement. Minimize total Euclidean distance of the 24 per-plane CT means, compared with minimizing XY distance. | Mean profile distance 51.18 → 24.67 across 36 pairs. Matching CT profiles can sacrifice spatial proximity. Controls may overlap. |
| D06 | [weights](select_ink.py) divides each supervised pixel's contribution by its visit count. Compare ordinary averaging over 64 dense windows per crop against the direct union. | Worst absolute prevalence error 15.093 percentage points → below 10⁻¹⁰ points. The gradient control below checks a separate training split. |
| D07 | [pooled_window](select_ink.py) reads four native planes at a time for just the D03 windows. Compare whole-crop pooling of 96 native planes. Both round means to nearest even. | 301,989,888 → 56,623,104 requested uint8 elements. All 14,155,776 outputs matched. |
| D08 | [plan and read_batch](select_ink.py) schedule nearby reads by the fewest additional 128 × 128 blocks within each batch of eight. Compare descending ink order with the same shared-block reader. | 354 → 167 logical block requests. All 192 images matched direct crops in their original positions. |
| D09 | [create and Bank](example_bank.py) store each selected CT and annotation block once in SQLite. Compare independent uncompressed examples with 24 CT bytes and one ternary state byte per pixel. | 78,643,200 → 26,681,344 bytes including database overhead. Every image, label and weight was checked. |
| D10 | [Bank.revise](example_bank.py) changes a shared annotation under a transaction. Compare editing one independent copy of the same high-overlap ink pixel in each crop. | 33 stale views → 0 across three controlled edits. All three stale retries were rejected. |

D06 and D08–D10 intentionally stress overlap by taking the top 64 eligible windows per crop. Sparse selections can make SQLite larger than flat copies. Each D10 edit changes one ink pixel to ignored in a disposable local bank. The measured baseline edits only one copy. An external program could instead enumerate and edit every duplicate.

### Sensitivity to review budget

| Cap per crop | Static ranking, unique ink | Incremental, unique ink | Incremental windows used across crops |
|---:|---:|---:|---:|
| 1 | 41,714 | 41,714 | 3 |
| 4 | 117,015 | 158,752 | 12 |
| 8 | 162,881 | 284,970 | 24 |
| 12 | 191,463 | 384,889 | 36 |
| 16 | 233,049 | 451,553 | 48 |
| 24 | 280,077 | 511,617 | 72 |
| 32 | 310,698 | 530,009 | 89 |

Static ranking used the full budget. Marginal selection is greedy. It can stop early and has no guarantee of finding the best subset.

## Consume, edit and read examples

[train_example.py](train_example.py) runs one CPU SGD step on [24 selected PHerc0009B examples](training-selection.json), with a pointwise linear classifier and double precision. The DataLoader returns `image` in BZYX order, `ink` and `weight` in BYX order. Divide the weighted binary cross-entropy sum by the total mass for the whole pass. Accumulate gradients across batches before stepping. A per-batch normalization or a changing model would break that comparison.

Across six batches, 393,216 supervised visits represented 318,464 unique positions. Direct unique-pixel BCE was 0.7196288. Ordinary averaging gave 0.7320280. Weighted BCE matched the direct value to within 10⁻¹¹. Maximum absolute gradient error fell from 0.0735854 to 4.81 × 10⁻¹⁵ or less. Networks that use neighboring pixels can output different predictions at the same coordinate in different contexts. Weighting gives each location unit total weight but cannot make these predictions identical.

For an existing local bank, supply the old and new ternary masks for the complete edit rectangle. Use 0 to ignore, 1 for background and 2 for ink. A stale expected value aborts the transaction, including earlier tiles. When multiple people can edit a bank, include the revision from the same snapshot. The value comparison alone cannot detect an intervening change followed by undo. Pause training while editing. A read snapshot covers one example.

~~~python
from example_bank import Bank
from select_ink import Box, plan, read_batch, pooled_window

bank = Bank("review.sqlite")
sample = bank[0]
box = bank.boxes[0]
old, token = bank.snapshot(box)
# Supply a reviewed ternary YX array called new for this region.
bank.revise(box, old, new, revision=token)

# These independent helpers take an array-like CT source in ZYX order.
for indices in plan(bank.boxes, side=128, capacity=8):
    images = read_batch(pooled, [bank.boxes[i] for i in indices], side=128)
    consume(list(zip(indices, images)))
tile = pooled_window(native, bank.boxes[0], z0, groups=24)
~~~

The last two examples assume a matching source, its manifest Z offset and a caller-provided consumer. D07 and D08 count logical requests. Backend decompression, operating-system caching and timing are outside the comparison. Batch planning can change training order. Restore the original order when needed. This implementation targets crops. It holds YX masks in memory, uses a dense assignment matrix for matching and a quadratic greedy batch planner. Partition large sources first and include extra context around validation boundaries.

## Reproduce

For the stored comparisons alone, `python -I -B verify.py` checks internal consistency and recomputes [totals.json](totals.json) using only the standard library. The [11 original tests](test_examples.py) and [four follow-up tests](test_revisions.py) need NumPy, SciPy and pytest. The [updated run](challenge-tests.txt) includes both sets.

The full replay uses [Villa f182f60](https://github.com/ScrollPrize/villa/tree/f182f60bde294c50583515b7a1e97e44386af848) with its vesuvius dependencies and LF line endings. Follow the preparation guide in the parent package for the original public crops and retain the associated `replay/inputs/inputs.json` manifest. No Reader weights are required. The replay verifies the decoded SHA-256 of all 15 arrays and the hash of the Villa module used in D01. Set all paths as absolute paths and choose a new WORK directory.

~~~bash
export VILLA=/path/to/villa
export INPUTS=/path/to/prepared/inputs
export MANIFEST=/path/to/replay/inputs/inputs.json
export WORK=/path/to/new/output
bash repeat.sh
~~~

[repeat.sh](repeat.sh) tests the software, runs the paired experiments, builds a training bank and performs both gradient controls. It compares the four original JSON reports and [additional measurements](challenge.json) byte for byte. [Timing samples](timings.json) are checked separately. The run leaves private training data in WORK. The distributed records contain no images or model weights. Tested on Linux CPU with Python 3.14.10, NumPy 2.4.6, SciPy 1.18.0, PyTorch 2.12.1, SQLite 3.54.1 and pytest 9.2.0. Floating-point details, assignment tie breaks, compression ratios and SQLite file size may vary on other systems.

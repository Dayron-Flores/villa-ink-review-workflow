# Transfer a score map to a new crop

**Original experiment.** See the [version 2 decision table](PROOF.md) for the current ten operations and their constraints.

Use a labeled source and a frozen Reader score map to fit a small correction. The inference command takes a registered uint8 score image, a ZYX stack, or both, and writes float32 probabilities. [Results by target](results.csv) · [Protocol](PROTOCOL.md) · [Recomputed means](summary.json)

On two target crops the source-selected beta curve lowered mean Brier loss from **0.11904 to 0.08284** while keeping AP at 0.78881. At 0.5, precision rose from 0.73115 to 0.82076 but recall fell from 0.72032 to 0.57096. The spatial head had the best mean AP here at 0.79265. That observation is exploratory. For fixed-threshold F1, keep the original score on these crops.

## Production option for a fixed decision boundary

Use [constrained calibration](LOCKED.md) for T01 and T02 when keeping a 0.5 operating point matters. Both constrained exports reduced Brier loss on all seven studied targets and preserved the original rankings and masks. The [five further areas](../REPLICATION.md) reversed most of the initial spatial ranking gain. T03, T05, T06, T07 and T09 remain experimental alternatives. T04 is for a histogram constraint only. T08 evaluates on the source and does not guarantee transfer. The table below describes the **original** evaluation.

## Use the trained heads

~~~bash
python transfer.py fit "$INPUTS/PHerc0009B" "$SCORES/PHerc0009B-native_state.npy" model.json
python transfer.py predict model.json spatial.npy --head spatial --rows 128 --score "$SCORES/PHerc0841-native_state.npy"
python transfer.py predict model.json choice.npy --head selected --score "$SCORES/PHerc0841-native_state.npy" --ct "$INPUTS/PHerc0841/pooled.npy"
~~~

The source directory needs 24-plane pooled uint8 CT and aligned inklabels, supervision and validation arrays. All four are NPY files. The source protocol requires 16,384 or more eligible training pixels and both validation classes. It uses 98,304 training labels if available. Use a new output file. Models are plain JSON. Commands produce no network traffic.

## Ten operations and what changed

| ID | Operation | Measured scope |
|---|---|---|
| T01 | Apply a fitted two-term beta calibration as a 256-entry table | Source-selected. Lower target squared error and unchanged AP with a recall cost. |
| T02 | Learn a monotone step function by isotonic regression | Source Brier 0.09093 → 0.04635. Tied scores reduced target AP to 0.75268. |
| T03 | Adapt score contrast and local variation over radii 3, 12 and 40 px | Target AP 0.81073 → 0.81094 on PHerc0500P2 and 0.76688 → 0.77436 on PHerc0841. |
| T04 | Reorder original bytes by the spatial ranking using `--keep-histogram` | All 256 bin counts match exactly on both whole crops. At 0.5 the total positive area is fixed. Mean target AP 0.79051 and F1 0.71983. This option needs a full-frame sort in memory. |
| T05 | Combine six bands of CT depth and local texture with the score features | At inference use `--head fusion`. Brier 0.08478. CT alone is a negative control with AP 0.21128. The fusion did not beat the score-only spatial model. |
| T06 | Simulate a second annotation batch chosen by uncertainty | Of 16,384 queried source pixels, 6,469 marked positives against 3,814 uniform. Target AP decreased to 0.75131. This tests query yield with existing labels. |
| T07 | Weight a 7 × 7 band crossing an ink edge threefold during fitting | Compared with unweighted fusion, AP 0.78185 → 0.78532 and Brier 0.08478 → 0.08357. The edge mask uses training labels across the eligible zone, beyond the coefficient sample. |
| T08 | Choose a model by source validation with an AP constraint | The 0.005 tolerance excluded the lower-loss isotonic table. Beta won among eligible models. |
| T09 | Fit a sparse average of several heads by minimizing source validation loss in 20 steps | The resulting 95% isotonic and 5% CT blend had Brier 0.08806. It underperformed the selected single head. |
| T10 | Run strip-wise inference with reflected edges and exact finite context | 128 output rows require at most 208 input rows on a 1,024-row raster. All 11 tested outputs agreed with whole-frame application on every pixel. This comparison excludes T04. |

These are separate capabilities in one tool. Alternative heads were measured side by side. They should not be added as independent accuracy gains.

## Reproduce

See the [shared instructions](../README.md). With an installed Villa environment, activated Python and absolute environment variables VILLA, KIT, INPUTS, READER, WORK, run `bash repeat.sh`. This builds the score maps using the original flat inference implementation. If those exact three maps already exist, set SCORES to the folder containing the NPY files. Their hashes are checked against the earlier kit. The transfer stage itself runs on CPU. `python -I -B verify.py` checks the stored records without external packages.

PHerc0009B had 760,717 eligible points after a 64-pixel margin and 181,931 validation points. A separate 1,593,449 positions came from the two targets. The software excludes validation labels from each feature fit. The full model uses source validation to make choices before loading target labels. The earlier Reader may already have seen related material in pretraining. At 0.5, a prediction set with no positives is reported with precision zero. No model parameters or CT arrays are redistributed.

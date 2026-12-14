# Preserve byte decisions while calibrating a Reader map

[Implementation](locked.py) · [Results by crop](locked.json) · [Tests](test_locked.py)

Use the fitted beta or isotonic lookup table from [the transfer tool](README.md). A raw score below 128 stays below 0.5. All higher scores remain above 0.5. We clamp the two halves of the nondecreasing probability table to their respective sides of 0.5, then blend in 2% of the original score divided by 255. This gives a strict slope even where the fitted curve has ties. All 256 entries are checked after conversion to float32. This property keeps the raw ranking, including ties on repeated bytes, and the same binary mask at 0.5. Other thresholds can change. A monotone calibration that changes the operating point could instead be used with a remapped threshold where applications support it.

| Mean per-crop Brier loss, lower is better | Original two | Additional five | All seven |
|---|---:|---:|---:|
| Original Reader byte score | 0.119044 | 0.116796 | 0.117438 |
| Constrained beta | 0.082082 | 0.089634 | 0.087476 |
| Constrained isotonic | 0.086508 | 0.090996 | 0.089714 |

Both tables reduced loss relative to raw on each of seven target areas. Across 3,319,246 supervised pixels the unconstrained beta and isotonic adjustments would have changed 163,358 and 383,283 decisions respectively. We verified zero changes to the decision at 0.5 over all **7,340,032** target pixels with each constrained table. All restored byte rasters matched. Equal average precision was checked on the annotated pixels. Better squared error does not imply a more legible text. The new constraint was devised after observing recall loss on these same areas. The 2% slope was fixed for both tables. There is no independent validation on another roll.

~~~bash
T="$WORK/training"
python -B training/locked.py "$T/replay/model.json" "$T/scores/PHerc0841-native_state.npy" "$T/beta.tif"
python -B training/locked.py "$T/replay/model.json" "$T/beta.tif" "$T/original.tif" --reverse
~~~

Use `--head isotonic` in both calls to test the second head. The inverse requires the same model, the same head, and the original float32 TIFF values. Conversion to bytes or image editing can destroy invertibility. Keep the original file and model. The inverse checks table membership, which does not authenticate the input. Only raster values are restored. Input metadata and physical coordinates are not preserved. Reversible processing is limited to single-plane memory-mappable TIFFs and scalar NPY arrays. The [extended replay](../extended.sh) runs both directions and checks all seven crops.

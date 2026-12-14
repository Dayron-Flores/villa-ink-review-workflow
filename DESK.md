# Review a crop and send the edits back to Villa

This local tool creates a job in a new directory. Its input is a prepared crop with 24 pooled CT planes and matching ink, supervision and validation rasters. Prepare them as in the [replay guide](README.md). Provide a registered byte score map as a top-left TIFF or NPY. All extents must match. This example uses a PHerc0009B copy to check the editing path. It uses the same source for calibration and editing, so it only tests mechanics. The [queue benchmark](queue/README.md) uses other scrolls for evaluation.

## 1. Make a review job

Activate the pinned environment. From the repository root in Bash, set the paths and use a new OUT directory. A trained score table is optional. With only a map, use `--policy positive` or `--policy margin` without `--model`.

~~~bash
export PYTHONPATH="$VILLA/vesuvius/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export A="$INPUTS/PHerc0009B"
export B="$WORK/training/scores/PHerc0009B-native_state.npy"
export OUT="$WORK/my-review"
mkdir "$OUT"
python -B queue/risk.py fit "$B" "$A/inklabels.npy" "$A/supervision.npy" "$A/validation.npy" "$OUT/risk.json"
python -B desk.py prepare "$A" "$B" "$OUT/job" --model "$OUT/risk.json" --budget 8
~~~

For this editable job only, any 128 × 128 window touching validation is excluded. The windows are disjoint. Both dimensions must be multiples of the selected side. Priority sums cover supervised positions only. If all positions are reserved, the job is rejected. For the read-only evaluation on held-out crops use [risk.py](queue/risk.py) directly. Scores must be correctly registered by the caller. A shared shape alone cannot establish registration.

## 2. Edit one TIFF

Open the job locally. Keep CT, model scores and the bank under the relevant data terms.

| File | How to use it |
|---|---|
| regions.csv | Review in order. Coordinates start at zero and end just before y1 and x1. |
| ct.tif | Examine the aligned 24-plane CT stack. |
| reader.tif | Compare the existing model scores. |
| allowed.tif | The white pixels delimit the editable windows. |
| edit.tif | Edit this file only. Use an 8-bit grayscale pencil without smoothing. Use 0 for ignored, 127 for supervised background and 255 for ink. |

Keep the full canvas, orientation and original resolution. Save one lossless grayscale plane. No resizing, thresholding, new layers or automatic model-based correction is required. Keep backup jobs separate. The job hashes guard against accidental changes to its fixed inputs. Use only a trusted local job, and close the editor before finishing.

## 3. Create a new segment

~~~bash
python -B desk.py finish "$A" "$OUT/job" "$OUT/new"
~~~

The tool checks the edits, makes a working copy of the bank and runs Villa's TIFF-to-Zarr converter. It rejects edits in reserved or unselected areas, unknown mask levels, no-op exports and existing output folders. [How to load the segment](bridge/README.md) describes the local grid at scale 0. The output is a standalone copy at the prepared crop resolution. Never use it to replace a full-resolution segment. Inspect counts.json before training.

## Rehearse on a copy

~~~bash
python -B demo_desk.py "$INPUTS" "$WORK/training/scores" "$WORK/another-rehearsal"
~~~

The [rehearsal](job-check.json) exercised all three prioritization modes, flipped one supervised state per selected window and checked the exported pixel positions. The [separate loader check](bridge/bridge.json) changed overlapping views in a disposable bank and compared the resulting Villa training tensors. These intentional changes are tests. Exclude both rehearsals from real training.

# Return reviewed examples to the Villa training loader

[Command and API](roundtrip.py) · [Real crop replay](demonstrate.py) · [Paired measurements](bridge.json) · [Tests](tests.txt)

A reviewer can change labels in an [example bank](../data/README.md) and make a **new local Villa segment** on the same prepared CT grid. The export writes all three label TIFFs, converts them with Villa's own `create_label_zarrs.convert_image`, copies the matching CT to Zarr and verifies the decoded contents before exposing the output. It preserves untouched positions even when an ignored position contains an original ink label. Changes to reserved positions abort the entire export.

## Demonstration on PHerc0009B

The controlled run uses real CT and annotations with **simulated edits**, solely to test data flow. The [script](demonstrate.py) creates two overlapping review windows outside validation and exports the original masks. In their shared region it marks 32 background pixels as ink, marks 16 ink pixels as background and removes supervision from 16 other background positions. It exports again, opens both releases through the original Villa `InkDataset` with independent indexes and checks every sample against direct array reads.

| Check | Before | After |
|---|---:|---:|
| Positions with simulated changes | 0 | 64 |
| Unique supervised training pixels | 838,677 | 838,661 |
| Supervised training ink pixels | 183,331 | 183,347 |
| Reserved validation positions | 181,931 | 181,931 |
| Training patches read | 58 | 58 |
| Validation patches read | 16 | 16 |

One training patch changed. Every image, label and supervision tensor in all 16 validation samples remained byte-identical. An attempted edit of one reserved position in a separate disposable bank was refused before writing any export. The four input arrays retained their original digests.

A pointwise 17-input linear classifier ran one CPU SGD step on the changed training patch before and after the simulated edits. With fixed initialization, each update matched the independent calculation directly from the expected arrays. The largest parameter difference between versions was 0.0001243. This demonstrates that edits reach a training update. The test uses Villa for conversion, segment discovery and data loading, with a small standalone optimization step. It provides no evidence that synthetic changes improve ink detection.

## Which coordinates and levels are valid?

- The bank and all four input arrays must already share the same crop, orientation and pixel registration. The program checks dimensions, compares every sample's CT at its stated location, checks the initial masks and records whole-input hashes and the box layout. An upstream registration mistake shared by all inputs cannot be detected from array shape alone.
- The example is a 1024 × 1024 region at source CT level 2, starting at YX (4480, 1664). Prepared labels summarize 4 × 4 higher-resolution cells. This reduction loses information. The bridge never scales edits back into those original cells.
- The **local** CT and labels each have a single level numbered 0, with identical XY spacing on the prepared grid. The CT has 24 pooled depth planes. Villa embeds labels at plane 32 of a 65-plane store. For the centered 17-plane CT input [4, 21), the loader places labels at index 8. The replay verifies all other label planes in the sample are zero. Use `volume_scale=0` with this export.
- The segment is specific to the prepared crop. No full-segment coordinates, high-resolution masks, external data or existing Villa directories are overwritten. Training and validation are preserved at the pixel level. Training patches can still contain validation context under the default Villa policy.

## Use on an unedited bank

Run from this directory in a Linux Villa environment with absolute paths and an existing, private OUT directory. Use new file names. Follow the [shared input instructions](../README.md) first. The example uses training-only windows from PHerc0009B. Both other original crops are fully reserved and cannot accept label changes through this bridge.

~~~bash
export PYTHONPATH="$VILLA/vesuvius/src${PYTHONPATH:+:$PYTHONPATH}"
export CROP="$INPUTS/PHerc0009B"
python ../data/example_bank.py "$CROP" "$OUT/bank.sqlite" --role train --pair
python roundtrip.py bind "$CROP" "$OUT/bank.sqlite" "$OUT/anchor.json"
~~~

The binding records a baseline and requires a bank at revision zero. Use the same bank throughout. Pause writers during binding and export. Use the bank's snapshot and revision APIs to update only the reviewed region. For example, with `corrected` supplied by the reviewer as an array of 0 for ignored, 1 for background or 2 for ink, a caller can use the following function.

~~~python
from roundtrip import Bank

def save_review(path, index, corrected, original, token):
    bank = Bank(path)
    bank.revise(bank.boxes[index], original, corrected, revision=token)

# Before review, obtain original and token from bank.snapshot(bank.boxes[index]).
~~~

Use a fresh destination and fresh index for every release.

~~~bash
python roundtrip.py export "$CROP" "$OUT/bank.sqlite" "$OUT/anchor.json" "$OUT/export"
~~~

The bridge creates `segments/tile/` with `tile_inklabels.tif`, `tile_supervision_mask.tif`, `tile_validation_mask.tif`, their matching Zarr groups and `surface-volume.zarr`. A separate `counts.json` records the change counts and export revision. Keep these files private and follow the source data terms.

~~~python
from pathlib import Path
import os
from roundtrip import config
from vesuvius.ink_detection.data.dataset import InkDataset

out = Path(os.environ["OUT"])
cfg = config(out/"export", out/"fresh-index")
dataset = InkDataset(cfg, do_augmentations=False)
sample = dataset[0]
~~~

## Repeat and inspect

The [seven controls](test_bridge.py) exercise overlapping edits, validation protection, stale sources, mismatched CT, incompatible dimensions, existing outputs and interrupted writes. The full replay needs the [pinned Villa environment](../README.md) including vc_reader, NumPy, SciPy, torch, tifffile and pytest. No Reader weights, network access or GPU are needed once the inputs and packages are available. Set VILLA, INPUTS, MANIFEST and WORK to absolute paths. MANIFEST points to the pinned `replay/inputs/inputs.json` and WORK must be a new directory.

~~~bash
python -I -B verify.py
bash repeat.sh
~~~

The first command cross-checks the recorded report with standard Python. The second runs the tests and the complete round trip, compares the result byte for byte and leaves simulated examples and local exports under WORK. Exact floating-point results can vary across environments. All runs used disposable copies. OpenAI Codex assisted with development and verification.

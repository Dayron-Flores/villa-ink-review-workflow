# PHerc0814 external crop

This folder reproduces a single crop from a fourth scroll for a frozen evaluation alongside PHerc0009B, PHerc0500P2 and PHerc0841. The input preparation runs no model and fits no parameter. Independence here refers to the scroll IDs. The training history of any checkpoint must be assessed separately.

## Reproduce

Run from the directory containing this guide. The tested environment used CPython 3.14.10, NumPy 2.4.6, zarr 3.4.2 and requests 2.34.2. Choose a separate writable work directory. The first command requests only the relevant public S3 objects anonymously. The second uses the same cache with network reads disabled.

```sh
python -B prepare.py WORK --fetch
python -B prepare.py WORK
```

The cache under `WORK/raw` includes the public L2 tile listing and 76 objects totalling 114,379,600 bytes before the listing. The original acquisition logged 114,509,562 bytes including the listing. The fetch limit is 125 MiB per run. Existing payloads are checked before use. If upstream contents or the selection change, the checks fail.

For an independent replay with the reference kit's own input reader, run

```sh
python -B verify_kit.py KIT/replay/inputs/prepare.py WORK
```

This offline check verifies the reader's SHA-256 after LF normalization, invokes its `prepare` function in a temporary directory, then checks that each file matches the recorded file hash and the local output. All five files matched byte for byte in the original run.

## Source and registration

The [Vesuvius Challenge PHerc. 814 catalogue](https://scrollprize.org/data_browser/PHerc0814) credits the Biblioteca Nazionale di Napoli “Vittorio Emanuele III”, Officina dei Papiri Ercolanesi. The CT source is ESRF Grenoble scan `20251206184543`, volume `20260309142202`, 78 keV at 2.399 µm. The catalogue lists [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) for the source data. This folder contains scripts and manifests only. Cropping, averaging and thresholding are described below.

Both surface CT and official republished annotations come from segment `20260226000000-46527_2um_try2` and the same volume. The 20260918 annotations identify source entry `814/814_46527_2um_try2`. Each mask has the same YX canvas of 8,520 × 13,820 as CT level 0 and the same 2.399 µm sampling. The republisher reports a canvas offset of (−21.14, −19.73). We use the published canvas directly, with no second shift, rotation or flip. The CT metadata gives zero translation and mean XY downsampling by four at L2, so the resulting sample spacing is 9.596 µm. Depth is unchanged in the L2 source.

Registration checks use source identifiers, scales, axes, the common raster extent and nonzero CT support. They do not independently establish subpixel anatomical alignment. This is a flattened surface stack for the replay kit. It cannot demonstrate performance on raw 3D scan data.

## Fixed selection

Among 307 available L2 tiles, 61 complete 8 × 8 tile windows fit. We maximized the count of fully supervised output pixels in the central 768 × 768 area, with a 128-pixel border excluded. Ties use lower Y, then lower X. The only selection inputs were metadata, tile availability and the supervision mask. This favors dense annotation and limits representativeness. No ink values, validation mask, CT intensities, model outputs or calibration results were used to rank windows.

The selected location was recorded before fetching the ink and validation data. The SHA-256 of `selection.json` with LF line endings is `d29eec977ec7b1668f1787b0a5f5adb8935731660c27a1fab5db133548f427d8`. The reader verifies both this digest and a fresh selection from the cache before preparing the crop. Keep the case fixed regardless of performance.

- CT L2 uses Y [896, 1920) and X [256, 1280).
- The masks use L0 Y [3584, 7680) and X [1024, 5120).
- All outputs in `WORK/inputs/PHerc0814/` are uint8 NumPy arrays. The stacks use ZYX order and masks use YX.

| File | Shape | Transform |
| --- | --- | --- |
| `native.npy` | 109 × 1024 × 1024 | All source depths at XY level 2 |
| `pooled.npy` | 24 × 1024 × 1024 | Average consecutive groups of four in ascending Z [4, 100), rounded with NumPy rint |
| `supervision.npy` | 1024 × 1024 | All 16 source pixels positive within each 4 × 4 square |
| `validation.npy` | 1024 × 1024 | At least one of 16 positive |
| `inklabels.npy` | 1024 × 1024 | At least eight of 16 positive |

Binary outputs are 0 and 255. An unsupervised pixel has no ground truth. Treat validation as a separate split indicator and report the exact evaluation intersection used. Keep ink labels out of the model inputs.

## Coverage and integrity

Every one of 504,226 supervised pixels has nonzero CT in at least one pooled plane in [4, 21). The same holds for all 348,779 supervised pixels in the core. Of 117,461 validation pixels, 117,035 are supervised and 44,228 are also within the core. These are counts of spatially related pixels in one crop. They cannot establish generalization across scrolls.

- `payloads.json` records SHA-256 and length of every CT or annotation object, including metadata. The S3 directory listing is dynamic. The reader checks its derived tile and candidate counts and selected coordinates instead.
- `hashes.json` records SHA-256 of each decoded C-order array. `file_hashes.json` covers the complete NumPy files including headers.
- `inputs.json` uses the reference kit's logical checksum keys. Its historical PNG and stack names are keys for decoded data. The files on disk are listed above.
- `coverage.json` records supervision, validation and CT support counts without reporting ink prevalence.

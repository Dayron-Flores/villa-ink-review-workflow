# From Reader v3 probability tiles to reviewable ink regions

**Original experiment.** See the [version 2 decision table](PROOF.md) for the current ten operations and their constraints.

[Seven-region checks and a separate PHerc0814 follow-up](PROOF.md) cover all ten operations, a 54-call depth replay and a queue for reviewing changes between two maps.

Use [ink.py](ink.py) to blend overlapping predictions, keep probabilities at float precision and identify places where different depth windows disagree. The tool also exports review windows, tiled TIFF pyramids and connected regions. It runs independently of Villa on registered NPY or TIFF rasters. The [CPU replay](repeat.sh) uses the original [Villa f182f60](https://github.com/ScrollPrize/villa/tree/f182f60bde294c50583515b7a1e97e44386af848) code for inference and for two numeric comparisons.

On the PHerc0841 crop, the **eight review windows** with the most variation across depths contained **29,228 prediction errors** at a 0.5 cutoff. Eight uniformly sampled windows would contain 11,001.125 errors in expectation. Inspection may therefore be more productive in those areas. This is a retrospective count against available labels. It does not measure a reader's time or establish a new transcription.

## Ten operations with production controls

We made 54 tile predictions with the published network on CPU. Each 1024 × 1024 crop supplied a grid of 384 × 384 tiles at offsets 0, 320 and 640 on both axes. The three 17-plane windows use the half-open ranges [3,20), [4,21) and [5,22) of the prepared 24-plane block. The [original evidence](evidence.json) and [additional controls](production.json) record the source and transfer crops separately. The second file supersedes the first file's I09 and I10 entries. The original measurements remain intact as negative controls.

| ID | Practical question and control | PHerc0500P2 | PHerc0841 |
|---|---|---|---|
| I01 | Can an external full-range uint16 probability TIFF be used without byte clipping? Compare restored mean absolute error against storing the same probabilities as bytes. | 0.00098110 → 0.00000382 | 0.00098154 → 0.00000382 |
| I02 | Can the fused TIFF be thresholded later? Compare decisions with the unrounded mean at 0.5. | 239 byte-rounding differences → 0 | 324 → 0 |
| I03 | Can a partial run suppress guesses that lack two source observations? Remove two central tiles and count unsupported outputs. | 65,536 → 0, with 983,040 valid pixels kept | 65,536 → 0, with 983,040 valid pixels kept |
| I04 | Can a calibrated one-depth plan save model calls? Compare Brier loss against the three-depth mean. | 0.112598 → 0.111233 on calibration. All 27 calls required to select the window. | 0.120263 → 0.115555 on transfer. 27 → 9 calls, all nine identical to full-run tiles. |
| I05 | Do interior seams survive blending? Compare mean absolute jumps at the hard-cut boundaries. | 0.035642 → 0.002340 | 0.063780 → 0.003205 |
| I06 | Which pixels are sensitive to depth? Compare split classes with the same number of lowest-margin pixels. | 19,316 additional conflicts, including 2,839 labeled errors missed by margin | 26,233 additional conflicts, including 12,504 errors missed by margin |
| I07 | Do partial child cells bias a TIFF pyramid? Compare equal-weight averages of nonempty children with native-support weighting. | 1,346 wrong reduced cells → 0 | 1,092 → 0 |
| I08 | Which eight 128 × 128 windows contain more labeled errors? Compare lowest mean margin with highest mean depth spread. | 13,130 → 19,677 | 20,465 → 29,228 |
| I09 | Can independently labeled bands preserve whole-image regions and areas? Check 32-row bands against a monolithic eight-neighbor labeling. | 89 fragments → 35 correct IDs. Area-filter omissions 208 → 0. | 142 → 53 correct IDs. Omissions 722 → 0. |
| I10 | Will an SVG overlay line up in a real renderer? Compare direct contour vertices with pixel-edge geometry in librsvg. | 2,611 wrong alpha values → 0. All 35 individual objects match. | 3,709 → 0. All 53 individual objects match. |

The two crops are reused examples with 791,774 and 801,675 supervised positions. The three depths overlap heavily. The evidence supports engineering decisions on those inputs. It does not establish a transcription, independent observations across depths or generalization to other scrolls. Reader pretraining may have involved related material. These ten operations are part of one toolkit. Basic placement, grouping tiles, previous patches and regression tests are excluded from the count.

### Which choices are worth using?

**Preserve precision and support.** I01 and I02 also run the original Villa soft mean. Its uint16 input path clips all 2,097,152 controlled values to 255. This is a deliberately re-encoded external input. Ordinary byte maps do not exhibit that saturation. For I02 all five cutoffs from 0.40 through 0.60 in steps of 0.05 agree with float64 arithmetic followed by one float32 conversion. I03 checks a controlled interruption with unchanged surviving predictions. If just one depth remains, the two-source policy abstains. The earlier tests also mix masks, NaN and missing stripes. I07 uses the real supervision footprint as a validity mask on a 1021 × 1019 slice. At each of five levels the independent reference averages valid native pixels and accepts absolute differences of at most 1e-7. The earlier zero-fill control is weaker.

**Choose compute cost or review information.** The I04 plan selects start 5 from the first crop only. It gave the lowest calibration loss among the three individual depths. On PHerc0841 its nine new network calls produced exactly the same nine NPY files as in the full 27-call comparison. The first calibration crop still costs 27 calls. Across this pair the deployment plan would require 36 calls versus 54. The experiment ran the extra nine calls deliberately to verify equality. This measures calls, not elapsed speed. A single depth cannot provide the I06 or I08 comparison. Use all three for review. The earlier fitted three-way mixture scored 0.118002 on transfer, better than equal averaging but worse than the selected single depth. Depth selection is exploratory and limited to these two crops.

**Judge seams and scores separately.** I05 trades some Brier loss for continuity. At the two midline cuts 352 and 672 on each axis, feathering lowered the immediate jump on both crops. Local signal is part of that jump. Compared with hard cuts, Brier changed from 0.112523 to 0.112598 and 0.120155 to 0.120263. Against uniform overlap blending the feathered scores improved on both crops. The fade width is 64 pixels.

**Separate pixel review from window review.** For I06 the competing pixel rank uses the absolute distance of the fused probability from 0.5. At identical budgets of 52,019 and 80,734 pixels, the split rule found 13,860 and 28,847 labeled errors, compared with margin's 18,651 and 23,651. The margin rule wins on PHerc0500P2. Split decisions provide a direct diagnostic for sensitivity to depth. They are not calibrated uncertainty estimates.

For I08 all ranks are computed before reading annotations. The alternative window rank uses the mean distance from 0.5. At budgets of eight and sixteen windows, depth spread found more errors on both crops. With four windows it lost on PHerc0500P2, finding 3,831 versus 8,003. It won on PHerc0841, 20,595 versus 6,355. Equal window areas may have different annotated coverage. The [supplement](production.json) records the denominators. Uniform eight-window expectations are exactly one eighth of each crop's supervised errors.

**Retain the geometry.** I09 joins provisional region IDs along all vertical and diagonal edges crossing a band boundary. The region filter runs after union. Band heights 32, 65, 128 and 256 produced identical native IDs and masks with both a one-pixel and a 128-pixel area minimum. All unfiltered boxes and pixel counts matched the whole-frame reference. The input and provisional labels are memory-mapped. Row work arrays depend on the band height and width. A separate union table grows with the number of provisional components. The stage writes a full int32 TIFF on disk. A noisy image can still require substantial memory.

I10 writes one selectable SVG path per region using closed rectangles along native scanline runs. The control transfers OpenCV contour vertices directly as an even-odd polygon. Such vertices refer to centers and can lose thin or isolated features. The benchmark independently renders the complete overlay and each of 88 region paths at native dimensions. These are geometric comparisons on predicted masks. The paths do not certify actual ink. Vector memory and file size increase with the number of runs. No vector or raster predictions are distributed.

### Earlier negative controls

The original I09 test transferred a fitted threshold of 0.472084. It improved F1 on PHerc0500P2 from 0.71263 to 0.71704 and lowered F1 on PHerc0841 from 0.74367 to 0.74136. The original I10 hysteresis test used a seed of 0.5 and growth at 0.45. Transfer F1 fell to 0.73674. Both options remain available to reproduce those records. Neither is counted as a production improvement. The new region and vector checks use a single 0.5 threshold.

## Use the tool on your predictions

Install NumPy, SciPy and tifffile. Add imagecodecs to read LZW or other compressed TIFF variants. The command accepts scalar, top-left 2D rasters. Supply a JSON recipe with paths relative to its directory. This example joins two 384 × 384 patches from one depth and one 384 × 704 map from a second depth.

```json
{
  "shape": [384, 704],
  "feather": 64,
  "quorum": 2,
  "sources": [
    {"name": "central", "scale": 1, "tiles": [
      {"path": "west.npy", "offset": [0, 0]},
      {"path": "east.npy", "offset": [0, 320]}
    ]},
    {"name": "shifted", "scale": 65535, "weight": 1.0, "tiles": [
      {"path": "shifted.tif", "mask": "valid.tif"}
    ]}
  ]
}
```

Use a new folder for each output. The following commands run from the folder containing ink.py with local input paths.

```bash
python ink.py fuse recipe.json result --rows 128
python ink.py queue result/disagreement.tif review --side 128 --limit 8
python ink.py pyramid result/probability.tif export --levels 4
python production.py regions result/probability.tif regions --rows 128 --area 1
python production.py overlay regions/regions.tif vectors
```

The two production commands in [production.py](production.py) accept uncompressed, memory-mappable TIFFs or scalar NPY files. The label map and regions.csv use matching positive integer IDs. Zero denotes excluded background. Open vectors/overlay.svg in a browser or vector editor. Each region ID is individually selectable. Preserve the accompanying probability and source-count maps to distinguish invalid cells from background.

For a trial of the separate [single-depth route](depth_plan.py), use the calibration tiles created by the replay and choose new output directories. It is specific to the prepared Reader crops.

```bash
export CAL="$INPUTS/PHerc0500P2"
python depth_plan.py choose "$WORK/tiles/PHerc0500P2/recipe.json" "$CAL/inklabels.npy" "$CAL/supervision.npy" plan
python depth_plan.py apply plan/selection.json "$INPUTS" PHerc0841 "$READER" single
```

Only the target's pooled.npy is required for application. The selected source needs no second contributor, so this path uses quorum one. If the calibration-depth ranking changes on another scroll, the single-depth decision may lose quality. For independent reproduction of the original controls, the following commands remain available.

```bash
python ink.py learn calibration.json inklabels.npy supervision.npy reliability
python ink.py fuse recipe.json weighted --weights reliability/weights.json
python ink.py fuse calibration.json calibration-map
python ink.py fit calibration-map/probability.tif inklabels.npy supervision.npy cutoff
python ink.py trace result/probability.tif transferred --profile cutoff/cutoff.json
```

### File contracts

- The canvas and offsets use row then column. Bounds in CSV files are half-open. Inputs must share a registered grid. The tool cannot infer offsets, detect mismatched scrolls or correct rotation.
- Scales 1, 255 and 65535 are explicit. NaN means unavailable, while a measured zero counts. Masks must match tile dimensions. Infinity and out-of-range values fail validation. A tile may occur only once per intended contribution. Supply trusted recipes.
- A zero feather width averages overlapping patches uniformly. Positive widths taper internal edges by a separable linear ramp. Each source is normalized before applying its positive weight. A supplied weight profile overrides recipe weights. The fitting command minimizes Brier loss plus 0.001 times the sum of squared weights by default. It requires all sources and both label classes on common support. Each fitted weight has a floor of 1e-8.
- The fusion folder contains float32 probability.tif, uint16 sources.tif and float32 disagreement.tif. Below quorum the probability is NaN. With fewer than two observations or insufficient quorum the disagreement is NaN. The split.tif image marks conflict at cutoff 0.5 with 255, unanimity with 0 and insufficient evidence with 127. Source counts always reflect observed contributors.
- The queue requires 80% of a full square by default. Smaller edge cells can therefore be excluded. Ties follow row-major order. The pyramid uses native support counts when merging cells. It requires a viewer that supports float TIFF SubIFDs.
- Region extraction uses eight neighbors and forbids growth through NaN. The output includes a binary mask, an integer ID image and a CSV of boxes and seed counts. Zero in a region mask also includes unobserved background. Retain the probability and support files.
- Fusion works in row bands with memory-mapped inputs when possible. Compressed TIFFs can require full decoding and the recipe keeps all input rasters open. Fitting uses per-band source stacks plus a source-by-source matrix. Threshold search, pyramid building and the original hysteresis control in ink.py require sufficient memory for a full map. The production region command uses bands. Use one writer per output directory.

## Reproduce the checks

The offline checks require no scans or checkpoints. The first uses only the Python standard library. The second runs [12 original cases](tests.txt) and [three production cases](production-tests.txt).

```bash
python -I -B verify.py
python -B -m unittest -v test_ink test_production
```

For the CT replay use the pinned Villa checkout and its installed vesuvius and vc_reader dependencies. Include PyTorch, scikit-learn, OpenCV, tifffile and imagecodecs. The independent SVG replay also uses Linux librsvg, GdkPixbuf and GObject shared libraries. On Ubuntu these are provided by librsvg2-2, libgdk-pixbuf-2.0-0 and GLib. The exporter itself does not need these system libraries. See [the recorded versions](evidence.json). Our build of PyTorch included CUDA support, but both runs disabled GPU access and explicitly used the CPU.

1. Prepare the public inputs with the input helper from the earlier [training reliability kit](https://github.com/Dayron-Flores/villa-ink-training-reliability). Follow its preparation instructions for the public mirror and set INPUTS to the resulting folder. The two case directories need pooled.npy, supervision.npy and inklabels.npy. The replay verifies the labeled counts and records file hashes. The level-two crop origins in row and column are (2560, 896) on PHerc0500P2 and (1536, 2816) on PHerc0841.
2. Obtain [Reader v3](https://huggingface.co/domenicor046/reader-v3/tree/aee1d64bced4eb35546348f3d276b9e2a0b99c46) and set READER to reader-v3.pth. The prediction script verifies the checkpoint digest. Set VILLA to the source root and WORK to a fresh scratch directory. Export these four variables. Optionally set PYTHON to the environment's interpreter.
3. Run the following in this folder. The script runs offline on local inputs. It writes predictions only in WORK. The report lists summary metrics and hashes. Both fresh CPU predictions gave the same report on our system. Other versions or hardware may change scores slightly.

```bash
bash repeat.sh
python -I -B verify.py "$WORK/evidence.json"
sha256sum evidence.json "$WORK/evidence.json" production.json "$WORK/production.json"
python ink.py fuse "$WORK/tiles/PHerc0841/recipe.json" "$WORK/inspection"
python ink.py queue "$WORK/inspection/disagreement.tif" "$WORK/review" --limit 8
```

The offline audit checks arithmetic and cross-references within the report. The live replay separately checks calculations against NumPy, scikit-learn, SciPy, OpenCV and the original Villa merger. See [predict.py](predict.py), [replay.py](replay.py), [production_replay.py](production_replay.py) and [the recorded report](evidence.json).

Credit goes to the [Vesuvius Challenge CT data and annotation contributors](https://scrollprize.org/data#how-to-cite), the Villa developers and the Reader v3 authors. The datasets and model retain their respective terms. This independent contribution was developed with OpenAI Codex assistance. No scan content, label images, predictions, manuscript text or model weights are distributed here.

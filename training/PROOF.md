# Which operations to deploy

The ten rows below are the revised set. The earlier [experiments](README.md) remain available for comparison. The five weak alternatives were replaced or narrowed. The previous rank transfer and gated selection now have stronger controls. We tested on seven development areas in two scrolls, followed by one PHerc0814 crop. PHerc0009B supplied the fitting data. The [design](PLAN-V2.md) and [operating decisions](FROZEN.md) are local records, without an external timestamp. The incremental replacement for T03 came **after** inspecting the test crop. Its exactness test uses synthetic CT changes and no ink labels.

[Seven areas](proof.json) · [PHerc0814](external.json) · [Validation subset](reserved.json) · [Local updates](incremental.json) · [Sampling](PREVALENCE.md) · [Frozen file digests](frozen.txt)

| ID | Use | Observed outcome and limit |
|---|---|---|
| T01 | Recalibrate confidence while keeping decisions and ordering | Across seven areas beta reduced mean squared probability error from 0.11744 to 0.08748. Temperature did a little better at 0.08688. On PHerc0814 beta scored 0.03920, temperature 0.04104 and raw 0.07643. No changed decisions at 0.5 or changed AP. |
| T02 | Fit an isotonic table from independent shards | Eleven shards reduce to 4,096 bytes of counts for 98,304 fitting observations. Identical counts in reverse order. Fit agreed with pointwise regression within 1e-12. The protected table retained the raw order and mask. On PHerc0814 its loss was 0.04051. The comparison counts the sufficient statistics only. |
| T03 | Refresh the predictions affected by a local surface change | Across 16 update cases, 40 tile evaluations instead of 144. All revised maps exactly matched full recomputation. A paste restricted to the edited rectangle left 8,806 wrong threshold decisions relative to a fresh run. The cache must already exist and costs storage. |
| T04 | Reorder bytes inside an editable region without changing other pixels or histogram | Compared with global reordering, 4,828,954 outside changes fell to zero in development and 684,873 to zero on PHerc0814. All bins matched. Ranking and accuracy inside the selected area can change. |
| T05 | Suppress contaminated CT fusion scores | In a simulated missing CT patch the ordinary footprint mask left 5,520 scores per crop differing from intact context by more than 1e-6. Expanding support to the actual feature radius removed them all by withholding those positions. Input Reader scores must remain valid. |
| T06 | Estimate supervised ink prevalence on a fixed sample budget | MAE improved over uniform sampling in all 24 target and budget combinations. The simpler binary stratification won six. These are sampling simulations using previously labeled pixels. |
| T07 | Recover the correct boundary weights when training from patches | Compared with treating every patch boundary in isolation, 2,483 disagreements with a full-frame oracle on source and development areas fell to zero. PHerc0814 went from 1,024 to zero. No updated model accuracy is implied. |
| T08 | Reject tables that break the operational contract before selection | On the seven development areas, the previous AP rule changed 345,160 binary decisions across all pixels. Checking all 256 possible scores eliminated the changes. PHerc0814 went from 32,288 to zero. The selected protected isotonic curve did not minimize loss on every target. |
| T09 | Make a prediction invariant to transposing the registered input and restoring the output | Two calls per position instead of one. Changing orientation altered 6,762,051 byte values before pairing and zero paired results in development. PHerc0814 went from 1,009,406 to zero. Use only if orientation consistency matters. Native AP was higher than the pair on PHerc0814. |
| T10 | Apply 11 outputs with bounded context | Applying 73 rows at a time required at most 153 input rows instead of 1,024. Both 73 and 191 row runs matched full outputs pixel for pixel in eight crops. This bounds feature construction, not total process memory or disk space. |

## Negative results kept in the record

The original T03 spatial head improved AP in only one of five added locations. Its replacement trial used an artificial reflected border. AP there rose from 0.55831 to 0.61709 over the five development rims with both classes. On PHerc0814 it fell from 0.92800 to 0.92225. This trial remains in the T03 fields in proof.json and external.json for audit. The active T03 evidence is in incremental.json. The 96 × 96 CT edits in that experiment simulate a height change of one pooled step. Each test starts from a populated nine-tile cache. One patch must be refreshed near the center, four at the seam. The cold start also requires nine evaluations. These are counts, not a measured wall-clock speedup.

For the original T05 and T07, simple calibration was competitive with the extra CT and boundary heads. The new tests examine validity and correct loss weights. The previous T06 acquisition scheme selected many positives without improving transfer. The new method estimates prevalence. The original T09 mixture underperformed the chosen single head. On seven development areas the new paired orientation rule yielded AP 0.81773 versus 0.81349 raw, 0.81274 with four mirrors and 0.81275 with eight views. On all 504,226 supervised PHerc0814 pixels, AP was 0.96878 for the pair and 0.97552 for raw. F1 fell from 0.91961 to 0.90892. The paired AP increased on the smaller 117,035-pixel validation subset. We keep the full supervised area as the main reference. Transpose symmetry is an algebraic property for the two registered outputs under deterministic inference.

## Commands

Use the repository root and the activated replay environment. Each command needs a new output file or directory. The [CLI smoke test](check_commands.py) contains a runnable example of all seven operations in operate.py, including the exact training mask used for fitting. Scores are scalar uint8 NPY files, CT is 24 × H × W uint8, and boolean masks accept 0/1 or 0/255. Rank arrays may be floating point. CT validity in the fusion command has the full CT shape. Training and validation masks must already incorporate supervision and any required guard area. Keep them disjoint. The fit command takes the previously fitted beta model. The replay deliberately fits the isotonic candidate on the same sampled positions.

~~~bash
export S="$ORIGINAL/training/scores"
export M="$ORIGINAL/training/replay/model.json"
export A="$INPUTS/PHerc0009B"
export PYTHONPATH="$PWD:$VILLA/vesuvius/src${PYTHONPATH:+:$PYTHONPATH}"
python -B training/operate.py fit "$S/PHerc0009B-native_state.npy" "$A/inklabels.npy" "$TRAIN" "$VAL" "$M" gate.json
python -B training/operate.py apply "$S/PHerc0841-native_state.npy" gate.json calibrated.npy
python -B training/operate.py sample "$S/PHerc0841-native_state.npy" "$INPUTS/PHerc0841/supervision.npy" query.csv --budget 1024
python -B training/operate.py edges "$A/inklabels.npy" "$TRAIN" weights.npy --box 128 128 128 128
python -B training/operate.py fusion "$M" "$S/PHerc0841-native_state.npy" "$INPUTS/PHerc0841/pooled.npy" "$OBSERVED" fusion.npy
python -B training/views.py "$INPUTS" "$READER" views PHerc0841
python -B training/operate.py combine views/PHerc0841/raw.npy views/PHerc0841/transpose.npy pair.npy
python -B training/operate.py rank views/PHerc0841/raw.npy pair.npy "$EDITABLE" ranked.npy
python -B training/incremental.py update "$A/pooled.npy" "$READER" private-cache first-run
python -B training/incremental.py update "$REVISED_CT" "$READER" private-cache second-run
~~~

For the prevalence estimate multiply each reviewed binary ink label by its row weight, then sum across the sample. The general views command generates extra controls for the comparison, including the mirror variants. Call [canvas, predict and align](views.py) for the two required orientations if deploying only the pair. The two-orientation proof uses two forward passes per tile. The eight-view comparison uses two mirror-averaged passes each containing four views. Both use an equal XY sampling interval.

The incremental path is specific to the [CPU tile recipe](../inference/predict.py), fixed 17-plane start 4 and registered 1,024-square input. It is separate from the flat CLI. It hashes the exact CT input of every tile before deciding which outputs to reuse. It still reads the CT and blends all tiles. Use a single writer, trusted private cache, the pinned code and a new cache after changes to code, library stack or execution environment. The digest guards against accidental corruption. It does not authenticate a cache. No model or cache artifacts ship with this code.

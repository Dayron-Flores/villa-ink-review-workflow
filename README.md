# Review Reader ink predictions and return edits to Villa

[Download v1.0.0](https://github.com/Dayron-Flores/villa-ink-review-workflow/archive/refs/tags/v1.0.0.zip) · [Local updates](training/incremental.py) · [Measured comparisons](training/incremental.json) · [Edit a TIFF](DESK.md) · [Villa integration](bridge/README.md)

After a local change to a surface, how much ink inference needs to run again? In 16 simulated changes on eight public CT crops, reusing unchanged tiles required **40 instead of 144 network evaluations** after initial caching. All 16 updated maps matched full recomputation exactly. These are counts of tile evaluations on a fixed CPU recipe. We have not measured an equivalent change in end-to-end time.

To check the included evidence without model weights, a GPU or a scan, extract the archive and run `python -I -B verify.py` from its root. Full inference instructions follow below.

This workflow brings together thirty operations with named comparators and a new PHerc0814 scroll check. The original measurements below remain as the development record. For current deployment decisions start with these three tables.

| Scope | Decision table | Additional scroll |
|---|---|---|
| D01–D10 · select examples, handle overlap and store CT | [Eight-region comparisons](data/PROOF.md) | [PHerc0814](data/external.json) |
| T01–T10 · update predictions, calibrate and protect training data | [Revised operations](training/PROOF.md) | [Confidence and orientation](training/external.json), [local updates](training/incremental.json), [sampling](training/PREVALENCE.md) |
| I01–I10 · inference, migration and export | [Seven-region comparisons](inference/PROOF.md) | [PHerc0814](inference/external.json) |

### Start with one practical task

- **Regenerate a map after a local change to the CT surface.** [Incremental inference](training/incremental.py) checks the source content of overlapping tiles, including those outside the edited rectangle. On eight 1024-square crops we simulated a one-plane local shift in two locations. With the original results cached, the 16 updates took **40 tile evaluations instead of 144** and yielded exactly the same maps as recomputing. Pasting only the rectangle would have missed 8,806 changes in classification at 0.5. These are engineering comparisons of Reader outputs. They do not measure newly recovered ink. The detailed schedule and limitations are in [T03](training/PROOF.md).
- **Review a model output and return edits to training.** [The editing guide](DESK.md) uses a private bank and a ternary TIFF. [The Villa check](bridge/README.md) compares loader batches before and after a simulated intervention. It requires compatible preprocessed data and writes a new segment.
- **Estimate supervised ink coverage with fewer labels.** [Stratified sampling](training/PREVALENCE.md) reduced mean absolute estimation error at 1,024 samples from 1.0326 to 0.6997 percentage points over eight target areas. A simple two-group control achieved 0.7089. These measurements do not measure human time.
- **Avoid overstating the result.** The extra [PHerc0814 crop](independent/README.md) comes from an additional scroll, with unknown exposure during Reader pretraining. The protected beta curve lowered Brier loss from 0.07643 to 0.03920 there, with an identical binary mask. Reflected edges and orientation averaging failed to improve their primary AP comparisons on this crop. We replaced the edge adjustment with an exact local update workflow. Pairing is useful for transpose consistency, with an accuracy tradeoff. T03 and the follow-up sampling comparison use the extra crop after its initial scoring and are engineering checks. Only the earlier frozen choices have a separate target test.

### Recheck or rerun

From the repository root, `python -I -B verify.py` checks the stored records offline with standard Python. Use the original procedure below to create WORK and [the extension](REPLICATION.md) for EXTRA. Leave SCORES unset for a fresh numerical replay. Keep the environment active, use absolute paths, and set up the [fourth crop](independent/README.md) in a separate directory. The explicit optional fetch there requires roughly 109.2 MiB from the official mirror if there is no local cache. No weights or raster data are included.

~~~bash
export ORIGINAL="$WORK"
export INDEPENDENT=/path/to/new/fourth-crop
export RUN=/path/to/new/proof
# Populate INDEPENDENT/raw first, as in the fourth-crop guide.
bash proof.sh
~~~

The [combined replay](proof.sh) reads local inputs and requires the pinned Villa environment, a CUDA GPU and Linux CPU libraries. It creates fresh scores and tiles in INDEPENDENT. Use a fresh directory containing only the raw mirror if rerunning. The [training replay](training/proof.sh) may also be run separately with a new WORK. To reuse its finished outputs, set TRAIN_PROOF to that work directory before running proof.sh. The baseline numerical comparisons are strict for the tested stack. Different hardware or software may change floating-point results. All scoring is offline. The root verifier does not rerun networks, measure timings or authenticate its own files.

### Fourth-scroll check of the review workflow

On the separate crop, the existing Reader score table located 11,873 annotated disagreements in eight windows with a supervision mask. Low confidence located 11,687 and the three-depth strategy located 11,326. Without the mask, the score table found 4,816 while counting predicted ink found 5,498. See the [64-window reference counts and exact selections](external_queue.json). This test uses the fixed native Reader output. The migration test in I08 looks at a different outcome, regressions after switching predictors.

## Original experiments and operating instructions

**A reviewer can rank local windows from an existing Reader map, inspect the CT, edit one grayscale TIFF and reopen the result in Villa.** The export creates an isolated segment on the prepared crop grid. This workflow never needs to modify the original scroll, existing annotations or a shared database.

[Start a review](DESK.md) · [Measured queue results](queue/README.md) · [Villa integration](bridge/README.md) · [Reversible score export](training/LOCKED.md) · [More spatial tests](REPLICATION.md)

## What held up

We chose eight of 64 disjoint windows per 1024 × 1024 crop. A **disagreement** is one supervised pixel where the fixed Reader v3 byte decision (≥128) differs from its reference annotation. Each row shows the number of such pixels located by each method. More is better at a fixed window budget. The columns differ in whether the ranking has access to a mask indicating the availability of annotations. No target ink values enter the ranking.

| Priority rule | Two original crops, no mask | Five further crops, no mask | All seven, no mask | All seven, with mask |
|---|---:|---:|---:|---:|
| Closest to 0.5 | 44,955 | 31,578 | 76,533 | 161,764 |
| Mean probability | 45,443 | 46,316 | 91,759 | 158,082 |
| Count predicted ink pixels | 53,376 | **54,559** | 107,935 | 153,377 |
| Mean p × (1 − p) | 36,550 | 33,015 | 69,565 | 159,032 |
| Variation across three depth ranges | 53,543 | 41,117 | 94,660 | **180,187** |
| Error frequency by score, trained on PHerc0009B | **59,258** | 53,705 | **112,963** | 175,475 |

The score table used only an existing Reader map at deployment. It beat predicted ink count by **4.66%** across all seven crops but trailed by **854 pixels** on the additional five. Where the annotation mask was known, the score table beat low confidence by **8.48%** overall. The three-depth method required additional inference. With that mask it led overall, but on the five additional crops it located 107,759 disagreements versus 117,129 for the score table. No method dominated. See [simple controls](controls.json) and [full queue results](queue/results.json). The masked and unmasked tasks are different. Differences in annotation coverage can drive these counts. For example, the score-table queue without a mask had a 23.45% disagreement rate on the supervised pixels selected, compared with 26.27% for the depth queue.

These are reused, disjoint locations from **two** target scrolls. Reader pretraining overlap is unknown. The [replication plan](REPLICATION.md) preceded the five new predictions. We added the [error table](queue/PLAN.md), simpler controls and constrained calibration afterwards. None of these follow-ups is an independent prospective test. Pixel counts are correlated and do not measure reviewer time, true mistakes resolved, characters read or downstream accuracy gains.

We ran the full TIFF edit path in [eight windows](job-check.json). In a [separate 64-state intervention](bridge/bridge.json), the pinned Villa loader read the changed training sample and returned all 16 validation samples unchanged. Both interventions used simulated edits. [Additional engineering checks](data/UTILITY.md) compare against disjoint sampling, compressed inputs, overlap-aware gradients and simultaneous writers.

## Original two-crop comparison

We fixed the prediction under review to the original 8-bit flat Reader v3 output at a threshold of 0.5. We split each 1,024 × 1,024 crop into 64 disjoint windows and selected eight using only the spread of three prediction maps. Annotation masks entered after selection to count supervised errors. Only the transfer module used PHerc0009B source labels in this initial comparison.

| Target | Expected errors in eight random windows | Variation across three transformations of one map | Variation across three depth windows | Labeled error rate on entire crop → in depth queue |
|---|---:|---:|---:|---:|
| PHerc0500P2 | 9,312.25 | 6,986 | 21,633 | 9.41% → 21.36% |
| PHerc0841 | 12,546.75 | 134 | 31,910 | 12.52% → 36.40% |

The depth queue contained 2.45 times the expected number of errors in these two crops. The uniform expectation is exactly one eighth of each crop's supervised errors. The comparison with three transformations uses the raw, beta and spatial scores. It was poor on PHerc0841. We added the depth comparison after seeing that failure. This is exploratory evidence on reused crops. The pipeline does not establish a transcription, a general speed-up or the number of human corrections. The three depth windows overlap heavily.

## Three modules, thirty operations

Each module provides a command-line tool, real-data replay and ten measured operations. We count the score table and the Villa handoff as integration work within this package. The 30 include experimental alternatives and conditional utilities. These are additions to an ink workflow. D01, I01 and I02 directly compare a specific Villa operation. The other controls range from ordinary baselines to deliberate perturbations. Alternative models can lose accuracy.

| Module | What to use | Result to inspect |
|---|---|---|
| [D01–D10 · example bank](data/README.md) | Select complementary windows, fetch CT, prevent duplicate label edits and reweight overlaps. | With 12 windows per crop, unique annotated ink pixels across three crops rose from 191,463 to 384,889. Against disjoint dense selection the gain was 0.79%. This test assumes labels already exist. |
| [T01–T10 · transfer](training/README.md) | Fit source-only calibration, spatial or CT features and apply the chosen mapping in bounded strips. | The original beta mapping traded recall for lower Brier loss. With a fixed class boundary, mean loss on seven crops fell from 0.11744 to 0.08748 with identical masks. |
| [I01–I10 · inference and review](inference/README.md) | Combine source tiles, handle missing support, export a pyramid and locate review windows. | The depth queue also concentrated errors when evaluated against its own fused output. This second analysis uses a different baseline from the table above. |

The primary workflow is separate from the [earlier Villa fixes](https://github.com/Dayron-Flores/villa-ink-training-reliability). It runs against the original pinned Villa revision, without applying the earlier patches.

## Check the records locally

With standard Python 3.10+ and the original LF line endings, from the repository root run

~~~bash
python -I -B verify.py
~~~

This checks the manifest, module records, IDs and review arithmetic. It does not rerun inference. Both replay scripts run offline by default. See the [five extra crops](REPLICATION.md) for the optional download.

## Replay the experiments

We used Linux, Python 3.14.10, PyTorch 2.12.1+cu130, NumPy 2.4.6, SciPy 1.18.0, scikit-learn 1.9.0, OpenCV 5, tifffile, imagecodecs, Zarr 3, vc_reader and pytest. Activate the vesuvius environment for [Villa f182f60](https://github.com/ScrollPrize/villa/tree/f182f60bde294c50583515b7a1e97e44386af848). The reference score generation needs CUDA, tested with a 4070 Ti. The depth comparison, transfer fitting, bank and review run on CPU. For code only, each module has its own instructions and tests.

1. Extract the [previous pinned kit](https://raw.githubusercontent.com/Dayron-Flores/villa-ink-training-reliability/v1.0.0/villa-ink-training-reliability.zip). Set KIT to the directory containing its replay folder. Only the input helper, manifest and reference hashes are used.
2. Follow [Prepare the real inputs](https://github.com/Dayron-Flores/villa-ink-training-reliability/blob/v1.0.0/REPRODUCE.md#prepare-the-real-inputs) for the three public crops. The [input manifest](https://github.com/Dayron-Flores/villa-ink-training-reliability/blob/v1.0.0/replay/inputs/inputs.json) fixes the volumes, coordinates and checksums.
3. Obtain the [original Reader v3 checkpoint](https://huggingface.co/domenicor046/reader-v3/tree/aee1d64bced4eb35546348f3d276b9e2a0b99c46) and follow its terms. The replay verifies its digest.
4. Use absolute paths and a new scratch folder, then run the following in Bash.

~~~bash
export VILLA=/path/to/villa
export KIT=/path/to/villa-ink-training-reliability
export INPUTS=/path/to/prepared/inputs
export READER=/path/to/reader-v3.pth
export WORK=/path/to/new/replay
bash repeat.sh
~~~

Output includes the local review banks under WORK/review and the two selection tables for each case. The combined folder holds the control. Use **depth/audit/review.csv** and **depth/audit/review.sqlite** for the depth queue. To run only this comparison with previously prepared outputs, set the two input directories to the previous run's training/scores and inference/tiles directories.

~~~bash
python review.py "$INPUTS" "$SCORES" "$TILES" /path/to/another/new/review
~~~

A full run checks recorded hashes and numerical equality strictly. Reproduction can differ across GPU, library, threading or codec versions. Inspect the saved results if a check fails. The software expects registered unwrapped inputs and is unrelated to direct 3D prize inference.

The primary replay also tests [the editing workflow](DESK.md), including the Villa training loader. The full set of checks requires Linux librsvg, GObject and GdkPixbuf for the SVG rasterization test. Run [the extended replay](REPLICATION.md) for the other five target crops, seven-crop calibration and score table comparisons.

## Credit and limits

Data credit goes to Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker and W. Brent Seales, [*Vesuvius Challenge – CT Scans of Herculaneum Papyri*](https://scrollprize.org/data#how-to-cite), and the ink annotation contributors. Thanks to the Villa contributors and Domenico Russo for Reader v3. OpenAI Codex assisted with development, testing and writing. Scans, label rasters, weights, CT banks, prediction images and private submissions are excluded. Data, models and third-party libraries retain their own licenses.


## License

[MIT](LICENSE) for the contributed code and documentation. Villa retains its [upstream MIT notice](UPSTREAM-LICENSE.txt). The separate terms for data, checkpoints and dependencies still apply.

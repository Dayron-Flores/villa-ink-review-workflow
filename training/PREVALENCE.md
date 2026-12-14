# T06 | How much ink is marked inside the supervised area?

This follow-up estimates the fraction of supervised pixels marked as ink. A simple uniform sample provides the baseline. T06 uses an existing Reader byte map to stratify sampling. Across the eight fixed target crops, T06 reduced mean absolute error relative to uniform sampling by **36.3%, 32.2% and 39.6%** at budgets of 256, 1,024 and 4,096 pixels respectively.

## Results

The table gives mean absolute error in **percentage points**. Each cell averages absolute errors over seeds 0 through 99 within each crop, then gives each crop equal weight. Lower is better. The seven earlier targets come from PHerc0500P2 and PHerc0841. The separate PHerc0814 row shows the additional scroll.

| Targets | Labels per crop | Uniform | Two groups | T06 |
| --- | ---: | ---: | ---: | ---: |
| Seven earlier | 256 | 2.0582 | 1.5281 | 1.4025 |
| Seven earlier | 1,024 | 1.0300 | **0.7278** | 0.7334 |
| Seven earlier | 4,096 | 0.5304 | 0.3765 | 0.3404 |
| PHerc0814 | 256 | 2.5000 | 0.9730 | 0.9530 |
| PHerc0814 | 1,024 | 1.0509 | 0.5770 | 0.4636 |
| PHerc0814 | 4,096 | 0.6342 | 0.2691 | 0.2448 |
| All eight | 256 | 2.1134 | 1.4587 | 1.3463 |
| All eight | 1,024 | 1.0326 | 0.7089 | 0.6997 |
| All eight | 4,096 | 0.5434 | 0.3631 | 0.3284 |

T06 had lower simulated mean absolute error than uniform sampling in all 24 crop and budget combinations. The simpler two-group design beat T06 in six. Those were PHerc0500P2 and PHerc0841 at 256, PHerc0500P2-B, PHerc0500P2-C and PHerc0841 at 1,024, and PHerc0500P2 at 4,096. At 1,024 labels the two-group design had a small advantage across the seven earlier regions. Its overall performance was close to T06.

## Fixed design

The population is every pixel where the supplied supervision mask is positive, including supervised validation pixels as in the target evaluation of `proof.py`. The reference fraction uses all ink labels in this population. The PHerc0009B source control remains separate. These are simulations on existing target labels. No model or sampling parameter was fitted here.

All methods draw exactly the stated number of distinct pixels without replacement. Uniform sampling uses one group. The two-group control splits Reader bytes at 128. T06 uses the eight fixed intervals of width 32 defined by `extensions.strata`. Only the score and supervision mask define the groups. Empty groups drop out. Each nonempty group receives one draw first. The remaining budget is allocated proportionally to remaining group sizes, with largest-remainder rounding as implemented in `extensions.draw`.

For a group of population size Nₕ and sample size nₕ, each sampled label receives weight Nₕ / (N × nₕ), where N is the total population. The weighted mean is unbiased for this fixed frame. The script checks eligibility, uniqueness, allocation and weights on every draw.

A second diagnostic computes exact root mean squared error under this sampling design. For each crop, sum (Nₕ / N)² × (1 − nₕ / Nₕ) × Sₕ² / nₕ over groups and take the square root. Sₕ² is the finite population variance of binary labels with denominator Nₕ − 1. A singleton contributes zero. This calculation uses complete labels only for evaluation. T06 had lower exact root mean squared error than both controls in all 24 combinations. This diagnostic uses a different loss than the simulated absolute errors above.

## Replay

Run from the training directory with the prepared data and flat Reader v3 maps. Set `INPUTS` to the kit's original input directory, `ORIGINAL` to the original run containing `training/scores`, and `EXTRA` and `INDEPENDENT` to the additional and PHerc0814 runs, each containing `inputs` and `scores`. The tested versions were NumPy 2.4.6, SciPy 1.18.0 and scikit-learn 1.9.0. No network or GPU is required.

```sh
python -B prevalence.py "$INPUTS" "$ORIGINAL" "$EXTRA" "$INDEPENDENT" --verify
```

To write a new report instead, replace `--verify` with `--out trial.json` using an unused filename. The verifier recomputes every estimate and compares the parsed JSON exactly, including the SHA-256 digests of the decoded input arrays. The bundled report stores fractions on the 0 to 1 scale, group populations and allocations, all 7,200 estimates, signed errors averaged over seeds, absolute and squared error summaries, and exact design RMSE. The original run also matched all eight flat score maps to the native views used for the other target tests.

## Scope

The 100 seeds measure sampling variability for each fixed population. These eight crops represent three target scrolls. Region selection and annotation coverage limit generalization. Prior exposure of Reader to target data is unknown. A score map and the population mask must already be available. The pixel budget does not measure annotation time, context switching or inference cost. Results concern existing supervised annotations only. They cannot establish true ink coverage outside the masks, better ink detection, improved training outcomes or savings in human review time.

# Protocol for the transfer module

This is an exploratory test on previously inspected public CT crops, with a known Reader v3 baseline. Use PHerc0009B only to fit the module. Exclude its validation mask plus a 64-pixel buffer when fitting parameters. Use the existing source validation mask to choose a head and fit the mixture. Score PHerc0500P2 and PHerc0841 only after freezing the model. The same images and labels featured in earlier work and there is no guarantee of independence from Reader pretraining. The buffer only separates the features computed by this add-on. Reader itself has a wider receptive field.

Compare against the actual 8-bit flat CLI outputs divided by 255, at the same locations, with threshold 0.5. Report Brier loss (primary for the calibrators), average precision, recall, precision, false-positive rate and F1. Average crops equally. The source selector minimizes Brier subject to losing at most 0.005 AP on source validation relative to the raw map. This constraint does not guarantee transfer. Fit the convex combination using a 20-step greedy average on the source validation pixels, keeping the raw map as an option.

Fixed variants include a beta calibration curve and an isotonic table, a spatial head on the raw score, a CT-only fallback, combined CT and score features, a 16,384-label two-stage training budget with an equal-budget uniform control, and edge-weighted fitting. Compare a 128-row deployment with whole-frame prediction. No optimization on either target. No letter claims or estimates of new reading performance.

## Exploratory follow-up

After the initial comparison showed a drop in recall at a fixed cutoff, add a separate rank transfer option. Use the complete raw histogram, without target labels or supervision masks. Reorder those bytes using the spatial score in a stable sort. Report the same endpoints and counts with the same two reused targets. This follow-up was designed after observing the initial scores. Check against independent crops before adoption.

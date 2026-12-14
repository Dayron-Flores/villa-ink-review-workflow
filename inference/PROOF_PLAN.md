# Seven-crop engineering check

This is a fixed follow-up on previously studied crops. Earlier score and review comparisons are known. Conclusions remain exploratory. No target-dependent choice of thresholds, budgets, grid, depth start or controls will be made from these new measurements.

* I01–I03. Round-trip a 16-bit probability archive, compare early and late 8-bit rounding with native floats at cutoffs 0.40 through 0.60 spaced by 0.05, and drop two central tiles. Verify native support and the usable partial result.
* I04. Keep the existing start index 5 selected on PHerc0500P2. Reconstruct the one-source map reading only those nine tiles. Compare the three-source equal mean and the central single window at index 4. Include the other start as a diagnostic and report PHerc0500P2 separately.
* I05. Use the existing 64-pixel linear feather. Evaluate mean and upper-tail jumps across all tile entries, exits and midlines. Compare nonoverlapping centers, uniform overlap and a Gaussian with standard deviation 64. Report squared error on supervised pixels separately.
* I06. Reuse an interval of per-source probabilities to answer the five cutoff queries. Compare with direct per-depth classes and a margin detector given the same number of flagged pixels. At 0.5 also compare detection of annotation errors without promising calibration.
* I07. Compare unweighted means of finite children with the native-count pyramid on the observed footprint at five reduced levels.
* I08. Keep the existing spread queue. For model migration, add a fixed queue ranked by the number of binary changes when replacing the three-depth mean with start 5 at 0.5. Eight of 64 squares receive review. Report annotated corrections and regressions, uniform expectation, mean margin, mean spread and mask availability controls. Freeze all selections before loading target ink. Report ordinary fused-map errors separately from migration events. No correction is applied.
* I09–I10. Four band heights, two area thresholds, eight-neighbor components and a true SVG render per object. Include the contour control and an independent mask reconstruction.

All seven use identical settings. No weight update or additional CT processing is required. This is a local plan and has no independent timestamp.

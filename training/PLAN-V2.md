# Follow-up decision log for the score module

This is a local design record, not a public preregistration. The seven previous targets and their disappointing variants have already been analyzed. Keep them. **PHerc0814** is reserved for one final check of the frozen methods, chosen by data availability and supervision coverage alone. Do not select or refit methods on its labels. Pretraining overlap with Reader is unknown. If its data fail a technical check, record the reason.

Use the published Reader v3 checkpoint and the same prepared 24-plane grid. Freeze all fitted components on PHerc0009B alone. The following comparisons are planned before running the new methods.

| ID | Primary purpose | Comparison |
|---|---|---|
| T01 | Adjust transferable confidence while keeping the original 0.5 mask and order | Brier loss against raw and source-only temperature scaling. Count changed pixels. |
| T02 | Fit a nonparametric calibrator on streams of scores | Per-byte sufficient statistics against the ungrouped isotonic fit. Test concatenation, validation exclusion, ranking and Brier. |
| T03 | Improve local prediction context near crop edges | Replicate the flat Reader call with a reflected margin of 96 pixels in XY. Compare average precision in the outer 64 pixels with the unmodified map and disclose the interior too. |
| T04 | Keep exact ink area and score histogram under reordering in a bounded region | Compare reordering over the entire image against sorting within an editable mask with all other values locked. Check all bins and changed locked locations. |
| T05 | Avoid learning local texture from missing CT | Remove an interior tile in a pooled CT band. Compare masking at its XY positions only with propagation through the actual context of the CT fusion model. Check numerical agreement on valid output and coverage. |
| T06 | Reduce annotation demand for estimating the ink fraction | Compare stratification by predicted score with equal-size simple random source samples, with inverse probability weights. Compare 100 fixed seeds with equal label budgets and report absolute estimation errors. This is a simulation. |
| T07 | Retain genuine edge weights under patch training | Exclude unknown and validation pixels. Compare independently computed patch weights with context-aware bands against a whole-raster oracle. |
| T08 | Prevent validation-based choices from silently changing operational masks | Compare unconstrained validation selection and the earlier AP rule with a strict whole-byte operating-point gate. Use the source validation labels only. |
| T09 | Average genuinely different score maps | Original plus transposed XY inputs, each with Villa's mirror averaging, then undo the transpose. Compare against original, four mirrors and simple paired views. Report AP, F1, Brier and costs. |
| T10 | Limit context memory without changing predictions | Exact raster comparison across nondividing block heights against full application. Record maximum input extent and the associated feature storage. |

If a new method fails in the seven development areas, retain its measurements, explain the failure and replace it with a useful tested operation before evaluating PHerc0814. Require no resampling tricks or label-based rejection of a test case. One extra area cannot establish universal gains. No transcription or paper claims.

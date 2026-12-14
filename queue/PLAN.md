# Review plan fixed before scoring the seven targets

This is an exploratory follow-up. The two original crops and their earlier review outcomes were known, and five other crops have already been analyzed by the wider project. This is a fixed analysis of reused inputs, not a prospective test. The additional queues below have not been scored on any of the seven targets at the time of writing this plan.

**Question.** Does allocating review by expected mistakes of the original Reader byte map find more annotation disagreements than allocating review by mean confidence margin? Each crop receives exactly eight of 64 disjoint 128 × 128 windows. A false positive and a false negative each cost one.

**Primary proposal, score only.** Fit a small table of empirical error probabilities versus raw byte score on supervised, non-validation pixels of PHerc0009B. Use 32 fixed bins of eight consecutive scores each. This keeps 127 and 128 in different bins. Shrink each estimate by 64 pseudo-observations at the source-wide error rate. Rank by descending sum of predicted errors. The approach requires one existing score map and no extra network calls at deployment.

**Secondary proposal, with depth maps.** For the same source pixels, tabulate error conditional on those 32 native bins and 16 bins of the mean depth probability. Apply 64 pseudo-observations at the corresponding score-only prediction. The mean is from the same three Reader windows as the depth-spread baseline. Quantize by floor of 16 times the clipped probability, capping at bin 15. No source validation selection or winner-switching.

**Controls.** Use mean depth spread, mean score uncertainty (0.5 minus distance to 0.5), exact expected counts under uniform sampling, and coverage-only ordering. Compare both proposals and both signal baselines on the whole square and separately with unsupported pixels assigned zero contribution. Keep the denominator fixed. Coverage alone is mask-aware. Ties follow row-major index.

**Evaluation.** Freeze all seven rankings before opening any target ink labels. On supervised positions count disagreement with the original 8-bit prediction at score >= 128. Report raw counts and support per crop and in aggregate, two original versus five additional crops, per-scroll totals and wins/losses versus the matching margin baseline. Keep inferences descriptive. Report both unfavorable and favorable comparisons. Do not select different methods for different crops after seeing results.

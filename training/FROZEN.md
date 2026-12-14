# Decisions before scoring PHerc0814

The original 7 targets are now development evidence. Use the existing projected beta and isotonic tables, plus temperature scaling as a simple challenger. Use a single choice by the strict byte-domain gate and the PHerc0009B validation loss. Log calibration results on the public supervision area and on the intersection with its validation mask. Neither is known to be unseen by Reader. The score-table fit uses only PHerc0009B. No retraining on this extra crop.

T03 is limited to the outside 64-pixel rim, because replacing the interior changed millions of bytes in development. Center values are preserved on purpose. Average precision is undefined for a class-constant rim. Keep Brier and errors even there. Record full-frame results for reference. Reflection adds synthetic boundary context and cannot create verifiable new letters.

For T09 use the two-orientation pair as the main low-cost test. On development it averaged 0.81773 AP, versus 0.81349 native, 0.81274 for four mirrors and 0.81275 for the full eight views. Although the pair was better on mean AP, the single pass had lower mean Brier loss and the four mirrors had better mean F1. Keep all methods. XY equivariance is a separate engineering outcome at equal in-plane sampling. Evaluate the difference of the two restored input orders, with no free rotations or per-roll choice. T04 uses this pair as the secondary ranking only in the rim.

T05 is a known missing-input test. T07 is a loss-weight equivalence test. T06 is estimated on PHerc0009B only. All other measured functions are replayed unchanged on the reserved crop. Do not select or exclude test data by labels. Keep negative outcomes. The run is exploratory and no threshold is chosen on PHerc0814.

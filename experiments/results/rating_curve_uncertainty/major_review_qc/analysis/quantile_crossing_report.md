# Quantile Crossing Audit

- Checked 8 seed-level or ensemble-level quantile caches for q05 <= q10 <= q50 <= q90 <= q95.
- Maximum crossing frequency: 0.
- Predictions were not altered.
- No crossing correction is applied by the scoring code before reliability or pinball evaluation; cached predictions are used as stored. The ensemble cache builder checks monotonicity after averaging, but this QC did not modify any arrays.

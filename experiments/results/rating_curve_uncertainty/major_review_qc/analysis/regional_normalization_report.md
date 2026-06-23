# Regional Normalization Sensitivity

Amplify 50% peak-error sensitivity was compared across five denominators. Rank 1 means the largest regional median sensitivity.

| model | normalization | Region 7 rank | Region 7 median | excluded basins | Spearman with Q0.99 |
|---|---|---:|---:|---:|---:|
| classicallstm_ensemble | absolute_shift | 1 | 21.4566 | 0 | 0.902991 |
| classicallstm_ensemble | shift_div_baseline_peak_error | 1 | 1.52586 | 0 | 0.412883 |
| classicallstm_ensemble | shift_div_median_event_peak | 7 | 0.53672 | 0 | -0.101858 |
| classicallstm_ensemble | shift_div_q99 | 7 | 0.697438 | 0 | -0.209479 |
| classicallstm_ensemble | shift_div_q99_minus_q95 | 5 | 1.43441 | 0 | -0.306235 |
| standard_cudalstm_ensemble | absolute_shift | 1 | 20.9266 | 0 | 0.892825 |
| standard_cudalstm_ensemble | shift_div_baseline_peak_error | 1 | 1.48372 | 0 | 0.355384 |
| standard_cudalstm_ensemble | shift_div_median_event_peak | 6 | 0.537531 | 0 | -0.00555642 |
| standard_cudalstm_ensemble | shift_div_q99 | 7 | 0.705684 | 0 | -0.161494 |
| standard_cudalstm_ensemble | shift_div_q99_minus_q95 | 4 | 1.43754 | 0 | -0.2478 |
